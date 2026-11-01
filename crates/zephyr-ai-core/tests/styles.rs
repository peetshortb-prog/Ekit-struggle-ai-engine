//! Step 7: playstyles. `style_id` selects a weight slice per row in one pass,
//! an interrupt switches a row to the brain's `interrupt_style`, and the
//! row's own style returns when the interrupt clears.

use zephyr_ai_core::{
    Brain, BrainSlots, CpuThinker, Decision, NpcCandidates, ObservationAdapter, TraceReason, NO_ID,
};

const BRAIN: &str = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.1\n\
switch_cost = 0.0\nsafe_action = hold\nsurvive_action = flee\nfeatures = hp, threat\n\
styles = calm, aggressive, cautious\ninterrupt_style = cautious\n\n\
action hold\n  bias 0.5\n\
action advance\n  feature hp 1.0\n  feature threat -2.0\n\
action flee\n  feature threat 1.0\n\n\
style aggressive\n  advance feature threat 0.5\n  advance bias 1.0\n\n\
style cautious\n  flee bias 3.0\n";

const ADAPTER: &str = "schema_version = 1\n\
map health -> hp scale=0.01 bias=0.0 default=1.0\n\
map danger -> threat scale=1.0 bias=0.0 default=0.0\n";

fn cand(style: u32, interrupt: bool) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: style * 10 + u32::from(interrupt),
        interrupt: u32::from(interrupt),
        trace_sample: 1,
        style_id: style,
        last_verb_id: NO_ID,
        target_mask: 1,
        legal_count: 3,
        ..NpcCandidates::default()
    };
    c.legal_verbs[..3].copy_from_slice(&[0, 1, 2]);
    c.target_scores[0] = 0.5;
    c
}

fn decide(
    brain: &Brain,
    ad: &ObservationAdapter,
    cands: &[NpcCandidates],
) -> (
    Vec<Decision>,
    Vec<zephyr_ai_core::TraceEntry>,
    zephyr_ai_core::ThinkReport,
) {
    let n = cands.len();
    let mut th = CpuThinker::new(brain, n as u32, n as u32).unwrap();
    // health 80, danger 1.0 for every row.
    let raw: Vec<f32> = (0..n).flat_map(|_| [80.0f32, 1.0]).collect();
    let mut dec = vec![Decision::default(); n];
    let rep = th
        .think_batch(brain, 1, Some(ad), &raw, 2, cands, &mut dec, n as u32)
        .unwrap();
    (dec, th.traces().to_vec(), rep)
}

#[test]
fn a_style_changes_the_decision_and_an_interrupt_switches_and_restores_it() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let (hold, advance, flee) = (0u32, 1u32, 2u32);
    // Scores at hp 0.8, threat 1.0: calm: hold 0.5, advance -1.2, flee 1.0 -> flee.
    // Aggressive: advance = 1.0 + 0.8 + 0.5 = 2.3 -> advance. Cautious: flee 4.0.
    let (dec, traces, rep) = decide(
        &brain,
        &ad,
        &[cand(0, false), cand(1, false), cand(2, false)],
    );
    assert_eq!(rep.rows_processed, 3);
    assert_eq!(
        [dec[0].action_id, dec[1].action_id, dec[2].action_id],
        [flee, advance, flee]
    );
    assert_eq!(
        traces.iter().map(|t| t.style_id).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    // The trace's top feature follows the style's weights: aggressive's
    // advance won on hp (1.0 * 0.8) over its threat term (0.5).
    assert_eq!(traces[1].top_feature_id, brain.feature_id("hp").unwrap());

    // Under interrupt an aggressive row is scored as cautious (and the
    // supervisor forces flee anyway); when the flag clears it is aggressive again.
    let (dec, traces, _) = decide(&brain, &ad, &[cand(1, true), cand(1, false)]);
    assert_eq!(dec[0].action_id, flee);
    assert_eq!(
        traces[0].style_id, 2,
        "interrupt_style while the flag is up"
    );
    assert_eq!(traces[0].reason, TraceReason::Interrupt as u32);
    assert_eq!(dec[1].action_id, advance);
    assert_eq!(
        traces[1].style_id, 1,
        "the row's own style once the flag clears"
    );

    // A style the brain lacks fails that row only; it keeps its decision.
    let mut bad = cand(7, false);
    bad.npc_id = 99;
    let n = 3;
    let mut th = CpuThinker::new(&brain, n, n).unwrap();
    let raw: Vec<f32> = (0..n).flat_map(|_| [80.0f32, 1.0]).collect();
    let mut dec = vec![
        Decision {
            action_id: hold,
            verb_id: 0,
            ..Decision::default()
        };
        n as usize
    ];
    let rep = th
        .think_batch(
            &brain,
            1,
            Some(&ad),
            &raw,
            2,
            &[cand(0, false), bad, cand(1, false)],
            &mut dec,
            n,
        )
        .unwrap();
    assert_eq!((rep.rows_processed, rep.rows_failed), (2, 1));
    assert_eq!(dec[1].action_id, hold, "kept");
    assert_eq!([dec[0].action_id, dec[2].action_id], [flee, advance]);

    // Styles in any mix give exactly what each style gives alone.
    let mixed: Vec<NpcCandidates> = (0..300u32)
        .map(|i| {
            let mut c = cand([0, 2, 1, 1, 0, 2, 2][i as usize % 7], i % 11 == 0);
            c.npc_id = i;
            c
        })
        .collect();
    let (dec_mixed, traces_mixed, _) = decide(&brain, &ad, &mixed);
    for (i, c) in mixed.iter().enumerate() {
        let (one, tr, _) = decide(&brain, &ad, &[*c]);
        assert_eq!(dec_mixed[i], one[0], "row {i}");
        assert_eq!(traces_mixed[i], tr[0], "row {i}");
    }

    // A brain without `styles =` is style 0 only, and style 0 rows see no change.
    let plain_text = BRAIN.replace(
        "styles = calm, aggressive, cautious\ninterrupt_style = cautious\n",
        "",
    );
    let plain = Brain::from_text(plain_text.split("\nstyle aggressive").next().unwrap()).unwrap();
    assert_eq!(plain.style_count(), 1);
    let (dec_plain, _, _) = decide(&plain, &ad, &[cand(0, false), cand(0, true)]);
    let (dec_styled, _, _) = decide(&brain, &ad, &[cand(0, false), cand(0, false)]);
    assert_eq!(dec_plain[0], dec_styled[0]);
}

#[test]
fn hot_swap_requires_the_same_style_names() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let cands = [cand(0, false), cand(1, false), cand(2, false)];
    let raw = [80.0f32, 1.0, 80.0, 1.0, 80.0, 1.0];
    let mut slots = BrainSlots::new(brain.clone(), ad.clone(), &raw, 2, &cands).unwrap();
    // Same styles, one weight changed: accepted.
    slots
        .stage_text(&BRAIN.replace("flee bias 3.0", "flee bias 2.0"), ADAPTER)
        .unwrap();
    assert!(slots.flip());
    // Renamed style: refused, the live pair stays.
    let e = slots
        .stage_text(&BRAIN.replace("cautious", "careful"), ADAPTER)
        .unwrap_err();
    assert!(format!("{e:?}").contains("styles differ"), "{e:?}");
    assert!(!slots.flip());
    assert_eq!(slots.live_brain().style_names()[2], "cautious");
}

#[test]
fn row_scores_are_the_softmax_behind_each_decision() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let mut th = CpuThinker::new(&brain, 4, 4).unwrap();
    let raw = [80.0f32, 1.0, 80.0, 1.0, 80.0, 1.0];
    let mut c2 = cand(0, false);
    c2.legal_count = 2; // hold and advance only: flee is masked
    let cands = [cand(0, false), cand(1, false), c2];
    let mut dec = vec![Decision::default(); 3];
    assert!(th.row_scores(0).is_none(), "nothing scored before a call");
    let rep = th
        .think_batch(&brain, 1, Some(&ad), &raw, 2, &cands, &mut dec, 3)
        .unwrap();
    assert_eq!(rep.rows_processed, 3);
    for r in 0..3u32 {
        let p = th.row_scores(r).unwrap();
        assert_eq!(p.len(), 3);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{p:?}");
        // The decision's score is the chosen verb's share among the legal verbs.
        let c = &cands[r as usize];
        let legal_sum: f32 = c.legal_verbs[..c.legal_count as usize]
            .iter()
            .map(|&v| p[v as usize])
            .sum();
        let chosen = p[dec[r as usize].action_id as usize] / legal_sum;
        assert!(
            (chosen - dec[r as usize].score).abs() < 1e-6,
            "row {r}: {chosen} vs {}",
            dec[r as usize].score
        );
        // The chosen verb has the largest score among the legal ones.
        let best = c.legal_verbs[..c.legal_count as usize]
            .iter()
            .copied()
            .max_by(|&x, &y| p[x as usize].partial_cmp(&p[y as usize]).unwrap())
            .unwrap();
        assert_eq!(best, dec[r as usize].action_id, "row {r}");
    }
    assert!(th.row_scores(3).is_none(), "past the batch");
    // A threaded call does not expose scores; a failed row has none.
    let mut many = CpuThinker::with_threads(&brain, 2048, 0, 3).unwrap();
    let big: Vec<NpcCandidates> = (0..2048).map(|_| cand(0, false)).collect();
    let braw: Vec<f32> = (0..2048).flat_map(|_| [80.0f32, 1.0]).collect();
    let mut bdec = vec![Decision::default(); 2048];
    many.think_batch(&brain, 1, Some(&ad), &braw, 2, &big, &mut bdec, 2048)
        .unwrap();
    assert!(many.row_scores(0).is_none());
    let mut bad = cand(0, false);
    bad.style_id = 9;
    th.think_batch(
        &brain,
        1,
        Some(&ad),
        &raw,
        2,
        &[bad, cand(0, false), cand(0, false)],
        &mut dec,
        3,
    )
    .unwrap();
    assert!(th.row_scores(0).is_none(), "a failed row has no scores");
    assert!(th.row_scores(1).is_some());
}
