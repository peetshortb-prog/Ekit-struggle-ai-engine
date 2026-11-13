//! Step 8 (asked for): the out-of-band training log. Record what NPCs saw,
//! could do, did and earned; train offline; install only through hot-swap.

use ekit_core::{
    train, Brain, BrainSlots, CpuThinker, Decision, NpcCandidates, ObservationAdapter, TrainFile,
    TrainLog, TrainOptions, NO_ID,
};

/// Three verbs; the brain starts indifferent (bias 0.1 on 'hold' so it is
/// not a tie). The hidden rule of the world: 'charge' pays when hp is high
/// and threat is low, 'hide' pays when threat is high, 'hold' pays little.
const BRAIN: &str = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.0\n\
switch_cost = 0.0\nsafe_action = hold\nsurvive_action = hide\nfeatures = hp, threat\n\
styles = calm, bold\n\naction hold\n  bias 0.1\naction charge\n  feature hp 0.0\n\
action hide\n  feature threat 0.0\n\nstyle bold\n  charge bias 0.05\n";
const ADAPTER: &str = "schema_version = 1\n\
map health -> hp scale=0.01 bias=0.0 default=0.5\n\
map danger -> threat scale=1.0 bias=0.0 default=0.0\n";

fn reward(hp: f32, threat: f32, action: u32) -> f32 {
    match action {
        1 => hp - threat,  // charge
        2 => threat - 0.5, // hide
        _ => 0.0,          // hold
    }
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

fn cands(n: usize, style: u32) -> Vec<NpcCandidates> {
    (0..n)
        .map(|i| {
            let mut c = NpcCandidates {
                npc_id: i as u32,
                last_verb_id: NO_ID,
                style_id: style,
                target_mask: 1,
                legal_count: 3,
                ..NpcCandidates::default()
            };
            c.legal_verbs[..3].copy_from_slice(&[0, 1, 2]);
            c.target_scores[0] = 0.5;
            c
        })
        .collect()
}

/// Mean reward of `brain`'s decisions over `n` random situations.
fn score(brain: &Brain, ad: &ObservationAdapter, seed: u64, n: usize, style: u32) -> f32 {
    let mut rng = Lcg(seed);
    let raw: Vec<f32> = (0..n)
        .flat_map(|_| [rng.next() * 100.0, rng.next()])
        .collect();
    let cs = cands(n, style);
    let mut th = CpuThinker::new(brain, n as u32, 0).unwrap();
    let mut dec = vec![Decision::default(); n];
    th.think_batch(brain, 1, Some(ad), &raw, 2, &cs, &mut dec, n as u32)
        .unwrap();
    (0..n)
        .map(|i| reward(raw[2 * i] * 0.01, raw[2 * i + 1], dec[i].action_id))
        .sum::<f32>()
        / n as f32
}

#[test]
fn a_trained_brain_earns_more_and_installs_only_through_hot_swap() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let before = score(&brain, &ad, 99, 2000, 0);

    // The game plays: 100 pulses of 128 NPCs, half calm, half bold. To explore,
    // the "game" overrides the thinker's verb with a random legal one and
    // records that verb with its reward (a mod that learns does this on
    // purpose; the engine itself never picks at random).
    let mut log = TrainLog::new(&brain, 4 << 20).unwrap();
    let mut rng = Lcg(7);
    const PULSES: u64 = 100;
    const N: usize = 128;
    for pulse in 0..PULSES {
        let n = N;
        let raw: Vec<f32> = (0..n)
            .flat_map(|_| [rng.next() * 100.0, rng.next()])
            .collect();
        let cs = cands(n, u32::from(pulse % 2 == 1));
        let mut dec = vec![Decision::default(); n];
        let mut rewards = vec![0.0f32; n];
        for i in 0..n {
            let a = (rng.next() * 3.0) as u32 % 3;
            dec[i] = Decision {
                verb_id: a,
                action_id: a,
                target_id: 7,
                waypoint_id: NO_ID,
                score: 0.5,
            };
            rewards[i] = reward(raw[2 * i] * 0.01, raw[2 * i + 1], a);
        }
        // Rows with an unknown reward are kept but skipped; a row with no verb is not recorded.
        rewards[0] = f32::NAN;
        dec[1].action_id = NO_ID;
        let recorded = log
            .record_batch(pulse, Some(&ad), &raw, 2, &cs, &dec, &rewards)
            .unwrap();
        assert_eq!(recorded as usize, N - 1);
    }
    let rows = PULSES as u32 * (N as u32 - 1);
    assert_eq!((log.rows(), log.dropped()), (u64::from(rows), 0));

    // One file: the brain and the rows; it decodes to what was recorded.
    let bytes = log.to_bytes();
    let file = TrainFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.rows.len(), rows as usize);
    assert_eq!(file.rows[0].state_version, 0);
    assert!(file.rows[0].reward.is_nan());
    assert_eq!(file.rows[1].legal, [0, 1, 2]);
    assert_eq!(file.rows[1].features.len(), 2);
    for cut in [0usize, 20, 27, 40, bytes.len() / 2, bytes.len() - 1] {
        assert!(TrainFile::from_bytes(&bytes[..cut]).is_err(), "cut {cut}");
    }

    // Train offline. The result is readable text and earns more.
    let opts = TrainOptions {
        learning_rate: 0.05,
        passes: 3,
        max_change: 2.0,
    };
    let (trained, rep) = train(&brain, &file, opts).unwrap();
    assert_eq!(rep.rows, rows);
    assert_eq!(rep.rows_skipped, PULSES as u32, "the NaN rewards");
    assert_eq!(rep.rows_used, rows - PULSES as u32);
    assert!(
        rep.weights_changed > 0 && rep.max_abs_change <= 2.0,
        "{rep:?}"
    );
    let text = trained.to_text().unwrap();
    assert!(text.contains("action charge\n"), "{text}");
    let reread = Brain::from_text(&text).unwrap();
    assert_eq!(
        reread.brain_hash(),
        trained.brain_hash(),
        "the trained brain is a plain text file"
    );
    let after = score(&trained, &ad, 99, 2000, 0);
    let after_bold = score(&trained, &ad, 99, 2000, 1);
    assert!(
        after > before + 0.1,
        "mean reward before {before:.3}, after {after:.3} ({rep:?})"
    );
    assert!(
        after_bold > before + 0.1,
        "bold style learned too: {after_bold:.3}"
    );
    // The learned weights say what the world rewarded: charge wants hp and
    // fears threat, hide wants threat.
    let w = trained.layer_weights(0).unwrap();
    let a = 3;
    let (hp, threat, charge, hide) = (0, 1, 1, 2);
    assert!(
        w[hp * a + charge] > 0.0 && w[threat * a + charge] < 0.0,
        "{text}"
    );
    assert!(w[threat * a + hide] > 0.0, "{text}");
    // Deterministic: the same log and settings give the same file.
    let (again, _) = train(&brain, &file, opts).unwrap();
    assert_eq!(again.to_bytes(), trained.to_bytes());

    // The only way in is the hot-swap, which replays held-out rows first.
    let held: Vec<f32> = (0..16).flat_map(|i| [50.0 + i as f32, 0.3]).collect();
    let hc = cands(16, 0);
    let mut slots = BrainSlots::new(brain.clone(), ad.clone(), &held, 2, &hc).unwrap();
    let sr = slots.stage_text(&text, ADAPTER).unwrap();
    assert!(
        sr.changed_rows > 0,
        "the trained brain decides differently: {sr:?}"
    );
    assert!(slots.flip());
    assert_eq!(slots.live_brain().brain_hash(), trained.brain_hash());

    // A cap of 0.01 barely moves anything; bad options and the wrong brain are refused.
    let (tiny, rep) = train(
        &brain,
        &file,
        TrainOptions {
            max_change: 0.01,
            ..opts
        },
    )
    .unwrap();
    assert!(rep.max_abs_change <= 0.01 + 1e-6);
    assert!((score(&tiny, &ad, 99, 2000, 0) - before).abs() < 0.3);
    assert!(train(
        &brain,
        &file,
        TrainOptions {
            learning_rate: 0.0,
            ..opts
        }
    )
    .is_err());
    assert!(train(&brain, &file, TrainOptions { passes: 0, ..opts }).is_err());
    let other =
        Brain::from_text(&BRAIN.replace("features = hp, threat", "features = hp, threat, x"))
            .unwrap();
    assert!(train(&other, &file, opts).is_err());
}

#[test]
fn the_training_ring_keeps_the_latest_rows_and_records_nothing_per_call() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    // Room for 10 rows of (9 + 64 + 2) words.
    let mut log = TrainLog::new(&brain, 10 * 75 * 4).unwrap();
    assert!(TrainLog::new(&brain, 74 * 4).is_err());
    let cs = cands(4, 0);
    let raw = [80.0f32, 0.2, 80.0, 0.2, 80.0, 0.2, 80.0, 0.2];
    let dec = vec![
        Decision {
            action_id: 1,
            ..Decision::default()
        };
        4
    ];
    for pulse in 0..7u64 {
        log.record_batch(pulse, Some(&ad), &raw, 2, &cs, &dec, &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
    }
    assert_eq!((log.rows(), log.dropped()), (10, 18));
    let file = TrainFile::from_bytes(&log.to_bytes()).unwrap();
    assert_eq!(file.dropped_before, 18);
    assert_eq!(
        file.rows
            .iter()
            .map(|r| r.state_version)
            .collect::<Vec<_>>(),
        [4, 4, 5, 5, 5, 5, 6, 6, 6, 6]
    );
    // Short raw data and a stride mismatch are not recorded / refused.
    assert_eq!(
        log.record_batch(9, Some(&ad), &raw[..6], 2, &cs, &dec, &[1.0; 4])
            .unwrap(),
        3
    );
    assert!(log
        .record_batch(9, Some(&ad), &raw, 3, &cs, &dec, &[1.0; 4])
        .is_err());
    assert!(log
        .record_batch(9, Some(&ad), &raw, 2, &cs, &dec, &[1.0; 3])
        .is_err());
}

#[test]
fn review_regressions_verbs_past_32_and_interrupt_style() {
    // 1. Brains may have far more than 32 actions; a chosen verb past 31 must
    //    train, and an illegal one past 31 must not.
    let mut text = String::from(
        "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.0\nswitch_cost = 0.0\n\
         safe_action = a0\nsurvive_action = a0\nfeatures = x\n\n",
    );
    for a in 0..40 {
        text.push_str(&format!("action a{a}\n  bias 0.0\n"));
    }
    let brain = Brain::from_text(&text).unwrap();
    let mut log = TrainLog::new(&brain, 1 << 16).unwrap();
    let mut c = NpcCandidates {
        legal_count: 2,
        ..NpcCandidates::default()
    };
    c.legal_verbs[..2].copy_from_slice(&[31, 35]);
    let legal = Decision {
        action_id: 35,
        ..Decision::default()
    };
    let illegal = Decision {
        action_id: 36,
        ..Decision::default()
    };
    log.record_batch(
        1,
        None,
        &[1.0, 1.0],
        0,
        &[c, c],
        &[legal, illegal],
        &[1.0, 1.0],
    )
    .unwrap();
    let file = TrainFile::from_bytes(&log.to_bytes()).unwrap();
    assert_eq!(file.rows[0].legal, [31, 35]);
    let (trained, rep) = train(&brain, &file, TrainOptions::default()).unwrap();
    assert_eq!((rep.rows_used, rep.rows_skipped), (1, 1), "{rep:?}");
    let b = trained.layer_bias(0).unwrap();
    assert!(b[35] > 0.0, "verb 35 learned");
    assert_eq!(b[36], 0.0, "illegal verb 36 did not");

    // 2. A row under interrupt was scored with the brain's interrupt style, so
    //    its reward trains that slice, not the row's own style.
    let brain = Brain::from_text(BRAIN).unwrap(); // styles calm, bold; no interrupt_style
    let with_is = Brain::from_text(&BRAIN.replace(
        "styles = calm, bold\n",
        "styles = calm, bold\ninterrupt_style = bold\n",
    ))
    .unwrap();
    let mut log = TrainLog::new(&with_is, 1 << 16).unwrap();
    let mut c = cands(1, 0)[0];
    c.interrupt = 1;
    let d = Decision {
        action_id: 1,
        ..Decision::default()
    };
    log.record_batch(1, None, &[0.9, 0.1], 0, &[c], &[d], &[1.0])
        .unwrap();
    let file = TrainFile::from_bytes(&log.to_bytes()).unwrap();
    assert_eq!(
        file.rows[0].style_id, 1,
        "recorded under the interrupt style"
    );
    let (trained, rep) = train(&with_is, &file, TrainOptions::default()).unwrap();
    assert_eq!(rep.rows_used, 1);
    assert_eq!(trained.layer_bias(0).unwrap()[1], 0.0, "calm untouched");
    assert!(
        trained.layer_bias_styled(1, 0).unwrap()[1] > 0.05,
        "bold learned"
    );
    // Without an interrupt style the row's own style is used.
    let mut log = TrainLog::new(&brain, 1 << 16).unwrap();
    log.record_batch(1, None, &[0.9, 0.1], 0, &[c], &[d], &[1.0])
        .unwrap();
    assert_eq!(
        TrainFile::from_bytes(&log.to_bytes()).unwrap().rows[0].style_id,
        0
    );
    // 3. A log of another feature order is refused.
    let swapped =
        Brain::from_text(&BRAIN.replace("features = hp, threat", "features = threat, hp")).unwrap();
    assert!(train(&swapped, &file, TrainOptions::default()).is_err());
}
