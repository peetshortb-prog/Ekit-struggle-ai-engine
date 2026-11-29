//! `scoring = considerations`: bounded, multiplicative scoring.

use ekit_core::brain::{consideration_factor, consideration_mod_factor, BRAIN_FORMAT_VERSION};
use ekit_core::explain::explain_row;
use ekit_core::{Brain, CoreError, CpuThinker, Decision, NpcCandidates, Scoring, NO_ID};

const SOLDIER: &str = include_str!("../../../examples/considerations_soldier.brain");

/// A two-verb brain: `rest` (one consideration) and `work` (two).
const SMALL: &str = "brain_version = 1
schema_version = 1
min_format = 14
confidence_threshold = 0.0
scoring = considerations
safe_action = rest
features = tired, task
target_features = distance

action rest
  consider tired curve clamp lo=0 hi=1

action work
  weight 1.0
  consider task curve clamp lo=0 hi=1
  consider tired curve points 0:1 1:0
";

fn cand(npc: u32, verbs: &[u32]) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: npc,
        trace_sample: 1,
        ..NpcCandidates::default()
    };
    c.legal_count = verbs.len() as u32;
    c.legal_verbs[..verbs.len()].copy_from_slice(verbs);
    c
}

fn decide(
    brain: &Brain,
    rows: &[Vec<f32>],
    cands: &[NpcCandidates],
) -> (Vec<Decision>, CpuThinker) {
    let n = rows.len();
    let fc = brain.feature_count() as usize;
    let raw: Vec<f32> = rows.iter().flatten().copied().collect();
    let mut th = CpuThinker::new(brain, n as u32, n as u32).unwrap();
    let mut d = vec![
        Decision {
            verb_id: NO_ID,
            action_id: NO_ID,
            target_id: NO_ID,
            waypoint_id: NO_ID,
            score: 0.0,
        };
        n
    ];
    th.think_batch(brain, 1, None, &raw, fc, cands, &mut d, n as u32)
        .unwrap();
    (d, th)
}

#[test]
fn the_compensation_factor_is_dave_marks() {
    // n = 1: the response itself; 0 and 1 are fixed points for every n.
    for s in [0.0f32, 0.1, 0.5, 0.9, 1.0] {
        assert_eq!(consideration_factor(s, consideration_mod_factor(1)), s);
        for n in 1..9 {
            let m = consideration_mod_factor(n);
            let f = consideration_factor(s, m);
            assert!(f >= s && f <= 1.0, "{s} {n} {f}");
        }
    }
    assert_eq!(consideration_mod_factor(0), 0.0);
    assert_eq!(consideration_mod_factor(2), 0.5);
    assert_eq!(consideration_mod_factor(4), 0.75);
    for n in 1..9 {
        let m = consideration_mod_factor(n);
        assert_eq!(consideration_factor(0.0, m), 0.0);
        assert_eq!(consideration_factor(1.0, m), 1.0);
    }
    // Two considerations at 0.5: 0.5 + 0.5 * 0.5 * 0.5 = 0.625 each,
    // 0.390625 together (vs 0.25 uncompensated).
    let f = consideration_factor(0.5, consideration_mod_factor(2));
    assert_eq!(f, 0.625);
    assert_eq!(f * f, 0.390_625);
    // Outside 0..1 and non-finite responses.
    assert_eq!(consideration_factor(-3.0, 0.5), 0.0);
    assert_eq!(consideration_factor(7.0, 0.5), 1.0);
    assert_eq!(consideration_factor(f32::NAN, 0.5), 0.0);
    assert_eq!(consideration_factor(f32::INFINITY, 0.5), 0.0);
    // Exact bits, the same on every platform (only + - * and a compare).
    let cases: [(f32, usize, u32); 4] = [
        (0.3, 3, 0x3ee1_47ae),
        (0.123_456, 5, 0x3e57_1180),
        (0.99, 7, 0x3f7f_9cc3),
        (0.001, 2, 0x3ac4_8ae0),
    ];
    for (s, n, bits) in cases {
        let got = consideration_factor(s, consideration_mod_factor(n));
        assert_eq!(
            got.to_bits(),
            bits,
            "factor({s}, n={n}) = {:#010x}",
            got.to_bits()
        );
    }
}

#[test]
fn the_example_loads_and_round_trips_through_text_and_bytes() {
    let b = Brain::from_text(SOLDIER).unwrap();
    assert_eq!(b.scoring(), Scoring::Considerations);
    assert_eq!(b.temperature(), 0.1);
    let flee = b.verb_id("flee").unwrap() as usize;
    let advance = b.verb_id("advance").unwrap() as usize;
    assert_eq!(b.action_weight(0, flee), Some(1.5));
    let aggressive = b.style_id("aggressive").unwrap();
    assert_eq!(b.action_weight(aggressive, advance), Some(1.3));
    assert_eq!(b.action_weight(aggressive, flee), Some(1.0));
    assert_eq!(b.consideration_count(advance), 5, "4 consider + 1 target");
    let text = b.to_text().unwrap();
    assert!(text.contains("scoring = considerations"), "{text}");
    assert!(text.contains("  target distance curve points"), "{text}");
    assert!(text.contains("  advance weight 1.3"), "{text}");
    let again = Brain::from_text(&text).unwrap();
    assert_eq!(again, b);
    let bytes = b.to_bytes();
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        BRAIN_FORMAT_VERSION
    );
    assert_eq!(Brain::from_bytes(&bytes).unwrap(), b);
    // A utility brain still says nothing about scoring.
    let u = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    assert_eq!(u.scoring(), Scoring::Utility);
    assert!(!u.to_text().unwrap().contains("scoring"));
}

fn line_of(text: &str) -> (usize, String) {
    match Brain::from_text(text).unwrap_err() {
        CoreError::FileSyntax { line, msg, .. } => (line, msg),
        e => panic!("{e}"),
    }
}

#[test]
fn mistakes_name_their_line() {
    let cases = [
        (
            SMALL.replace("  consider task", "  feature task 1.0\n  consider task"),
            15,
            "consider <feature> curve",
        ),
        (
            SMALL.replace("  weight 1.0\n", "  bias 1.0\n"),
            14,
            "not a bias",
        ),
        (
            SMALL.replace("  weight 1.0\n", "  weight -1\n"),
            14,
            "0 or more",
        ),
        (
            SMALL.replace("  weight 1.0\n", "  weight 1.0\n  weight 2.0\n"),
            15,
            "two weight lines",
        ),
        (
            SMALL.replace("  weight 1.0\n", "  target distance 1.0\n"),
            14,
            "target <target feature> curve",
        ),
        (
            SMALL.replace("scoring = considerations", "scoring = fuzzy"),
            5,
            "'utility' or 'considerations'",
        ),
        (
            SMALL.replace(
                "scoring = considerations",
                "scoring = considerations\ntemperature = -1",
            ),
            6,
            "temperature",
        ),
        (
            SMALL
                .replace("scoring = considerations\n", "temperature = 0.5\n")
                .replace("  weight 1.0\n", ""),
            5,
            "needs 'scoring = considerations'",
        ),
        (
            SMALL
                .replace("scoring = considerations\n", "")
                .replace("  consider task", "  feature task 1.0\n  consider task"),
            13,
            "'weight <n>' is an action's priority",
        ),
    ];
    for (text, line, msg) in cases {
        let (l, m) = line_of(&text);
        assert_eq!(l, line, "{m}");
        assert!(m.contains(msg), "line {l}: {m}");
    }
    // A style may change weights only.
    let styled = SMALL.replace("features = tired", "styles = a, b\nfeatures = tired")
        + "\nstyle b\n  work weight 2\n  rest feature tired 1.0\n";
    let (l, m) = line_of(&styled);
    assert_eq!(l, 21, "{m}");
    assert!(m.contains("'<action> weight <number>'"), "{m}");
}

#[test]
fn the_score_is_weight_times_the_compensated_product() {
    let b = Brain::from_text(SMALL).unwrap();
    // tired 0.25: rest = 0.25 (one consideration, no compensation);
    // work = f(0.5) * f(0.75) with n = 2.
    let rows = vec![vec![0.25, 0.5]];
    let (d, th) = decide(&b, &rows, &[cand(1, &[0, 1])]);
    let m = consideration_mod_factor(2);
    let work = consideration_factor(0.5, m) * consideration_factor(0.75, m);
    assert_eq!(d[0].action_id, 1);
    assert_eq!(d[0].score, work, "the decision carries the score");
    // temperature 0: all the probability on the winner.
    assert_eq!(th.row_scores(0).unwrap(), &[0.0, 1.0]);

    // Tripling rest's weight changes rest only: work scores the same bits.
    let heavy =
        Brain::from_text(&SMALL.replace("action rest\n", "action rest\n  weight 3.0\n")).unwrap();
    let x = explain_row(&heavy, None, &rows[0], &cand(1, &[0, 1]), d[0], None).unwrap();
    assert_eq!(x.verbs[0].logit, 0.75);
    assert_eq!(x.verbs[1].logit, work);
    assert_eq!(x.decision.action_id, 0);
    assert_eq!(x.decision.score, 0.75);
}

#[test]
fn a_zero_factor_vetoes_and_the_threshold_reads_the_score() {
    let b = Brain::from_text(SMALL).unwrap();
    // No task: work's product is 0, so it is vetoed even when rest scores 0
    // too; then nothing is legal and the NPC keeps its decision.
    let (d, th) = decide(
        &b,
        &[vec![0.0, 0.0], vec![0.1, 0.0]],
        &[cand(1, &[0, 1]), cand(2, &[1])],
    );
    assert_eq!(d[0].action_id, NO_ID, "{d:?}");
    assert!(th.row_scores(0).is_none());
    assert_eq!(d[1].action_id, NO_ID, "{d:?}");

    // confidence_threshold compares the winning score: work 0.3 < 0.4.
    let t = Brain::from_text(
        &SMALL.replace("confidence_threshold = 0.0", "confidence_threshold = 0.4"),
    )
    .unwrap();
    let (d, _) = decide(&t, &[vec![0.05, 0.3]], &[cand(1, &[0, 1])]);
    assert_eq!(d[0].action_id, 0, "safe_action replaces a weak pick: {d:?}");
    assert_eq!(d[0].score, 0.05);
}

#[test]
fn temperature_softens_the_probabilities_through_the_engines_exp() {
    let b = Brain::from_text(&SMALL.replace(
        "scoring = considerations",
        "scoring = considerations\ntemperature = 0.25",
    ))
    .unwrap();
    let (d, th) = decide(&b, &[vec![0.5, 1.0]], &[cand(1, &[0, 1])]);
    let p = th.row_scores(0).unwrap();
    let m = consideration_mod_factor(2);
    let rest = 0.5f32;
    let work = consideration_factor(1.0, m) * consideration_factor(0.5, m);
    assert_eq!(d[0].action_id, 1);
    // Softmax of score / T with the engine's exp and its f64 sum.
    let (zr, zw) = (rest / 0.25, work / 0.25);
    let mx = zr.max(zw);
    let (er, ew) = (
        ekit_core::dmath::exp(zr - mx),
        ekit_core::dmath::exp(zw - mx),
    );
    let s = f64::from(er) + f64::from(ew);
    assert_eq!(p[0], (f64::from(er) / s) as f32);
    assert_eq!(p[1], (f64::from(ew) / s) as f32);
    assert!(p[0] > 0.1 && p[1] > 0.5, "{p:?}");
}

#[test]
fn target_lines_multiply_in_and_pick_the_target() {
    let text = SMALL.replace(
        "  consider tired curve points 0:1 1:0\n",
        "  consider tired curve points 0:1 1:0\n  target distance curve points 0:1 10:0\n",
    );
    let b = Brain::from_text(&text).unwrap();
    assert_eq!(b.consideration_count(1), 3);
    let mut c = cand(1, &[0, 1]);
    c.target_mask = 0b111;
    c.target_ids[..3].copy_from_slice(&[40, 41, 42]);
    c.target_scores[..3].copy_from_slice(&[9.0, 0.0, 0.0]); // ignored by work
    c.target_features[0] = 8.0;
    c.target_features[ekit_core::MAX_TARGET_FEATURES] = 2.0;
    c.target_features[2 * ekit_core::MAX_TARGET_FEATURES] = f32::NAN; // counts as 0
    let (d, _) = decide(&b, &[vec![0.0, 1.0]], &[c]);
    let m = consideration_mod_factor(3);
    let want =
        consideration_factor(1.0, m) * consideration_factor(1.0, m) * consideration_factor(0.8, m);
    assert_eq!(d[0].action_id, 1);
    assert_eq!(d[0].target_id, 41, "the nearest target");
    assert_eq!(d[0].score, want);
    // rest has no target line: it aims at the best game score, unchanged.
    let x = explain_row(&b, None, &[0.0, 1.0], &c, d[0], None).unwrap();
    assert_eq!(x.verbs[0].target_id, 40);
    let w = &x.verbs[1];
    assert_eq!(w.logit, want);
    assert_eq!(w.target_id, 41);
    assert_eq!(w.factors.len(), 3, "{w:?}");
    assert!(w.factors[2].target);
    assert_eq!(w.factors[2].value, 2.0);
    assert_eq!(w.factors[2].response, 0.8);
    assert_eq!(w.factors[2].factor, consideration_factor(0.8, m));
    assert!(w.terms.is_empty());
    // No legal target: the target line is skipped.
    let mut none = c;
    none.target_mask = 0;
    let (d, _) = decide(&b, &[vec![0.0, 1.0]], &[none]);
    assert_eq!(d[0].target_id, NO_ID);
    assert_eq!(
        d[0].score,
        consideration_factor(1.0, m) * consideration_factor(1.0, m)
    );
}

#[test]
fn switch_cost_keep_bonus_and_supervisor_rules_still_apply() {
    let b = Brain::from_text(SOLDIER).unwrap();
    let flee = b.verb_id("flee").unwrap();
    let hold = b.verb_id("hold_cover").unwrap();
    // Badly hurt under fire: flee (weight 1.5) wins.
    let hurt = vec![0.1, 0.8, 1.0, 2.5, 0.0];
    let all = [0, 1, 2, 3];
    let (d, _) = decide(&b, std::slice::from_ref(&hurt), &[cand(1, &all)]);
    assert_eq!(d[0].action_id, flee, "{d:?}");
    // Not legal: never chosen.
    let (d, _) = decide(&b, std::slice::from_ref(&hurt), &[cand(1, &[0, 1, 2])]);
    assert_ne!(d[0].action_id, flee, "{d:?}");
    // Interrupt forces survive_action, even where another verb scores higher.
    let mut c = cand(1, &all);
    c.interrupt = 1;
    let shaken = vec![0.4, 1.0, 0.5, 0.5, 0.0];
    let (d, _) = decide(&b, std::slice::from_ref(&shaken), &[c]);
    assert_eq!(d[0].action_id, flee);
    let (d, _) = decide(&b, &[shaken], &[cand(1, &all)]);
    assert_ne!(d[0].action_id, flee);
    // A verb scored 0 is not legal for the row, as a consider veto is: at
    // full health flee is out even under interrupt, and the safe verb plays.
    let calm = vec![1.0, 1.0, 0.5, 0.0, 0.0];
    let (d, _) = decide(&b, std::slice::from_ref(&calm), &[c]);
    assert_eq!(d[0].action_id, hold);
    // keep_bonus / switch_cost are added to the bounded score.
    let mut c = cand(1, &all);
    c.last_verb_id = hold;
    let x = explain_row(&b, None, &calm, &c, Decision::default(), None).unwrap();
    assert_eq!(x.verbs[hold as usize].switch_term, 0.05);
    assert_eq!(x.verbs[flee as usize].switch_term, -0.05);
    let v = &x.verbs[hold as usize];
    assert_eq!(v.logit, v.bias * v.consider + 0.05);
}

#[test]
fn a_utility_brain_refuses_considerations_only_lines() {
    let u = include_str!("../../../examples/sample_role.brain");
    let e =
        Brain::from_text(&u.replace("action flank\n", "action flank\n  weight 2\n")).unwrap_err();
    assert!(
        e.to_string()
            .contains("'weight <n>' is an action's priority"),
        "{e}"
    );
    // The binary reader runs the same check (`with_scoring`): a brain with
    // feature weights cannot become a considerations brain.
    let ub = Brain::from_text(u).unwrap();
    assert!(ub
        .clone()
        .with_scoring(Scoring::Considerations, 0.0)
        .is_err());
    assert!(ub.with_scoring(Scoring::Utility, 0.5).is_err());
    // An unknown scoring tag is refused. The tag sits just before the
    // temperature, found as the first byte that differs at another one.
    let b = Brain::from_text(SMALL).unwrap();
    let mut bytes = b.to_bytes();
    let other = b
        .clone()
        .with_scoring(Scoring::Considerations, 1.0)
        .unwrap()
        .to_bytes();
    // 1.0 is 00 00 80 3f: its third byte is the first to differ from 0.0.
    let temp_at = bytes.iter().zip(&other).position(|(x, y)| x != y).unwrap() - 2;
    let tag_at = temp_at - 4;
    assert_eq!(bytes[tag_at..tag_at + 4], 1u32.to_le_bytes());
    bytes[tag_at..tag_at + 4].copy_from_slice(&7u32.to_le_bytes());
    assert!(Brain::from_bytes(&bytes).is_err());
}

/// The worked example in README ("Bounded scoring").
#[test]
fn the_readme_worked_example() {
    let text = "brain_version = 1
schema_version = 1
confidence_threshold = 0.0
scoring = considerations
temperature = 0
safe_action = advance
features = hp_ratio, ammo_ratio
target_features = distance

action advance
  consider hp_ratio curve points 0:0 0.3:0.4 0.8:1
  consider ammo_ratio curve points 0:0 0.2:0.5 0.5:1
  target distance curve points 1:1 10:0.3

action flee
  weight 1.5
  consider hp_ratio curve points 0:1 0.25:0.8 0.5:0
";
    let b = Brain::from_text(text).unwrap();
    let mut c = cand(1, &[0, 1]);
    c.target_mask = 1;
    c.target_features[0] = 2.0;
    let x = explain_row(&b, None, &[0.8, 0.35], &c, Decision::default(), None).unwrap();
    let adv = &x.verbs[0];
    let r: Vec<f32> = adv.factors.iter().map(|f| f.response).collect();
    let f: Vec<f32> = adv.factors.iter().map(|f| f.factor).collect();
    assert_eq!(r[0], 1.0);
    assert!(
        (r[1] - 0.75).abs() < 1e-6 && (r[2] - 0.922).abs() < 1e-3,
        "{r:?}"
    );
    assert!(
        (f[1] - 0.875).abs() < 1e-6 && (f[2] - 0.97).abs() < 1e-3,
        "{f:?}"
    );
    assert!((adv.logit - 0.85).abs() < 0.005, "{}", adv.logit);
    assert_eq!(x.verbs[1].logit, 0.0);
    assert_eq!(x.decision.action_id, 0);
}
