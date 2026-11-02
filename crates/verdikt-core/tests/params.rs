//! Per-NPC parameters: `feature <f> <w> [curve ...] times <param>` multiplies
//! a feature's (curved) value by another feature the game supplies per NPC,
//! so one brain file plays many personalities.

use verdikt_core::{explain::explain_row, Brain, CpuThinker, Decision, NpcCandidates};

const GUARD: &str = include_str!("../../../examples/roles/guard_params.brain");

fn cand(npc: u32) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: npc,
        trace_sample: 1,
        ..NpcCandidates::default()
    };
    c.legal_count = 3;
    c.legal_verbs[..3].copy_from_slice(&[0, 1, 2]);
    c
}

fn decide(brain: &Brain, rows: &[[f32; 4]]) -> Vec<Decision> {
    let n = rows.len();
    let raw: Vec<f32> = rows.iter().flatten().copied().collect();
    let mut th = CpuThinker::new(brain, n as u32, n as u32).unwrap();
    let cands: Vec<NpcCandidates> = (0..n as u32).map(cand).collect();
    let mut d = vec![Decision::default(); n];
    th.think_batch(brain, 1, None, &raw, 4, &cands, &mut d, n as u32)
        .unwrap();
    d
}

#[test]
fn one_brain_plays_a_brave_guard_and_a_timid_one() {
    let b = Brain::from_text(GUARD).unwrap();
    assert_eq!(b.feature_count(), 4);
    assert_eq!(b.input_count(), 6, "two derived columns");
    assert_eq!(b.input_label(4), "threat_level times bravery");
    assert_eq!(
        b.input_label(5),
        "threat_level curve logistic mid=0.5 k=10.0 times caution"
    );
    let (attack, flee) = (b.verb_id("attack").unwrap(), b.verb_id("flee").unwrap());
    // Same situation (threat 1.0, full health); only the parameters differ.
    let d = decide(
        &b,
        &[
            [1.0, 1.0, 1.0, 0.0], // brave, fearless: 2 + 1 vs hold 1
            [1.0, 1.0, 0.0, 1.0], // timid: flee 3*~1 - 1 = ~2 vs attack 1
            [1.0, 1.0, 0.0, 0.0], // neither: attack 1 vs hold 1 -> tie broken
            [0.0, 1.0, 1.0, 1.0], // no threat: attack 1, flee ~0 - 1
        ],
    );
    assert_eq!(d[0].action_id, attack, "{d:?}");
    assert_eq!(d[1].action_id, flee, "{d:?}");
    assert_ne!(d[2].action_id, flee, "{d:?}");
    assert_ne!(d[3].action_id, flee, "{d:?}");
}

#[test]
fn params_round_trip_through_text_and_bytes() {
    let b = Brain::from_text(GUARD).unwrap();
    let again = Brain::from_text(&b.to_text().unwrap()).unwrap();
    assert_eq!(again.curves(), b.curves());
    let bytes = b.to_bytes();
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        verdikt_core::brain::BRAIN_FORMAT_VERSION
    );
    let back = Brain::from_bytes(&bytes).unwrap();
    assert_eq!(back.curves(), b.curves());
    assert_eq!(back.to_text().unwrap(), b.to_text().unwrap());
}

#[test]
fn the_same_column_twice_is_one_column() {
    let text = GUARD.replace(
        "  feature hp_ratio 1.0\n",
        "  feature hp_ratio 1.0\naction charge\n  feature threat_level 0.5 times bravery\n",
    );
    let b = Brain::from_text(&text).unwrap();
    assert_eq!(b.input_count(), 6, "threat_level*bravery is shared");
}

#[test]
fn bad_times_lines_are_refused_with_the_line() {
    for (bad, want) in [
        ("times nerve", "unknown feature 'nerve' after 'times'"),
        ("times", "'times' needs exactly one feature name"),
        (
            "times bravery caution",
            "'times' needs exactly one feature name",
        ),
        (
            "times bravery curve step at=1",
            "'times' needs exactly one feature name",
        ),
        ("bogus", "got 'bogus'"),
    ] {
        let text = GUARD.replace(
            "  feature hp_ratio 1.0\n",
            &format!("  feature hp_ratio 1.0 {bad}\n"),
        );
        let e = Brain::from_text(&text).unwrap_err().to_string();
        assert!(e.contains(want), "{bad}: {e}");
        assert!(e.contains("line 26"), "{bad}: {e}");
    }
}

#[test]
fn a_missing_parameter_fails_the_row_not_the_batch() {
    let b = Brain::from_text(GUARD).unwrap();
    let d = decide(&b, &[[1.0, 1.0, f32::NAN, 1.0], [1.0, 1.0, 1.0, 0.0]]);
    assert_eq!(d[1].action_id, b.verb_id("attack").unwrap());
}

#[test]
fn explain_shows_the_param_term_under_its_feature() {
    let b = Brain::from_text(GUARD).unwrap();
    let raw = [1.0, 1.0, 0.5, 0.0];
    let e = explain_row(&b, None, &raw, &cand(0), Decision::default(), None).unwrap();
    let attack = &e.verbs[b.verb_id("attack").unwrap() as usize];
    let t = attack.terms.iter().find(|t| t.input == 4).unwrap();
    assert_eq!(t.feature, b.feature_id("threat_level").unwrap());
    assert_eq!(t.value, 0.5, "threat 1.0 times bravery 0.5");
    assert_eq!(t.contribution, 1.0);
}
