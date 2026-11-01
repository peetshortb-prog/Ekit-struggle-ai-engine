//! Build-order step 4: hot-swap of the brain + adapter pair.
//!
//! A good pair is staged off the pulse and becomes live only at `flip`; a bad
//! file, an incompatible pair or a failed replay keeps the live pair and
//! returns an error; LifeTable goals and memory survive a good swap and a
//! refused one.

use zephyr_ai_core::thinker::TraceReason;
use zephyr_ai_core::Brain;
use zephyr_ai_core::{
    BrainSlots, CoreError, CpuThinker, Decision, LifeTable, NpcCandidates, ObservationAdapter,
    NO_ID,
};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;

/// Which error a refused stage must return.
type ErrCheck = fn(&CoreError) -> bool;

/// Candidates with every verb legal and two targets.
fn cand(npc: u32, interrupt: bool) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: npc,
        interrupt: interrupt as u32,
        trace_sample: 1,
        target_mask: 0b11,
        waypoint_mask: 0b1,
        ..NpcCandidates::default()
    };
    c.target_ids = [70, 80, 0, 0, 0, 0, 0, 0];
    c.target_scores = [0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    c.waypoint_ids[0] = 5;
    c.legal_count = 4;
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    c
}

/// Held-out rows: calm, low ammo, under fire, near cover.
const REPLAY_RAW: [f32; 4 * FIELDS] = [
    100.0, 10.0, 5.0, 0.0, 0.0, //
    100.0, 0.0, 5.0, 0.0, 0.0, //
    30.0, 5.0, 1.0, 2.0, 0.0, //
    80.0, 6.0, 0.5, 0.5, 0.5, //
];

fn replay_cands() -> Vec<NpcCandidates> {
    (0..4).map(|i| cand(i, false)).collect()
}

fn slots() -> BrainSlots {
    let brain = Brain::from_text(BRAIN).unwrap();
    let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    BrainSlots::new(brain, adapter, &REPLAY_RAW, FIELDS, &replay_cands()).unwrap()
}

/// The sample brain with `from` replaced by `to` (exactly once).
fn edit(from: &str, to: &str) -> String {
    assert_eq!(BRAIN.matches(from).count(), 1, "{from:?}");
    BRAIN.replacen(from, to, 1)
}

/// One decision for one calm row with the live pair.
fn decide(s: &BrainSlots, raw: &[f32]) -> Decision {
    let mut th = CpuThinker::new(s.live_brain(), 1, 0).unwrap();
    let mut d = [Decision::default()];
    th.think_batch(
        s.live_brain(),
        0,
        Some(s.live_adapter()),
        raw,
        FIELDS,
        &[cand(1, false)],
        &mut d,
        1,
    )
    .unwrap();
    d[0]
}

#[test]
fn a_good_pair_goes_live_only_at_the_flip() {
    let mut s = slots();
    let flank = s.live_brain().verb_id("flank").unwrap();
    let advance = s.live_brain().verb_id("advance").unwrap();
    let calm = &REPLAY_RAW[..FIELDS];
    assert_eq!(decide(&s, calm).action_id, advance);

    // One weight changes the decision: flank values ammo far more.
    let new = edit("  feature ammo_ratio 1.0\n", "  feature ammo_ratio 9.0\n");
    let new = new.replacen("brain_version = 1", "brain_version = 2", 1);
    let rep = s.stage_text(&new, ADAPTER).unwrap();
    assert_eq!(rep.replay_rows, 4);
    assert_eq!(rep.brain_version, 2);
    assert!(rep.changed_rows >= 1, "{rep:?}");
    assert!(s.has_staged());
    // Staged is not live: the decision is unchanged until the boundary.
    assert_eq!(s.live_brain().brain_version(), 1);
    assert_eq!(decide(&s, calm).action_id, advance);

    assert!(s.flip());
    assert_eq!(s.generation(), 1);
    assert!(!s.has_staged());
    assert_eq!(s.live_brain().brain_version(), 2);
    assert_eq!(decide(&s, calm).action_id, flank);
    // Nothing staged: a second flip does nothing.
    assert!(!s.flip());
    assert_eq!(s.generation(), 1);

    // A patched adapter alone (same fields, new scale) is a valid swap too.
    let new_ad = ADAPTER.replacen(
        "scale=0.1  bias=0.0 default=0.5",
        "scale=0.05 bias=0.0 default=0.5",
        1,
    );
    assert_ne!(new_ad, ADAPTER);
    s.stage_text(&new, &new_ad).unwrap();
    assert!(s.flip());
    assert_eq!(s.generation(), 2);
}

#[test]
fn a_bad_or_incompatible_pair_keeps_the_live_pair() {
    let mut s = slots();
    let live = s.live_brain().clone();
    let live_ad = s.live_adapter().clone();
    let shape = |e: &CoreError| matches!(e, CoreError::ShapeMismatch(_));

    let cases: Vec<(&str, String, String, ErrCheck)> = vec![
        (
            "syntax error",
            edit("  feature ammo_ratio 1.0\n", "  feature ammo_ratio lots\n"),
            ADAPTER.to_string(),
            |e| matches!(e, CoreError::FileSyntax { .. }),
        ),
        (
            "schema_version",
            BRAIN.replacen("schema_version = 1", "schema_version = 2", 1),
            ADAPTER.replacen("schema_version = 1", "schema_version = 2", 1),
            shape,
        ),
        (
            "renamed action",
            BRAIN.replace("flank", "outflank"),
            ADAPTER.to_string(),
            shape,
        ),
        (
            "renamed goal",
            BRAIN.replace("resupply", "restock"),
            ADAPTER.to_string(),
            shape,
        ),
        (
            "target features",
            BRAIN
                .replace(
                    "target_features = distance, threat",
                    "target_features = distance",
                )
                .replace("  target threat -1.0\n", "")
                .replace("  flank target threat -0.2\n", ""),
            ADAPTER.to_string(),
            shape,
        ),
        (
            "adapter fields",
            BRAIN.to_string(),
            ADAPTER.replace("map rounds ", "map ammo   "),
            shape,
        ),
    ];
    for (what, brain, adapter, want) in cases {
        let e = s.stage_text(&brain, &adapter).unwrap_err();
        assert!(want(&e), "{what}: {e}");
        assert!(!s.has_staged(), "{what}");
        assert!(!s.flip(), "{what}");
        assert_eq!(s.live_brain(), &live, "{what}");
        assert_eq!(s.live_adapter(), &live_ad, "{what}");
    }

    // A failed stage also drops a pair that was staged before it.
    let good = edit("  feature ammo_ratio 1.0\n", "  feature ammo_ratio 2.0\n");
    s.stage_text(&good, ADAPTER).unwrap();
    assert!(s.has_staged());
    assert!(s.stage_text("not a brain", ADAPTER).is_err());
    assert!(!s.has_staged());
    assert!(!s.flip());
    assert_eq!(s.generation(), 0);
}

#[test]
fn a_failed_replay_keeps_the_live_pair() {
    let mut s = slots();
    // Parses and is compatible, but health * 3e38 overflows to infinity, so
    // every replay row fails with the new adapter.
    let bad_ad = ADAPTER.replacen(
        "scale=0.01 bias=0.0 default=1.0",
        "scale=3e38 bias=0.0 default=1.0",
        1,
    );
    assert_ne!(bad_ad, ADAPTER);
    let e = s.stage_text(BRAIN, &bad_ad).unwrap_err();
    assert!(
        matches!(e, CoreError::InvalidBrain(m) if m.contains("replay")),
        "{e}"
    );
    assert!(!s.has_staged());
    assert!(!s.flip());

    // Finite features whose weighted sum overflows: the softmax is NaN and the
    // thinker would quietly fall back to the safe verb with score 0. Refused.
    let nan_ad = ADAPTER
        .replacen(
            "map health    -> hp_ratio      scale=0.01 bias=0.0",
            "map health    -> hp_ratio      scale=0.0 bias=3e38",
            1,
        )
        .replacen(
            "map objective -> goal_progress scale=1.0  bias=0.0",
            "map objective -> goal_progress scale=0.0 bias=3e38",
            1,
        );
    assert_eq!(nan_ad.matches("bias=3e38").count(), 2);
    let e = s.stage_text(BRAIN, &nan_ad).unwrap_err();
    assert!(
        matches!(e, CoreError::InvalidBrain(m) if m.contains("non-finite")),
        "{e}"
    );
    assert!(!s.has_staged());

    // A replay set the live pair cannot read is refused at creation.
    let brain = Brain::from_text(BRAIN).unwrap();
    let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let mut raw = REPLAY_RAW;
    raw[0] = f32::INFINITY;
    assert!(BrainSlots::new(
        brain.clone(),
        adapter.clone(),
        &raw,
        FIELDS,
        &replay_cands()
    )
    .is_err());
    assert!(BrainSlots::new(brain.clone(), adapter.clone(), &REPLAY_RAW, FIELDS, &[]).is_err());
    // Rows without a legal verb check nothing: the live pair must decide every row.
    let mut undecided = replay_cands();
    for c in &mut undecided {
        c.legal_count = 0;
    }
    assert!(BrainSlots::new(
        brain.clone(),
        adapter.clone(),
        &REPLAY_RAW,
        FIELDS,
        &undecided
    )
    .is_err());
    undecided = replay_cands();
    undecided[2].legal_count = 0;
    assert!(BrainSlots::new(
        brain.clone(),
        adapter.clone(),
        &REPLAY_RAW,
        FIELDS,
        &undecided
    )
    .is_err());
    assert!(matches!(
        BrainSlots::new(brain, adapter, &REPLAY_RAW[..7], FIELDS, &replay_cands()),
        Err(CoreError::LengthMismatch { .. })
    ));
}

/// One life pulse for resident 3 with the live pair; returns the trace reason.
fn life_pulse(s: &BrainSlots, life: &mut LifeTable, pulse: u64, interrupt: bool) -> u32 {
    let mut th = CpuThinker::new(s.live_brain(), 1, 1).unwrap();
    let mut d = [Decision::default()];
    th.think_batch_life(
        s.live_brain(),
        life,
        &[3],
        pulse,
        pulse,
        Some(s.live_adapter()),
        &REPLAY_RAW[..FIELDS],
        FIELDS,
        &[cand(1, interrupt)],
        &mut d,
        1,
    )
    .unwrap();
    th.traces()[0].reason
}

#[test]
fn goals_and_memory_survive_a_good_swap_and_a_refused_one() {
    let mut s = slots();
    let mut life = LifeTable::new(8).unwrap();
    let take_hill = s.live_brain().goal_id("take_hill").unwrap();
    life.push_event(3, 41).unwrap();
    life_pulse(&s, &mut life, 0, false);
    life_pulse(&s, &mut life, 1, false);
    // Interrupted: the old goal is saved while the interrupt goal runs.
    life_pulse(&s, &mut life, 2, true);
    life.push_event(3, 42).unwrap();
    let before = life.info(3).unwrap();
    assert_eq!(before.interrupted, 1);

    // Refused swap (schema mismatch): the table is not touched.
    let bad = BRAIN.replacen("schema_version = 1", "schema_version = 2", 1);
    let bad_ad = ADAPTER.replacen("schema_version = 1", "schema_version = 2", 1);
    assert!(s.stage_text(&bad, &bad_ad).is_err());
    assert_eq!(life.info(3).unwrap(), before);

    // Good swap with new goal and action weights, flipped at the boundary.
    let good = edit("  feature ammo_ratio 1.0\n", "  feature ammo_ratio 3.0\n");
    s.stage_text(&good, ADAPTER).unwrap();
    assert!(s.flip());
    // The flip itself does not touch the table...
    assert_eq!(life.info(3).unwrap(), before);
    // ...and with the new brain, the interrupt clears and the saved goal
    // resumes with its progress and memory.
    let reason = life_pulse(&s, &mut life, 3, false);
    let after = life.info(3).unwrap();
    assert_eq!(after.goal_id, take_hill);
    assert_eq!(after.interrupted, 0);
    assert_eq!(reason, TraceReason::ResumedGoal as u32);
    assert!(after.progress >= before.progress);
    assert_eq!(after.memory_len, 2);
    assert_eq!(&after.memory[..2], &[41, 42]);
    assert_ne!(after.goal_id, NO_ID);
}

#[test]
fn stage_files_reads_both_files_and_reports_plain_errors() {
    let dir = std::env::temp_dir().join(format!("zai-swap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bp = dir.join("role.brain");
    let ap = dir.join("role.adapter");
    std::fs::write(
        &bp,
        edit("  feature ammo_ratio 1.0\n", "  feature ammo_ratio 2.0\n"),
    )
    .unwrap();
    std::fs::write(&ap, ADAPTER).unwrap();
    let mut s = slots();
    s.stage_files(&bp, &ap).unwrap();
    assert!(s.flip());
    // A missing file is an error and keeps the live pair.
    let live = s.live_brain().clone();
    assert!(s.stage_files(&dir.join("missing.brain"), &ap).is_err());
    assert_eq!(s.live_brain(), &live);
    // A binary brain blob is refused on the file path, as everywhere.
    std::fs::write(&bp, live.to_bytes()).unwrap();
    assert!(s.stage_files(&bp, &ap).is_err());
    assert!(!s.has_staged());
    let _ = std::fs::remove_dir_all(&dir);
}
