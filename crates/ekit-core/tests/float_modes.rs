//! Decisions do not depend on the host thread's float modes.
//!
//! Game hosts often switch the CPU to flush-to-zero / denormals-are-zero
//! (x86 MXCSR FTZ/DAZ, Arm FPCR FZ) for speed. The modes belong to the
//! thread, so a host that sets them would change decisions wherever a value
//! is subnormal. This battle is built so that it does: a points curve with
//! breakpoints at 1.2e-38 and 1.6e-38 (both normal floats) reads a feature
//! of 1.5e-38; the distance from the first breakpoint, 3e-39, is subnormal.
//! With IEEE defaults the curve gives 0.75 and `act` wins clearly; with
//! flush-to-zero that distance becomes 0, the curve gives 0 and `wait` wins.

use ekit_core::fpenv;
use ekit_core::{Brain, CpuThinker, Decision, NpcCandidates, NO_ID};

const BRAIN: &str = "\
brain_version = 1
schema_version = 1
min_format = 8
confidence_threshold = 0.0
safe_action = wait
survive_action = wait
features = tiny

action wait
  bias 1.0

action act
  feature tiny 10.0 curve points 1.2e-38:0 1.6e-38:1
";

fn decide() -> u32 {
    let brain = Brain::from_text(BRAIN).unwrap();
    let wait = brain.verb_id("wait").unwrap();
    let act = brain.verb_id("act").unwrap();
    let mut th = CpuThinker::new(&brain, 1, 0).unwrap();
    let mut c = NpcCandidates::default();
    c.legal_verbs[0] = wait;
    c.legal_verbs[1] = act;
    c.legal_count = 2;
    let raw = [std::hint::black_box(1.5e-38_f32)];
    let mut out = [Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    }];
    th.think_batch(&brain, 1, None, &raw, 1, &[c], &mut out, 1)
        .unwrap();
    let _ = wait;
    assert_eq!(
        out[0].action_id, act,
        "with IEEE defaults the curve reads 0.75 and act wins"
    );
    out[0].action_id
}

#[test]
fn a_subnormal_feature_decides_the_same_with_the_host_flush_modes_on() {
    let expected = decide();
    let Some(saved) = fpenv::set_fast_modes_for_test() else {
        return; // no known float control register on this target
    };
    // Prove the host modes really flush on this machine ...
    let flushed = std::hint::black_box(1.5e-38_f32) - std::hint::black_box(1.2e-38_f32);
    let got = decide();
    fpenv::restore_modes(saved);
    assert_eq!(
        flushed, 0.0,
        "the test's host modes did not flush subnormals here"
    );
    // ... and that the engine decided as if they were off.
    assert_eq!(got, expected);
}
