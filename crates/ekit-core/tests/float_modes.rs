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

/// The sample role with two rows: ordinary inputs, and finite inputs of
/// +/-3e38 whose weighted sums overflow (the engine decides such a row by
/// the supervisor's fallback, on purpose).
struct Overflowing {
    brain: Brain,
    th: CpuThinker,
    raw: Vec<f32>,
    cands: Vec<NpcCandidates>,
}

impl Overflowing {
    fn new(threads: u32) -> Self {
        let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
        let fc = brain.feature_count() as usize;
        let rows = 2 * ekit_core::MIN_ROWS_PER_THREAD as usize;
        let mut raw = Vec::new();
        let mut cands = Vec::new();
        for r in 0..rows {
            let v = if r % 2 == 1 { 3.0e38f32 } else { 0.5 };
            raw.extend((0..fc).map(|i| if i % 2 == 0 { v } else { -v }));
            let mut c = NpcCandidates {
                npc_id: r as u32,
                ..NpcCandidates::default()
            };
            c.legal_count = brain.action_count();
            for (i, v) in c.legal_verbs[..c.legal_count as usize]
                .iter_mut()
                .enumerate()
            {
                *v = i as u32;
            }
            cands.push(c);
        }
        let th = CpuThinker::with_threads(&brain, rows as u32, 0, threads).unwrap();
        Self {
            brain,
            th,
            raw,
            cands,
        }
    }

    /// One call; nothing here but the call itself touches a float.
    fn decide(&mut self, out: &mut [Decision]) {
        let fc = self.brain.feature_count() as usize;
        self.th
            .think_batch(
                &self.brain,
                1,
                None,
                &self.raw,
                fc,
                &self.cands,
                out,
                self.cands.len() as u32,
            )
            .unwrap();
    }
}

fn bits(d: &[Decision]) -> Vec<[u32; 5]> {
    d.iter()
        .map(|d| {
            [
                d.verb_id,
                d.action_id,
                d.target_id,
                d.waypoint_id,
                d.score.to_bits(),
            ]
        })
        .collect()
}

/// A host that traps on invalid, divide-by-zero and overflow (some engines'
/// debug builds do): the overflowing rows must not kill the process, and the
/// host must get its control word and its flags back untouched.
#[test]
fn an_overflowing_row_decides_with_the_host_exceptions_unmasked() {
    for threads in [1, 2] {
        let mut w = Overflowing::new(threads);
        let mut expected = vec![Decision::default(); w.cands.len()];
        w.decide(&mut expected);
        assert!(
            w.th.nonfinite_rows() > 0,
            "the test's rows did not overflow"
        );
        let mut got = vec![Decision::default(); w.cands.len()];
        let Some(saved) = fpenv::unmask_exceptions_for_test() else {
            return; // no control register here, or a core that cannot trap
        };
        let host = fpenv::host_state_for_test();
        w.decide(&mut got);
        let after = fpenv::host_state_for_test();
        fpenv::restore_modes(saved);
        assert_eq!(
            after, host,
            "the call changed the host's float control or status ({threads} thread(s))"
        );
        assert_eq!(bits(&got), bits(&expected));
    }
}

/// With default modes too, the flags the engine's maths raises (overflow,
/// invalid, inexact) are not left in the host's status register.
#[test]
fn a_call_leaves_no_exception_flags_behind() {
    let mut w = Overflowing::new(1);
    let mut out = vec![Decision::default(); w.cands.len()];
    let host = fpenv::host_state_for_test();
    w.decide(&mut out);
    assert_eq!(fpenv::host_state_for_test(), host);
    assert!(w.th.nonfinite_rows() > 0);
}
