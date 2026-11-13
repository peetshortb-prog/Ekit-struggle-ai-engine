//! A host thread that traps on float exceptions (invalid, divide-by-zero,
//! overflow unmasked, as `_controlfp_s` or `feenableexcept` set them in some
//! engines' debug builds) calls the library with a row whose weighted sums
//! overflow. The engine computes through overflow on purpose, so without
//! masking this is a hardware trap inside the call (Windows:
//! `STATUS_FLOAT_OVERFLOW`, the process is gone). Each call must return
//! normally and leave the host's float control word and flags as they were.

use std::ptr;

use ekit_core::fpenv;
use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");

/// One overflowing row of the sample role: finite inputs of +/-3e38.
fn overflowing_row() -> ([f32; 5], EktNpcCandidates) {
    let big = 3.0e38f32;
    // SAFETY: plain integers and floats.
    let mut c: EktNpcCandidates = unsafe { std::mem::zeroed() };
    c.npc_id = 1;
    c.last_verb_id = EKT_NO_ID;
    c.prev_verb_id = EKT_NO_ID;
    c.legal_count = 4;
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    ([big, -big, big, -big, big], c)
}

fn load() -> *mut EktBrain {
    let mut br: *mut EktBrain = ptr::null_mut();
    // SAFETY: valid text and out pointer.
    let st = unsafe { ekt_brain_load(BRAIN.as_ptr(), BRAIN.len(), &mut br) };
    assert_eq!(st, EktStatus::Ok);
    br
}

#[test]
fn ekt_think_survives_a_host_that_traps_on_float_exceptions() {
    let br = load();
    let (raw, c) = overflowing_row();
    let mut d = EktDecision::default();
    let mut rep = EktThinkReport::default();
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 4, 0, 1, &mut th), EktStatus::Ok);
        let mut a: EktThinkArgs = std::mem::zeroed();
        a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
        a.batch_rows = 1;
        a.brain = br;
        a.inputs = EktTensorView {
            data: raw.as_ptr(),
            len: raw.len(),
        };
        a.npcs = &c;
        a.out_decisions = &mut d;
        a.out_report = &mut rep;
        a.state_version = 1;
        let Some(saved) = fpenv::unmask_exceptions_for_test() else {
            return; // no control register here, or a core that cannot trap
        };
        let host = fpenv::host_state_for_test();
        let st = ekt_think(th, &a);
        let after = fpenv::host_state_for_test();
        fpenv::restore_modes(saved);
        assert_eq!(st, EktStatus::Ok);
        assert_eq!(after, host, "ekt_think changed the host's float state");
        // The supervisor's fallback, with a plain score.
        assert_eq!((rep.rows_processed, d.score.to_bits()), (1, 0));
        ekt_thinker_destroy(th);
        ekt_brain_destroy(br);
    }
}

/// A call that is not a decision call does float maths on the caller's
/// values too (`value * weight` per term here).
#[test]
fn ekt_explain_row_survives_a_host_that_traps_on_float_exceptions() {
    let br = load();
    let (raw, c) = overflowing_row();
    let mut rep = EktExplainReport::default();
    let mut verbs = vec![EktExplainVerb::default(); 4];
    let mut terms = vec![EktExplainTerm::default(); 64];
    let Some(saved) = fpenv::unmask_exceptions_for_test() else {
        return;
    };
    let host = fpenv::host_state_for_test();
    // SAFETY: valid local buffers and handles.
    let st = unsafe {
        ekt_explain_row(
            br,
            ptr::null(),
            raw.as_ptr(),
            raw.len(),
            &c,
            EktDecision::default(),
            ptr::null(),
            0,
            0,
            verbs.as_mut_ptr(),
            verbs.len(),
            terms.as_mut_ptr(),
            terms.len(),
            &mut rep,
        )
    };
    let after = fpenv::host_state_for_test();
    fpenv::restore_modes(saved);
    assert_eq!(st, EktStatus::Ok);
    assert_eq!(
        after, host,
        "ekt_explain_row changed the host's float state"
    );
    assert_eq!(rep.verb_count, 4);
    // SAFETY: live handle.
    unsafe { ekt_brain_destroy(br) };
}
