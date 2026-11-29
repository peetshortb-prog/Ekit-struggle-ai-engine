//! `threads` of `ekt_thinker_create`: 0 and 1 are the calling thread alone,
//! `EKT_THREADS_PER_CORE` asks for one per core, and the count never
//! changes a decision.

use std::ptr;

use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const FEATURES: usize = 5;
/// Enough rows for every thread count below to get a share (a thread
/// decides at least 256 rows).
const ROWS: usize = 4096;

fn threads_of(th: *const EktThinker) -> u32 {
    let mut n = 0u32;
    // SAFETY: a live handle and a valid out pointer.
    assert_eq!(unsafe { ekt_thinker_threads(th, &mut n) }, EktStatus::Ok);
    n
}

#[test]
fn zero_is_one_thread_and_the_constant_is_one_per_core() {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let mut brain = ptr::null_mut();
    // SAFETY: valid buffers, live handles, each destroyed once.
    unsafe {
        assert_eq!(
            ekt_brain_load(BRAIN.as_ptr(), BRAIN.len(), &mut brain),
            EktStatus::Ok
        );
        for (threads, want) in [
            (0, 1),
            (1, 1),
            (2, 2),
            (6, 6),
            (64, 64),
            (65, 64),
            (1000, 64),
            (EKT_THREADS_PER_CORE - 1, 64),
            (EKT_THREADS_PER_CORE, cores.min(64)),
        ] {
            // 64 threads need 64 * 256 rows before each has a share.
            let mut th = ptr::null_mut();
            assert_eq!(
                ekt_thinker_create(brain, 64 * 256, 0, threads, &mut th),
                EktStatus::Ok
            );
            assert_eq!(threads_of(th), want, "threads = {threads:#x}");
            ekt_thinker_destroy(th);
        }
        ekt_brain_destroy(brain);
    }
}

/// What one thinker wrote: its `threads`, decisions, traces and report counts.
type Run = (u32, Vec<EktDecision>, Vec<EktTraceEntry>, [u32; 4]);

#[test]
fn the_thread_count_changes_no_decision() {
    let mut feats = Vec::with_capacity(ROWS * FEATURES);
    let mut rows = Vec::with_capacity(ROWS);
    let mut x = 0x2545_f491_4f6c_dd1du64;
    for r in 0..ROWS {
        for _ in 0..FEATURES {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            feats.push((x % 1000) as f32 / 1000.0);
        }
        // SAFETY: plain `#[repr(C)]` integers and floats.
        let mut c: EktNpcCandidates = unsafe { std::mem::zeroed() };
        c.npc_id = r as u32;
        c.trace_sample = u32::from(r % 97 == 0);
        c.last_verb_id = EKT_NO_ID;
        c.prev_verb_id = EKT_NO_ID;
        c.legal_count = 4;
        c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        c.target_ids[0] = 9;
        c.target_scores[0] = 0.25;
        c.target_mask = 1;
        rows.push(c);
    }
    let mut brain = ptr::null_mut();
    let mut outs: Vec<Run> = Vec::new();
    // SAFETY: valid buffers, live handles, each destroyed once.
    unsafe {
        assert_eq!(
            ekt_brain_load(BRAIN.as_ptr(), BRAIN.len(), &mut brain),
            EktStatus::Ok
        );
        for threads in [0, 1, 6, EKT_THREADS_PER_CORE] {
            let mut th = ptr::null_mut();
            assert_eq!(
                ekt_thinker_create(brain, ROWS as u32, 64, threads, &mut th),
                EktStatus::Ok
            );
            let mut d = vec![EktDecision::default(); ROWS];
            let mut traces = vec![EktTraceEntry::default(); 64];
            let mut rep = EktThinkReport::default();
            let mut a: EktThinkArgs = std::mem::zeroed();
            a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
            a.batch_rows = ROWS as u32;
            a.brain = brain;
            a.inputs = EktTensorView {
                data: feats.as_ptr(),
                len: feats.len(),
            };
            a.npcs = rows.as_ptr();
            a.out_decisions = d.as_mut_ptr();
            a.out_traces = traces.as_mut_ptr();
            a.max_traces_out = traces.len();
            a.out_report = &mut rep;
            for tick in 1..=3u64 {
                a.state_version = tick;
                assert_eq!(ekt_think(th, &a), EktStatus::Ok);
            }
            assert_eq!(rep.used_threads, u32::from(threads_of(th) > 1));
            traces.truncate(rep.trace_count as usize);
            outs.push((
                threads,
                d,
                traces,
                [
                    rep.rows_processed,
                    rep.rows_failed,
                    rep.rows_no_legal,
                    rep.trace_count,
                ],
            ));
            ekt_thinker_destroy(th);
        }
        ekt_brain_destroy(brain);
    }
    let (_, d0, t0, r0) = &outs[0];
    assert_eq!(r0[0] as usize, ROWS);
    for (threads, d, t, r) in &outs[1..] {
        assert!(d == d0, "decisions with threads = {threads:#x}");
        assert!(t == t0, "traces with threads = {threads:#x}");
        assert_eq!(r, r0, "report with threads = {threads:#x}");
    }
}
