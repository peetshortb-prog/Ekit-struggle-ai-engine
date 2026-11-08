//! Heap allocations of `ekt_think` and `ekt_think_range` with every option
//! on (life, candidate scoring, outcomes, fixed-point rows, why snapshots,
//! candidate indices, traces, report), counted by the library's allocator.
//! Own binary without the test harness (its threads allocate).

use std::ptr;

use ekt::*;

/// Allocations so far, from the library's own counting allocator.
fn allocs() -> u64 {
    let mut st = EktMemoryStats::default();
    // SAFETY: live local.
    assert_eq!(unsafe { ekt_memory_stats(&mut st) }, EktStatus::Ok);
    st.allocations
}

fn main() {
    let text = include_str!("../../../examples/sample_role.brain");
    const N: usize = 256;
    let mut rows = vec![ekit_core::NpcCandidates::default(); N];
    for (r, c) in rows.iter_mut().enumerate() {
        c.npc_id = r as u32;
        c.trace_sample = 1;
        c.interrupt = u32::from(r % 13 == 0);
        c.legal_count = 4;
        c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        c.last_verb_id = (r % 4) as u32;
    }
    let q16: Vec<i32> = (0..N * 5).map(|i| (i % 17) as i32 * 9000).collect();
    let list: Vec<EktCandidate> = (0..N * 8)
        .map(|i| EktCandidate {
            id: i as u32,
            action_id: if i % 3 == 0 { 1 } else { EKT_NO_ID },
            score: (i % 5) as f32 * 0.1,
            features: [(i % 7) as f32, (i % 2) as f32, 0.0, 0.0],
            reserved: 0,
        })
        .collect();
    let runs: Vec<EktCandidateRun> = (0..N)
        .map(|r| EktCandidateRun {
            first: (r * 8) as u32,
            count: (r % 9) as u32,
        })
        .collect();
    let outcomes: Vec<u32> = (0..N).map(|r| (r % 4) as u32).collect();
    let residents: Vec<u32> = (0..N as u32).collect();
    let mut d = vec![EktDecision::default(); N];
    let mut idx = vec![0u32; N];
    // SAFETY: plain integers and floats.
    let mut why = vec![unsafe { std::mem::zeroed::<EktWhy>() }; N];
    let mut traces = vec![EktTraceEntry::default(); N];
    let mut rep = EktThinkReport::default();
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut br),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(
            ekt_thinker_create(br, N as u32, N as u32, 1, &mut th),
            EktStatus::Ok
        );
        let mut life: *mut EktLife = ptr::null_mut();
        assert_eq!(ekt_life_create(N as u32, &mut life), EktStatus::Ok);
        let mut a: EktThinkArgs = std::mem::zeroed();
        a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
        a.batch_rows = N as u32;
        a.brain = br;
        a.npcs = rows.as_ptr().cast();
        a.out_decisions = d.as_mut_ptr();
        a.out_traces = traces.as_mut_ptr();
        a.max_traces_out = traces.len();
        a.out_report = &mut rep;
        a.input_format = EKT_INPUT_Q16_16;
        a.fixed_inputs = q16.as_ptr().cast();
        a.fixed_input_len = q16.len();
        a.candidate_runs = runs.as_ptr();
        a.candidate_list = list.as_ptr();
        a.candidate_count = list.len();
        a.out_candidate = idx.as_mut_ptr();
        a.outcomes = outcomes.as_ptr();
        a.out_why = why.as_mut_ptr();
        a.why_size = std::mem::size_of::<EktWhy>() as u32;
        let before = allocs();
        for pulse in 0..20u64 {
            a.life = life;
            a.residents = residents.as_ptr();
            a.pulse = pulse;
            a.state_version = pulse;
            assert_eq!(ekt_think(th, &a), EktStatus::Ok);
            assert_eq!(rep.trace_count as usize, N);
            a.life = ptr::null_mut();
            a.residents = ptr::null();
            for (first, n) in [(0u32, 100u32), (100, 156)] {
                assert_eq!(ekt_think_range(th, &a, first, n), EktStatus::Ok);
            }
        }
        let n = allocs() - before;
        assert_eq!(n, 0, "ekt_think with every option allocated {n} times");
        ekt_life_destroy(life);
        ekt_thinker_destroy(th);
        ekt_brain_destroy(br);
    }
    println!("think_alloc: ekt_think and ekt_think_range with every option allocate nothing");
}
