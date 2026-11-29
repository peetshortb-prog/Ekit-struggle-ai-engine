//! `ekt_think` and `ekt_think_range` through the C ABI: the plain args
//! call decides exactly as the deprecated `ekt_thinker_think_cpu` /
//! `_life`, every option matches the Rust core bit for bit, any split into
//! ranges matches one call, and malformed args are refused before anything
//! is decided.

// The deprecated think calls are still part of the ABI and tested.
#![allow(deprecated)]

use std::ptr;

use ekit_core::{
    Brain, Candidate, CandidateRun, CpuThinker, Decision, Inputs, NpcCandidates,
    ObservationAdapter, ThinkArgs, ThinkOut, Why, NO_ID,
};
use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() % 10_000) as f32 / 10_000.0
    }
}

/// A seeded batch: raw rows and candidate rows (some with targets, some
/// tracing, some interrupted, some mid-verb).
fn batch(seed: u64, rows: usize) -> (Vec<f32>, Vec<NpcCandidates>) {
    let mut rng = Rng(seed);
    let mut raw = Vec::new();
    let mut cands = Vec::new();
    for r in 0..rows {
        raw.extend([
            rng.f(0.0, 100.0),
            rng.f(0.0, 30.0),
            rng.f(0.0, 10.0),
            rng.f(0.0, 1.5),
            rng.f(0.0, 1.0),
        ]);
        let mut c = NpcCandidates {
            npc_id: r as u32,
            trace_sample: (r % 3 == 0) as u32,
            interrupt: (r % 11 == 5) as u32,
            style_id: (r % 2) as u32,
            ..NpcCandidates::default()
        };
        let legal: Vec<u32> = (0..4)
            .filter(|v| !(r + *v as usize).is_multiple_of(7))
            .collect();
        c.legal_count = legal.len() as u32;
        c.legal_verbs[..legal.len()].copy_from_slice(&legal);
        for t in 0..(r % 5) {
            c.target_ids[t] = 100 + t as u32;
            c.target_scores[t] = rng.f(-0.5, 0.5);
            c.target_features[t * 4] = rng.f(0.0, 2.0);
            c.target_features[t * 4 + 1] = rng.f(0.0, 1.0);
            c.target_mask |= 1 << t;
        }
        if r % 4 == 1 {
            c.last_verb_id = (r % 4) as u32;
            c.verb_age_pulses = 1;
        }
        cands.push(c);
    }
    (raw, cands)
}

/// A candidate list: row `r` gets `r % 9` candidates (some for one verb).
fn candidate_list(rows: usize) -> (Vec<CandidateRun>, Vec<Candidate>) {
    let mut rng = Rng(77);
    let mut runs = Vec::new();
    let mut list = Vec::new();
    for r in 0..rows {
        let first = list.len() as u32;
        for i in 0..r % 9 {
            list.push(Candidate {
                id: 5000 + (r * 10 + i) as u32,
                action_id: if i % 4 == 3 { (r % 4) as u32 } else { NO_ID },
                score: rng.f(-0.5, 0.5),
                features: [rng.f(0.0, 3.0), rng.f(0.0, 1.0), 0.0, 0.0],
                token_slot_id: 0,
            });
        }
        runs.push(CandidateRun {
            first,
            count: list.len() as u32 - first,
        });
    }
    (runs, list)
}

struct Handles {
    brain: *mut EktBrain,
    adapter: *mut EktAdapter,
}

fn load() -> Handles {
    let mut brain = ptr::null_mut();
    let mut adapter = ptr::null_mut();
    // SAFETY: valid buffers and out-pointers.
    unsafe {
        assert_eq!(
            ekt_brain_load(BRAIN.as_ptr(), BRAIN.len(), &mut brain),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_adapter_load_text(ADAPTER.as_ptr().cast(), ADAPTER.len(), brain, &mut adapter),
            EktStatus::Ok
        );
    }
    Handles { brain, adapter }
}

impl Drop for Handles {
    fn drop(&mut self) {
        // SAFETY: live handles, destroyed once.
        unsafe {
            ekt_adapter_destroy(self.adapter);
            ekt_brain_destroy(self.brain);
        }
    }
}

fn thinker(h: &Handles, max_batch: u32) -> *mut EktThinker {
    let mut th = ptr::null_mut();
    // SAFETY: live brain, valid out-pointer.
    assert_eq!(
        unsafe { ekt_thinker_create(h.brain, max_batch, 64, 1, &mut th) },
        EktStatus::Ok
    );
    th
}

/// Zeroed args with `struct_size` set, the brain, adapter, rows and outputs.
fn args(
    h: &Handles,
    raw: &[f32],
    cands: &[NpcCandidates],
    decs: &mut [EktDecision],
) -> EktThinkArgs {
    // SAFETY: every field of EktThinkArgs is an integer or a pointer: all
    // zero is valid (NULL / 0).
    let mut a: EktThinkArgs = unsafe { std::mem::zeroed() };
    a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
    a.batch_rows = cands.len() as u32;
    a.brain = h.brain;
    a.adapter = h.adapter;
    a.inputs = EktTensorView {
        data: raw.as_ptr(),
        len: raw.len(),
    };
    a.row_stride = FIELDS;
    a.npcs = cands.as_ptr().cast();
    a.out_decisions = decs.as_mut_ptr();
    a
}

fn status(th: *mut EktThinker, a: &EktThinkArgs) -> EktStatus {
    // SAFETY: live thinker; `a` points at valid buffers by construction.
    unsafe { ekt_think(th, a) }
}

#[test]
fn ekt_think_decides_as_the_deprecated_calls() {
    let h = load();
    let (raw, cands) = batch(3, 40);
    let n = cands.len();
    let (ta, tb) = (thinker(&h, 64), thinker(&h, 64));
    let mut da = vec![EktDecision::default(); n];
    let mut db = vec![EktDecision::default(); n];
    let mut tra = vec![EktTraceEntry::default(); 64];
    let mut trb = vec![EktTraceEntry::default(); 64];
    let mut ra = EktThinkReport::default();
    let mut rb = EktThinkReport::default();
    let mut la = ptr::null_mut();
    let mut lb = ptr::null_mut();
    let residents: Vec<u32> = (0..n as u32).collect();
    // SAFETY: live handles, valid local buffers.
    unsafe {
        assert_eq!(ekt_life_create(n as u32, &mut la), EktStatus::Ok);
        assert_eq!(ekt_life_create(n as u32, &mut lb), EktStatus::Ok);
        for pulse in 0..4u64 {
            let life = pulse >= 2;
            let s = if life {
                ekt_thinker_think_life(
                    ta,
                    h.brain,
                    la,
                    residents.as_ptr(),
                    pulse,
                    pulse,
                    h.adapter,
                    EktTensorView {
                        data: raw.as_ptr(),
                        len: raw.len(),
                    },
                    FIELDS,
                    cands.as_ptr().cast(),
                    n as u32,
                    da.as_mut_ptr(),
                    tra.as_mut_ptr(),
                    tra.len(),
                    &mut ra,
                )
            } else {
                ekt_thinker_think_cpu(
                    ta,
                    h.brain,
                    pulse,
                    h.adapter,
                    EktTensorView {
                        data: raw.as_ptr(),
                        len: raw.len(),
                    },
                    FIELDS,
                    cands.as_ptr().cast(),
                    n as u32,
                    da.as_mut_ptr(),
                    tra.as_mut_ptr(),
                    tra.len(),
                    &mut ra,
                )
            };
            assert_eq!(s, EktStatus::Ok);
            let mut a = args(&h, &raw, &cands, &mut db);
            a.state_version = pulse;
            a.out_traces = trb.as_mut_ptr();
            a.max_traces_out = trb.len();
            a.out_report = &mut rb;
            if life {
                a.life = lb;
                a.residents = residents.as_ptr();
                a.pulse = pulse;
            }
            assert_eq!(status(tb, &a), EktStatus::Ok);
            assert_eq!(da, db, "pulse {pulse}");
            assert_eq!(tra, trb);
            ra.measured_cpu_ns = 0;
            rb.measured_cpu_ns = 0;
            assert_eq!(
                (
                    ra.rows_processed,
                    ra.rows_failed,
                    ra.trace_count,
                    ra.state_version
                ),
                (
                    rb.rows_processed,
                    rb.rows_failed,
                    rb.trace_count,
                    rb.state_version
                )
            );
        }
        let (mut ha, mut hb) = (0u64, 0u64);
        assert_eq!(ekt_life_hash(la, 0, &mut ha), EktStatus::Ok);
        assert_eq!(ekt_life_hash(lb, 0, &mut hb), EktStatus::Ok);
        assert_eq!(ha, hb);
        ekt_life_destroy(la);
        ekt_life_destroy(lb);
        ekt_thinker_destroy(ta);
        ekt_thinker_destroy(tb);
    }
}

/// The same call through the Rust core.
#[allow(clippy::type_complexity)]
fn core_result(
    q48: &[i64],
    cands: &[NpcCandidates],
    runs: &[CandidateRun],
    list: &[Candidate],
    outcomes: &[u32],
) -> (Vec<Decision>, Vec<u32>, Vec<Why>) {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let n = cands.len();
    let mut th = CpuThinker::new(&brain, n as u32, 8).unwrap();
    let mut d = vec![Decision::default(); n];
    let mut idx = vec![0u32; n];
    let mut why = vec![Why::default(); n];
    th.think(
        &brain,
        ThinkArgs::new(cands, Inputs::Q48_16(q48))
            .adapter(&ad, FIELDS)
            .candidates(runs, list)
            .outcomes(outcomes),
        ThinkOut::new(&mut d).candidate(&mut idx).why(&mut why),
    )
    .unwrap();
    (d, idx, why)
}

#[test]
fn every_option_matches_the_core_and_any_split_matches_one_call() {
    let h = load();
    let (raw, cands) = batch(9, 53);
    let n = cands.len();
    let q48: Vec<i64> = raw
        .iter()
        .map(|x| (f64::from(*x) * 65536.0) as i64)
        .collect();
    let (runs, list) = candidate_list(n);
    let outcomes: Vec<u32> = (0..n).map(|r| (r % 4) as u32).collect();
    let (want_d, want_i, want_w) = core_result(&q48, &cands, &runs, &list, &outcomes);
    let set = |a: &mut EktThinkArgs, idx: &mut [u32], why: &mut [EktWhy]| {
        a.inputs = EktTensorView {
            data: ptr::null(),
            len: 0,
        };
        a.input_format = EKT_INPUT_Q48_16;
        a.fixed_inputs = q48.as_ptr().cast();
        a.fixed_input_len = q48.len();
        a.candidate_runs = runs.as_ptr().cast();
        a.candidate_list = list.as_ptr().cast();
        a.candidate_count = list.len();
        a.outcomes = outcomes.as_ptr();
        a.out_candidate = idx.as_mut_ptr();
        a.out_why = why.as_mut_ptr();
        a.why_size = std::mem::size_of::<EktWhy>() as u32;
    };
    let zero_why = || {
        // SAFETY: plain integers and floats.
        unsafe { std::mem::zeroed::<EktWhy>() }
    };
    let as_core = |d: &[EktDecision]| -> Vec<Decision> {
        // SAFETY: identical #[repr(C)] layouts (asserted in the library).
        d.iter()
            .map(|x| unsafe { std::mem::transmute::<EktDecision, Decision>(*x) })
            .collect()
    };
    let why_core = |w: &[EktWhy]| -> Vec<Why> {
        // SAFETY: identical #[repr(C)] layouts (asserted in the library).
        w.iter()
            .map(|x| unsafe { std::mem::transmute::<EktWhy, Why>(*x) })
            .collect()
    };
    // One ekt_think call.
    let th = thinker(&h, 64);
    let mut d = vec![EktDecision::default(); n];
    let mut idx = vec![0u32; n];
    let mut why = vec![zero_why(); n];
    let mut a = args(&h, &raw, &cands, &mut d);
    set(&mut a, &mut idx, &mut why);
    assert_eq!(status(th, &a), EktStatus::Ok);
    assert_eq!(as_core(&d), want_d);
    assert_eq!(idx, want_i);
    assert_eq!(why_core(&why), want_w);
    assert!(idx.iter().any(|&i| i != EKT_NO_ID));
    assert!(why.iter().all(|w| w.version == EKT_WHY_VERSION));
    // Ranges on small thinkers, in a shuffled order; each its own report.
    for split in [
        vec![53],
        vec![1, 52],
        vec![20, 20, 13],
        vec![5; 10].into_iter().chain([3]).collect(),
    ] {
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        let mut at = 0;
        for len in split {
            ranges.push((at, len));
            at += len;
        }
        assert_eq!(at as usize, n);
        let mut rng = Rng(u64::from(at) + ranges.len() as u64);
        for i in (1..ranges.len()).rev() {
            ranges.swap(i, rng.next() as usize % (i + 1));
        }
        let mut d = vec![EktDecision::default(); n];
        let mut idx = vec![0u32; n];
        let mut why = vec![zero_why(); n];
        let mut processed = 0;
        for &(first, len) in &ranges {
            let worker = thinker(&h, len);
            let mut rep = EktThinkReport::default();
            let mut a = args(&h, &raw, &cands, &mut d);
            set(&mut a, &mut idx, &mut why);
            a.out_report = &mut rep;
            // SAFETY: live thinker; valid args.
            assert_eq!(
                unsafe { ekt_think_range(worker, &a, first, len) },
                EktStatus::Ok
            );
            processed += rep.rows_processed + rep.rows_failed + rep.rows_no_legal;
            // SAFETY: live handle, destroyed once.
            unsafe { ekt_thinker_destroy(worker) };
        }
        assert_eq!(processed as usize, n);
        assert_eq!(as_core(&d), want_d, "{ranges:?}");
        assert_eq!(idx, want_i);
        assert_eq!(why_core(&why), want_w);
    }
    // SAFETY: live handle, destroyed once.
    unsafe { ekt_thinker_destroy(th) };
}

#[test]
fn malformed_args_are_refused_before_anything_is_decided() {
    let h = load();
    let (raw, cands) = batch(5, 4);
    let th = thinker(&h, 4);
    let mut d = vec![EktDecision::default(); 4];
    let untouched = d.clone();
    let check = |a: &EktThinkArgs, want: EktStatus, what: &str| {
        assert_eq!(status(th, a), want, "{what}");
    };
    // SAFETY: NULL args is refused, not read.
    assert_eq!(
        unsafe { ekt_think(th, ptr::null()) },
        EktStatus::NullPointer
    );
    // The calls below that succeed repeat one tick: no tick check here
    // (tests/determinism.rs covers it).
    let mut base = args(&h, &raw, &cands, &mut d);
    base.flags = EKT_THINK_UNCHECKED;
    let mut a = base;
    a.struct_size -= 8;
    check(
        &a,
        EktStatus::InvalidArgument,
        "struct_size inside the reserved words",
    );
    // Two bytes in: inside the pointer whatever its width.
    a.struct_size = std::mem::offset_of!(EktThinkArgs, out_traces) as u32 + 2;
    check(&a, EktStatus::InvalidArgument, "struct_size inside a field");
    a.struct_size = std::mem::offset_of!(EktThinkArgs, out_traces) as u32 - 8;
    check(
        &a,
        EktStatus::InvalidArgument,
        "struct_size without out_decisions",
    );
    a = base;
    a.reserved3[3] = 1;
    check(&a, EktStatus::InvalidArgument, "reserved word");
    a = base;
    a.input_format = 9;
    check(&a, EktStatus::InvalidArgument, "unknown input_format");
    a = base;
    let q = [0i32; 20];
    a.input_format = EKT_INPUT_Q16_16;
    a.fixed_inputs = q.as_ptr().cast();
    a.fixed_input_len = q.len();
    check(
        &a,
        EktStatus::InvalidArgument,
        "float and fixed rows both set",
    );
    a.inputs = EktTensorView {
        data: ptr::null(),
        len: 0,
    };
    check(&a, EktStatus::Ok, "fixed rows alone");
    a = base;
    a.fixed_inputs = q.as_ptr().cast();
    check(
        &a,
        EktStatus::InvalidArgument,
        "fixed rows with EKT_INPUT_F32",
    );
    a = base;
    // SAFETY: plain integers and floats.
    let mut why = vec![unsafe { std::mem::zeroed::<EktWhy>() }; 4];
    a.out_why = why.as_mut_ptr();
    a.why_size = 64;
    check(&a, EktStatus::InvalidArgument, "why_size");
    a.why_size = std::mem::size_of::<EktWhy>() as u32;
    check(&a, EktStatus::Ok, "why");
    a.out_why = cands.as_ptr().cast_mut().cast();
    check(&a, EktStatus::InvalidArgument, "why overlaps npcs");
    a = base;
    let runs = [CandidateRun { first: 0, count: 2 }; 4];
    let list = [Candidate::default(); 1];
    a.candidate_runs = runs.as_ptr().cast();
    a.candidate_list = list.as_ptr().cast();
    a.candidate_count = list.len();
    check(&a, EktStatus::ShapeMismatch, "run past the list");
    a = base;
    a.candidate_list = list.as_ptr().cast();
    a.candidate_count = 1;
    check(&a, EktStatus::InvalidArgument, "list without runs");
    a = base;
    a.batch_rows = 5;
    check(&a, EktStatus::CapacityExceeded, "over max_batch");
    a = base;
    a.batch_rows = 0;
    // An empty batch is a success, but not with input values for rows it
    // does not have.
    check(&a, EktStatus::ShapeMismatch, "no rows, inputs given");
    // SAFETY: live thinker; `a` is valid apart from the range.
    unsafe {
        assert_eq!(ekt_think_range(th, &base, 3, 2), EktStatus::InvalidArgument);
        // An empty range succeeds (tests/empty_batch.rs); STRICT refuses it.
        assert_eq!(ekt_think_range(th, &base, 0, 0), EktStatus::Ok);
        let mut strict = base;
        strict.flags = EKT_THINK_STRICT;
        assert_eq!(ekt_think_range(th, &strict, 0, 0), EktStatus::ShapeMismatch);
        let mut life = ptr::null_mut();
        assert_eq!(ekt_life_create(4, &mut life), EktStatus::Ok);
        let residents = [0u32, 1, 2, 3];
        let mut a = base;
        a.life = life;
        a.residents = residents.as_ptr();
        assert_eq!(ekt_think_range(th, &a, 0, 2), EktStatus::InvalidArgument);
        assert_eq!(ekt_think(th, &a), EktStatus::Ok);
        ekt_life_destroy(life);
    }
    // Nothing above that failed decided a row.
    let mut fresh = vec![EktDecision::default(); 4];
    let a = args(&h, &raw, &cands, &mut fresh);
    let mut bad = a;
    bad.reserved3[0] = 1;
    check(&bad, EktStatus::InvalidArgument, "reserved again");
    assert_eq!(fresh, untouched);
    // A bigger struct from a newer header: fine while its new bytes are 0.
    #[repr(C)]
    struct Newer {
        a: EktThinkArgs,
        extra: [u64; 2],
    }
    let mut newer = Newer { a, extra: [0; 2] };
    newer.a.struct_size = std::mem::size_of::<Newer>() as u32;
    // SAFETY: valid for `struct_size` bytes.
    assert_eq!(unsafe { ekt_think(th, &newer.a) }, EktStatus::Ok);
    newer.extra[1] = 1;
    // SAFETY: as above.
    assert_eq!(
        unsafe { ekt_think(th, &newer.a) },
        EktStatus::InvalidArgument
    );
    // SAFETY: live handle, destroyed once.
    unsafe { ekt_thinker_destroy(th) };
}

#[test]
fn an_older_smaller_args_struct_reads_the_missing_fields_as_0() {
    let h = load();
    let (raw, cands) = batch(21, 30);
    let n = cands.len();
    let th = thinker(&h, 64);
    let mut want = vec![EktDecision::default(); n];
    let mut want_rep = EktThinkReport::default();
    let mut a = args(&h, &raw, &cands, &mut want);
    a.out_report = &mut want_rep;
    assert_eq!(status(th, &a), EktStatus::Ok);
    // A header that ended before `input_format`: everything past it (here
    // set to an option that would change decisions, `flags` turning the
    // checks off, and a reserved word that would be refused) is not read.
    let (runs, list) = candidate_list(n);
    let outcomes = vec![EKT_OUTCOME_FAILED; n];
    let mut got = vec![EktDecision::default(); n];
    let mut got_rep = EktThinkReport::default();
    let mut a = args(&h, &raw, &cands, &mut got);
    a.out_report = &mut got_rep;
    a.candidate_runs = runs.as_ptr().cast();
    a.candidate_list = list.as_ptr().cast();
    a.candidate_count = list.len();
    a.outcomes = outcomes.as_ptr();
    a.flags = EKT_THINK_UNCHECKED;
    a.reserved3[0] = 1;
    a.struct_size = std::mem::offset_of!(EktThinkArgs, input_format) as u32;
    // `flags` reads as 0: the checks are on, and the tick did not advance.
    assert_eq!(status(th, &a), EktStatus::TickNotAdvancing);
    // So does a header that ended just before `flags`.
    a.reserved3[0] = 0;
    a.struct_size = std::mem::offset_of!(EktThinkArgs, flags) as u32;
    assert_eq!(status(th, &a), EktStatus::TickNotAdvancing);
    // On a fresh thinker the same short call decides as the plain one.
    a.reserved3[0] = 1;
    a.struct_size = std::mem::offset_of!(EktThinkArgs, input_format) as u32;
    let th2 = thinker(&h, 64);
    assert_eq!(status(th2, &a), EktStatus::Ok);
    assert_eq!(got, want);
    assert_eq!(got_rep.think_options, 0);
    assert_eq!(got_rep.rows_processed, want_rep.rows_processed);
    // The full size reads them all: `flags` lets the same tick through,
    // and the options make a different call.
    a.reserved3[0] = 0;
    a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
    assert_eq!(status(th2, &a), EktStatus::Ok);
    assert_ne!(got, want);
    assert_eq!(
        got_rep.think_options,
        EKT_THINK_OPTION_CANDIDATES | EKT_THINK_OPTION_OUTCOMES
    );
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_thinker_destroy(th);
        ekt_thinker_destroy(th2);
    }
}

/// Output pointers of a call.
#[derive(Clone, Copy)]
struct Outs(*mut EktDecision, *mut u32, *mut EktWhy);

/// One args struct shared by worker threads: its inputs are only read, and
/// each worker writes only its own range of the outputs (what
/// `ekt_think_range` promises).
struct Shared(EktThinkArgs);
// SAFETY: see above; the brain and adapter are read-only once loaded.
unsafe impl Sync for Shared {}

#[test]
fn workers_on_threads_split_one_batch_into_disjoint_ranges() {
    let h = load();
    let (raw, cands) = batch(31, 97);
    let n = cands.len();
    let (runs, list) = candidate_list(n);
    let outcomes: Vec<u32> = (0..n).map(|r| (r % 4) as u32).collect();
    let zero_why = || {
        // SAFETY: plain integers and floats.
        unsafe { std::mem::zeroed::<EktWhy>() }
    };
    let fill = |a: &mut EktThinkArgs, o: Outs| {
        a.candidate_runs = runs.as_ptr().cast();
        a.candidate_list = list.as_ptr().cast();
        a.candidate_count = list.len();
        a.outcomes = outcomes.as_ptr();
        a.out_decisions = o.0;
        a.out_candidate = o.1;
        a.out_why = o.2;
        a.why_size = std::mem::size_of::<EktWhy>() as u32;
    };
    // One call.
    let th = thinker(&h, 128);
    let mut want = vec![EktDecision::default(); n];
    let mut want_i = vec![0u32; n];
    let mut want_w = vec![zero_why(); n];
    let mut a = args(&h, &raw, &cands, &mut want);
    fill(
        &mut a,
        Outs(want.as_mut_ptr(), want_i.as_mut_ptr(), want_w.as_mut_ptr()),
    );
    assert_eq!(status(th, &a), EktStatus::Ok);
    // SAFETY: live handle, destroyed once.
    unsafe { ekt_thinker_destroy(th) };
    // Several workers at once on the same output arrays, one thinker each.
    for split in [vec![49, 48], vec![25, 24, 24, 24], vec![10; 9]] {
        let mut ranges = Vec::new();
        let mut at = 0u32;
        for len in split {
            let len = len.min(n as u32 - at);
            ranges.push((at, len));
            at += len;
        }
        if at < n as u32 {
            ranges.push((at, n as u32 - at));
        }
        let mut got = vec![EktDecision::default(); n];
        let mut got_i = vec![0u32; n];
        let mut got_w = vec![zero_why(); n];
        let outs = Outs(got.as_mut_ptr(), got_i.as_mut_ptr(), got_w.as_mut_ptr());
        let mut base = args(&h, &raw, &cands, &mut []);
        fill(&mut base, outs);
        base.batch_rows = n as u32;
        let base = &Shared(base);
        std::thread::scope(|s| {
            for &(first, len) in &ranges {
                s.spawn(move || {
                    let mut th = ptr::null_mut();
                    let mut rep = EktThinkReport::default();
                    let mut a = base.0;
                    a.out_report = &mut rep;
                    // SAFETY: live brain; each worker its own thinker and
                    // report, a disjoint range of the shared outputs.
                    unsafe {
                        assert_eq!(
                            ekt_thinker_create(a.brain, len, 8, 1, &mut th),
                            EktStatus::Ok
                        );
                        assert_eq!(ekt_think_range(th, &a, first, len), EktStatus::Ok);
                        ekt_thinker_destroy(th);
                    }
                    assert_eq!(
                        rep.rows_processed + rep.rows_failed + rep.rows_no_legal,
                        len
                    );
                    assert_eq!(rep.used_threads, 0);
                });
            }
        });
        assert_eq!(got, want, "{ranges:?}");
        assert_eq!(got_i, want_i);
        let bytes = |w: &[EktWhy]| -> Vec<u8> {
            // SAFETY: plain-old-data structs, read as bytes.
            unsafe {
                std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), std::mem::size_of_val(w))
                    .to_vec()
            }
        };
        assert_eq!(bytes(&got_w), bytes(&want_w));
    }
}

#[test]
fn the_report_says_when_worker_threads_decided_the_call() {
    let h = load();
    let n = 1024;
    let (raw, cands) = batch(41, n);
    let mut th = ptr::null_mut();
    // SAFETY: live brain, valid out-pointer.
    assert_eq!(
        unsafe { ekt_thinker_create(h.brain, n as u32, 8, 4, &mut th) },
        EktStatus::Ok
    );
    let mut d = vec![EktDecision::default(); n];
    let mut rep = EktThinkReport::default();
    let mut a = args(&h, &raw, &cands, &mut d);
    a.out_report = &mut rep;
    assert_eq!(status(th, &a), EktStatus::Ok);
    assert_eq!((rep.used_threads, rep.think_options), (1, 0));
    // An option: one thread.
    let outcomes = vec![EKT_OUTCOME_RUNNING; n];
    a.outcomes = outcomes.as_ptr();
    a.state_version += 1;
    assert_eq!(status(th, &a), EktStatus::Ok);
    assert_eq!(
        (rep.used_threads, rep.think_options),
        (0, EKT_THINK_OPTION_OUTCOMES)
    );
    // SAFETY: live handle, destroyed once.
    unsafe { ekt_thinker_destroy(th) };
}

/// A temporary file path for this test process.
fn temp_path(name: &str) -> std::ffi::CString {
    let p = std::env::temp_dir().join(format!("ekt-{}-{name}", std::process::id()));
    std::ffi::CString::new(p.to_str().unwrap()).unwrap()
}

fn check_file(path: &std::ffi::CStr) -> EktReplayReport {
    let mut rep = EktReplayReport::default();
    // SAFETY: valid C string and out-pointer.
    assert_eq!(
        unsafe { ekt_replay_check_file(path.as_ptr(), &mut rep) },
        EktStatus::Ok
    );
    rep
}

#[test]
fn replays_record_every_think_option_and_re_decide_it() {
    let h = load();
    let (raw, cands) = batch(51, 12);
    let n = cands.len();
    let th = thinker(&h, 64);
    let mut replay = ptr::null_mut();
    // SAFETY: live handles, valid out-pointer.
    assert_eq!(
        unsafe { ekt_replay_create(h.brain, h.adapter, 1 << 20, 64, &mut replay) },
        EktStatus::Ok
    );
    let other_text = ADAPTER.replace("scale=0.01", "scale=0.02");
    let mut other = ptr::null_mut();
    // SAFETY: valid buffer, live brain, valid out-pointer.
    assert_eq!(
        unsafe {
            ekt_adapter_load_text(
                other_text.as_ptr().cast(),
                other_text.len(),
                h.brain,
                &mut other,
            )
        },
        EktStatus::Ok
    );
    // SAFETY: plain integers and floats.
    let mut why = vec![unsafe { std::mem::zeroed::<EktWhy>() }; n];
    let (runs, list) = candidate_list(n);
    let outcomes: Vec<u32> = (0..n as u32).map(|i| i % 4).collect();
    let q16: Vec<i32> = raw.iter().map(|x| (x * 65536.0) as i32).collect();
    let q48: Vec<i64> = raw.iter().map(|x| (x * 65536.0) as i64 * 3).collect();
    let mut d = vec![EktDecision::default(); n];
    let mut chosen = vec![0u32; n];
    let mut chosen_at = None;
    for (tick, what) in [
        "plain",
        "why",
        "candidates",
        "outcomes",
        "q16",
        "q48",
        "everything",
    ]
    .into_iter()
    .enumerate()
    {
        let before = d.clone();
        let mut rep = EktThinkReport::default();
        let mut a = args(&h, &raw, &cands, &mut d);
        a.out_report = &mut rep;
        a.state_version = tick as u64 + 1;
        let all = what == "everything";
        if what == "why" || all {
            a.out_why = why.as_mut_ptr();
            a.why_size = std::mem::size_of::<EktWhy>() as u32;
        }
        if what == "candidates" || all {
            a.candidate_runs = runs.as_ptr().cast();
            a.candidate_list = list.as_ptr().cast();
            a.candidate_count = list.len();
            a.out_candidate = chosen.as_mut_ptr();
        }
        if what == "outcomes" || all {
            a.outcomes = outcomes.as_ptr();
        }
        if what == "q16" || what == "q48" || all {
            a.inputs = EktTensorView {
                data: ptr::null(),
                len: 0,
            };
            if what == "q48" {
                a.input_format = EKT_INPUT_Q48_16;
                a.fixed_inputs = q48.as_ptr().cast();
                a.fixed_input_len = q48.len();
            } else {
                a.input_format = EKT_INPUT_Q16_16;
                a.fixed_inputs = q16.as_ptr().cast();
                a.fixed_input_len = q16.len();
            }
        }
        assert_eq!(status(th, &a), EktStatus::Ok, "{what}");
        let plain = rep.think_options == 0;
        assert_eq!(plain, what == "plain" || what == "why", "{what}");
        // The older record call has no room for the options.
        // SAFETY: live replay; every array `n` long.
        let old = unsafe {
            ekt_replay_record(
                replay,
                rep.state_version,
                EktTensorView {
                    data: raw.as_ptr(),
                    len: raw.len(),
                },
                FIELDS,
                cands.as_ptr().cast(),
                n as u32,
                before.as_ptr(),
                d.as_ptr(),
                &rep,
            )
        };
        if plain {
            assert_eq!(old, EktStatus::Ok, "{what}");
        } else {
            assert_eq!(old, EktStatus::InvalidArgument, "{what}");
            // Through another adapter than the replay's: refused (the
            // replay re-decides with its own), nothing recorded.
            let mut wrong = a;
            wrong.adapter = other;
            // SAFETY: as below, with a live adapter.
            let s = unsafe {
                ekt_replay_record_think(replay, &wrong, before.as_ptr(), ptr::null(), ptr::null())
            };
            assert_eq!(s, EktStatus::InvalidArgument, "{what}");
            // SAFETY: `a` as passed to `ekt_think`; `before` `n` long.
            let s = unsafe {
                ekt_replay_record_think(replay, &a, before.as_ptr(), ptr::null(), ptr::null())
            };
            assert_eq!(s, EktStatus::Ok, "{what}");
        }
        if all {
            let row = chosen.iter().position(|&c| c != NO_ID).unwrap();
            chosen_at = Some((tick, row, list[(runs[row].first + chosen[row]) as usize]));
        }
    }
    let path = temp_path("think-options.ekreplay");
    // SAFETY: live replay, valid C string.
    assert_eq!(
        unsafe { ekt_replay_write(replay, path.as_ptr()) },
        EktStatus::Ok
    );
    let bytes = std::fs::read(path.to_str().unwrap()).unwrap();
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 13);
    // Expanded to format 12, the tampering below edits the stored words.
    let bytes = ekit_core::expand_replay(&bytes).unwrap();
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 12);
    let rep = check_file(&path);
    assert_eq!((rep.records, rep.mismatched_records), (7, 0), "{rep:?}");

    // A tampered candidate in the file is caught: the row that chose it
    // re-decides another target.
    let (tick, row, cand) = chosen_at.unwrap();
    let mut want = Vec::new();
    for w in [cand.id, cand.action_id, cand.score.to_bits()] {
        want.extend(w.to_le_bytes());
    }
    let at: Vec<usize> = bytes
        .windows(12)
        .enumerate()
        .filter(|(_, w)| **w == want[..])
        .map(|(k, _)| k)
        .collect();
    // In the "candidates" record and the "everything" record.
    assert_eq!(at.len(), 2, "{at:?}");
    let mut bad = bytes.clone();
    bad[at[1]..at[1] + 4].copy_from_slice(&(cand.id + 1).to_le_bytes());
    let bad_path = temp_path("think-options-tampered.ekreplay");
    std::fs::write(bad_path.to_str().unwrap(), &bad).unwrap();
    let rep = check_file(&bad_path);
    assert_eq!(
        (
            rep.mismatched_records,
            rep.first_mismatch_record,
            rep.first_mismatch_row,
            rep.first_mismatch_kind
        ),
        (1, tick as u32, row as u32, EKT_REPLAY_MISMATCH_DECISION),
        "{rep:?}"
    );
    let _ = std::fs::remove_file(path.to_str().unwrap());
    let _ = std::fs::remove_file(bad_path.to_str().unwrap());
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_adapter_destroy(other);
        ekt_replay_destroy(replay);
        ekt_thinker_destroy(th);
    }
}

#[test]
fn a_life_call_with_options_records_with_its_resident_states() {
    let h = load();
    let (raw, cands) = batch(61, 10);
    let n = cands.len();
    let th = thinker(&h, 64);
    let mut replay = ptr::null_mut();
    let mut life = ptr::null_mut();
    // SAFETY: live handles, valid out-pointers.
    unsafe {
        assert_eq!(
            ekt_replay_create(h.brain, h.adapter, 1 << 21, 64, &mut replay),
            EktStatus::Ok
        );
        assert_eq!(ekt_life_create(32, &mut life), EktStatus::Ok);
    }
    let residents: Vec<u32> = (0..n as u32).map(|r| 3 * r % 32).collect();
    let (runs, list) = candidate_list(n);
    let outcomes: Vec<u32> = (0..n as u32).map(|i| (i + 1) % 4).collect();
    let mut d = vec![EktDecision::default(); n];
    let mut chosen = vec![0u32; n];
    let mut modes = vec![EktModeState::default(); n];
    let mut life_before = vec![0u32; n * EKT_LIFE_ROW_WORDS];
    for pulse in 1..5u64 {
        // SAFETY: live table; buffers sized for `n` rows.
        assert_eq!(
            unsafe {
                ekt_life_save_rows(
                    life,
                    residents.as_ptr(),
                    n as u32,
                    life_before.as_mut_ptr(),
                    life_before.len(),
                )
            },
            EktStatus::Ok
        );
        let before = d.clone();
        let mut rep = EktThinkReport::default();
        let mut a = args(&h, &raw, &cands, &mut d);
        a.out_report = &mut rep;
        a.life = life;
        a.residents = residents.as_ptr();
        a.pulse = pulse;
        a.candidate_runs = runs.as_ptr().cast();
        a.candidate_list = list.as_ptr().cast();
        a.candidate_count = list.len();
        a.out_candidate = chosen.as_mut_ptr();
        a.outcomes = outcomes.as_ptr();
        assert_eq!(status(th, &a), EktStatus::Ok);
        // SAFETY: live thinker; `modes` `n` long; then the recorded call.
        unsafe {
            assert_eq!(
                ekt_thinker_modes(th, modes.as_mut_ptr(), n as u32, ptr::null_mut()),
                EktStatus::Ok
            );
            assert_eq!(
                ekt_replay_record_think(
                    replay,
                    &a,
                    before.as_ptr(),
                    modes.as_ptr(),
                    life_before.as_ptr()
                ),
                EktStatus::Ok
            );
        }
    }
    let path = temp_path("think-life.ekreplay");
    // SAFETY: live replay, valid C string.
    assert_eq!(
        unsafe { ekt_replay_write(replay, path.as_ptr()) },
        EktStatus::Ok
    );
    let rep = check_file(&path);
    assert_eq!(
        (
            rep.records,
            rep.life_records,
            rep.unrecorded_life_records,
            rep.mismatched_records
        ),
        (4, 4, 0, 0),
        "{rep:?}"
    );
    let _ = std::fs::remove_file(path.to_str().unwrap());
    // A life call without its resident states is refused.
    let mut rep = EktThinkReport::default();
    let mut a = args(&h, &raw, &cands, &mut d);
    a.out_report = &mut rep;
    a.life = life;
    a.residents = residents.as_ptr();
    a.outcomes = outcomes.as_ptr();
    let before = d.clone();
    // SAFETY: as above, `life_before` NULL.
    assert_eq!(
        unsafe { ekt_replay_record_think(replay, &a, before.as_ptr(), ptr::null(), ptr::null()) },
        EktStatus::NullPointer
    );
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_life_destroy(life);
        ekt_replay_destroy(replay);
        ekt_thinker_destroy(th);
    }
}

/// `ekt_think` and `ekt_think_range` take exactly `batch_rows` rows of
/// input: a buffer one value short or long is refused before anything is
/// decided, with floats or fixed point, with or without an adapter.
#[test]
fn inputs_must_be_exactly_the_batch() {
    let h = load();
    let (raw, cands) = batch(9, 12);
    let n = cands.len();
    let th = thinker(&h, 16);
    let kept = EktDecision {
        action_id: 3,
        ..Default::default()
    };
    let mut d = vec![kept; n];
    let mut tick = 0u64;
    let mut check = |what: &str, a: &mut EktThinkArgs, exact: usize| {
        let len = |a: &mut EktThinkArgs, v: usize| {
            if a.input_format == EKT_INPUT_F32 {
                a.inputs.len = v;
            } else {
                a.fixed_input_len = v;
            }
        };
        // SAFETY: a refused call reads no row; the accepted ones are given
        // buffers at least `exact` values long; `out_decisions` is a live
        // array of `batch_rows` that nothing else borrows meanwhile.
        unsafe {
            for wrong in [exact - 1, exact + 1, exact - FIELDS, exact + FIELDS, 0] {
                len(a, wrong);
                assert_eq!(
                    ekt_think(th, a),
                    EktStatus::ShapeMismatch,
                    "{what}: {wrong}"
                );
                assert_eq!(
                    ekt_think_range(th, a, 2, 5),
                    EktStatus::ShapeMismatch,
                    "{what}: range, {wrong}"
                );
            }
            // The batch's decisions, through the pointer the call was given.
            let d = std::slice::from_raw_parts_mut(a.out_decisions, a.batch_rows as usize);
            assert!(
                d.iter().all(|x| *x == kept),
                "{what}: a refused call decided"
            );
            len(a, exact);
            tick += 1;
            a.state_version = tick;
            assert_eq!(ekt_think_range(th, a, 2, 5), EktStatus::Ok, "{what}: range");
            tick += 1;
            a.state_version = tick;
            assert_eq!(ekt_think(th, a), EktStatus::Ok, "{what}");
            std::slice::from_raw_parts_mut(a.out_decisions, a.batch_rows as usize).fill(kept);
        }
    };

    // One more value than the batch needs, so "one long" reads owned memory.
    let mut floats = raw.clone();
    floats.extend([0.0; FIELDS]);
    let mut a = args(&h, &floats, &cands, &mut d);
    check("float rows through the adapter", &mut a, n * FIELDS);

    // Without an adapter the width is the brain's feature count (5 too).
    let feats: Vec<f32> = floats.iter().map(|x| x / 100.0).collect();
    let mut a = args(&h, &feats, &cands, &mut d);
    a.adapter = ptr::null();
    a.row_stride = 0;
    check("feature rows", &mut a, n * FIELDS);

    let q16: Vec<i32> = floats.iter().map(|&x| (x * 65536.0) as i32).collect();
    let mut a = args(&h, &[], &cands, &mut d);
    a.input_format = EKT_INPUT_Q16_16;
    a.fixed_inputs = q16.as_ptr().cast();
    check("Q16.16 rows", &mut a, n * FIELDS);

    let q48: Vec<i64> = q16.iter().map(|&x| i64::from(x)).collect();
    let mut a = args(&h, &[], &cands, &mut d);
    a.input_format = EKT_INPUT_Q48_16;
    a.fixed_inputs = q48.as_ptr().cast();
    check("Q48.16 rows", &mut a, n * FIELDS);

    // The message names the field and the three numbers.
    let mut a = args(&h, &floats, &cands, &mut d);
    a.inputs.len = n * FIELDS + 3;
    assert_eq!(status(th, &a), EktStatus::ShapeMismatch);
    let mut msg = [0u8; 160];
    // SAFETY: a live buffer of the given length.
    let len = unsafe { ekt_last_error_message(msg.as_mut_ptr().cast(), msg.len()) };
    assert_eq!(
        std::str::from_utf8(&msg[..len]).unwrap(),
        "inputs.len is 63 values; batch_rows 12 rows of 5 need exactly 60"
    );
    // SAFETY: live handle, destroyed once.
    unsafe { ekt_thinker_destroy(th) };
}

/// Bounding a frame: a game that decides a slice of its NPCs each frame (a
/// cursor over `ekt_think_range`, the tick advancing with every frame,
/// the checks on) gets, for every row it decides, the bits one call over
/// the whole batch writes that frame, and leaves every other row alone.
#[test]
fn cross_tick_range_slicing_decides_as_whole_batches() {
    const N: usize = 300;
    const SLICE: usize = 77;
    let h = load();
    let slicer = thinker(&h, SLICE as u32);
    let whole = thinker(&h, N as u32);
    // SAFETY: plain integers and floats; all zero is valid.
    let zero_why = || unsafe { std::mem::zeroed::<EktWhy>() };
    // SAFETY: `EktWhy` is `u32` and `f32` fields with no padding.
    let bytes = |w: &EktWhy| unsafe {
        std::slice::from_raw_parts(
            (w as *const EktWhy).cast::<u8>(),
            std::mem::size_of::<EktWhy>(),
        )
        .to_vec()
    };
    let mut dec = vec![EktDecision::default(); N];
    let mut why = vec![zero_why(); N];
    let mut row_status = vec![u32::MAX; N];
    let mut cursor = 0usize;
    let mut decided = vec![0u32; N];
    for frame in 1..=25u64 {
        let (raw, mut cands) = batch(frame, N);
        for (c, d) in cands.iter_mut().zip(&dec) {
            c.last_verb_id = d.action_id;
            c.verb_age_pulses = (frame % 3) as u32;
        }
        let outcomes: Vec<u32> = (0..N).map(|r| ((r as u64 + frame) % 4) as u32).collect();
        let with_options = |a: &mut EktThinkArgs, why: &mut [EktWhy], status: &mut [u32]| {
            a.state_version = frame;
            a.outcomes = outcomes.as_ptr();
            a.out_why = why.as_mut_ptr();
            a.why_size = std::mem::size_of::<EktWhy>() as u32;
            a.out_row_status = status.as_mut_ptr();
        };

        // One call over everybody, from the same decisions.
        let mut want = dec.clone();
        let mut want_why = vec![zero_why(); N];
        let mut want_status = vec![u32::MAX; N];
        let mut a = args(&h, &raw, &cands, &mut want);
        with_options(&mut a, &mut want_why, &mut want_status);
        assert_eq!(status(whole, &a), EktStatus::Ok);

        // This frame's slice: `SLICE` rows from the cursor, wrapping.
        let before = dec.clone();
        let mut a = args(&h, &raw, &cands, &mut dec);
        with_options(&mut a, &mut why, &mut row_status);
        let mut in_slice = vec![false; N];
        let mut left = SLICE;
        while left > 0 {
            let count = left.min(N - cursor);
            // SAFETY: live thinker; the range is inside the batch.
            assert_eq!(
                unsafe { ekt_think_range(slicer, &a, cursor as u32, count as u32) },
                EktStatus::Ok,
                "frame {frame}, rows {cursor}..{}",
                cursor + count
            );
            in_slice[cursor..cursor + count].fill(true);
            cursor = (cursor + count) % N;
            left -= count;
        }
        for r in 0..N {
            if in_slice[r] {
                assert_eq!(dec[r], want[r], "frame {frame}, row {r}");
                assert_eq!(row_status[r], want_status[r], "frame {frame}, row {r}");
                assert!(
                    bytes(&why[r]) == bytes(&want_why[r]),
                    "frame {frame}, row {r}: why"
                );
                decided[r] += 1;
            } else {
                assert_eq!(
                    dec[r], before[r],
                    "frame {frame}, row {r} was not in the slice"
                );
            }
        }
    }
    // 25 frames of 77 rows over 300: every row 6 or 7 times.
    assert!(decided.iter().all(|&n| n == 6 || n == 7), "{decided:?}");
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_thinker_destroy(whole);
        ekt_thinker_destroy(slicer);
    }
}

/// Records held by `replay`.
fn records(replay: *mut EktReplay) -> u64 {
    let mut n = u64::MAX;
    // SAFETY: live replay, valid out-pointer.
    assert_eq!(
        unsafe { ekt_replay_state(replay, &mut n, ptr::null_mut()) },
        EktStatus::Ok
    );
    n
}

/// A recorded call whose stated view lengths do not fit its `batch_rows`
/// and `row_stride` is refused with `EKT_STATUS_SHAPE_MISMATCH` before
/// anything is read or written (round-3 tester: `inputs.len = 3` with 2,000
/// rows was recorded), with and without think options, as its contract
/// says; `ekt_replay_record` refuses a wrong stride. A
/// call larger than the ring is `EKT_STATUS_CAPACITY_EXCEEDED`, also with
/// nothing written.
#[test]
fn a_record_whose_views_do_not_fit_its_rows_is_refused() {
    let h = load();
    let (raw, cands) = batch(61, 40);
    let n = cands.len();
    let th = thinker(&h, 64);
    let mut replay = ptr::null_mut();
    // SAFETY: live handles, valid out-pointer.
    assert_eq!(
        unsafe { ekt_replay_create(h.brain, h.adapter, 1 << 20, 64, &mut replay) },
        EktStatus::Ok
    );
    let mut d = vec![EktDecision::default(); n];
    let before = d.clone();
    let mut rep = EktThinkReport::default();
    let mut a = args(&h, &raw, &cands, &mut d);
    a.out_report = &mut rep;
    assert_eq!(status(th, &a), EktStatus::Ok);
    let (runs, list) = candidate_list(n);
    let q16: Vec<i32> = raw.iter().map(|x| (x * 65536.0) as i32).collect();
    let record = |a: &EktThinkArgs| {
        // SAFETY: every array a stated length points at is at least that
        // long (`raw`, `q16`, `list`) and every row array is `n` long.
        unsafe { ekt_replay_record_think(replay, a, before.as_ptr(), ptr::null(), ptr::null()) }
    };
    let view = |len: usize| EktTensorView {
        data: raw.as_ptr(),
        len,
    };
    for opts in [false, true] {
        let mut a = a;
        if opts {
            a.candidate_runs = runs.as_ptr().cast();
            a.candidate_list = list.as_ptr().cast();
            a.candidate_count = list.len();
        }
        for (what, b) in [
            ("inputs.len 3", {
                let mut b = a;
                b.inputs = view(3);
                b
            }),
            ("inputs one value short", {
                let mut b = a;
                b.inputs = view(raw.len() - 1);
                b
            }),
            ("row_stride not the adapter's fields", {
                let mut b = a;
                b.row_stride = FIELDS - 1;
                b.inputs = view(n * (FIELDS - 1));
                b
            }),
            ("fixed-point rows short", {
                let mut b = a;
                b.inputs = view(0);
                b.input_format = EKT_INPUT_Q16_16;
                b.fixed_inputs = q16.as_ptr().cast();
                b.fixed_input_len = q16.len() - FIELDS;
                b
            }),
            ("row_stride * batch_rows overflows", {
                let mut b = a;
                b.row_stride = usize::MAX / 2;
                b
            }),
        ] {
            assert_eq!(
                record(&b),
                EktStatus::ShapeMismatch,
                "{what}, options {opts}"
            );
            assert_eq!(records(replay), 0, "{what}, options {opts}");
        }
    }
    // The refusal is `ekt_think`'s own (one rule, one message).
    let mut short = a;
    short.inputs = view(3);
    assert_eq!(record(&short), EktStatus::ShapeMismatch);
    let mut msg = [0u8; 160];
    // SAFETY: a live buffer of the given length.
    let len = unsafe { ekt_last_error_message(msg.as_mut_ptr().cast(), msg.len()) };
    assert_eq!(
        std::str::from_utf8(&msg[..len]).unwrap(),
        format!(
            "inputs.len is 3 values; batch_rows {n} rows of 5 need exactly {}",
            n * 5
        )
    );
    // The older record call: a stride other than the adapter's is refused
    // too; its inputs are stored as given (as `ekt_thinker_think_cpu`
    // takes them, failing the rows they do not cover).
    // SAFETY: `raw` holds `n * (FIELDS - 1)` values and more; every row
    // array is `n` long.
    let s = unsafe {
        ekt_replay_record(
            replay,
            0,
            view(n * (FIELDS - 1)),
            FIELDS - 1,
            cands.as_ptr().cast(),
            n as u32,
            before.as_ptr(),
            d.as_ptr(),
            &rep,
        )
    };
    assert_eq!(s, EktStatus::ShapeMismatch, "ekt_replay_record: row_stride");
    assert_eq!(records(replay), 0, "ekt_replay_record: row_stride");
    // A well-formed call still records.
    assert_eq!(record(&a), EktStatus::Ok);
    assert_eq!(records(replay), 1);
    // SAFETY: live handle, destroyed once.
    unsafe { ekt_replay_destroy(replay) };

    // A ring that holds one record of 4 rows, given a call of 40 rows: a
    // clean refusal, nothing written.
    let mut small = ptr::null_mut();
    let mut cap = 0usize;
    // SAFETY: live handles, valid out-pointer; destroyed below.
    while unsafe { ekt_replay_create(h.brain, h.adapter, cap, 4, &mut small) } != EktStatus::Ok {
        cap += 64;
    }
    assert_eq!(
        // SAFETY: as `record`.
        unsafe { ekt_replay_record_think(small, &a, before.as_ptr(), ptr::null(), ptr::null()) },
        EktStatus::CapacityExceeded
    );
    assert_eq!(records(small), 0);
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_replay_destroy(small);
        ekt_thinker_destroy(th);
    }
}

#[test]
fn f3_c_abi_side_target_features_validation_and_explain_target() {
    let mut brain_text = String::from(
        "brain_version = 1\n\
         schema_version = 1\n\
         min_format = 20\n\
         confidence_threshold = 0.0\n\
         safe_action = hold\n\
         survive_action = hold\n\
         features = dist\n\
         styles = calm, fierce\n\
         target_features = tf0, tf1, tf2, tf3, tf4, tf5, tf6, tf7, tf8, tf9, tf10, tf11, tf12, tf13, tf14, tf15\n\
         action hold\n\
           bias 0.0\n\
         action strike\n\
           bias 0.1\n\
           feature dist -0.2\n",
    );
    for k in 0..16 {
        brain_text.push_str(&format!("  target tf{k} {}\n", 0.05 * (k + 1) as f32));
    }
    brain_text.push_str("  target tf15 1.0 curve clamp lo=0 hi=5\n");
    // Wait: tf15 cannot have two target lines per action; override in fierce style instead!
    let brain_text = brain_text.replacen(
        "  target tf15 0.8\n  target tf15 1.0 curve clamp lo=0 hi=5\n",
        "  target tf15 1.0 curve clamp lo=0 hi=5\n",
        1,
    ) + "style fierce\n  strike target tf15 1.5\n  strike bias 0.25\n";

    let adapter_text = "schema_version = 1\nmap dist -> dist\n";
    let mut br: *mut EktBrain = ptr::null_mut();
    let mut ad: *mut EktAdapter = ptr::null_mut();
    let mut th: *mut EktThinker = ptr::null_mut();
    unsafe {
        assert_eq!(
            ekt_brain_load(brain_text.as_ptr().cast(), brain_text.len(), &mut br),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_adapter_load_text(
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                br,
                &mut ad
            ),
            EktStatus::Ok
        );
        assert_eq!(ekt_thinker_create(br, 8, 8, 1, &mut th), EktStatus::Ok);
    }

    let raw = [1.0f32, 2.0];
    let mut npcs = [
        NpcCandidates {
            npc_id: 1,
            style_id: 1,
            legal_count: 2,
            target_mask: 0b11,
            ..NpcCandidates::default()
        },
        NpcCandidates {
            npc_id: 2,
            style_id: 0,
            legal_count: 2,
            target_mask: 0b1,
            ..NpcCandidates::default()
        },
    ];
    for npc in &mut npcs {
        npc.legal_verbs[..2].copy_from_slice(&[0, 1]);
        npc.target_ids[0] = 40;
        npc.target_ids[1] = 41;
        npc.target_scores[0] = 0.2;
        npc.target_scores[1] = 0.1;
        npc.target_features[..4].copy_from_slice(&[1.0, 2.0, 0.5, 0.25]);
        npc.target_features[4..8].copy_from_slice(&[0.5, 0.5, 0.5, 0.5]);
    }
    let mut row_extra = vec![0.0f32; 2 * 32 * 12];
    row_extra[12 + 11] = 4.0; // row 0 slot 1 wins via tf15
    row_extra[32 * 12 + 11] = f32::NAN; // row 1 active slot nonfinite

    let mut dec = [EktDecision::default(); 2];
    let mut whys: [EktWhy; 2] = unsafe { [std::mem::zeroed(), std::mem::zeroed()] };
    let mut row_status = [0u32; 2];
    let mut rep = EktThinkReport::default();

    let mut extra = EktTargetFeaturesExtra {
        struct_size: std::mem::size_of::<EktTargetFeaturesExtra>() as u32,
        count: 12,
        row_features: row_extra.as_ptr(),
        cand_features: ptr::null(),
        reserved: [0; 4],
    };

    let mut a: EktThinkArgs = unsafe { std::mem::zeroed() };
    a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
    a.batch_rows = 2;
    a.brain = br;
    a.adapter = ad;
    a.inputs = EktTensorView {
        data: raw.as_ptr(),
        len: raw.len(),
    };
    a.row_stride = 1;
    a.npcs = npcs.as_ptr().cast();
    a.out_decisions = dec.as_mut_ptr();
    a.out_report = &mut rep;
    a.why_size = std::mem::size_of::<EktWhy>() as u32;
    a.out_why = whys.as_mut_ptr();
    a.out_row_status = row_status.as_mut_ptr();
    a.state_version = 1;

    // Missing target_features_extra on >4 TF brain -> ShapeMismatch.
    assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::ShapeMismatch);

    // Older struct_size <= offsetof(EktThinkArgs, target_features_extra) reads target_features_extra as NULL -> ShapeMismatch.
    a.target_features_extra = &extra;
    a.struct_size = std::mem::offset_of!(EktThinkArgs, target_features_extra) as u32;
    a.flags = EKT_THINK_UNCHECKED;
    assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::ShapeMismatch);
    a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
    a.flags = 0;

    // Invalid extra struct_size / reserved / count / misaligned / overlap checks.
    extra.struct_size -= 4;
    a.target_features_extra = &extra;
    assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::InvalidArgument);
    extra.struct_size = std::mem::size_of::<EktTargetFeaturesExtra>() as u32;
    extra.reserved[0] = 1;
    a.target_features_extra = &extra;
    assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::InvalidArgument);
    extra.reserved[0] = 0;
    extra.count = 13;
    a.target_features_extra = &extra;
    assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::ShapeMismatch);
    extra.count = 12;
    extra.row_features = unsafe { row_extra.as_ptr().cast::<u8>().add(2).cast() };
    a.target_features_extra = &extra;
    assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::InvalidArgument);
    extra.row_features = row_extra.as_ptr();
    a.target_features_extra = &extra;

    // Valid call succeeds, sets EKT_THINK_OPTION_TARGET_SIDE, reports Nonfinite on row 1.
    assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok);
    assert_ne!(rep.think_options & EKT_THINK_OPTION_TARGET_SIDE, 0);
    assert_eq!(rep.rows_nonfinite, 1);
    assert_eq!(row_status[0], EktRowStatus::Ok as u32);
    assert_eq!(row_status[1], EktRowStatus::Nonfinite as u32);
    assert_eq!(dec[0].target_id, 41);

    // ekt_explain_target for chosen target (slot 1) matches EktWhyVerb::target_term.
    let mut query = EktExplainTarget {
        struct_size: std::mem::size_of::<EktExplainTarget>() as u32,
        action_id: 1,
        style_id: whys[0].style_id,
        target_id: 41,
        target_score: npcs[0].target_scores[1],
        target_features: [
            npcs[0].target_features[4],
            npcs[0].target_features[5],
            npcs[0].target_features[6],
            npcs[0].target_features[7],
        ],
        extra_count: 12,
        extra_features: row_extra[12..2 * 12].as_ptr(),
        reserved: [0; 2],
    };
    let mut ex_rep: EktExplainTargetReport = unsafe { std::mem::zeroed() };
    ex_rep.struct_size = std::mem::size_of::<EktExplainTargetReport>() as u32;
    assert_eq!(
        unsafe { ekt_explain_target(br, &query, &mut ex_rep) },
        EktStatus::Ok
    );
    assert_eq!(ex_rep.count, 16);
    let contrib_sum: f32 = ex_rep.features[..16].iter().map(|f| f.contribution).sum();
    assert!((ex_rep.target_score + contrib_sum - ex_rep.target_term).abs() < 1e-5);
    let strike_why = whys[0].verbs[..whys[0].verb_count as usize]
        .iter()
        .find(|v| v.action_id == 1)
        .unwrap();
    assert_eq!(
        ex_rep.target_term.to_bits(),
        strike_why.target_term.to_bits()
    );

    // Runner-up target (slot 0) has lower target_term.
    query.target_id = 40;
    query.target_score = npcs[0].target_scores[0];
    query
        .target_features
        .copy_from_slice(&npcs[0].target_features[..4]);
    query.extra_features = row_extra[..12].as_ptr();
    let mut runner_rep: EktExplainTargetReport = unsafe { std::mem::zeroed() };
    runner_rep.struct_size = std::mem::size_of::<EktExplainTargetReport>() as u32;
    assert_eq!(
        unsafe { ekt_explain_target(br, &query, &mut runner_rep) },
        EktStatus::Ok
    );
    assert!(runner_rep.target_term < ex_rep.target_term);

    // Invalid query/report validation for ekt_explain_target.
    query.reserved[0] = 1;
    assert_eq!(
        unsafe { ekt_explain_target(br, &query, &mut runner_rep) },
        EktStatus::InvalidArgument
    );

    // Replay format 15 roundtrip via C API.
    let mut replay: *mut EktReplay = ptr::null_mut();
    assert_eq!(
        unsafe { ekt_replay_create(br, ad, 1 << 20, 4, &mut replay) },
        EktStatus::Ok
    );
    let before_dec = [EktDecision::default(); 2];
    assert_eq!(
        unsafe {
            ekt_replay_record_think(replay, &a, before_dec.as_ptr(), ptr::null(), ptr::null())
        },
        EktStatus::Ok
    );
    let dir = std::env::temp_dir();
    let path = dir.join("ekt_f3_format15_test.ekreplay");
    let cpath = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    assert_eq!(
        unsafe { ekt_replay_write(replay, cpath.as_ptr()) },
        EktStatus::Ok
    );
    let mut check_rep = EktReplayReport::default();
    assert_eq!(
        unsafe { ekt_replay_check_file(cpath.as_ptr(), &mut check_rep) },
        EktStatus::Ok
    );
    assert_eq!(check_rep.mismatched_records, 0);
    let _ = std::fs::remove_file(&path);

    unsafe {
        ekt_replay_destroy(replay);
        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
}
