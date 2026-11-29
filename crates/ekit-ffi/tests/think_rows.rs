//! `EktThinkArgs::out_row_status` and `out_modes`: what a think call says
//! about each row, without a second call on the thinker.
//!
//! Both arrays are the thinker's own per-row records copied out, so the
//! tests compare them with the experimental calls that read those records
//! (`ekt_thinker_row_status`, `ekt_thinker_modes`), with what each hostile
//! row must get, and across every way of splitting a batch into ranges.

use std::ptr;

use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const MODES_BRAIN: &str = include_str!("../../../examples/stealth_guard_modes.brain");
const FEATURES: usize = 5;

/// A status value no call writes: an entry still holding it was skipped.
const UNWRITTEN: u32 = 0xdead_beef;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 10_000) as f32 / 10_000.0
    }
}

fn load(text: &str) -> *mut EktBrain {
    let mut brain = ptr::null_mut();
    // SAFETY: a valid buffer and out pointer.
    assert_eq!(
        unsafe { ekt_brain_load(text.as_ptr(), text.len(), &mut brain) },
        EktStatus::Ok
    );
    brain
}

fn thinker(brain: *const EktBrain, max_batch: u32, threads: u32) -> *mut EktThinker {
    let mut th = ptr::null_mut();
    // SAFETY: a live brain and a valid out pointer.
    assert_eq!(
        unsafe { ekt_thinker_create(brain, max_batch, 0, threads, &mut th) },
        EktStatus::Ok
    );
    th
}

fn row(npc_id: u32, verbs: u32) -> EktNpcCandidates {
    // SAFETY: plain `#[repr(C)]` integers and floats.
    let mut c: EktNpcCandidates = unsafe { std::mem::zeroed() };
    c.npc_id = npc_id;
    c.last_verb_id = EKT_NO_ID;
    c.prev_verb_id = EKT_NO_ID;
    c.legal_count = verbs;
    for v in 0..verbs {
        c.legal_verbs[v as usize] = v;
    }
    c
}

/// The hostile-input matrix: `n` feature rows of the sample brain (no
/// adapter), every twelfth a different way of being wrong, and the status
/// each must get.
fn hostile(n: usize) -> (Vec<f32>, Vec<EktNpcCandidates>, Vec<EktRowStatus>) {
    let mut rng = Rng(11);
    let mut feats = Vec::with_capacity(n * FEATURES);
    let mut rows = Vec::with_capacity(n);
    let mut want = Vec::with_capacity(n);
    for r in 0..n {
        let at = feats.len();
        feats.extend((0..FEATURES).map(|_| rng.unit()));
        let mut c = row(r as u32, 4);
        want.push(match r % 12 {
            1 => {
                feats[at] = f32::INFINITY;
                EktRowStatus::BadObservation
            }
            2 => {
                c.reserved2[0] = 1;
                EktRowStatus::ReservedSet
            }
            3 => {
                c.legal_count = EKT_MAX_LEGAL_VERBS as u32 + 1;
                EktRowStatus::TooManyLegal
            }
            4 => {
                c.mode_id = 1;
                EktRowStatus::BadMode
            }
            5 => {
                c.style_id = 7;
                EktRowStatus::BadStyle
            }
            6 => {
                c.legal_verbs[1] = 99;
                EktRowStatus::UnknownVerb
            }
            7 => {
                c.legal_count = 0;
                EktRowStatus::NoLegalVerb
            }
            8 => {
                feats[at + 3] = f32::NAN;
                EktRowStatus::BadObservation
            }
            9 => {
                feats[at + 4] = f32::NEG_INFINITY;
                EktRowStatus::BadObservation
            }
            10 => {
                c.interrupt = 1;
                EktRowStatus::Ok
            }
            11 => {
                // Every listed verb is outside the brain.
                c.legal_count = 2;
                c.legal_verbs[0] = 1000;
                c.legal_verbs[1] = u32::MAX;
                EktRowStatus::UnknownVerb
            }
            _ => EktRowStatus::Ok,
        });
        rows.push(c);
    }
    (feats, rows, want)
}

fn args(
    brain: *const EktBrain,
    feats: &[f32],
    rows: &[EktNpcCandidates],
    decisions: &mut [EktDecision],
    report: &mut EktThinkReport,
) -> EktThinkArgs {
    // SAFETY: all-zero is every option off.
    let mut a: EktThinkArgs = unsafe { std::mem::zeroed() };
    a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
    a.batch_rows = rows.len() as u32;
    a.brain = brain;
    a.inputs = EktTensorView {
        data: feats.as_ptr(),
        len: feats.len(),
    };
    a.npcs = rows.as_ptr();
    a.out_decisions = decisions.as_mut_ptr();
    a.out_report = report;
    a
}

/// The thinker's own record of its last call's rows.
fn thinker_status(th: *const EktThinker, rows: usize) -> Vec<u32> {
    let mut out = vec![UNWRITTEN; rows];
    let mut n = 0u32;
    // SAFETY: `out` holds `rows` entries.
    assert_eq!(
        unsafe { ekt_thinker_row_status(th, out.as_mut_ptr(), rows as u32, &mut n) },
        EktStatus::Ok
    );
    out.truncate(n as usize);
    out
}

fn thinker_modes(th: *const EktThinker, rows: usize) -> Vec<EktModeState> {
    let mut out = vec![EktModeState::default(); rows];
    let mut n = 0u32;
    // SAFETY: `out` holds `rows` entries.
    assert_eq!(
        unsafe { ekt_thinker_modes(th, out.as_mut_ptr(), rows as u32, &mut n) },
        EktStatus::Ok
    );
    out.truncate(n as usize);
    out
}

fn codes(want: &[EktRowStatus]) -> Vec<u32> {
    want.iter().map(|&s| s as u32).collect()
}

/// Every status code, through every shape of call, is the code the row
/// must get and the code `ekt_thinker_row_status` reports.
#[test]
fn every_status_code_is_written_for_every_shape_of_call() {
    const N: usize = 96;
    let brain = load(BRAIN);
    let th = thinker(brain, N as u32, 1);
    let (feats, rows, want) = hostile(N);
    let want = codes(&want);
    let fresh = EktDecision {
        verb_id: EKT_NO_ID,
        action_id: EKT_NO_ID,
        target_id: EKT_NO_ID,
        waypoint_id: EKT_NO_ID,
        score: 0.0,
    };
    let mut tick = 0u64;
    let mut run = |shape: &str, set: &dyn Fn(&mut EktThinkArgs), want: &[u32]| {
        let mut d = vec![fresh; N];
        let mut rep = EktThinkReport::default();
        let mut status = vec![UNWRITTEN; N];
        let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
        a.out_row_status = status.as_mut_ptr();
        tick += 1;
        a.state_version = tick;
        a.pulse = tick;
        set(&mut a);
        // SAFETY: every array of `a` is live and `N` long.
        assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok, "{shape}");
        assert_eq!(status, want, "{shape}: out_row_status");
        assert_eq!(
            status,
            thinker_status(th, N),
            "{shape}: ekt_thinker_row_status"
        );
        let failed = want.iter().filter(|&&s| (1..=5).contains(&s)).count();
        assert_eq!(rep.rows_failed as usize, failed, "{shape}: rows_failed");
    };

    run("plain", &|_| {}, &want);

    let mut why: Vec<EktWhy> = (0..N).map(|_| unsafe { std::mem::zeroed() }).collect();
    let why_p = why.as_mut_ptr();
    run(
        "why",
        &|a| {
            a.out_why = why_p;
            a.why_size = std::mem::size_of::<EktWhy>() as u32;
        },
        &want,
    );
    for (w, &s) in why.iter().zip(&want) {
        assert_eq!(w.status, s, "EktWhy::status is the same code");
    }

    let runs = vec![EktCandidateRun { first: 0, count: 0 }; N];
    let mut chosen = vec![0u32; N];
    let chosen_p = chosen.as_mut_ptr();
    run(
        "candidates",
        &|a| {
            a.candidate_runs = runs.as_ptr();
            a.out_candidate = chosen_p;
        },
        &want,
    );

    // An outcome code the library does not know is a reserved word set.
    let outcomes: Vec<u32> = (0..N)
        .map(|r| if r % 24 == 0 { 9 } else { EKT_OUTCOME_NONE })
        .collect();
    let want_outcomes: Vec<u32> = (0..N)
        .map(|r| {
            if r % 24 == 0 {
                EktRowStatus::ReservedSet as u32
            } else {
                want[r]
            }
        })
        .collect();
    run(
        "outcomes",
        &|a| a.outcomes = outcomes.as_ptr(),
        &want_outcomes,
    );

    let mut life = ptr::null_mut();
    // SAFETY: a valid out pointer.
    assert_eq!(
        unsafe { ekt_life_create(N as u32, &mut life) },
        EktStatus::Ok
    );
    let residents: Vec<u32> = (0..N as u32).collect();
    run(
        "life",
        &|a| {
            a.life = life;
            a.residents = residents.as_ptr();
        },
        &want,
    );

    // Fixed-point rows cannot hold a value that is not finite: the rows
    // whose only fault was one decide.
    let q16: Vec<i32> = feats
        .iter()
        .map(|&x| {
            if x.is_finite() {
                (x * 65536.0) as i32
            } else {
                0
            }
        })
        .collect();
    let want_fixed: Vec<u32> = want
        .iter()
        .map(|&s| {
            if s == EktRowStatus::BadObservation as u32 {
                EktRowStatus::Ok as u32
            } else {
                s
            }
        })
        .collect();
    run(
        "fixed point",
        &|a| {
            a.inputs = EktTensorView {
                data: ptr::null(),
                len: 0,
            };
            a.input_format = EKT_INPUT_Q16_16;
            a.fixed_inputs = q16.as_ptr().cast();
            a.fixed_input_len = q16.len();
        },
        &want_fixed,
    );

    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_life_destroy(life);
        ekt_thinker_destroy(th);
        ekt_brain_destroy(brain);
    }
}

/// A thinker's worker threads decide a plain call: the statuses are the
/// same, in batch order.
#[test]
fn worker_threads_write_the_same_statuses() {
    const N: usize = 2048;
    let brain = load(BRAIN);
    let (feats, rows, want) = hostile(N);
    let want = codes(&want);
    let mut per_threads = Vec::new();
    for threads in [1, 4] {
        let th = thinker(brain, N as u32, threads);
        let mut d = vec![EktDecision::default(); N];
        let mut rep = EktThinkReport::default();
        let mut status = vec![UNWRITTEN; N];
        let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
        a.out_row_status = status.as_mut_ptr();
        // SAFETY: every array of `a` is live and `N` long.
        assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok);
        assert_eq!(rep.used_threads, u32::from(threads > 1));
        assert_eq!(status, want);
        assert_eq!(status, thinker_status(th, N));
        per_threads.push((status, d));
        // SAFETY: a live handle, destroyed once.
        unsafe { ekt_thinker_destroy(th) };
    }
    assert_eq!(per_threads[0].0, per_threads[1].0);
    assert!(per_threads[0].1 == per_threads[1].1);
    // SAFETY: a live handle, destroyed once.
    unsafe { ekt_brain_destroy(brain) };
}

/// The guard brain's rows for one pulse: noise and sightings that walk
/// the mode machine, and one row whose mode the brain lacks.
fn guard_rows(pulse: u64, modes: &[EktModeState]) -> (Vec<f32>, Vec<EktNpcCandidates>) {
    let n = modes.len();
    let mut rng = Rng(pulse * 977 + 5);
    let mut feats = Vec::with_capacity(n * FEATURES);
    let mut rows = Vec::with_capacity(n);
    for (r, mode) in modes.iter().enumerate() {
        // noise, seen, hp_ratio, cover, alarm
        feats.extend([
            rng.unit(),
            rng.unit(),
            0.2 + 0.8 * rng.unit(),
            10.0 * rng.unit(),
            rng.unit(),
        ]);
        let mut c = row(r as u32, 10);
        c.mode_id = mode.mode_id;
        c.mode_age_pulses = mode.mode_age_pulses;
        c.interrupt = u32::from(r % 17 == 3 && pulse % 5 == 2);
        if r == 6 {
            c.mode_id = 40;
            c.mode_age_pulses = 9;
        }
        rows.push(c);
    }
    (feats, rows)
}

/// Splits of `n` rows into ranges, each in a shuffled order.
fn shuffled_splits(n: u32) -> Vec<Vec<(u32, u32)>> {
    let mut out = Vec::new();
    for (seed, pieces) in [(1u64, 2u32), (2, 5), (3, 13), (4, n)] {
        let mut rng = Rng(seed);
        let mut cuts: Vec<u32> = (1..pieces).map(|k| k * n / pieces).collect();
        cuts.dedup();
        let mut ranges = Vec::new();
        let mut lo = 0;
        for hi in cuts.into_iter().chain([n]) {
            if hi > lo {
                ranges.push((lo, hi - lo));
            }
            lo = hi;
        }
        for i in (1..ranges.len()).rev() {
            ranges.swap(i, rng.next() as usize % (i + 1));
        }
        out.push(ranges);
    }
    out
}

/// Modes go round: what `out_modes` gives is what the next call takes,
/// pulse after pulse; it is what `ekt_thinker_modes` reports; a failed row
/// keeps what it sent; and any split into ranges, in any order, fills the
/// same status and mode arrays as one call.
#[test]
fn modes_round_trip_and_match_across_shuffled_range_splits() {
    const N: usize = 60;
    let brain = load(MODES_BRAIN);
    let whole = thinker(brain, N as u32, 1);
    let worker = thinker(brain, N as u32, 1);
    let mut modes = vec![EktModeState::default(); N];
    let mut decisions = vec![EktDecision::default(); N];
    let mut seen_modes = std::collections::BTreeSet::new();
    let mut transitions = 0;
    for pulse in 1..=40u64 {
        let (feats, rows) = guard_rows(pulse, &modes);
        let before = decisions.clone();
        let mut rep = EktThinkReport::default();
        let mut status = vec![UNWRITTEN; N];
        let mut out_modes = vec![EktModeState::default(); N];
        let mut a = args(brain, &feats, &rows, &mut decisions, &mut rep);
        a.state_version = pulse;
        a.out_row_status = status.as_mut_ptr();
        a.out_modes = out_modes.as_mut_ptr();
        // SAFETY: every array of `a` is live and `N` long.
        assert_eq!(unsafe { ekt_think(whole, &a) }, EktStatus::Ok);
        assert_eq!(status, thinker_status(whole, N));
        assert!(out_modes == thinker_modes(whole, N));
        assert_eq!(status[6], EktRowStatus::BadMode as u32);
        assert_eq!(
            (out_modes[6].mode_id, out_modes[6].mode_age_pulses),
            (40, 9),
            "a failed row keeps the mode it sent"
        );

        for split in shuffled_splits(N as u32) {
            let mut d = before.clone();
            let mut split_status = vec![UNWRITTEN; N];
            let mut split_modes = vec![EktModeState::default(); N];
            let mut r = EktThinkReport::default();
            let mut b = args(brain, &feats, &rows, &mut d, &mut r);
            b.state_version = pulse;
            b.out_row_status = split_status.as_mut_ptr();
            b.out_modes = split_modes.as_mut_ptr();
            for (k, &(first, count)) in split.iter().enumerate() {
                // SAFETY: as above; the range is inside the batch.
                assert_eq!(
                    unsafe { ekt_think_range(worker, &b, first, count) },
                    EktStatus::Ok
                );
                // A range call writes its own entries only.
                let done: Vec<bool> = (0..N as u32)
                    .map(|i| split[..=k].iter().any(|&(f, c)| (f..f + c).contains(&i)))
                    .collect();
                for (i, &was_done) in done.iter().enumerate() {
                    assert_eq!(split_status[i] != UNWRITTEN, was_done, "row {i}");
                }
                let (lo, hi) = (first as usize, (first + count) as usize);
                assert_eq!(
                    split_status[lo..hi],
                    thinker_status(worker, N)[..],
                    "the thinker's record is the range's"
                );
            }
            assert_eq!(split_status, status);
            assert!(split_modes == out_modes);
            assert!(d == decisions);
        }

        for (r, m) in out_modes.iter().enumerate() {
            if r != 6 {
                seen_modes.insert(m.mode_id);
                transitions += u32::from(m.transition != 0);
            }
        }
        modes = out_modes;
        modes[6] = EktModeState::default();
    }
    assert!(
        seen_modes.len() >= 4,
        "the guards moved through {seen_modes:?}"
    );
    assert!(transitions > 50);
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_thinker_destroy(worker);
        ekt_thinker_destroy(whole);
        ekt_brain_destroy(brain);
    }
}

/// Neither array changes a decision or the report: the same call with and
/// without them writes the same bits and no `think_options` bit.
#[test]
fn the_row_arrays_change_no_decision() {
    const N: usize = 96;
    let brain = load(BRAIN);
    let (feats, rows, _) = hostile(N);
    let mut outs = Vec::new();
    for with in [false, true] {
        let th = thinker(brain, N as u32, 1);
        let mut d = vec![EktDecision::default(); N];
        let mut rep = EktThinkReport::default();
        let mut status = vec![UNWRITTEN; N];
        let mut modes = vec![EktModeState::default(); N];
        let mut bits = Vec::new();
        for pulse in 1..=6u64 {
            let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
            a.state_version = pulse;
            if with {
                a.out_row_status = status.as_mut_ptr();
                a.out_modes = modes.as_mut_ptr();
            }
            // SAFETY: every array of `a` is live and `N` long.
            assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok);
            assert_eq!(rep.think_options, 0);
            bits.extend(d.iter().flat_map(|x| {
                [
                    x.verb_id,
                    x.action_id,
                    x.target_id,
                    x.waypoint_id,
                    x.score.to_bits(),
                ]
            }));
            bits.extend([rep.rows_processed, rep.rows_failed, rep.rows_no_legal]);
        }
        outs.push(bits);
        // SAFETY: a live handle, destroyed once.
        unsafe { ekt_thinker_destroy(th) };
    }
    assert!(outs[0] == outs[1]);
    // SAFETY: a live handle, destroyed once.
    unsafe { ekt_brain_destroy(brain) };
}

/// A call refused before it looks at the rows writes neither array, and
/// the arrays are checked like every other output: aligned, and apart from
/// the inputs and the other outputs.
#[test]
fn refused_calls_write_nothing_and_bad_arrays_are_refused() {
    const N: usize = 24;
    let brain = load(BRAIN);
    let th = thinker(brain, N as u32, 1);
    let (feats, mut rows, _) = hostile(N);
    let mut d = vec![EktDecision::default(); N];
    let mut rep = EktThinkReport::default();
    let mut status = vec![UNWRITTEN; N];
    let untouched = EktModeState {
        mode_id: 77,
        ..Default::default()
    };
    let mut modes = vec![untouched; N];
    let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
    a.out_row_status = status.as_mut_ptr();
    a.out_modes = modes.as_mut_ptr();
    a.state_version = 5;
    let (status_p, modes_p) = (a.out_row_status, a.out_modes);
    // SAFETY (every call below): the arrays of `a` are live and `N` long,
    // or the call is refused before it reads the one that is not.
    unsafe {
        assert_eq!(ekt_think(th, &a), EktStatus::Ok);
        status.fill(UNWRITTEN);
        modes.fill(untouched);
        let check = |what: &str, a: &EktThinkArgs, want: EktStatus| {
            assert_eq!(ekt_think(th, a), want, "{what}");
            assert!(
                status.iter().all(|&s| s == UNWRITTEN) && modes.iter().all(|m| *m == untouched),
                "{what}: a refused call wrote a row array"
            );
        };

        // Refused before the rows are looked at.
        check("an old tick", &a, EktStatus::TickNotAdvancing);
        a.state_version = 6;
        rows[3].npc_id = rows[2].npc_id;
        check("npc order", &a, EktStatus::NpcOrder);
        rows[3].npc_id = 3;
        a.batch_rows = N as u32 + 1;
        check("too many rows", &a, EktStatus::CapacityExceeded);
        a.batch_rows = N as u32;
        a.reserved3[3] = 1;
        check("a reserved word", &a, EktStatus::InvalidArgument);
        a.reserved3[3] = 0;

        // Misaligned.
        a.out_row_status = status_p.cast::<u8>().add(2).cast();
        check("misaligned out_row_status", &a, EktStatus::InvalidArgument);
        a.out_row_status = status_p;
        a.out_modes = modes_p.cast::<u8>().add(1).cast();
        check("misaligned out_modes", &a, EktStatus::InvalidArgument);
        a.out_modes = modes_p;

        // Overlapping an input, another output, each other.
        a.out_row_status = feats.as_ptr().cast_mut().cast();
        check("out_row_status over inputs", &a, EktStatus::InvalidArgument);
        a.out_row_status = a.out_decisions.cast();
        check(
            "out_row_status over out_decisions",
            &a,
            EktStatus::InvalidArgument,
        );
        a.out_row_status = modes_p.cast();
        check(
            "out_row_status over out_modes",
            &a,
            EktStatus::InvalidArgument,
        );
        a.out_row_status = status_p;
        a.out_modes = rows.as_ptr().cast_mut().cast();
        check("out_modes over npcs", &a, EktStatus::InvalidArgument);
        a.out_modes = modes_p;

        // And the call still works once the arrays are right again.
        assert_eq!(ekt_think(th, &a), EktStatus::Ok);
        assert!(status.iter().all(|&s| s != UNWRITTEN));
        ekt_thinker_destroy(th);
        ekt_brain_destroy(brain);
    }
}

/// A caller built before the two words existed (`struct_size` ends at
/// them, or at `flags`) is read as leaving both NULL.
#[test]
fn an_older_struct_size_reads_both_arrays_as_off() {
    const N: usize = 12;
    let brain = load(BRAIN);
    let th = thinker(brain, N as u32, 1);
    let (feats, rows, _) = hostile(N);
    let mut d = vec![EktDecision::default(); N];
    let mut rep = EktThinkReport::default();
    let mut status = vec![UNWRITTEN; N];
    let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
    // Bytes past an older caller's struct are not the caller's: they may
    // hold anything, and the library must not read them.
    a.out_row_status = status.as_mut_ptr();
    a.out_modes = ptr::dangling_mut();
    for (tick, size) in [
        (1, std::mem::offset_of!(EktThinkArgs, flags)),
        (2, std::mem::offset_of!(EktThinkArgs, out_row_status)),
    ] {
        a.struct_size = size as u32;
        a.state_version = tick;
        // SAFETY: the arrays the call may read are live and `N` long.
        assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok);
        assert!(status.iter().all(|&s| s == UNWRITTEN));
    }
    // Ending between the two: the status array is on, the mode array off.
    a.struct_size = std::mem::offset_of!(EktThinkArgs, out_modes) as u32;
    a.state_version = 3;
    // SAFETY: as above.
    assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok);
    assert!(status.iter().all(|&s| s != UNWRITTEN));
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_thinker_destroy(th);
        ekt_brain_destroy(brain);
    }
}

fn last_error() -> String {
    let mut msg = [0u8; 512];
    // SAFETY: `msg` holds 512 bytes.
    let len = unsafe { ekt_last_error_message(msg.as_mut_ptr().cast(), msg.len()) };
    String::from_utf8_lossy(&msg[..len.min(msg.len() - 1)]).into_owned()
}

/// `EKT_THINK_STRICT`: a row with status 1 to 6 refuses the call before
/// anything is decided (decisions, life table and tick untouched), the
/// message names the row, its `npc_id` and the reason, `out_row_status` is
/// still filled; no legal verb (7) is not a failure; a range call refuses
/// its own range only; and a call it lets through decides as without it.
#[test]
fn strict_refuses_a_bad_row_and_decides_nothing() {
    const N: usize = 24;
    let brain = load(BRAIN);
    let th = thinker(brain, N as u32, 1);
    let plain = thinker(brain, N as u32, 1);
    let (feats, mut rows, want) = hostile(N);
    for (r, c) in rows.iter_mut().enumerate() {
        c.npc_id = 100 + r as u32;
    }
    let mut life: *mut EktLife = ptr::null_mut();
    let residents: Vec<u32> = (0..N as u32).collect();
    // SAFETY (every call below): live handles; the arrays of `a` are live
    // and `N` long.
    unsafe {
        assert_eq!(ekt_life_create(N as u32, &mut life), EktStatus::Ok);
        let sentinel = EktDecision {
            verb_id: 7,
            action_id: 7,
            target_id: 7,
            waypoint_id: 7,
            score: 0.5,
        };
        let mut d = vec![sentinel; N];
        let mut rep = EktThinkReport::default();
        let mut status = vec![UNWRITTEN; N];
        let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
        a.out_row_status = status.as_mut_ptr();
        a.flags = EKT_THINK_STRICT;
        a.state_version = 5;
        a.life = life;
        a.residents = residents.as_ptr();
        a.pulse = 5;
        let mut life_hash = 0u64;
        assert_eq!(ekt_life_hash(life, 0, &mut life_hash), EktStatus::Ok);

        // Row 1 (npc 101) has an infinite input: refused, nothing decided,
        // every status written.
        assert_eq!(ekt_think(th, &a), EktStatus::BadRow);
        let msg = last_error();
        assert!(
            msg.contains("row 1") && msg.contains("npc_id 101") && msg.contains("bad observation"),
            "{msg}"
        );
        assert!(d.iter().all(|x| *x == sentinel), "a refused call decided");
        // Every bad row's code; "no legal verb" is known only once a call
        // decides, so a refused call reports those rows as 0.
        let no_legal = EktRowStatus::NoLegalVerb as u32;
        let refused: Vec<u32> = codes(&want)
            .into_iter()
            .map(|c| if c == no_legal { 0 } else { c })
            .collect();
        assert_eq!(status, refused);
        let mut after = 0u64;
        assert_eq!(ekt_life_hash(life, 0, &mut after), EktStatus::Ok);
        assert_eq!(after, life_hash, "a refused call changed the life table");
        // The tick did not advance: the same tick is accepted next.
        a.flags = 0;
        assert_eq!(ekt_think(th, &a), EktStatus::Ok);
        assert_eq!(rep.rows_failed, 14);

        // Rows that only lack a legal verb (and good rows) pass, and decide
        // as without the flag.
        let keep: Vec<usize> = (0..N).filter(|r| matches!(r % 12, 0 | 7 | 10)).collect();
        let sub_feats: Vec<f32> = keep
            .iter()
            .flat_map(|&r| feats[r * FEATURES..(r + 1) * FEATURES].to_vec())
            .collect();
        let sub_rows: Vec<EktNpcCandidates> = keep.iter().map(|&r| rows[r]).collect();
        let mut strict_d = vec![sentinel; keep.len()];
        let mut plain_d = vec![sentinel; keep.len()];
        let mut rep2 = EktThinkReport::default();
        let mut b = args(brain, &sub_feats, &sub_rows, &mut strict_d, &mut rep2);
        b.flags = EKT_THINK_STRICT;
        b.state_version = 9;
        assert_eq!(ekt_think(th, &b), EktStatus::Ok, "{}", last_error());
        assert_eq!(rep2.rows_no_legal, 2);
        b.flags = 0;
        b.out_decisions = plain_d.as_mut_ptr();
        assert_eq!(ekt_think(plain, &b), EktStatus::Ok);
        let bits = |v: &[EktDecision]| -> Vec<u32> {
            v.iter()
                .flat_map(|x| {
                    [
                        x.verb_id,
                        x.action_id,
                        x.target_id,
                        x.waypoint_id,
                        x.score.to_bits(),
                    ]
                })
                .collect()
        };
        assert_eq!(bits(&strict_d), bits(&plain_d));

        // A range call refuses its own range only. Row 6 (npc 106) names a
        // verb outside the brain: decided without the flag, refused with it.
        let mut d = vec![sentinel; N];
        let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
        status.fill(UNWRITTEN);
        a.out_row_status = status.as_mut_ptr();
        a.flags = EKT_THINK_STRICT;
        a.state_version = 20;
        assert_eq!(ekt_think_range(th, &a, 0, 1), EktStatus::Ok);
        assert_eq!(ekt_think_range(th, &a, 6, 1), EktStatus::BadRow);
        let msg = last_error();
        assert!(msg.contains("row 6") && msg.contains("npc_id 106"), "{msg}");
        assert_eq!(d[6], sentinel);
        assert_ne!(d[0], sentinel);
        assert_eq!(status[6], EktRowStatus::UnknownVerb as u32);
        assert!(status[1..6]
            .iter()
            .chain(&status[7..])
            .all(|&s| s == UNWRITTEN));
        a.flags = 0;
        assert_eq!(ekt_think_range(th, &a, 6, 1), EktStatus::Ok);
        assert_ne!(d[6], sentinel);

        ekt_life_destroy(life);
        ekt_thinker_destroy(plain);
        ekt_thinker_destroy(th);
        ekt_brain_destroy(brain);
    }
}

/// A row whose features are each finite but whose weighted sum overflows
/// (the buyers' +-3e38 input) is still decided, with the supervisor's
/// fallback, and says so: `EKT_ROW_STATUS_NONFINITE` (8), a decided row
/// with a note, not a failed one. The note changes no decision and fails
/// nothing, on one thread, with worker threads and through ranges.
#[test]
fn an_overflowing_row_is_decided_with_the_nonfinite_note() {
    const N: usize = 1024;
    let brain = load(BRAIN);
    let mut rng = Rng(5);
    let mut feats: Vec<f32> = (0..N * FEATURES).map(|_| rng.unit()).collect();
    let rows: Vec<EktNpcCandidates> = (0..N as u32).map(|r| row(r, 4)).collect();
    let mut want = vec![EktRowStatus::Ok as u32; N];
    for r in (0..N).step_by(7) {
        // hp_ratio and ammo_ratio at +-3e38: finite, but the sums overflow.
        let big = if r % 2 == 0 { 3.0e38 } else { -3.0e38 };
        feats[r * FEATURES] = big;
        feats[r * FEATURES + 1] = big;
        want[r] = EktRowStatus::Nonfinite as u32;
    }
    let mut plain = vec![EktDecision::default(); N];
    let mut plain_rep = EktThinkReport::default();
    let th0 = thinker(brain, N as u32, 1);
    let a = args(brain, &feats, &rows, &mut plain, &mut plain_rep);
    // SAFETY: live handles, arrays of N rows.
    assert_eq!(unsafe { ekt_think(th0, &a) }, EktStatus::Ok);
    for threads in [1u32, 4] {
        let th = thinker(brain, N as u32, threads);
        let mut d = vec![EktDecision::default(); N];
        let mut rep = EktThinkReport::default();
        let mut status = vec![UNWRITTEN; N];
        let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
        a.out_row_status = status.as_mut_ptr();
        // SAFETY: as above.
        assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok);
        assert_eq!(status, want, "{threads} thread(s)");
        assert_eq!(thinker_status(th, N), want);
        assert_eq!(rep.rows_failed, 0, "a note fails no row");
        let noted = want
            .iter()
            .filter(|&&w| w == EktRowStatus::Nonfinite as u32)
            .count();
        assert_eq!(rep.rows_nonfinite as usize, noted, "{threads} thread(s)");
        assert_eq!(rep.rows_processed, plain_rep.rows_processed);
        let bits = |d: &[EktDecision]| {
            d.iter()
                .map(|x| {
                    (
                        x.verb_id,
                        x.action_id,
                        x.target_id,
                        x.waypoint_id,
                        x.score.to_bits(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&d), bits(&plain), "the note changes no decision");
        // Through ranges, on a fresh thinker.
        let tr = thinker(brain, N as u32, 1);
        let mut status = vec![UNWRITTEN; N];
        let mut d = vec![EktDecision::default(); N];
        let mut rep = EktThinkReport::default();
        let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
        a.out_row_status = status.as_mut_ptr();
        for (first, count) in [(0u32, 300u32), (300, 724)] {
            // SAFETY: as above.
            assert_eq!(
                unsafe { ekt_think_range(tr, &a, first, count) },
                EktStatus::Ok
            );
        }
        assert_eq!(status, want, "ranges");
        // SAFETY: live handles, destroyed once.
        unsafe {
            ekt_thinker_destroy(tr);
            ekt_thinker_destroy(th);
        }
    }
    // Every way one feature overflows a legal verb's weighted sum gets the
    // note (buyers round 4, finding 4: `cover_dist` at -3e38 makes flank's
    // logit -inf while hold_cover's stays finite, so the probabilities were
    // finite and the row had no note; +3e38 made one +inf and the row NaN).
    // `cover_dist` is feature 2; flank weighs it 1.5, hold_cover -1.0.
    for big in [3.0e38f32, -3.0e38] {
        let mut f: Vec<f32> = (0..4 * FEATURES).map(|i| 0.25 + i as f32 / 100.0).collect();
        f[FEATURES + 2] = big;
        let r4: Vec<EktNpcCandidates> = (0..4).map(|r| row(r, 4)).collect();
        let th = thinker(brain, 4, 1);
        let mut d = vec![EktDecision::default(); 4];
        let mut rep = EktThinkReport::default();
        let mut status = vec![UNWRITTEN; 4];
        let mut a = args(brain, &f, &r4, &mut d, &mut rep);
        a.out_row_status = status.as_mut_ptr();
        // SAFETY: live handles, arrays of 4 rows.
        assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok);
        assert_eq!(status, [0, 8, 0, 0], "cover_dist = {big:e}");
        assert_eq!((rep.rows_nonfinite, rep.rows_failed), (1, 0));
        // Every row overflowing: no row failed, yet nothing was decided
        // normally, and the documented test says so.
        for r in 0..4 {
            f[r * FEATURES + 2] = big;
        }
        let mut a = args(brain, &f, &r4, &mut d, &mut rep);
        a.out_row_status = status.as_mut_ptr();
        a.state_version = 1;
        // SAFETY: as above.
        assert_eq!(unsafe { ekt_think(th, &a) }, EktStatus::Ok);
        assert_eq!(status, [8; 4]);
        assert_eq!(rep.rows_failed, 0);
        assert_eq!(rep.rows_failed + rep.rows_nonfinite, a.batch_rows);
        // SAFETY: live handle, destroyed once.
        unsafe { ekt_thinker_destroy(th) };
    }
    // STRICT does not refuse a row that was decided with a note.
    let ts = thinker(brain, N as u32, 1);
    let mut d = vec![EktDecision::default(); N];
    let mut rep = EktThinkReport::default();
    let mut a = args(brain, &feats, &rows, &mut d, &mut rep);
    a.flags = EKT_THINK_STRICT;
    // SAFETY: as above.
    assert_eq!(unsafe { ekt_think(ts, &a) }, EktStatus::Ok);
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_thinker_destroy(ts);
        ekt_thinker_destroy(th0);
        ekt_brain_destroy(brain);
    }
}
