//! An empty batch or range through the 1.0 calls (decision Q4 of
//! `reviews/decisions/api-1.0-round3.md`): `ekt_think` with
//! `batch_rows == 0` and `ekt_think_range` with `row_count == 0` (also at
//! `first_row == batch_rows`) succeed, write a zeroed report with
//! `state_version` echoed and nothing else, may take NULL arrays, need
//! `inputs.len == 0`, and are not a tick. `EKT_THINK_STRICT` still refuses
//! them; a range that starts past the batch is still a range error;
//! `ekt_replay_record_think` records nothing for them.

use std::ptr;

use ekit_core::NpcCandidates;
use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;

struct Fixture {
    brain: *mut EktBrain,
    adapter: *mut EktAdapter,
}

impl Fixture {
    fn new() -> Self {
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
        Self { brain, adapter }
    }

    fn thinker(&self, max_batch: u32) -> Thinker {
        let mut th = ptr::null_mut();
        // SAFETY: live brain, valid out-pointer.
        assert_eq!(
            unsafe { ekt_thinker_create(self.brain, max_batch, 0, 1, &mut th) },
            EktStatus::Ok
        );
        Thinker(th)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // SAFETY: live handles, destroyed once.
        unsafe {
            ekt_adapter_destroy(self.adapter);
            ekt_brain_destroy(self.brain);
        }
    }
}

struct Thinker(*mut EktThinker);

impl Drop for Thinker {
    fn drop(&mut self) {
        // SAFETY: live handle, destroyed once.
        unsafe { ekt_thinker_destroy(self.0) };
    }
}

/// `n` rows of raw fields and candidates (ids 0..n, every verb legal).
fn rows(n: usize) -> (Vec<f32>, Vec<NpcCandidates>) {
    let raw = (0..n * FIELDS).map(|i| ((i * 7) % 50) as f32).collect();
    let npcs = (0..n as u32)
        .map(|i| {
            let mut c = NpcCandidates {
                npc_id: i,
                legal_count: 4,
                trace_sample: u32::from(i % 3 == 0),
                ..NpcCandidates::default()
            };
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            c.target_ids[0] = 100 + i;
            c.target_mask = 1;
            c
        })
        .collect();
    (raw, npcs)
}

fn args(f: &Fixture, raw: &[f32], npcs: &[NpcCandidates], out: &mut [EktDecision]) -> EktThinkArgs {
    // SAFETY: every field is an integer or a pointer: all zero is valid.
    let mut a: EktThinkArgs = unsafe { std::mem::zeroed() };
    a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
    a.batch_rows = npcs.len() as u32;
    a.brain = f.brain;
    a.adapter = f.adapter;
    a.inputs = EktTensorView {
        data: raw.as_ptr(),
        len: raw.len(),
    };
    a.row_stride = FIELDS;
    a.npcs = npcs.as_ptr().cast();
    a.out_decisions = out.as_mut_ptr();
    a
}

/// An empty call with every array NULL and a report to fill.
fn empty_args(f: &Fixture, report: &mut EktThinkReport) -> EktThinkArgs {
    // SAFETY: as above.
    let mut a: EktThinkArgs = unsafe { std::mem::zeroed() };
    a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
    a.brain = f.brain;
    a.adapter = f.adapter;
    a.row_stride = FIELDS;
    a.out_report = report;
    a
}

/// A report with every byte set, to see that the call overwrote it.
fn dirty_report() -> EktThinkReport {
    // SAFETY: integers only.
    let mut r: EktThinkReport = unsafe { std::mem::zeroed() };
    // SAFETY: plain integers; any bytes are valid.
    unsafe {
        ptr::write_bytes(
            ptr::addr_of_mut!(r).cast::<u8>(),
            0xAB,
            std::mem::size_of_val(&r),
        );
    }
    r
}

fn expect_echoed(report: &EktThinkReport, state_version: u64) {
    let want = EktThinkReport {
        state_version,
        ..EktThinkReport::default()
    };
    assert_eq!(*report, want, "a zeroed report with state_version echoed");
}

#[test]
fn an_empty_batch_succeeds_and_writes_only_the_report() {
    let f = Fixture::new();
    let th = f.thinker(8);
    let mut report = dirty_report();
    let mut a = empty_args(&f, &mut report);
    a.state_version = 77;
    // SAFETY: live handles; every array is NULL and its count 0.
    assert_eq!(unsafe { ekt_think(th.0, &a) }, EktStatus::Ok);
    expect_echoed(&report, 77);

    // The arrays may also be real: nothing in them is written.
    let (_, npcs) = rows(4);
    let sentinel = EktDecision {
        verb_id: 9,
        action_id: 9,
        target_id: 9,
        waypoint_id: 9,
        score: 9.0,
    };
    let mut out = vec![sentinel; 4];
    let mut status = vec![0xEEu32; 4];
    let mut report = dirty_report();
    let mut a = empty_args(&f, &mut report);
    a.npcs = npcs.as_ptr().cast();
    a.out_decisions = out.as_mut_ptr();
    a.out_row_status = status.as_mut_ptr();
    a.state_version = 78;
    // SAFETY: as above; the arrays are valid for 4 rows.
    assert_eq!(unsafe { ekt_think(th.0, &a) }, EktStatus::Ok);
    expect_echoed(&report, 78);
    assert!(out.iter().all(|d| *d == sentinel), "no decision written");
    assert!(status.iter().all(|&s| s == 0xEE), "no row status written");

    // Inputs for rows that are not there: a shape error, as for any batch.
    let raw = [1.0f32; FIELDS];
    let mut report = dirty_report();
    let mut a = empty_args(&f, &mut report);
    a.inputs = EktTensorView {
        data: raw.as_ptr(),
        len: raw.len(),
    };
    // SAFETY: as above.
    assert_eq!(unsafe { ekt_think(th.0, &a) }, EktStatus::ShapeMismatch);
    let mut report = dirty_report();
    let mut a = empty_args(&f, &mut report);
    let q = [65536i32; FIELDS];
    a.input_format = EKT_INPUT_Q16_16;
    a.fixed_inputs = q.as_ptr().cast();
    a.fixed_input_len = q.len();
    // SAFETY: as above.
    assert_eq!(unsafe { ekt_think(th.0, &a) }, EktStatus::ShapeMismatch);
}

#[test]
fn empty_ranges_succeed_at_the_start_and_the_end_not_past_it() {
    let f = Fixture::new();
    let th = f.thinker(64);
    let (raw, npcs) = rows(41);
    let mut out = vec![EktDecision::default(); 41];
    let mut report = dirty_report();
    let mut a = args(&f, &raw, &npcs, &mut out);
    a.out_report = &mut report;
    a.state_version = 3;
    for first in [0u32, 17, 41] {
        report = dirty_report();
        // SAFETY: live handles, arrays valid for 41 rows.
        assert_eq!(
            unsafe { ekt_think_range(th.0, &a, first, 0) },
            EktStatus::Ok
        );
        expect_echoed(&report, 3);
    }
    // SAFETY: as above.
    let s = unsafe { ekt_think_range(th.0, &a, 42, 0) };
    assert_eq!(s, EktStatus::InvalidArgument, "a range past the batch");
    // SAFETY: as above.
    let s = unsafe { ekt_think_range(th.0, &a, u32::MAX, 0) };
    assert_eq!(s, EktStatus::InvalidArgument, "a range past the batch");

    // An empty range of an empty batch, with NULL arrays.
    let mut report = dirty_report();
    let mut e = empty_args(&f, &mut report);
    e.state_version = 4;
    // SAFETY: as above.
    assert_eq!(unsafe { ekt_think_range(th.0, &e, 0, 0) }, EktStatus::Ok);
    expect_echoed(&report, 4);
    // SAFETY: as above.
    assert_eq!(
        unsafe { ekt_think_range(th.0, &e, 1, 0) },
        EktStatus::InvalidArgument
    );
}

#[test]
fn strict_still_refuses_an_empty_call() {
    let f = Fixture::new();
    let th = f.thinker(8);
    let mut report = dirty_report();
    let mut a = empty_args(&f, &mut report);
    a.flags = EKT_THINK_STRICT;
    // SAFETY: live handles; NULL arrays with count 0.
    assert_eq!(unsafe { ekt_think(th.0, &a) }, EktStatus::ShapeMismatch);
    let (raw, npcs) = rows(4);
    let mut out = vec![EktDecision::default(); 4];
    let mut a = args(&f, &raw, &npcs, &mut out);
    a.flags = EKT_THINK_STRICT;
    // SAFETY: arrays valid for 4 rows.
    assert_eq!(
        unsafe { ekt_think_range(th.0, &a, 2, 0) },
        EktStatus::ShapeMismatch
    );
}

#[test]
fn an_empty_call_is_not_a_tick() {
    let f = Fixture::new();
    let th = f.thinker(8);
    let (raw, npcs) = rows(4);
    let mut out = vec![EktDecision::default(); 4];
    let mut life = ptr::null_mut();
    // SAFETY: valid out-pointer.
    assert_eq!(unsafe { ekt_life_create(4, &mut life) }, EktStatus::Ok);
    let residents = [0u32, 1, 2, 3];
    let mut a = args(&f, &raw, &npcs, &mut out);
    a.life = life;
    a.residents = residents.as_ptr();
    a.state_version = 5;
    a.pulse = 5;
    // SAFETY: live handles, arrays valid for 4 rows.
    assert_eq!(unsafe { ekt_think(th.0, &a) }, EktStatus::Ok);
    let life_hash = || {
        let mut h = 0u64;
        // SAFETY: live handle, valid out-pointer.
        assert_eq!(unsafe { ekt_life_hash(life, 0, &mut h) }, EktStatus::Ok);
        h
    };
    let before = life_hash();

    // Empty calls with older and newer ticks, the life table given: no
    // tick check, no life pulse, the last tick unchanged.
    for (tick, pulse) in [(2u64, 2u64), (9, 9), (5, 5)] {
        let mut report = dirty_report();
        let mut e = empty_args(&f, &mut report);
        e.life = life;
        e.state_version = tick;
        e.pulse = pulse;
        // SAFETY: as above; NULL arrays with count 0.
        assert_eq!(unsafe { ekt_think(th.0, &e) }, EktStatus::Ok, "tick {tick}");
        expect_echoed(&report, tick);
    }
    assert_eq!(life_hash(), before, "no life pulse");
    // The thinker's last tick is still 5: 6 advances it (9 would have been
    // the last tick had the empty call counted), 5 again does not.
    a.state_version = 6;
    a.pulse = 6;
    // SAFETY: as above.
    assert_eq!(unsafe { ekt_think(th.0, &a) }, EktStatus::Ok);
    a.state_version = 6;
    // SAFETY: as above.
    assert_eq!(unsafe { ekt_think(th.0, &a) }, EktStatus::TickNotAdvancing);
    // SAFETY: live handle, destroyed once.
    unsafe { ekt_life_destroy(life) };
}

#[test]
fn ranges_of_20_then_0_then_21_match_one_call_of_41() {
    let f = Fixture::new();
    let (one, split) = (f.thinker(64), f.thinker(64));
    let (raw, npcs) = rows(41);
    let mut da = vec![EktDecision::default(); 41];
    let mut db = vec![EktDecision::default(); 41];
    for tick in 1..4u64 {
        let mut a = args(&f, &raw, &npcs, &mut da);
        a.state_version = tick;
        // SAFETY: live handles, arrays valid for 41 rows.
        assert_eq!(unsafe { ekt_think(one.0, &a) }, EktStatus::Ok);
        let mut b = args(&f, &raw, &npcs, &mut db);
        b.state_version = tick;
        for (first, count) in [(0u32, 20u32), (20, 0), (20, 21)] {
            // SAFETY: as above.
            assert_eq!(
                unsafe { ekt_think_range(split.0, &b, first, count) },
                EktStatus::Ok
            );
        }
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
        assert_eq!(bits(&da), bits(&db), "tick {tick}");
    }
}

#[test]
fn recording_an_empty_call_records_nothing() {
    let f = Fixture::new();
    let th = f.thinker(8);
    let mut rp = ptr::null_mut();
    // SAFETY: live handles, valid out-pointer.
    assert_eq!(
        unsafe { ekt_replay_create(f.brain, f.adapter, 1 << 20, 8, &mut rp) },
        EktStatus::Ok
    );
    let mut report = dirty_report();
    let mut e = empty_args(&f, &mut report);
    e.state_version = 1;
    let records = || {
        let mut n = 0u64;
        // SAFETY: live handle, valid out-pointer.
        assert_eq!(
            unsafe { ekt_replay_state(rp, &mut n, ptr::null_mut()) },
            EktStatus::Ok
        );
        n
    };
    // SAFETY: live handles; NULL arrays with count 0.
    unsafe {
        assert_eq!(ekt_think(th.0, &e), EktStatus::Ok);
        assert_eq!(
            ekt_replay_record_think(rp, &e, ptr::null(), ptr::null(), ptr::null()),
            EktStatus::Ok
        );
    }
    assert_eq!(records(), 0);
    // A real call after it records as usual.
    let (raw, npcs) = rows(4);
    let mut out = vec![EktDecision::default(); 4];
    let before = out.clone();
    let mut rep = EktThinkReport::default();
    let mut a = args(&f, &raw, &npcs, &mut out);
    a.out_report = &mut rep;
    a.state_version = 2;
    // SAFETY: arrays valid for 4 rows.
    unsafe {
        assert_eq!(ekt_think(th.0, &a), EktStatus::Ok);
        assert_eq!(
            ekt_replay_record_think(rp, &a, before.as_ptr(), ptr::null(), ptr::null()),
            EktStatus::Ok
        );
    }
    assert_eq!(records(), 1);
    // SAFETY: live handle, destroyed once.
    unsafe { ekt_replay_destroy(rp) };
}

#[test]
fn the_hash_of_zero_decisions_is_the_seed_s() {
    let mut h = 1u64;
    let mut g = 2u64;
    let one = [EktDecision::default()];
    // SAFETY: valid out-pointers; zero rows read nothing.
    unsafe {
        assert_eq!(
            ekt_decisions_hash(ptr::null(), 0, 42, &mut h),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_decisions_hash(one.as_ptr(), 0, 42, &mut g),
            EktStatus::Ok
        );
    }
    assert_eq!(h, g, "zero rows hash the same whatever the pointer");
}
