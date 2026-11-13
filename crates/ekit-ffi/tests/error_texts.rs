//! The texts `ekt_last_error_message` gives a C program. A C caller prints
//! `ekt_status_str(s)` and then the message, so the message must not start
//! with the status text again ("capacity exceeded: capacity exceeded: ..."),
//! must not repeat its own prefix, and must not name Rust items
//! (`CpuThinker::max_batch`). Walks every error path that is cheap to reach.

// The deprecated think calls are still part of the ABI and reach the same
// checks.
#![allow(deprecated)]

use std::ffi::{c_char, CStr};
use std::ptr;

use ekit_core::NpcCandidates;
use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;

fn last_error() -> String {
    let mut buf = [0 as c_char; 512];
    // SAFETY: buf is valid for its length.
    unsafe { ekt_last_error_message(buf.as_mut_ptr(), buf.len()) };
    // SAFETY: NUL-terminated when buf_len > 0.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// The message of a failed call, checked: an error status, a message, no
/// status text in front, no prefix said twice, no Rust path.
fn check(what: &str, s: EktStatus) -> String {
    assert_ne!(s, EktStatus::Ok, "{what}: expected an error");
    let msg = last_error();
    // SAFETY: static NUL-terminated string.
    let status = unsafe { CStr::from_ptr(ekt_status_str(s as i32)) }
        .to_string_lossy()
        .into_owned();
    assert!(!msg.is_empty(), "{what}: no message");
    assert!(
        !msg.starts_with(&format!("{status}:")),
        "{what}: message repeats the status text: {status}: {msg}"
    );
    let mut parts = msg.split(": ");
    let mut prev = parts.next();
    for p in parts {
        assert_ne!(prev, Some(p), "{what}: prefix said twice: {msg}");
        prev = Some(p);
    }
    assert!(
        !msg.contains("::"),
        "{what}: Rust path in a C message: {msg}"
    );
    msg
}

struct Fixture {
    brain: *mut EktBrain,
    adapter: *mut EktAdapter,
    thinker: *mut EktThinker,
}

impl Fixture {
    fn new(max_batch: u32) -> Self {
        let mut brain = ptr::null_mut();
        let mut adapter = ptr::null_mut();
        let mut thinker = ptr::null_mut();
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
            assert_eq!(
                ekt_thinker_create(brain, max_batch, 0, 1, &mut thinker),
                EktStatus::Ok
            );
        }
        Self {
            brain,
            adapter,
            thinker,
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // SAFETY: live handles, destroyed once.
        unsafe {
            ekt_thinker_destroy(self.thinker);
            ekt_adapter_destroy(self.adapter);
            ekt_brain_destroy(self.brain);
        }
    }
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

fn rows(n: usize) -> (Vec<f32>, Vec<NpcCandidates>, Vec<EktDecision>) {
    let raw = vec![1.0f32; n * FIELDS];
    let npcs = (0..n as u32)
        .map(|i| {
            let mut c = NpcCandidates {
                npc_id: i,
                legal_count: 2,
                ..NpcCandidates::default()
            };
            c.legal_verbs[1] = 1;
            c
        })
        .collect();
    (raw, npcs, vec![EktDecision::default(); n])
}

#[test]
fn think_errors_have_plain_c_texts() {
    let f = Fixture::new(8);
    let (raw, npcs, mut out) = rows(16);
    // SAFETY: every call gets live handles and buffers of the stated sizes,
    // or a NULL / bad value the call must refuse.
    unsafe {
        let a = args(&f, &raw[..4 * FIELDS], &npcs[..4], &mut out[..4]);
        assert_eq!(ekt_think(f.thinker, &a), EktStatus::Ok);

        check("think NULL thinker", ekt_think(ptr::null_mut(), &a));
        check("think NULL args", ekt_think(f.thinker, ptr::null()));
        let mut b = a;
        b.struct_size = 3;
        check("think struct_size 3", ekt_think(f.thinker, &b));
        let mut b = a;
        b.batch_rows = 0;
        check("think batch_rows 0 with inputs", ekt_think(f.thinker, &b));
        let mut b = a;
        b.inputs.len -= 1;
        check("think short inputs", ekt_think(f.thinker, &b));
        let mut b = a;
        b.row_stride = 0;
        check("think row_stride 0", ekt_think(f.thinker, &b));
        let mut b = a;
        b.npcs = ptr::null();
        check("think NULL npcs", ekt_think(f.thinker, &b));
        let mut b = a;
        b.out_decisions = ptr::null_mut();
        check("think NULL out_decisions", ekt_think(f.thinker, &b));
        let mut b = a;
        b.out_decisions = b.out_decisions.cast::<u8>().add(1).cast();
        check("think misaligned out_decisions", ekt_think(f.thinker, &b));
        let mut b = a;
        b.max_traces_out = 4;
        check("think NULL out_traces", ekt_think(f.thinker, &b));
        let mut b = a;
        b.input_format = 99;
        check("think input_format 99", ekt_think(f.thinker, &b));

        // Over max_batch, through every think call that checks it.
        let big = args(&f, &raw, &npcs, &mut out);
        let s = ekt_think(f.thinker, &big);
        assert_eq!(s, EktStatus::CapacityExceeded);
        check("think over max_batch", s);
        let mut report = EktThinkReport::default();
        let s = ekt_thinker_think_cpu(
            f.thinker,
            f.brain,
            1,
            f.adapter,
            big.inputs,
            FIELDS,
            npcs.as_ptr().cast(),
            16,
            out.as_mut_ptr(),
            ptr::null_mut(),
            0,
            &mut report,
        );
        assert_eq!(s, EktStatus::CapacityExceeded);
        check("think_cpu over max_batch", s);
        let s = ekt_think_range(f.thinker, &big, 0, 9);
        assert_eq!(s, EktStatus::CapacityExceeded);
        check("think_range over max_batch", s);

        // Ranges outside the batch, the wrapping ones included, are range
        // errors whatever max_batch is.
        let s = ekt_think_range(f.thinker, &big, 10, 7);
        assert_eq!(s, EktStatus::InvalidArgument, "{}", last_error());
        check("think_range past the end", s);
        let s = ekt_think_range(f.thinker, &big, 10, u32::MAX - 5);
        assert_eq!(s, EktStatus::InvalidArgument, "{}", last_error());
        check("think_range wrapping", s);
        let s = ekt_think_range(f.thinker, &big, u32::MAX, 2);
        assert_eq!(s, EktStatus::InvalidArgument, "{}", last_error());
        check("think_range first u32::MAX", s);
        let mut b = a;
        b.flags = EKT_THINK_STRICT;
        check(
            "think_range count 0, STRICT",
            ekt_think_range(f.thinker, &b, 0, 0),
        );

        // npc ids out of order, the tick going back.
        let mut swapped = npcs[..4].to_vec();
        swapped.swap(0, 1);
        let mut b = a;
        b.npcs = swapped.as_ptr().cast();
        b.state_version = 5;
        check("think npc order", ekt_think(f.thinker, &b));
        let mut b = a;
        b.state_version = 5;
        assert_eq!(ekt_think(f.thinker, &b), EktStatus::Ok);
        b.state_version = 4;
        check("think tick back", ekt_think(f.thinker, &b));
    }
}

#[test]
fn load_and_create_errors_have_plain_c_texts() {
    let f = Fixture::new(4);
    // SAFETY: valid or NULL out-pointers and buffers of the stated sizes.
    unsafe {
        let mut brain = ptr::null_mut();
        check(
            "brain_load NULL",
            ekt_brain_load(ptr::null(), 4, &mut brain),
        );
        let junk = b"this is not a brain";
        check(
            "brain_load junk",
            ekt_brain_load(junk.as_ptr(), junk.len(), &mut brain),
        );
        let bin = b"UAEBRN01\0\0\0\0";
        check(
            "brain_load short binary",
            ekt_brain_load(bin.as_ptr(), bin.len(), &mut brain),
        );
        check(
            "brain_load_file missing",
            ekt_brain_load_file(c"no/such/file.brain".as_ptr(), &mut brain),
        );
        let mut ad = ptr::null_mut();
        let bad = "field nonsense\n";
        check(
            "adapter_load_text junk",
            ekt_adapter_load_text(bad.as_ptr().cast(), bad.len(), f.brain, &mut ad),
        );
        check(
            "adapter_load_file missing",
            ekt_adapter_load_file(c"no/such.adapter".as_ptr(), f.brain, &mut ad),
        );
        let mut th = ptr::null_mut();
        check(
            "thinker_create max_batch 0",
            ekt_thinker_create(f.brain, 0, 0, 1, &mut th),
        );
        check(
            "thinker_create huge",
            ekt_thinker_create(f.brain, u32::MAX, 0, 1, &mut th),
        );
        check(
            "thinker_create NULL brain",
            ekt_thinker_create(ptr::null(), 4, 0, 1, &mut th),
        );
        let mut id = 0u32;
        check(
            "brain_verb_id unknown",
            ekt_brain_verb_id(f.brain, c"no_such_verb".as_ptr(), &mut id),
        );
        let mut n = 0usize;
        let mut buf = [0 as c_char; 8];
        check(
            "brain_name bad index",
            ekt_brain_name(f.brain, 0, 9999, buf.as_mut_ptr(), buf.len(), &mut n),
        );
        let mut count = 0u32;
        check(
            "brain_name_count bad kind",
            ekt_brain_name_count(f.brain, 999, &mut count),
        );
    }
}

#[test]
fn life_replay_snapshot_sync_errors_have_plain_c_texts() {
    let f = Fixture::new(4);
    // SAFETY: valid or NULL handles and buffers of the stated sizes.
    unsafe {
        let mut life = ptr::null_mut();
        check("life_create 0", ekt_life_create(0, &mut life));
        check("life_create huge", ekt_life_create(u32::MAX, &mut life));
        assert_eq!(ekt_life_create(4, &mut life), EktStatus::Ok);
        check(
            "life_push_event resident out of range",
            ekt_life_push_event(life, 99, 1),
        );
        check("life_clear out of range", ekt_life_clear(life, 99));
        let residents = [0u32, 1];
        let mut words = [0u32; 2];
        check(
            "life_save_rows short buffer",
            ekt_life_save_rows(life, residents.as_ptr(), 2, words.as_mut_ptr(), words.len()),
        );

        let mut size = 0usize;
        let mut small = [0u8; 4];
        check(
            "snapshot small buffer",
            ekt_snapshot(
                f.thinker,
                life,
                ptr::null(),
                small.as_mut_ptr(),
                small.len(),
                &mut size,
            ),
        );
        let junk = [7u8; 64];
        check(
            "restore junk",
            ekt_restore(f.thinker, life, ptr::null_mut(), junk.as_ptr(), junk.len()),
        );
        ekt_life_destroy(life);

        let mut rp = ptr::null_mut();
        check(
            "replay_create NULL brain",
            ekt_replay_create(ptr::null(), f.adapter, 1 << 20, 4, &mut rp),
        );
        check(
            "replay_create tiny capacity",
            ekt_replay_create(f.brain, f.adapter, 8, 4, &mut rp),
        );
        let mut rep = std::mem::zeroed::<EktReplayReport>();
        check(
            "replay_check_file missing",
            ekt_replay_check_file(c"no/such.ekreplay".as_ptr(), &mut rep),
        );
        let mut digest = 0u64;
        check(
            "replay_digest_file missing",
            ekt_replay_digest_file(c"no/such.ekreplay".as_ptr(), &mut rep, &mut digest),
        );

        let mut log = ptr::null_mut();
        check("sync_open 0 bytes", ekt_sync_open(0, 0, 0, &mut log));
        check(
            "sync_open bad flags",
            ekt_sync_open(1 << 20, 0, 0xFFFF, &mut log),
        );
        assert_eq!(ekt_sync_open(1 << 20, 0, 0, &mut log), EktStatus::Ok);
        let v = [1u8; 4];
        check(
            "sync_record without a tick",
            ekt_sync_record(log, 1, 0, v.as_ptr().cast(), v.len()),
        );
        check(
            "sync_end_tick without a tick",
            ekt_sync_end_tick(log, ptr::null_mut()),
        );
        assert_eq!(ekt_sync_begin_tick(log, 5), EktStatus::Ok);
        check("sync_begin_tick twice", ekt_sync_begin_tick(log, 6));
        assert_eq!(ekt_sync_end_tick(log, ptr::null_mut()), EktStatus::Ok);
        check("sync_begin_tick back", ekt_sync_begin_tick(log, 4));
        let mut len = 0usize;
        let mut tiny = [0u8; 2];
        check(
            "sync_write small buffer",
            ekt_sync_write(log, tiny.as_mut_ptr(), tiny.len(), &mut len),
        );
        ekt_sync_close(log);

        let mut h = 0u64;
        check(
            "decisions_hash NULL",
            ekt_decisions_hash(ptr::null(), 3, 0, &mut h),
        );
    }
}
