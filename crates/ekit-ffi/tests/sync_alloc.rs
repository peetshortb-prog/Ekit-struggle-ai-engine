//! The sync tracer's C ABI allocates nothing per tick: after
//! `ekt_sync_open`, every begin, record (typed, raw, decisions), end, channel
//! hash, stats call and `ekt_sync_write` into the caller's buffer runs in the
//! memory allocated at open.
//!
//! Own test binary with no test harness (`harness = false`): the counter is
//! process-wide, and libtest's own threads would allocate at random moments.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use ekt::*;

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards to the system allocator; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn ok(s: EktStatus) {
    assert_eq!(s, EktStatus::Ok);
}

fn main() {
    let rows: Vec<EktDecision> = (0..32)
        .map(|i| EktDecision {
            verb_id: i % 3,
            action_id: i % 5,
            target_id: i,
            waypoint_id: EKT_NO_ID,
            score: 0.5,
        })
        .collect();
    let ids: Vec<u64> = (0..32).map(|i| 1000 + i).collect();
    let mut out = vec![0u8; 1 << 21];
    for (name, ring, flags) in [
        ("full bytes, kept from the start", 0u32, 0u32),
        ("full bytes, ring of 32 ticks", 32, EKT_SYNC_CANONICAL_NAN),
        ("hash only, ring of 600 ticks", 600, EKT_SYNC_HASH_ONLY),
    ] {
        let mut log = ptr::null_mut();
        // SAFETY: live local.
        ok(unsafe { ekt_sync_open(1 << 20, ring, flags, &mut log) });
        // SAFETY: live handle.
        ok(unsafe { ekt_sync_name_channel(log, 1, c"positions".as_ptr()) });
        // One error first: the per-thread message buffer gets its capacity.
        // SAFETY: live handle.
        assert_ne!(
            unsafe { ekt_sync_end_tick(log, ptr::null_mut()) },
            EktStatus::Ok
        );
        let before = ALLOCS.load(Ordering::Relaxed);
        let mut acc = 0u64;
        for t in 0..1_000u64 {
            let pos = [t as f32, 1.0, 2.0];
            // SAFETY: live handle; locals of the lengths passed.
            unsafe {
                ok(ekt_sync_begin_tick(log, t));
                for e in 0..64u64 {
                    ok(ekt_sync_record_f32s(log, 1, e, pos.as_ptr(), 3));
                    ok(ekt_sync_record_u32(log, 2, e, (t + e) as u32));
                }
                ok(ekt_sync_record_u64(log, 3, EKT_SYNC_NO_ENTITY, t * 31));
                ok(ekt_sync_record_f64(log, 3, EKT_SYNC_NO_ENTITY, 0.5));
                ok(ekt_sync_record(
                    log,
                    4,
                    9,
                    b"abcd".as_ptr().cast::<c_void>(),
                    4,
                ));
                ok(ekt_sync_record_decisions(
                    log,
                    5,
                    rows.as_ptr(),
                    32,
                    ids.as_ptr(),
                    0,
                ));
                ok(ekt_sync_record_decisions(
                    log,
                    6,
                    rows.as_ptr(),
                    32,
                    ptr::null(),
                    EKT_SYNC_DECISIONS_AIHASH,
                ));
                let mut h = 0u64;
                ok(ekt_sync_end_tick(log, &mut h));
                acc ^= h;
                let (mut ch, mut n) = (0u64, 0u32);
                ok(ekt_sync_channel_hash(log, 1, &mut ch, &mut n));
                let mut st = EktSyncStats::default();
                ok(ekt_sync_stats(log, &mut st));
                if t.is_multiple_of(250) {
                    let mut len = 0usize;
                    ok(ekt_sync_write(log, out.as_mut_ptr(), out.len(), &mut len));
                }
            }
        }
        let after = ALLOCS.load(Ordering::Relaxed);
        assert_eq!(
            after - before,
            0,
            "{name}: allocated {} times",
            after - before
        );
        println!("{name}: 1000 ticks, 0 allocations (xor of tick hashes {acc:#x})");
        // SAFETY: opened above, closed once.
        unsafe { ekt_sync_close(log) };
    }
    println!("sync_alloc (C ABI): ok");
}
