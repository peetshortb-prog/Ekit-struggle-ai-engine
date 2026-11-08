//! After `SyncLog::new`, recording allocates nothing: every tick, record,
//! hash, ring eviction and `write` into the caller's buffer works in the
//! memory allocated at open.
//!
//! Own test binary with no test harness (`harness = false`): the counter is
//! process-wide, and libtest's own threads would allocate at random moments.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use ekit_sync::{
    SyncLog, SyncOptions, FLAG_CANONICAL_NAN, FLAG_HASH_ONLY, KIND_DECISION, NO_ENTITY, ROLE_AI,
    ROLE_HOST,
};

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

fn session(log: &mut SyncLog, out: &mut [u8]) -> u64 {
    let mut h = 0;
    for t in 0..2_000u64 {
        log.begin_tick(t).unwrap();
        for e in 0..64u64 {
            log.record_f32s(1, e, &[e as f32, t as f32, f32::NAN])
                .unwrap();
            log.record_u32(2, e, (t ^ e) as u32).unwrap();
        }
        log.record_u64(3, NO_ENTITY, t.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .unwrap();
        log.record(4, 0, &[1, 2, 3]).unwrap();
        log.record_kind(5, 7, KIND_DECISION, &[0u8; 20]).unwrap();
        // A new channel now and then, up to the table's size.
        log.record_f64(100 + (t % 50) as u32, 1, 0.5).unwrap();
        log.name_channel(1, "positions").unwrap();
        log.describe_channel(1, ROLE_HOST, "x,y,z").unwrap();
        log.describe_channel(5, ROLE_AI, "").unwrap();
        h ^= log.end_tick().unwrap();
        if t.is_multiple_of(500) {
            let n = log.write(out).unwrap();
            assert!(n > 0);
        }
    }
    h
}

fn main() {
    for (name, opt) in [
        (
            "full bytes, kept from the start until full",
            SyncOptions {
                capacity_bytes: 1 << 20,
                ring_ticks: 0,
                flags: 0,
            },
        ),
        (
            "full bytes, ring of 64 ticks (evicting)",
            SyncOptions {
                capacity_bytes: 1 << 20,
                ring_ticks: 64,
                flags: FLAG_CANONICAL_NAN,
            },
        ),
        (
            "full bytes, ring smaller than one tick (records dropped)",
            SyncOptions {
                capacity_bytes: 2048,
                ring_ticks: 4,
                flags: 0,
            },
        ),
        (
            "hash only, ring of 600 ticks",
            SyncOptions {
                capacity_bytes: 1 << 20,
                ring_ticks: 600,
                flags: FLAG_HASH_ONLY,
            },
        ),
    ] {
        let mut log = SyncLog::new(opt).unwrap();
        let mut out = vec![0u8; (1 << 20) + 64 * 1024];
        let before = ALLOCS.load(Ordering::Relaxed);
        let h = session(&mut log, &mut out);
        let after = ALLOCS.load(Ordering::Relaxed);
        assert_eq!(
            after - before,
            0,
            "{name}: allocated {} times",
            after - before
        );
        println!("{name}: 2000 ticks, 0 allocations (hash {h:#x})");
    }
    println!("sync_alloc: ok");
}
