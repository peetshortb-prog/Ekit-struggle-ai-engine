//! Heap allocations of `ekt_thinker_think_compact`, counted with a global
//! allocator. Own binary without the test harness (its threads allocate).
//! The expansion buffer is sized at create, so the first compact call
//! allocates nothing; `ekt_thinker_reserve_compact` covers bigger batches.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use ekt::*;

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn main() {
    let text = include_str!("../../../examples/sample_role.brain");
    let legal = [0u32, 1, 2, 3];
    let row = EktCompactRow {
        last_verb_id: EKT_NO_ID,
        prev_verb_id: EKT_NO_ID,
        legal_count: 4,
        ..Default::default()
    };
    let n = 2000usize;
    let rows = vec![row; n];
    let feats = [1.0f32, 0.5, 0.2, 0.0, 0.0].repeat(n);
    let mut d = vec![EktDecision::default(); n];
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut br),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 4096, 0, 1, &mut th), EktStatus::Ok);
        let think = |b: usize, d: &mut [EktDecision]| {
            let before = ALLOCS.load(Ordering::Relaxed);
            let s = ekt_thinker_think_compact(
                th,
                br,
                ptr::null_mut(),
                ptr::null(),
                0,
                1,
                ptr::null(),
                EktTensorView {
                    data: feats.as_ptr(),
                    len: b * 5,
                },
                5,
                rows.as_ptr(),
                b as u32,
                ptr::null(),
                0,
                ptr::null(),
                0,
                legal.as_ptr(),
                legal.len(),
                d.as_mut_ptr(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            );
            assert_eq!(s, EktStatus::Ok);
            ALLOCS.load(Ordering::Relaxed) - before
        };
        assert_eq!(think(1000, &mut d), 0, "first compact call allocated");
        assert_eq!(ekt_thinker_reserve_compact(th, n as u32), EktStatus::Ok);
        assert_eq!(think(n, &mut d), 0, "reserved compact call allocated");
        assert_eq!(
            ekt_thinker_reserve_compact(th, 4097),
            EktStatus::CapacityExceeded
        );
        ekt_thinker_destroy(th);
        ekt_brain_destroy(br);
    }
    println!("compact_alloc: the first compact call and a reserved one allocate nothing");
}
