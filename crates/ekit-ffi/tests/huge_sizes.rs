//! Every create call that sizes storage from a caller's number answers an
//! absurd size with a status (`CAPACITY_EXCEEDED`, or `SHAPE_MISMATCH` /
//! `INVALID_ARGUMENT` where a documented bound is broken), never an
//! allocation-failure abort or a panic, and leaves `*out` NULL (round-3
//! tester: `ekt_sync_open` aborted for 64 GiB).
//!
//! The refusal must come before the allocator is asked: a "fallible" 16 GiB
//! reservation can be granted by an overcommitting OS and then paged in, and
//! the sanitizer job's allocator aborts on it (`ekt_life_create(UINT32_MAX)`
//! asked for `0x3fffffffc` bytes). Built without `alloc-hooks` (what the C ABI
//! and sanitizer jobs run), this binary has its own allocator that records
//! the largest single request of each thread and refuses anything above
//! 2 GiB, so a missing bound fails the size check instead of exhausting the
//! machine. With `alloc-hooks` the library's allocator is the global one and
//! only the statuses are checked.

use std::ffi::CStr;
use std::ptr;

use ekt::*;

/// The most a refused call may allocate (its error message, a brain lookup).
const REFUSED_MAX_BYTES: usize = 1 << 20;

#[cfg(not(feature = "alloc-hooks"))]
mod largest {
    /// Requests above this get NULL (and are still recorded).
    const REFUSE_ABOVE: usize = 2 << 30;

    thread_local! {
        static LARGEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn note(size: usize) -> bool {
        let _ = LARGEST.try_with(|c| c.set(c.get().max(size)));
        size <= REFUSE_ABOVE
    }

    struct Largest;

    unsafe impl std::alloc::GlobalAlloc for Largest {
        unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
            if !note(l.size()) {
                return std::ptr::null_mut();
            }
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { std::alloc::System.alloc(l) }
        }
        unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
            if !note(l.size()) {
                return std::ptr::null_mut();
            }
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { std::alloc::System.alloc_zeroed(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { std::alloc::System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
            if !note(n) {
                return std::ptr::null_mut();
            }
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { std::alloc::System.realloc(p, l, n) }
        }
    }

    #[global_allocator]
    static GLOBAL: Largest = Largest;

    /// The largest request on this thread since the last call.
    pub fn take() -> Option<usize> {
        Some(LARGEST.with(|c| c.replace(0)))
    }
}

#[cfg(feature = "alloc-hooks")]
mod largest {
    /// Not measured: the library's allocator is the global one.
    pub fn take() -> Option<usize> {
        None
    }
}

fn last_error() -> String {
    let mut buf = [0 as std::ffi::c_char; 256];
    // SAFETY: buf is valid for 256 bytes.
    unsafe { ekt_last_error_message(buf.as_mut_ptr(), buf.len()) };
    // SAFETY: the function always NUL-terminates when buf_len > 0.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// `s` is a refusal, `*out` stayed NULL, and nothing big was asked for since
/// the last check.
fn refused(what: &str, s: EktStatus, out_null: bool) {
    assert!(
        matches!(
            s,
            EktStatus::CapacityExceeded | EktStatus::ShapeMismatch | EktStatus::InvalidArgument
        ),
        "{what}: {s:?} ({})",
        last_error()
    );
    assert!(out_null, "{what}: *out not NULL");
    small(what);
}

/// Nothing above `REFUSED_MAX_BYTES` was asked for since the last check.
fn small(what: &str) {
    if let Some(big) = largest::take() {
        assert!(
            big <= REFUSED_MAX_BYTES,
            "{what}: asked the allocator for {big:#x} bytes"
        );
    }
}

#[test]
fn every_caller_sized_allocation_fails_with_a_status() {
    let text = include_str!("../../../examples/sample_role.brain");
    let mut br = ptr::null_mut();
    let mut ad = ptr::null_mut();
    let at = include_str!("../../../examples/sample_role.adapter");
    // SAFETY: valid buffers and out-pointers.
    unsafe {
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut br),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_adapter_load_text(at.as_ptr().cast(), at.len(), br, &mut ad),
            EktStatus::Ok
        );
    }
    let over = ekit_core::MAX_POPULATION + 1;
    // SAFETY: live handles; every out-pointer a live local.
    unsafe {
        for (b, t, n) in [(u32::MAX, 0, 1), (64, u32::MAX, 1), (64, 0, u32::MAX)] {
            let _ = largest::take();
            let mut th = ptr::null_mut();
            let s = ekt_thinker_create(br, b, t, n, &mut th);
            if s == EktStatus::Ok {
                // A thread count is clamped, not allocated per value.
                assert_eq!((b, t), (64, 0), "thinker {b} {t} {n}");
                ekt_thinker_destroy(th);
            } else {
                refused(&format!("thinker {b} {t} {n}"), s, th.is_null());
            }
        }
        for n in [u32::MAX, over] {
            let _ = largest::take();
            let mut l = ptr::null_mut();
            refused(
                &format!("life {n}"),
                ekt_life_create(n, &mut l),
                l.is_null(),
            );
            let mut c = ptr::null_mut();
            refused(
                &format!("prioritized crowd population {n}"),
                ekt_crowd_create_prioritized(n, 8, 5, &mut c),
                c.is_null(),
            );
            let mut sq = ptr::null_mut();
            refused(
                &format!("squads {n}"),
                ekt_squads_create(n, &mut sq),
                sq.is_null(),
            );
            let mut cfg = std::mem::zeroed();
            assert_eq!(ekt_memory_config_default(&mut cfg), EktStatus::Ok);
            let _ = largest::take();
            let mut m = ptr::null_mut();
            refused(
                &format!("memory {n}"),
                ekt_memory_create(&cfg, n, &mut m),
                m.is_null(),
            );
            let mut ob = ptr::null_mut();
            refused(
                &format!("order board {n}"),
                ekt_order_board_create(n, &mut ob),
                ob.is_null(),
            );
        }
        // A round-robin crowd stores no per-NPC state: any population opens.
        let _ = largest::take();
        let mut c = ptr::null_mut();
        assert_eq!(ekt_crowd_create(u32::MAX, &mut c), EktStatus::Ok);
        ekt_crowd_destroy(c);
        small("round-robin crowd");
        // `max_rows` is clamped to the population.
        let mut c = ptr::null_mut();
        assert_eq!(
            ekt_crowd_create_prioritized(8, u32::MAX, 5, &mut c),
            EktStatus::Ok
        );
        ekt_crowd_destroy(c);
        small("prioritized crowd max_rows");
        for stride in [usize::MAX, 1 << 28] {
            let mut c = ptr::null_mut();
            refused(
                &format!("prioritized crowd stride {stride}"),
                ekt_crowd_create_prioritized(8, 8, stride, &mut c),
                c.is_null(),
            );
        }
        for (cap, rows) in [(usize::MAX, 64), (1 << 20, u32::MAX)] {
            let mut r = ptr::null_mut();
            refused(
                &format!("replay {cap} {rows}"),
                ekt_replay_create(br, ad, cap, rows, &mut r),
                r.is_null(),
            );
        }
        let mut tr = ptr::null_mut();
        refused(
            "train",
            ekt_train_create(br, usize::MAX, &mut tr),
            tr.is_null(),
        );
        for cap in [1u64 << 40, u64::MAX] {
            let mut sl = ptr::null_mut();
            refused(
                &format!("sync {cap}"),
                ekt_sync_open(cap, 0, 0, &mut sl),
                sl.is_null(),
            );
        }
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
}

/// The bound itself is accepted (a squad table at `MAX_POPULATION` is 4 MiB).
#[test]
fn a_table_at_the_population_bound_opens() {
    let n = ekit_core::MAX_POPULATION;
    let mut sq = ptr::null_mut();
    // SAFETY: live local out-pointer; the handle is destroyed once.
    unsafe {
        assert_eq!(ekt_squads_create(n, &mut sq), EktStatus::Ok);
        let mut ob = ptr::null_mut();
        assert_eq!(ekt_order_board_create(n, &mut ob), EktStatus::Ok);
        ekt_order_board_destroy(ob);
        ekt_squads_destroy(sq);
    }
}
