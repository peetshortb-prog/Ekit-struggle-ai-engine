//! The library's allocator shim, read through `ekt_memory_stats`: the C ABI
//! decision calls allocate nothing once warmed up, and `ekt_set_allocator`
//! refuses to change allocators after the first allocation.
//!
//! Own test binary with no test harness (`harness = false`): the counters
//! are process-wide, and libtest's own threads would allocate at random
//! moments. (A Rust program's runtime allocates before `main`, so here the
//! game's allocator cannot be installed; the C example `console_smoke.c`
//! runs the library on a custom allocator.)

// The deprecated think calls are still part of the ABI and tested.
#![allow(deprecated)]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use ekt::*;

fn stats() -> EktMemoryStats {
    let mut s = EktMemoryStats::default();
    // SAFETY: `s` is a live local.
    assert_eq!(unsafe { ekt_memory_stats(&mut s) }, EktStatus::Ok);
    s
}

unsafe extern "C" fn never_malloc(_: usize, _: usize, _: *mut c_void) -> *mut c_void {
    unreachable!("a refused allocator is never called")
}

unsafe extern "C" fn never_free(_: *mut c_void, _: usize, _: usize, _: *mut c_void) {
    unreachable!("a refused allocator is never called")
}

static LOG_LINES: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" fn count_log(_level: u32, _msg: *const std::ffi::c_char, _user: *mut c_void) {
    LOG_LINES.fetch_add(1, Ordering::Relaxed);
}

fn view(v: &[f32]) -> EktTensorView {
    EktTensorView {
        data: v.as_ptr(),
        len: v.len(),
    }
}

const FIELDS: usize = 5;

fn rows(n: usize) -> (Vec<f32>, Vec<EktNpcCandidates>) {
    let raw = (0..n * FIELDS)
        .map(|i| {
            if i % 7 == 3 {
                f32::NAN
            } else {
                ((i * 7) % 50) as f32
            }
        })
        .collect();
    let cands = (0..n)
        .map(|i| {
            // SAFETY: plain `#[repr(C)]` integers and floats.
            let mut c: EktNpcCandidates = unsafe { std::mem::zeroed() };
            c.npc_id = i as u32;
            c.trace_sample = (i % 3 == 0) as u32;
            c.last_verb_id = EKT_NO_ID;
            c.prev_verb_id = EKT_NO_ID;
            c.target_mask = 0b11;
            c.target_scores[0] = 0.5;
            c.target_scores[1] = 0.25;
            c.waypoint_mask = 0b1;
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            c
        })
        .collect();
    (raw, cands)
}

fn main() {
    allocator_is_refused_after_the_first_allocation();
    decision_calls_allocate_nothing_after_warm_up();
    a_think_call_fits_a_small_stack();
    first_calls_on_a_fresh_thread_allocate_nothing();
    zero_threads_is_one_thread_and_one_workspace();
    println!(
        "alloc_hooks: ekt_set_allocator refused once allocated; think_cpu (1 and 4 threads), \
         think_budget and replay_record allocate nothing after warm-up; ekt_think and ekt_think_range allocate nothing from the first call on a fresh thread on (a failing call too); think_cpu runs on a small stack; threads = 0 allocates what threads = 1 does"
    );
}

fn allocator_is_refused_after_the_first_allocation() {
    // Unused otherwise: an optimized build would drop the allocation.
    let b = std::hint::black_box(Box::new(7u64));
    let s = stats();
    assert!(s.allocations >= 1, "{s:?}");
    assert!(s.bytes_live >= 8 && s.bytes_peak >= s.bytes_live, "{s:?}");
    assert_eq!(s.custom_allocator, 0);
    drop(b);
    assert!(stats().frees >= 1);

    let mut a = EktAllocator {
        malloc_fn: Some(never_malloc),
        realloc_fn: None,
        free_fn: Some(never_free),
        user: ptr::null_mut(),
        reserved_tail: [0; 4],
    };
    // SAFETY: valid struct or NULL, as the call allows.
    unsafe {
        // A refused call allocates nothing (in a C game it would otherwise
        // lock the system allocator in before the right call), and its
        // message is still readable.
        let before = stats().allocations;
        assert_eq!(ekt_set_allocator(ptr::null()), EktStatus::NullPointer);
        a.reserved_tail[1] = 1;
        assert_eq!(ekt_set_allocator(&a), EktStatus::InvalidArgument);
        a.reserved_tail[1] = 0;
        a.free_fn = None;
        assert_eq!(ekt_set_allocator(&a), EktStatus::NullPointer);
        assert_eq!(ekt_memory_stats(ptr::null_mut()), EktStatus::NullPointer);
        assert_eq!(stats().allocations, before, "a refused call allocated");
        let mut buf = [0 as std::ffi::c_char; 128];
        let n = ekt_last_error_message(buf.as_mut_ptr(), buf.len());
        let msg = std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
        assert_eq!((n, msg), (msg.len(), "out is NULL"));
        a.free_fn = Some(never_free);
        assert_eq!(ekt_set_allocator(&a), EktStatus::AllocatorLocked);
        assert_eq!(ekt_set_allocator(&a), EktStatus::AllocatorLocked);
    }
    assert_eq!(stats().custom_allocator, 0, "the system allocator stays");
}

fn decision_calls_allocate_nothing_after_warm_up() {
    let brain_text = include_str!("../../../examples/sample_role.brain");
    let adapter_text = include_str!("../../../examples/sample_role.adapter");
    const N: usize = 1024;
    let (raw, cands) = rows(N);
    // SAFETY: every pointer below references a live local of the right size.
    unsafe {
        // A sink at the most verbose level: the success path sends nothing.
        ekt_set_log_callback(Some(count_log), ptr::null_mut());
        ekt_set_log_level(EKT_LOG_TRACE);

        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(brain_text.as_ptr(), brain_text.len(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_text(
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                br,
                &mut ad
            ),
            EktStatus::Ok
        );
        let mut th1: *mut EktThinker = ptr::null_mut();
        assert_eq!(
            ekt_thinker_create(br, N as u32, 64, 1, &mut th1),
            EktStatus::Ok
        );
        let mut th4: *mut EktThinker = ptr::null_mut();
        assert_eq!(
            ekt_thinker_create(br, N as u32, 64, 4, &mut th4),
            EktStatus::Ok
        );
        let mut crowd: *mut EktCrowd = ptr::null_mut();
        assert_eq!(ekt_crowd_create(N as u32, &mut crowd), EktStatus::Ok);
        assert_eq!(ekt_crowd_set_fixed_rows(crowd, 256), EktStatus::Ok);
        let mut log: *mut EktReplay = ptr::null_mut();
        assert_eq!(
            ekt_replay_create(br, ad, 1 << 22, 64, &mut log),
            EktStatus::Ok
        );

        let mut live = vec![EktDecision::default(); N];
        let mut fresh = vec![EktDecision::default(); N];
        let mut traces = vec![EktTraceEntry::default(); 64];
        let mut frame = |th: *mut EktThinker, v: u64, rows: usize| {
            let mut rep = EktThinkReport::default();
            let s = ekt_thinker_think_cpu(
                th,
                br,
                v,
                ad,
                view(&raw[..rows * FIELDS]),
                FIELDS,
                cands.as_ptr(),
                rows as u32,
                fresh.as_mut_ptr(),
                traces.as_mut_ptr(),
                traces.len(),
                &mut rep,
            );
            assert_eq!(s, EktStatus::Ok);
            assert_eq!(rep.rows_processed, rows as u32);
            if rows <= 64 {
                assert_eq!(
                    ekt_replay_record(
                        log,
                        v,
                        view(&raw[..rows * FIELDS]),
                        FIELDS,
                        cands.as_ptr(),
                        rows as u32,
                        live.as_ptr(),
                        fresh.as_ptr(),
                        &rep
                    ),
                    EktStatus::Ok
                );
            }
            live.copy_from_slice(&fresh);
            let mut brep = EktBudgetReport::default();
            assert_eq!(
                ekt_thinker_think_budget(
                    th,
                    br,
                    crowd,
                    0,
                    v,
                    ad,
                    view(&raw),
                    FIELDS,
                    cands.as_ptr(),
                    live.as_mut_ptr(),
                    traces.as_mut_ptr(),
                    traces.len(),
                    &mut brep
                ),
                EktStatus::Ok
            );
            assert_eq!(brep.rows_decided, 256);
        };
        // Warm up: the first calls may settle lazily created state.
        for v in 0..3 {
            frame(th1, v, 64);
            frame(th4, v, N);
        }
        let before = stats();
        let lines = LOG_LINES.load(Ordering::Relaxed);
        for v in 3..103 {
            frame(th1, v, 64);
            frame(th4, v, N);
        }
        let after = stats();
        assert_eq!(
            after.allocations - before.allocations,
            0,
            "100 frames of think_cpu (1 and 4 threads), think_budget and replay_record allocated: {before:?} -> {after:?}"
        );
        assert_eq!(after.bytes_live, before.bytes_live);
        assert_eq!(
            LOG_LINES.load(Ordering::Relaxed),
            lines,
            "the success path logs nothing"
        );

        // A failing call sends its message at EKT_LOG_DEBUG.
        let mut id = 0u32;
        assert_eq!(
            ekt_brain_verb_id(br, c"no_such_verb".as_ptr(), &mut id),
            EktStatus::InvalidArgument
        );
        assert!(LOG_LINES.load(Ordering::Relaxed) > lines);
        ekt_set_log_callback(None, ptr::null_mut());
        ekt_set_log_level(EKT_LOG_WARN);

        ekt_replay_destroy(log);
        ekt_crowd_destroy(crowd);
        ekt_thinker_destroy(th4);
        ekt_thinker_destroy(th1);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
        assert!(stats().bytes_live < after.bytes_live, "destroy frees");
    }
}

/// Console job threads and fibers often have small stacks: a CPU think call
/// (the whole C ABI path) runs on `EKT_TEST_STACK_KIB` (default 64) KiB.
/// Loading stays on the main thread: it happens once, off the pulse.
/// The guarantee is for the profile this test is built with. `cargo test`
/// is the unoptimized build, the deepest one: the call used about 24 KiB
/// of stack there and about 3.5 KiB in a release build (x86_64 Windows).
/// There a 64 KiB thread has only about 32 KiB free for the call (std
/// keeps 20 KiB for its overflow handler, plus the guard page and a
/// random start offset), so the unoptimized path keeps its big
/// functions' rarely used steps in functions of their own.
fn a_think_call_fits_a_small_stack() {
    let kib: usize = std::env::var("EKT_TEST_STACK_KIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let brain_text = include_str!("../../../examples/sample_role.brain");
    let adapter_text = include_str!("../../../examples/sample_role.adapter");
    let (raw, cands) = rows(64);
    struct Handles(*mut EktBrain, *mut EktAdapter, *mut EktThinker);
    // SAFETY: the handles move to one thread and are used there only.
    unsafe impl Send for Handles {}
    // SAFETY: every pointer below references a live local of the right size.
    let h = unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(brain_text.as_ptr(), brain_text.len(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_text(
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                br,
                &mut ad
            ),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 64, 64, 1, &mut th), EktStatus::Ok);
        Handles(br, ad, th)
    };
    let mut out = vec![EktDecision::default(); 64];
    let mut traces = vec![EktTraceEntry::default(); 64];
    let (out_p, traces_p) = (out.as_mut_ptr() as usize, traces.as_mut_ptr() as usize);
    let (raw_p, cands_p) = (raw.as_ptr() as usize, cands.as_ptr() as usize);
    let h = std::thread::Builder::new()
        .stack_size(kib * 1024)
        .spawn(move || {
            let h = h;
            let mut rep = EktThinkReport::default();
            // SAFETY: the buffers outlive the thread (joined below) and are
            // used by it alone meanwhile.
            let s = unsafe {
                ekt_thinker_think_cpu(
                    h.2,
                    h.0,
                    1,
                    h.1,
                    EktTensorView {
                        data: raw_p as *const f32,
                        len: 64 * FIELDS,
                    },
                    FIELDS,
                    cands_p as *const EktNpcCandidates,
                    64,
                    out_p as *mut EktDecision,
                    traces_p as *mut EktTraceEntry,
                    64,
                    &mut rep,
                )
            };
            assert_eq!((s, rep.rows_processed), (EktStatus::Ok, 64));
            h
        })
        .unwrap();
    let h = h.join().unwrap();
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_thinker_destroy(h.2);
        ekt_adapter_destroy(h.1);
        ekt_brain_destroy(h.0);
    }
    drop((out, traces, raw, cands));
}

/// `threads = 0` is `threads = 1`: one thread, and exactly the heap one
/// thread's workspace takes. A second thread adds a workspace.
fn zero_threads_is_one_thread_and_one_workspace() {
    const ROWS: u32 = 4096;
    let brain_text = include_str!("../../../examples/sample_role.brain");
    // SAFETY: every pointer below references a live local of the right size.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(brain_text.as_ptr(), brain_text.len(), &mut br),
            EktStatus::Ok
        );
        let workspace = |threads: u32| {
            let before = stats().bytes_live;
            let mut th: *mut EktThinker = ptr::null_mut();
            assert_eq!(
                ekt_thinker_create(br, ROWS, 0, threads, &mut th),
                EktStatus::Ok
            );
            let bytes = stats().bytes_live - before;
            let mut n = 0u32;
            assert_eq!(ekt_thinker_threads(th, &mut n), EktStatus::Ok);
            ekt_thinker_destroy(th);
            (n, bytes)
        };
        let (zero, one, two) = (workspace(0), workspace(1), workspace(2));
        assert_eq!(zero, one, "(threads, heap bytes) of threads = 0 and 1");
        assert_eq!(one.0, 1);
        assert_eq!(two.0, 2);
        assert!(two.1 > one.1, "{two:?} against {one:?}");
        ekt_brain_destroy(br);
    }
}

/// A game's job thread that never called the library before: its first
/// `ekt_think` and `ekt_think_range` (and its first failing call) allocate
/// nothing, so "ticks never allocate" holds from the first tick of every
/// thread. Counted inside the thread, after std's own thread start-up; the
/// spawning thread waits in `join` meanwhile.
fn first_calls_on_a_fresh_thread_allocate_nothing() {
    let brain_text = include_str!("../../../examples/sample_role.brain");
    let adapter_text = include_str!("../../../examples/sample_role.adapter");
    const N: usize = 64;
    let (raw, cands) = rows(N);
    let mut out = vec![EktDecision::default(); N];
    struct Call(*mut EktThinker, EktThinkArgs);
    // SAFETY: the thread uses the thinker and the buffers alone, and is
    // joined before they are freed.
    unsafe impl Send for Call {}
    // SAFETY: every pointer below references a live local of the right size.
    let (br, ad, call) = unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(brain_text.as_ptr(), brain_text.len(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_text(
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                br,
                &mut ad
            ),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(
            ekt_thinker_create(br, N as u32, 0, 1, &mut th),
            EktStatus::Ok
        );
        let mut a: EktThinkArgs = std::mem::zeroed();
        a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
        a.batch_rows = N as u32;
        a.brain = br;
        a.adapter = ad;
        a.inputs = view(&raw);
        a.row_stride = FIELDS;
        a.npcs = cands.as_ptr();
        a.out_decisions = out.as_mut_ptr();
        (br, ad, Call(th, a))
    };
    {
        let thread_calls = |name: &str, body: fn(&mut Call)| {
            let mut c = Call(call.0, call.1);
            let n = std::thread::scope(|s| {
                s.spawn(move || {
                    let before = stats().allocations;
                    body(&mut c);
                    stats().allocations - before
                })
                .join()
                .unwrap()
            });
            assert_eq!(n, 0, "{name} on a fresh thread allocated {n} times");
        };
        thread_calls("the first ekt_think", |c| {
            c.1.state_version = 1;
            // SAFETY: as above.
            assert_eq!(unsafe { ekt_think(c.0, &c.1) }, EktStatus::Ok);
        });
        thread_calls("the first ekt_think_range", |c| {
            c.1.state_version = 2;
            // SAFETY: as above.
            assert_eq!(unsafe { ekt_think_range(c.0, &c.1, 0, 20) }, EktStatus::Ok);
        });
        thread_calls("the first, failing, ekt_think", |c| {
            // The tick goes back: a formatted message.
            c.1.state_version = 0;
            // SAFETY: as above.
            assert_eq!(unsafe { ekt_think(c.0, &c.1) }, EktStatus::TickNotAdvancing);
            let mut buf = [0 as std::ffi::c_char; 64];
            // SAFETY: `buf` is valid for its length.
            assert!(unsafe { ekt_last_error_message(buf.as_mut_ptr(), buf.len()) } > 0);
        });
    }
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_thinker_destroy(call.0);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
    drop((out, raw, cands));
}
