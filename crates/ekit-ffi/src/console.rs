//! Console hooks: the game's allocator, log sink and clock.
//!
//! Console certification asks a middleware library to allocate only through
//! the title's allocator, to print nothing, and to take time from the title's
//! own clock. This module gives the C ABI those three hooks:
//!
//! * `ekt_set_allocator`: every heap allocation of the library (this crate's
//!   `#[global_allocator]`, so ekit-core and `std` too) goes through the
//!   game's callbacks. Set once, before anything else; `ekt_memory_stats`
//!   reports bytes live, peak and allocation counts either way.
//! * `ekt_set_log_callback` / `ekt_set_log_level`: the library's messages
//!   (error details, caught panics, wgpu's warnings in a GPU build) go to the
//!   game's sink. Nothing is ever written to stdout or stderr: with no sink,
//!   nothing is printed, panics included.
//! * `ekt_set_clock`: the monotonic nanosecond clock behind
//!   `measured_cpu_ns` and time budgets. Decisions never read it.
//!
//! The `#[global_allocator]` is behind the `alloc-hooks` cargo feature, on
//! for the C libraries (`libekt.a`, `libekt.so`, `ekt.dll`: the default
//! features and `console`). A Rust program depending on the `ekt` crate
//! turns it off, or its own global allocator would collide with it; without
//! it `ekt_set_allocator` refuses and `ekt_memory_stats` reads 0. Until
//! `ekt_set_allocator` it forwards to the system allocator (it only
//! counts), so a test that never sets an allocator sees the system's.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::{c_char, c_void};
use std::panic::UnwindSafe;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Once;

use crate::EktStatus;

// ---------------------------------------------------------------- allocator

/// `EktAllocator::malloc_fn`: return `size` bytes (never 0) aligned to
/// `align` (a power of two, possibly above 16), or NULL when out of memory
/// (the library then aborts the process: Rust's allocation-failure path).
pub type EktMallocFn =
    Option<unsafe extern "C" fn(size: usize, align: usize, user: *mut c_void) -> *mut c_void>;

/// `EktAllocator::realloc_fn`: grow or shrink the block at `ptr` (from this
/// allocator, `old_size` bytes, `align`) to `size` bytes with the same
/// alignment, keeping the first `min(old_size, size)` bytes; NULL when out
/// of memory (the old block is then untouched).
pub type EktReallocFn = Option<
    unsafe extern "C" fn(
        ptr: *mut c_void,
        old_size: usize,
        size: usize,
        align: usize,
        user: *mut c_void,
    ) -> *mut c_void,
>;

/// `EktAllocator::free_fn`: release the block at `ptr` (never NULL), which
/// this allocator returned with this `size` and `align`.
pub type EktFreeFn =
    Option<unsafe extern "C" fn(ptr: *mut c_void, size: usize, align: usize, user: *mut c_void)>;

/// The game's allocator (`ekt_set_allocator`). Every heap allocation of the
/// library goes through it, from any thread the library runs on (the
/// caller's, and the thinker's own workers when `threads > 1`), so the
/// callbacks must be thread-safe. Sizes and alignments are passed back on
/// `realloc_fn` and `free_fn`, so a sized allocator needs no header.
///
/// Stability: declared in `ekt_experimental.h`, but this struct's layout
/// will not change in any 1.x release (a change would be a 2.0), like the
/// core.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktAllocator {
    /// Required. (The fields are `*_fn`: a game's `#define malloc ...` cannot
    /// reach them.)
    pub malloc_fn: EktMallocFn,
    /// Optional: NULL means `malloc_fn` a new block, copy, `free_fn` the old
    /// one.
    pub realloc_fn: EktReallocFn,
    /// Required.
    pub free_fn: EktFreeFn,
    /// Passed to every callback as `user`.
    pub user: *mut c_void,
    /// Reserved for fields added after the ABI freeze. Must be 0.
    pub reserved_tail: [u64; 4],
}

/// The library's heap use (`ekt_memory_stats`), counted at the allocator
/// whether or not the game's allocator is installed. Covers every Rust
/// allocation of the library; not the game's own memory, and not GPU memory
/// a driver allocates.
///
/// Stability: declared in `ekt_experimental.h`, but this struct's layout
/// will not change in any 1.x release (a change would be a 2.0), like the
/// core.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktMemoryStats {
    /// Bytes currently allocated.
    pub bytes_live: u64,
    /// Most bytes allocated at once since the process started.
    pub bytes_peak: u64,
    /// Allocations so far (every new block, plus every resize).
    pub allocations: u64,
    /// Frees so far.
    pub frees: u64,
    /// 1 when the game's allocator (`ekt_set_allocator`) is in use, else 0.
    pub custom_allocator: u32,
    /// Written as 0.
    pub reserved: u32,
    /// Reserved for fields added after the ABI freeze; written as 0.
    pub reserved_tail: [u64; 4],
}

/// Nothing allocated yet, no allocator chosen.
const MODE_UNSET: u8 = 0;
/// `ekt_set_allocator` is storing the callbacks.
const MODE_SETTING: u8 = 1;
/// The game's callbacks.
const MODE_CUSTOM: u8 = 2;
/// The system allocator, for good: something was allocated before
/// `ekt_set_allocator`.
const MODE_SYSTEM: u8 = 3;

static MODE: AtomicU8 = AtomicU8::new(MODE_UNSET);
static HOOK_MALLOC: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static HOOK_REALLOC: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static HOOK_FREE: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static HOOK_USER: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static FREES: AtomicU64 = AtomicU64::new(0);

/// The allocator in use, fixing it to the system's on the first allocation
/// made before `ekt_set_allocator`.
#[inline]
fn mode() -> u8 {
    let m = MODE.load(Ordering::Acquire);
    if m == MODE_CUSTOM || m == MODE_SYSTEM {
        return m;
    }
    if m == MODE_UNSET {
        match MODE.compare_exchange(MODE_UNSET, MODE_SYSTEM, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return MODE_SYSTEM,
            Err(MODE_SETTING) => {}
            Err(other) => return other,
        }
    }
    // Another thread is inside `ekt_set_allocator`: it finishes in a few
    // stores, and every block from now on is the game's.
    loop {
        let m = MODE.load(Ordering::Acquire);
        if m != MODE_SETTING {
            return m;
        }
        std::hint::spin_loop();
    }
}

/// The callbacks, read once `mode()` said `MODE_CUSTOM`.
fn hooks() -> (
    unsafe extern "C" fn(usize, usize, *mut c_void) -> *mut c_void,
    EktReallocFn,
    unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void),
    *mut c_void,
) {
    let m = HOOK_MALLOC.load(Ordering::Relaxed);
    let r = HOOK_REALLOC.load(Ordering::Relaxed);
    let f = HOOK_FREE.load(Ordering::Relaxed);
    // SAFETY: `ekt_set_allocator` stored non-null `malloc` and `free` function
    // pointers of exactly these types (and a `realloc` or null) before
    // publishing MODE_CUSTOM with Release; `mode()` read it with Acquire.
    unsafe {
        (
            std::mem::transmute::<
                *mut (),
                unsafe extern "C" fn(usize, usize, *mut c_void) -> *mut c_void,
            >(m),
            (!r.is_null()).then(|| {
                std::mem::transmute::<
                    *mut (),
                    unsafe extern "C" fn(
                        *mut c_void,
                        usize,
                        usize,
                        usize,
                        *mut c_void,
                    ) -> *mut c_void,
                >(r)
            }),
            std::mem::transmute::<
                *mut (),
                unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void),
            >(f),
            HOOK_USER.load(Ordering::Relaxed),
        )
    }
}

#[inline]
fn count_alloc(size: usize) {
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    let live = LIVE.fetch_add(size, Ordering::Relaxed) + size;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

#[inline]
fn count_free(size: usize) {
    FREES.fetch_add(1, Ordering::Relaxed);
    LIVE.fetch_sub(size, Ordering::Relaxed);
}

/// The library's global allocator: the game's callbacks once
/// `ekt_set_allocator` installed them, the system allocator otherwise.
/// Counts both ways for `ekt_memory_stats`.
pub struct EktGlobalAlloc;

// SAFETY: every block is allocated and freed by the same allocator: the mode
// is fixed (custom or system) before the first block exists and never changes
// afterwards, so a block from one is never handed to the other.
unsafe impl GlobalAlloc for EktGlobalAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = if mode() == MODE_CUSTOM {
            let (malloc, _, _, user) = hooks();
            // SAFETY: the game's callback, called as documented.
            unsafe { malloc(l.size(), l.align(), user) }.cast::<u8>()
        } else {
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { System.alloc(l) }
        };
        if !p.is_null() {
            count_alloc(l.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if mode() == MODE_CUSTOM {
            // SAFETY: forwarded GlobalAlloc contract.
            let p = unsafe { self.alloc(l) };
            if !p.is_null() {
                // SAFETY: `p` holds `l.size()` writable bytes.
                unsafe { p.write_bytes(0, l.size()) };
            }
            return p;
        }
        // SAFETY: forwarded GlobalAlloc contract.
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            count_alloc(l.size());
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        count_free(l.size());
        if mode() == MODE_CUSTOM {
            let (_, _, free, user) = hooks();
            // SAFETY: `p` came from this allocator with layout `l`.
            unsafe { free(p.cast(), l.size(), l.align(), user) };
        } else {
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { System.dealloc(p, l) };
        }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        let q = if mode() == MODE_CUSTOM {
            let (malloc, realloc, free, user) = hooks();
            match realloc {
                // SAFETY: `p` came from this allocator with layout `l`.
                Some(re) => unsafe { re(p.cast(), l.size(), new_size, l.align(), user) }.cast(),
                None => {
                    // SAFETY: the game's callbacks, called as documented; the
                    // new block holds `new_size` bytes and the old `l.size()`.
                    unsafe {
                        let q = malloc(new_size, l.align(), user).cast::<u8>();
                        if !q.is_null() {
                            std::ptr::copy_nonoverlapping(p, q, l.size().min(new_size));
                            free(p.cast(), l.size(), l.align(), user);
                        }
                        q
                    }
                }
            }
        } else {
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { System.realloc(p, l, new_size) }
        };
        if !q.is_null() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            if new_size >= l.size() {
                let live =
                    LIVE.fetch_add(new_size - l.size(), Ordering::Relaxed) + new_size - l.size();
                PEAK.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(l.size() - new_size, Ordering::Relaxed);
            }
        }
        q
    }
}

/// Route every heap allocation of the library through the game's allocator.
///
/// Call it first: before any other ekt call, on one thread, while no other
/// ekt call runs. It works only while the library has allocated nothing; once
/// it has (any earlier ekt call may allocate), it returns
/// `EKT_STATUS_ALLOCATOR_LOCKED` and the system allocator stays, so no block
/// is ever freed by an allocator that did not make it. A second call returns
/// `EKT_STATUS_ALLOCATOR_LOCKED` too. `malloc_fn` and `free_fn` are required,
/// `realloc_fn` is optional, `reserved_tail` must be 0. The struct is copied;
/// the callbacks and `user` must stay valid for the life of the process.
///
/// A refused call (NULL, a missing callback, a reserved word set) allocates
/// nothing, so a correct call after it still succeeds.
///
/// A Rust program linking the `ekt` crate allocates in its runtime before
/// `main`, so there this always returns `EKT_STATUS_ALLOCATOR_LOCKED`; from a
/// C or C++ game that links the library, the first call succeeds. A library
/// built without the `alloc-hooks` feature always returns
/// `EKT_STATUS_ALLOCATOR_LOCKED`.
///
/// Stability: declared in `ekt_experimental.h`, but this function's
/// signature will not change in any 1.x release (a change would be a 2.0),
/// like the core.
///
/// # Safety
/// `allocator` must be NULL or valid for a read; its callbacks must behave
/// as `EktMallocFn`, `EktReallocFn` and `EktFreeFn` document.
#[no_mangle]
pub unsafe extern "C" fn ekt_set_allocator(allocator: *const EktAllocator) -> EktStatus {
    // No `guard`, and failures use the static error slot: this call must
    // allocate nothing (an allocation would lock the system allocator in, so
    // one bad call would refuse every later good one).
    if allocator.is_null() {
        return crate::fail_static(EktStatus::NullPointer, "allocator is NULL");
    }
    // SAFETY: non-null, valid for a read by contract.
    let a = unsafe { allocator.read_unaligned() };
    let (Some(malloc), Some(free)) = (a.malloc_fn, a.free_fn) else {
        return crate::fail_static(
            EktStatus::NullPointer,
            "EktAllocator.malloc_fn and EktAllocator.free_fn are required",
        );
    };
    if a.reserved_tail != [0; 4] {
        return crate::fail_static(
            EktStatus::InvalidArgument,
            "EktAllocator.reserved_tail must be 0",
        );
    }
    if cfg!(not(feature = "alloc-hooks")) {
        return crate::fail_static(
            EktStatus::AllocatorLocked,
            "this ekt was built without the `alloc-hooks` feature: it uses the program's allocator",
        );
    }
    if MODE
        .compare_exchange(
            MODE_UNSET,
            MODE_SETTING,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        let msg = if MODE.load(Ordering::Acquire) == MODE_CUSTOM {
            "ekt_set_allocator was already called; the allocator is set once"
        } else {
            "ekt_set_allocator came after the library's first allocation: call it before any other ekt function"
        };
        log_message(EKT_LOG_WARN, msg);
        return crate::fail_static(EktStatus::AllocatorLocked, msg);
    }
    HOOK_MALLOC.store(malloc as *mut (), Ordering::Relaxed);
    HOOK_REALLOC.store(
        a.realloc_fn.map_or(std::ptr::null_mut(), |r| r as *mut ()),
        Ordering::Relaxed,
    );
    HOOK_FREE.store(free as *mut (), Ordering::Relaxed);
    HOOK_USER.store(a.user, Ordering::Relaxed);
    MODE.store(MODE_CUSTOM, Ordering::Release);
    EktStatus::Ok
}

/// The library's heap use so far into `*out` (see `EktMemoryStats`). Reads
/// counters only: allocates nothing, and may be called at any time, from any
/// thread, before `ekt_set_allocator` too. All 0 in a library built without
/// the `alloc-hooks` feature.
///
/// Stability: declared in `ekt_experimental.h`, but this function's
/// signature will not change in any 1.x release (a change would be a 2.0),
/// like the core.
///
/// # Safety
/// `out` must be NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_stats(out: *mut EktMemoryStats) -> EktStatus {
    if out.is_null() {
        return crate::fail_static(EktStatus::NullPointer, "out is NULL");
    }
    let s = EktMemoryStats {
        bytes_live: LIVE.load(Ordering::Relaxed) as u64,
        bytes_peak: PEAK.load(Ordering::Relaxed) as u64,
        allocations: ALLOCS.load(Ordering::Relaxed),
        frees: FREES.load(Ordering::Relaxed),
        custom_allocator: (MODE.load(Ordering::Acquire) == MODE_CUSTOM) as u32,
        reserved: 0,
        reserved_tail: [0; 4],
    };
    // SAFETY: non-null and writable by contract.
    unsafe { out.write_unaligned(s) };
    EktStatus::Ok
}

// ------------------------------------------------------------------ logging

/// Log level: logging off (`ekt_set_log_level`).
pub const EKT_LOG_OFF: u32 = 0;
/// Log level: errors, and Rust panics caught at the boundary.
pub const EKT_LOG_ERROR: u32 = 1;
/// Log level: warnings (a refused `ekt_set_allocator`, wgpu warnings).
pub const EKT_LOG_WARN: u32 = 2;
/// Log level: information (wgpu adapter and device notes).
pub const EKT_LOG_INFO: u32 = 3;
/// Log level: the message of every failing call (what
/// `ekt_last_error_message` returns), as it happens.
pub const EKT_LOG_DEBUG: u32 = 4;
/// Log level: everything, wgpu's trace output included.
pub const EKT_LOG_TRACE: u32 = 5;

/// The game's log sink: `level` is one of `EKT_LOG_ERROR` ...
/// `EKT_LOG_TRACE`, `msg` a NUL-terminated UTF-8 line (no trailing newline)
/// valid only during the call, `user` the pointer given to
/// `ekt_set_log_callback`. Called on whatever thread logs, possibly several
/// at once. It must not call back into ekt.
pub type EktLogFn = Option<unsafe extern "C" fn(level: u32, msg: *const c_char, user: *mut c_void)>;

static LOG_FN: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static LOG_USER: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static LOG_LEVEL: AtomicU32 = AtomicU32::new(EKT_LOG_WARN);

/// Whether a message at `level` would reach a sink.
#[inline]
pub(crate) fn log_enabled(level: u32) -> bool {
    level <= LOG_LEVEL.load(Ordering::Relaxed) && !LOG_FN.load(Ordering::Acquire).is_null()
}

/// Send `msg` to the game's sink if one is set and `level` passes the
/// filter. Formats a NUL-terminated copy (an allocation) only then.
pub(crate) fn log_message(level: u32, msg: &str) {
    if !log_enabled(level) {
        return;
    }
    let f = LOG_FN.load(Ordering::Acquire);
    if f.is_null() {
        return;
    }
    // SAFETY: only `EktLogFn` function pointers are stored (see
    // `ekt_set_log_callback`).
    let f = unsafe {
        std::mem::transmute::<*mut (), unsafe extern "C" fn(u32, *const c_char, *mut c_void)>(f)
    };
    let mut line = Vec::with_capacity(msg.len() + 1);
    // An interior NUL would cut the line short; show it as a space.
    line.extend(msg.bytes().map(|b| if b == 0 { b' ' } else { b }));
    line.push(0);
    // SAFETY: the game's callback, called as documented with a NUL-terminated
    // string that lives for the call.
    unsafe {
        f(
            level,
            line.as_ptr().cast(),
            LOG_USER.load(Ordering::Relaxed),
        )
    };
}

/// Send the library's messages to `callback` (NULL: send them nowhere, the
/// default). Nothing is ever printed to stdout or stderr, whatever is set
/// here. Messages pass the level filter (`ekt_set_log_level`, default
/// `EKT_LOG_WARN`). Call it while no other ekt call runs; it allocates
/// nothing (so it may come right after `ekt_set_allocator`). In a build with
/// the GPU engine it also becomes the logger of wgpu's `log` output, unless
/// a Rust host program installed its own logger first.
///
/// # Safety
/// `callback` must be NULL or behave as `EktLogFn` documents; `user` is
/// passed through untouched and must stay valid while the callback is set.
#[no_mangle]
pub unsafe extern "C" fn ekt_set_log_callback(callback: EktLogFn, user: *mut c_void) {
    LOG_USER.store(user, Ordering::Relaxed);
    LOG_FN.store(
        callback.map_or(std::ptr::null_mut(), |f| f as *mut ()),
        Ordering::Release,
    );
    #[cfg(feature = "gpu")]
    gpu_log::install();
}

/// Set the most verbose level sent to the log callback: `EKT_LOG_OFF` (0)
/// to `EKT_LOG_TRACE` (5); larger values mean `EKT_LOG_TRACE`. The default
/// is `EKT_LOG_WARN`. Allocates nothing.
#[no_mangle]
pub extern "C" fn ekt_set_log_level(level: u32) {
    let level = level.min(EKT_LOG_TRACE);
    LOG_LEVEL.store(level, Ordering::Relaxed);
    #[cfg(feature = "gpu")]
    gpu_log::set_max_level(level);
}

/// wgpu (and the crates under it) log through the `log` facade; forward
/// those records to the game's sink.
#[cfg(feature = "gpu")]
mod gpu_log {
    use super::*;

    struct Forward;

    fn ekt_level(l: log::Level) -> u32 {
        match l {
            log::Level::Error => EKT_LOG_ERROR,
            log::Level::Warn => EKT_LOG_WARN,
            log::Level::Info => EKT_LOG_INFO,
            log::Level::Debug => EKT_LOG_DEBUG,
            log::Level::Trace => EKT_LOG_TRACE,
        }
    }

    impl log::Log for Forward {
        fn enabled(&self, m: &log::Metadata<'_>) -> bool {
            log_enabled(ekt_level(m.level()))
        }

        fn log(&self, r: &log::Record<'_>) {
            let level = ekt_level(r.level());
            if log_enabled(level) {
                log_message(level, &format!("{}: {}", r.target(), r.args()));
            }
        }

        fn flush(&self) {}
    }

    static FORWARD: Forward = Forward;
    static INSTALL: Once = Once::new();

    pub(super) fn install() {
        INSTALL.call_once(|| {
            // Fails when the host program set its own logger: keep theirs.
            if log::set_logger(&FORWARD).is_ok() {
                set_max_level(LOG_LEVEL.load(Ordering::Relaxed));
            }
        });
    }

    pub(super) fn set_max_level(level: u32) {
        if !INSTALL.is_completed() {
            return;
        }
        log::set_max_level(match level {
            EKT_LOG_OFF => log::LevelFilter::Off,
            EKT_LOG_ERROR => log::LevelFilter::Error,
            EKT_LOG_WARN => log::LevelFilter::Warn,
            EKT_LOG_INFO => log::LevelFilter::Info,
            EKT_LOG_DEBUG => log::LevelFilter::Debug,
            _ => log::LevelFilter::Trace,
        });
    }
}

// ------------------------------------------------------------------- panics

thread_local! {
    /// Nesting depth of ekt entry points on this thread.
    static IN_EKT: Cell<u32> = const { Cell::new(0) };
}

static PANIC_HOOK: Once = Once::new();

/// Replace `std`'s panic hook, once, by one that sends a panic raised inside
/// the library (an ekt entry point, or one of the thinker's worker threads)
/// to the log sink instead of stderr. Other panics, a Rust host program's
/// own, go to the hook that was there before.
fn install_panic_hook() {
    PANIC_HOOK.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let ours = IN_EKT.with(Cell::get) > 0
                || std::thread::current()
                    .name()
                    .is_some_and(|n| n.starts_with("ekt-"));
            if ours {
                if log_enabled(EKT_LOG_ERROR) {
                    log_message(EKT_LOG_ERROR, &format!("Rust panic (caught): {info}"));
                }
            } else {
                prev(info);
            }
        }));
    });
}

/// `std::panic::catch_unwind` for the C entry points: also marks the thread
/// as inside the library so a panic is logged, not printed.
pub(crate) fn catch_unwind<R>(f: impl FnOnce() -> R + UnwindSafe) -> std::thread::Result<R> {
    install_panic_hook();
    IN_EKT.with(|d| d.set(d.get() + 1));
    let r = std::panic::catch_unwind(f);
    IN_EKT.with(|d| d.set(d.get() - 1));
    r
}

/// Panic inside an ekt entry point; for tests of the panic path (the C ABI
/// has no call that panics on purpose). Not in the header.
#[doc(hidden)]
pub fn test_support_panic_at_boundary() -> EktStatus {
    crate::guard(|| panic!("test_support_panic_at_boundary"))
}

// -------------------------------------------------------------------- clock

/// The game's clock: monotonic nanoseconds (any epoch), `user` the pointer
/// given to `ekt_set_clock`. Called on the thread that runs a think call, at
/// its start and end (and per chunk of a budgeted call).
pub type EktClockFn = Option<unsafe extern "C" fn(user: *mut c_void) -> u64>;

static CLOCK_FN: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static CLOCK_USER: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

fn game_clock() -> u64 {
    let f = CLOCK_FN.load(Ordering::Acquire);
    if f.is_null() {
        return 0;
    }
    // SAFETY: only `EktClockFn` function pointers are stored (`ekt_set_clock`).
    let f = unsafe { std::mem::transmute::<*mut (), unsafe extern "C" fn(*mut c_void) -> u64>(f) };
    // SAFETY: the game's callback, called as documented.
    unsafe { f(CLOCK_USER.load(Ordering::Relaxed)) }
}

/// Take time from the game's clock (NULL: back to the platform clock, or to
/// none in a `console` build). The clock only feeds `measured_cpu_ns`,
/// `wall_ns` and the time budget of `ekt_thinker_think_budget`; decisions
/// never read it. Without any clock, those read 0 and a time budget is not
/// enforced (use fixed rows). Call it while no other ekt call runs; it
/// allocates nothing.
///
/// # Safety
/// `now_ns` must be NULL or behave as `EktClockFn` documents; `user` must
/// stay valid while it is set.
#[no_mangle]
pub unsafe extern "C" fn ekt_set_clock(now_ns: EktClockFn, user: *mut c_void) {
    CLOCK_USER.store(user, Ordering::Relaxed);
    CLOCK_FN.store(
        now_ns.map_or(std::ptr::null_mut(), |f| f as *mut ()),
        Ordering::Release,
    );
    ekit_core::clock::set_clock_source(now_ns.map(|_| game_clock as fn() -> u64));
}
