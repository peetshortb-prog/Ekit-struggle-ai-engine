//! C ABI for `uae-core`.
//!
//! Conventions:
//! * Every function returns a [`UaeStatus`]; `UAE_STATUS_OK` (0) is success.
//!   On failure a human-readable message is stored per thread and can be read
//!   with [`uae_last_error_message`].
//! * Objects are opaque handles created by `*_create` and released by
//!   `*_destroy`. Destroying `NULL` is a no-op. Using a handle after destroying
//!   it, or destroying it twice, is undefined behaviour (as in any C API).
//! * No Rust panic ever unwinds across the boundary: every entry point is
//!   wrapped in `catch_unwind` and reports `UAE_STATUS_PANIC` instead.
//! * Handles are not internally synchronised: do not call into the same
//!   engine from several threads at once.
//! * `uae_plan_run` performs no heap allocation and creates no GPU resources.

#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use uae_core::gpu::{ContextOptions, GpuEngine, GpuPlan, RingConfig};
use uae_core::{CoreError, Graph, Shape, ValueId, MAX_RANK};

/// Maximum number of inputs or outputs `uae_plan_run` accepts per call
/// (bindings are kept in fixed stack arrays so the call never allocates).
pub const UAE_MAX_BINDINGS: usize = 16;

/// ABI version; bumped on any breaking change.
pub const UAE_ABI_VERSION: u32 = 1;

/// Result code of every C entry point.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UaeStatus {
    /// Success.
    Ok = 0,
    /// A required pointer argument was NULL.
    NullPointer = 1,
    /// An argument was out of range or inconsistent (bad op, aliasing buffers, ...).
    InvalidArgument = 2,
    /// Shapes or buffer lengths do not match.
    ShapeMismatch = 3,
    /// A fixed capacity (ring segment, binding count, ...) would be exceeded.
    CapacityExceeded = 4,
    /// No GPU adapter is available.
    NoAdapter = 5,
    /// The GPU device or a buffer mapping reported an error.
    DeviceError = 6,
    /// A Rust panic was caught at the boundary. The handle involved should be
    /// considered unusable and destroyed.
    Panic = 7,
}

/// Graph operation codes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UaeOp {
    /// Element-wise add.
    Add = 0,
    /// Element-wise multiply.
    Mul = 1,
    /// Row-major matmul `[m,k] x [k,n]`.
    Matmul = 2,
}

/// Fixed ring sizes (bytes are per ring slot).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UaeRingConfig {
    /// Ring slots / frames in flight (>= 1).
    pub frames_in_flight: u32,
    /// Max kernel dispatches per frame (>= 1).
    pub max_dispatches: u32,
    /// Storage arena bytes per slot.
    pub arena_bytes: u64,
    /// Upload staging bytes per slot.
    pub upload_bytes: u64,
    /// Readback staging bytes per slot.
    pub readback_bytes: u64,
}

/// Read-only view of caller memory holding `len` floats.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UaeTensorView {
    /// Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
    pub data: *const f32,
    /// Number of floats.
    pub len: usize,
}

/// Writable view of caller memory holding `len` floats.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UaeTensorViewMut {
    /// Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
    pub data: *mut f32,
    /// Number of floats.
    pub len: usize,
}

/// Opaque engine handle (device + fixed GPU ring + pipelines).
pub struct UaeEngine {
    inner: GpuEngine,
}

/// Opaque graph-builder handle.
pub struct UaeGraph {
    inner: Graph,
}

/// Opaque compiled-plan handle.
pub struct UaePlan {
    inner: GpuPlan,
}

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_last_error(msg: &str) {
    LAST_ERROR.with(|e| {
        let mut e = e.borrow_mut();
        e.clear();
        e.push_str(msg);
    });
}

fn map_err(e: CoreError) -> UaeStatus {
    set_last_error(&e.to_string());
    match e {
        CoreError::InvalidShape(_)
        | CoreError::ShapeMismatch(_)
        | CoreError::LengthMismatch { .. } => UaeStatus::ShapeMismatch,
        CoreError::CapacityExceeded(_) => UaeStatus::CapacityExceeded,
        CoreError::InvalidId(_) | CoreError::StaleTicket => UaeStatus::InvalidArgument,
        CoreError::NoAdapter(_) => UaeStatus::NoAdapter,
        CoreError::DeviceRequest(_) | CoreError::Device(_) | CoreError::Map(_) => {
            UaeStatus::DeviceError
        }
    }
}

fn fail(status: UaeStatus, msg: &str) -> UaeStatus {
    set_last_error(msg);
    status
}

/// Run `f`, converting `Err` into a status and any panic into `UAE_STATUS_PANIC`.
fn guard(f: impl FnOnce() -> Result<(), UaeStatus>) -> UaeStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            set_last_error("");
            UaeStatus::Ok
        }
        Ok(Err(s)) => s,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("panic");
            set_last_error(&format!("internal panic: {msg}"));
            UaeStatus::Panic
        }
    }
}

/// Write `value` through `out`, failing on NULL.
///
/// # Safety
/// `out` must be NULL or valid for a write of `T`.
unsafe fn write_out<T>(out: *mut T, value: T) -> Result<(), UaeStatus> {
    if out.is_null() {
        return Err(fail(UaeStatus::NullPointer, "output pointer is NULL"));
    }
    // SAFETY: non-null checked above; validity for writes is the caller's
    // documented contract.
    unsafe { out.write(value) };
    Ok(())
}

/// Return `UAE_ABI_VERSION`.
#[no_mangle]
pub extern "C" fn uae_abi_version() -> u32 {
    UAE_ABI_VERSION
}

/// Static, NUL-terminated description of a status code. Never NULL.
/// Takes the code as an integer so unknown values from C are well-defined.
#[no_mangle]
pub extern "C" fn uae_status_str(status: i32) -> *const c_char {
    let s: &'static [u8] = match status {
        0 => b"ok\0",
        1 => b"null pointer\0",
        2 => b"invalid argument\0",
        3 => b"shape mismatch\0",
        4 => b"capacity exceeded\0",
        5 => b"no GPU adapter\0",
        6 => b"GPU device error\0",
        7 => b"internal panic\0",
        _ => b"unknown status\0",
    };
    s.as_ptr().cast()
}

/// Copy the calling thread's last error message into `buf` (NUL-terminated,
/// truncated to `buf_len - 1` bytes). Returns the full message length in bytes
/// excluding the NUL, so a caller can retry with a larger buffer. `buf` may be
/// NULL when `buf_len == 0`.
///
/// # Safety
/// `buf` must be NULL or valid for writes of `buf_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn uae_last_error_message(buf: *mut c_char, buf_len: usize) -> usize {
    catch_unwind(|| {
        LAST_ERROR.with(|e| {
            let e = e.borrow();
            let bytes = e.as_bytes();
            if !buf.is_null() && buf_len > 0 {
                let n = bytes.len().min(buf_len - 1);
                // SAFETY: `buf` is non-null and valid for `buf_len` bytes by
                // contract; we write `n + 1 <= buf_len` bytes, and `bytes` is a
                // separate Rust allocation so the ranges cannot overlap.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
                    buf.add(n).write(0);
                }
            }
            bytes.len()
        })
    })
    .unwrap_or(0)
}

/// Fill `out` with the default ring configuration.
///
/// # Safety
/// `out` must be NULL or valid for a write of `UaeRingConfig`.
#[no_mangle]
pub unsafe extern "C" fn uae_ring_config_default(out: *mut UaeRingConfig) -> UaeStatus {
    guard(|| {
        let d = RingConfig::default();
        let c = UaeRingConfig {
            frames_in_flight: d.frames_in_flight,
            max_dispatches: d.max_dispatches,
            arena_bytes: d.arena_bytes,
            upload_bytes: d.upload_bytes,
            readback_bytes: d.readback_bytes,
        };
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, c) }
    })
}

/// Create a headless GPU engine. All GPU memory (the fixed ring) is allocated
/// here. `config` may be NULL for defaults. On success `*out` receives the
/// handle; on failure `*out` is set to NULL.
///
/// # Safety
/// `config` must be NULL or point to a valid `UaeRingConfig`; `out` must be
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn uae_engine_create(
    config: *const UaeRingConfig,
    out: *mut *mut UaeEngine,
) -> UaeStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(UaeStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: `out` is non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let cfg = if config.is_null() {
            RingConfig::default()
        } else {
            // SAFETY: non-null and points to a valid, initialised config by contract.
            let c = unsafe { &*config };
            RingConfig {
                frames_in_flight: c.frames_in_flight,
                arena_bytes: c.arena_bytes,
                upload_bytes: c.upload_bytes,
                readback_bytes: c.readback_bytes,
                max_dispatches: c.max_dispatches,
            }
        };
        let engine = GpuEngine::new_headless(&ContextOptions::default(), cfg).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(UaeEngine { inner: engine }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Destroy an engine. NULL is a no-op.
///
/// # Safety
/// `engine` must be NULL or a live handle from `uae_engine_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn uae_engine_destroy(engine: *mut UaeEngine) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the pointer came from `Box::into_raw` in `uae_engine_create`
        // and ownership is transferred back exactly once by contract.
        drop(unsafe { Box::from_raw(engine) });
    }));
}

/// Number of GPU buffers the engine has ever created. It is fixed after
/// `uae_engine_create`; it never grows while running plans.
///
/// # Safety
/// `engine` must be a live handle; `out` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_engine_buffer_creations(
    engine: *const UaeEngine,
    out: *mut u64,
) -> UaeStatus {
    guard(|| {
        // SAFETY: NULL is rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, e.inner.buffer_creations()) }
    })
}

/// Create an empty graph.
///
/// # Safety
/// `out` must be valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn uae_graph_create(out: *mut *mut UaeGraph) -> UaeStatus {
    guard(|| {
        let h = Box::into_raw(Box::new(UaeGraph {
            inner: Graph::new(),
        }));
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, h) }.inspect_err(|_| {
            // SAFETY: `h` was just produced by Box::into_raw and never shared.
            drop(unsafe { Box::from_raw(h) });
        })
    })
}

/// Destroy a graph. NULL is a no-op.
///
/// # Safety
/// `graph` must be NULL or a live handle from `uae_graph_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn uae_graph_destroy(graph: *mut UaeGraph) {
    if graph.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(graph) });
    }));
}

/// Declare an input of the given shape (`rank` in 1..=4). Writes the value id
/// to `*out_value`.
///
/// # Safety
/// `graph` must be a live handle, `dims` valid for `rank` reads, `out_value`
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_graph_input(
    graph: *mut UaeGraph,
    dims: *const u32,
    rank: usize,
    out_value: *mut u32,
) -> UaeStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "graph is NULL"))?;
        if dims.is_null() {
            return Err(fail(UaeStatus::NullPointer, "dims is NULL"));
        }
        if rank == 0 || rank > MAX_RANK {
            return Err(fail(UaeStatus::ShapeMismatch, "rank must be in 1..=4"));
        }
        // SAFETY: `dims` is non-null and valid for `rank` (<= 4) u32 reads by contract.
        let dims = unsafe { std::slice::from_raw_parts(dims, rank) };
        let shape = Shape::new(dims).map_err(map_err)?;
        let v = g.inner.input(shape).map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_value, v.0) }
    })
}

/// Append `op(a, b)` and write the result value id to `*out_value`.
/// `op` is a `UaeOp` passed as an integer so that out-of-range values from C
/// are rejected instead of being undefined behaviour.
///
/// # Safety
/// `graph` must be a live handle and `out_value` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_graph_op(
    graph: *mut UaeGraph,
    op: u32,
    a: u32,
    b: u32,
    out_value: *mut u32,
) -> UaeStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "graph is NULL"))?;
        let (a, b) = (ValueId(a), ValueId(b));
        let v = match op {
            x if x == UaeOp::Add as u32 => g.inner.add(a, b),
            x if x == UaeOp::Mul as u32 => g.inner.mul(a, b),
            x if x == UaeOp::Matmul as u32 => g.inner.matmul(a, b),
            _ => return Err(fail(UaeStatus::InvalidArgument, "unknown op code")),
        }
        .map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_value, v.0) }
    })
}

/// Mark a value as an output (outputs are bound in marking order).
///
/// # Safety
/// `graph` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_graph_mark_output(graph: *mut UaeGraph, value: u32) -> UaeStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "graph is NULL"))?;
        g.inner.mark_output(ValueId(value)).map_err(map_err)
    })
}

/// Compile `graph` for `engine`. The graph is copied; it may be destroyed or
/// modified afterwards. On failure `*out` is set to NULL.
///
/// # Safety
/// `engine` and `graph` must be live handles; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn uae_plan_create(
    engine: *const UaeEngine,
    graph: *const UaeGraph,
    out: *mut *mut UaePlan,
) -> UaeStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(UaeStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let g = unsafe { graph.as_ref() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "graph is NULL"))?;
        let plan = e.inner.prepare(&g.inner).map_err(map_err)?;
        let h = Box::into_raw(Box::new(UaePlan { inner: plan }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy a plan. NULL is a no-op.
///
/// # Safety
/// `plan` must be NULL or a live handle from `uae_plan_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn uae_plan_destroy(plan: *mut UaePlan) {
    if plan.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(plan) });
    }));
}

fn byte_range(ptr: usize, len: usize) -> Result<(usize, usize), UaeStatus> {
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| fail(UaeStatus::InvalidArgument, "tensor view too large"))?;
    let end = ptr.checked_add(bytes).ok_or_else(|| {
        fail(
            UaeStatus::InvalidArgument,
            "tensor view wraps address space",
        )
    })?;
    Ok((ptr, end))
}

fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Upload `inputs`, run the plan on the GPU and read results into `outputs`.
/// Inputs/outputs are bound positionally to the graph's inputs / marked
/// outputs and each `len` must equal the value's element count. Output views
/// must not overlap each other or any input view. At most `UAE_MAX_BINDINGS`
/// of each. Performs no heap allocation and creates no GPU resources.
///
/// # Safety
/// `engine`/`plan` must be live handles. `inputs` must be valid for
/// `n_inputs` reads and `outputs` for `n_outputs` reads (either may be NULL
/// when its count is 0). Every view's `data` must be valid for `len` floats
/// (reads for inputs, writes for outputs), suitably aligned, and not mutated
/// by other threads during the call.
#[no_mangle]
pub unsafe extern "C" fn uae_plan_run(
    engine: *mut UaeEngine,
    plan: *const UaePlan,
    inputs: *const UaeTensorView,
    n_inputs: usize,
    outputs: *const UaeTensorViewMut,
    n_outputs: usize,
) -> UaeStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(UaeStatus::NullPointer, "plan is NULL"))?;
        if n_inputs > UAE_MAX_BINDINGS || n_outputs > UAE_MAX_BINDINGS {
            return Err(fail(
                UaeStatus::CapacityExceeded,
                "more than UAE_MAX_BINDINGS views",
            ));
        }
        if (n_inputs > 0 && inputs.is_null()) || (n_outputs > 0 && outputs.is_null()) {
            return Err(fail(UaeStatus::NullPointer, "view array is NULL"));
        }
        let in_views: &[UaeTensorView] = if n_inputs == 0 {
            &[]
        } else {
            // SAFETY: non-null and valid for `n_inputs` (<= 16) reads by contract.
            unsafe { std::slice::from_raw_parts(inputs, n_inputs) }
        };
        let out_views: &[UaeTensorViewMut] = if n_outputs == 0 {
            &[]
        } else {
            // SAFETY: non-null and valid for `n_outputs` (<= 16) reads by contract.
            unsafe { std::slice::from_raw_parts(outputs, n_outputs) }
        };

        // Validate pointers and aliasing before creating any Rust references.
        let mut in_ranges = [(0usize, 0usize); UAE_MAX_BINDINGS];
        for (i, v) in in_views.iter().enumerate() {
            if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
                return Err(fail(
                    UaeStatus::InvalidArgument,
                    "input view NULL or misaligned",
                ));
            }
            in_ranges[i] = byte_range(v.data as usize, v.len)?;
        }
        let mut out_ranges = [(0usize, 0usize); UAE_MAX_BINDINGS];
        for (i, v) in out_views.iter().enumerate() {
            if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
                return Err(fail(
                    UaeStatus::InvalidArgument,
                    "output view NULL or misaligned",
                ));
            }
            let r = byte_range(v.data as usize, v.len)?;
            let clash = in_ranges[..in_views.len()].iter().any(|&q| overlaps(r, q))
                || out_ranges[..i].iter().any(|&q| overlaps(r, q));
            if clash {
                return Err(fail(
                    UaeStatus::InvalidArgument,
                    "output view overlaps another view",
                ));
            }
            out_ranges[i] = r;
        }

        let mut ins: [&[f32]; UAE_MAX_BINDINGS] = [&[]; UAE_MAX_BINDINGS];
        for (slot, v) in ins.iter_mut().zip(in_views) {
            if v.len > 0 {
                // SAFETY: non-null, aligned, valid for `len` reads and not
                // mutated during the call (caller contract); the byte length
                // was checked to be <= isize::MAX.
                *slot = unsafe { std::slice::from_raw_parts(v.data, v.len) };
            }
        }
        let mut outs: [&mut [f32]; UAE_MAX_BINDINGS] = std::array::from_fn(|_| &mut [][..]);
        for (slot, v) in outs.iter_mut().zip(out_views) {
            if v.len > 0 {
                // SAFETY: non-null, aligned, valid for `len` writes (caller
                // contract); checked above not to overlap any input or other
                // output view, so this `&mut` is unique.
                *slot = unsafe { std::slice::from_raw_parts_mut(v.data, v.len) };
            }
        }
        e.inner
            .run(&p.inner, &ins[..n_inputs], &mut outs[..n_outputs])
            .map_err(map_err)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panics_are_caught_at_the_boundary() {
        let s = guard(|| panic!("boom"));
        assert_eq!(s, UaeStatus::Panic);
        LAST_ERROR.with(|e| assert!(e.borrow().contains("boom")));
    }
}
