//! Out-of-process mode (ABI 5): the GPU engine lives in a `vdk-host` helper
//! process; these functions talk to it through fixed shared memory.
//!
//! * `vdk_remote_create` / `vdk_remote_plan_create` / `vdk_remote_respawn`
//!   are init-time calls and may block (bounded by the timeouts in
//!   `VdkRemoteOptions`).
//! * `vdk_remote_submit` / `vdk_remote_poll` / `vdk_remote_read` /
//!   `vdk_remote_check` never wait for the host and allocate nothing on
//!   success. One job is in flight at a time.
//! * If the host crashes, hangs (no heartbeat) or is killed, every call
//!   returns `VDK_STATUS_HOST_LOST` until `vdk_remote_respawn`, which starts a
//!   new host and re-creates every plan (plan ids stay valid; tickets from
//!   before the respawn return `VDK_STATUS_INVALID_TICKET`).
//! * `vdk_remote_brain_load_file` parses a text brain (and adapter) in the
//!   host at load; `vdk_remote_think_cpu` runs the same CPU thinker as
//!   `vdk_thinker_think_cpu` in the host and waits for its answer (bounded by
//!   `request_timeout_ns`). Same file, same ids. Brains are re-loaded by
//!   `vdk_remote_respawn`. (ABI 7)
//! * The whole pulse through the host (protocol 5): the host's thinker runs
//!   on worker threads of the helper process (`threads` of `vdk_remote_brain_load_file`;
//!   the game process spawns none), life tables live in the host
//!   (`vdk_remote_life_*`, `vdk_remote_think_cpu_life`), the crowd filler
//!   walks a `VdkCrowd` over the wire (`vdk_remote_think_budget`) and a brain
//!   is hot-swapped with `vdk_remote_slots_*`. Squads, replay logs and
//!   `vdk_budget_apply` work on the decisions the game holds, so they are the
//!   in-process functions. After a host loss and `vdk_remote_respawn` a life
//!   table comes back empty: residents start with no goal and no memory.
//! * Destroying the handle stops and reaps the host and deletes the shared
//!   file. The in-process API is unaffected.

use std::ffi::{c_char, CStr};
use std::path::PathBuf;
use std::ptr;
use std::time::Duration;

#[cfg(feature = "remote")]
use verdikt_core::gpu::{MatmulKernel, RingConfig};
#[cfg(feature = "remote")]
use verdikt_core::{Decision, NpcCandidates, TraceEntry};
#[cfg(feature = "remote")]
use verdikt_remote::proto::code;
#[cfg(feature = "remote")]
use verdikt_remote::{
    GpuMode, PrepareOpts, RemoteBrain, RemoteBrainOptions, RemoteEngine, RemoteError, RemoteLife,
    RemoteOptions, RemotePlan, RemoteSlots, RemoteTicket,
};

#[cfg(feature = "remote")]
use super::{
    bind_inputs, bind_outputs, byte_range, overlaps, set_last_error, slice_options, write_out,
};
use super::{
    fail, guard, VdkBudgetReport, VdkCrowd, VdkDecision, VdkEngineOptions, VdkGraph,
    VdkNpcCandidates, VdkResidentInfo, VdkRingConfig, VdkSliceOptions, VdkStageReport, VdkStatus,
    VdkTensorView, VdkTensorViewMut, VdkThinkReport, VdkTraceEntry, VDK_REMOTE_GPU_OFF,
    VDK_REMOTE_GPU_OPTIONAL, VDK_REMOTE_GPU_REQUIRED,
};

/// The status every `vdk_remote_*` entry point returns in a build without
/// the `remote` cargo feature: the header and the symbols are the same, only
/// the helper process is missing.
#[cfg(not(feature = "remote"))]
fn not_built_remote() -> VdkStatus {
    fail(
        VdkStatus::HostSpawnFailed,
        "this vdk was built without the helper process (cargo feature `remote`)",
    )
}

/// Opaque handle to a helper-process engine.
pub struct VdkRemote {
    #[cfg(feature = "remote")]
    inner: RemoteEngine,
}

/// Opaque hot-swap slots of a brain in the host.
pub struct VdkRemoteSlots {
    #[cfg(feature = "remote")]
    inner: RemoteSlots,
}

/// Settings for `vdk_remote_create`. Fill with `vdk_remote_options_default`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VdkRemoteOptions {
    /// Ring of the host's engine.
    pub ring: VdkRingConfig,
    /// Engine options of the host's engine.
    pub engine: VdkEngineOptions,
    /// Shared tensor region in bytes: inputs plus outputs of the largest
    /// plan (rounded up to 4 KiB). Fixed for the handle's lifetime.
    pub data_bytes: u64,
    /// GPU budget of each host tick, ns.
    pub tick_budget_ns: u64,
    /// Max wait for the host to start and create its engine, ns.
    pub startup_timeout_ns: u64,
    /// Max wait for plan creation/destruction, ns.
    pub request_timeout_ns: u64,
    /// A host whose heartbeat stops for this long is declared lost and
    /// killed, ns.
    pub heartbeat_timeout_ns: u64,
    /// NUL-terminated path of the `vdk-host` executable, or NULL for
    /// `$VDK_HOST_PATH`, else `vdk-host` next to the executable or in its
    /// parent directory.
    pub host_path: *const c_char,
    /// `VDK_REMOTE_GPU_REQUIRED` (0, the default: no adapter fails
    /// `vdk_remote_create` with `VDK_STATUS_NO_ADAPTER`),
    /// `VDK_REMOTE_GPU_OPTIONAL` (1: use the GPU if there is one) or
    /// `VDK_REMOTE_GPU_OFF` (2: never touch it). Without a GPU the helper
    /// serves the CPU thinker, life, hot-swap and the budget filler; plans,
    /// jobs and GPU brains answer `VDK_STATUS_NO_ADAPTER`;
    /// `vdk_remote_has_gpu` says which.
    pub gpu_mode: u32,
    /// Reserved for fields added after the ABI freeze. Must be 0
    /// (`vdk_remote_options_default` gives 0).
    pub reserved_tail: [u64; 4],
}

#[cfg(feature = "remote")]
fn map_remote(e: RemoteError) -> VdkStatus {
    set_last_error(&e.to_string());
    match e {
        RemoteError::HostLost(_) => VdkStatus::HostLost,
        RemoteError::Busy => VdkStatus::Busy,
        RemoteError::NotReady => VdkStatus::NotReady,
        RemoteError::InvalidTicket => VdkStatus::InvalidTicket,
        RemoteError::InvalidArgument(_) => VdkStatus::InvalidArgument,
        RemoteError::Shape(_) => VdkStatus::ShapeMismatch,
        RemoteError::Spawn(_) => VdkStatus::HostSpawnFailed,
        RemoteError::Protocol(_) => VdkStatus::ProtocolError,
        RemoteError::Host { code: c, .. } => match c {
            code::SHAPE => VdkStatus::ShapeMismatch,
            code::CAPACITY => VdkStatus::CapacityExceeded,
            code::INVALID_ARGUMENT
            | code::UNKNOWN_PLAN
            | code::UNKNOWN_BRAIN
            | code::UNKNOWN_LIFE => VdkStatus::InvalidArgument,
            code::NO_ADAPTER => VdkStatus::NoAdapter,
            code::DEVICE => VdkStatus::DeviceError,
            code::BUSY => VdkStatus::Busy,
            code::NOT_READY => VdkStatus::NotReady,
            code::STALE => VdkStatus::InvalidTicket,
            _ => VdkStatus::ProtocolError,
        },
    }
}

#[cfg(feature = "remote")]
fn defaults() -> VdkRemoteOptions {
    let o = RemoteOptions::default();
    let ns = |d: Duration| d.as_nanos().min(u64::MAX as u128) as u64;
    VdkRemoteOptions {
        reserved_tail: Default::default(),
        ring: VdkRingConfig {
            reserved_tail: Default::default(),
            frames_in_flight: o.ring.frames_in_flight,
            max_dispatches: o.ring.max_dispatches,
            arena_bytes: o.ring.arena_bytes,
            upload_bytes: o.ring.upload_bytes,
            readback_bytes: o.ring.readback_bytes,
        },
        engine: VdkEngineOptions::default(),
        data_bytes: o.data_bytes as u64,
        tick_budget_ns: ns(o.tick_budget),
        startup_timeout_ns: ns(o.startup_timeout),
        request_timeout_ns: ns(o.request_timeout),
        heartbeat_timeout_ns: ns(o.heartbeat_timeout),
        host_path: ptr::null(),
        gpu_mode: VDK_REMOTE_GPU_REQUIRED,
    }
}

/// Fill `out` with the defaults (16 MiB data region, 1 ms tick budget, 60 s
/// startup/request timeouts, 3 s heartbeat timeout, default ring).
///
/// # Safety
/// `out` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_options_default(out: *mut VdkRemoteOptions) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = out;
        return not_built_remote();
    }
    // SAFETY: forwarded caller contract.
    #[cfg(feature = "remote")]
    return guard(|| unsafe { write_out(out, defaults()) });
}

/// Start a `vdk-host` helper process and create its engine. Blocks until the
/// host is ready or `startup_timeout_ns` passes. `options` may be NULL for
/// the defaults. Errors: `VDK_STATUS_HOST_SPAWN_FAILED` (executable not
/// found or not startable), `VDK_STATUS_NO_ADAPTER`, `VDK_STATUS_HOST_LOST`
/// (the host died or timed out during start-up).
///
/// # Safety
/// `options` must be NULL or valid (with `host_path` NULL or a valid C
/// string); `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_create(
    options: *const VdkRemoteOptions,
    out: *mut *mut VdkRemote,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (options, out);
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        unsafe { write_out(out, ptr::null_mut())? };
        let o = if options.is_null() {
            defaults()
        } else {
            // SAFETY: non-null and valid by contract.
            unsafe { *options }
        };
        if o.engine.reserved != 0
            || o.engine.reserved_tail != [0; 4]
            || o.ring.reserved_tail != [0; 4]
            || o.reserved_tail != [0; 4]
        {
            return Err(fail(VdkStatus::InvalidArgument, "reserved must be 0"));
        }
        let gpu = match o.gpu_mode {
            VDK_REMOTE_GPU_REQUIRED => GpuMode::Required,
            VDK_REMOTE_GPU_OPTIONAL => GpuMode::Optional,
            VDK_REMOTE_GPU_OFF => GpuMode::Off,
            _ => {
                return Err(fail(
                    VdkStatus::InvalidArgument,
                    "gpu_mode must be 0, 1 or 2",
                ))
            }
        };
        let data_bytes = usize::try_from(o.data_bytes)
            .map_err(|_| fail(VdkStatus::InvalidArgument, "data_bytes too large"))?;
        let host_path = if o.host_path.is_null() {
            None
        } else {
            // SAFETY: non-null, NUL-terminated by contract.
            let s = unsafe { CStr::from_ptr(o.host_path) };
            let s = s
                .to_str()
                .map_err(|_| fail(VdkStatus::InvalidArgument, "host_path is not UTF-8"))?;
            Some(PathBuf::from(s))
        };
        let opts = RemoteOptions {
            host_path,
            ring: RingConfig {
                frames_in_flight: o.ring.frames_in_flight,
                arena_bytes: o.ring.arena_bytes,
                upload_bytes: o.ring.upload_bytes,
                readback_bytes: o.ring.readback_bytes,
                max_dispatches: o.ring.max_dispatches,
            },
            gpu_timing: o.engine.gpu_timing != 0,
            gpu,
            max_binding_bytes: (o.engine.max_binding_bytes != 0)
                .then_some(o.engine.max_binding_bytes),
            data_bytes,
            tick_budget: Duration::from_nanos(o.tick_budget_ns),
            startup_timeout: Duration::from_nanos(o.startup_timeout_ns),
            request_timeout: Duration::from_nanos(o.request_timeout_ns),
            heartbeat_timeout: Duration::from_nanos(o.heartbeat_timeout_ns),
            ..RemoteOptions::default()
        };
        let inner = RemoteEngine::spawn(opts).map_err(map_remote)?;
        let h = Box::into_raw(Box::new(VdkRemote { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// Stop the host (asks it to exit, then kills it), reap it and delete the
/// shared file. NULL is a no-op.
///
/// # Safety
/// `remote` must be NULL or a live handle not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_destroy(remote: *mut VdkRemote) {
    if remote.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: from Box::into_raw in vdk_remote_create; released once.
        drop(unsafe { Box::from_raw(remote) });
    }));
}

/// # Safety
/// `remote` must be NULL or a live handle.
#[cfg(feature = "remote")]
unsafe fn handle<'a>(remote: *mut VdkRemote) -> Result<&'a mut RemoteEngine, VdkStatus> {
    if remote.is_null() {
        return Err(fail(VdkStatus::NullPointer, "remote is NULL"));
    }
    // SAFETY: live and not aliased during the call (caller contract).
    Ok(unsafe { &mut (*remote).inner })
}

/// Compile `graph` in the host (tiled matmul). `slice` NULL and `cap_ns` 0:
/// one dispatch per op; `slice` set and `cap_ns` 0: sliced under the default
/// 2 ms dispatch cap; `cap_ns` > 0: capped (see `vdk_plan_create`).
/// Init-time call: blocks up to `request_timeout_ns`. The graph may be
/// destroyed afterwards; the plan id stays valid across respawns.
///
/// # Safety
/// `remote` and `graph` live handles; `slice` NULL or valid; `out_plan`
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_plan_create(
    remote: *mut VdkRemote,
    graph: *const VdkGraph,
    slice: *const VdkSliceOptions,
    cap_ns: u64,
    out_plan: *mut u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, graph, slice, cap_ns, out_plan);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if graph.is_null() {
            return Err(fail(VdkStatus::NullPointer, "graph is NULL"));
        }
        // SAFETY: live handle by contract.
        let g = unsafe { &(*graph).inner };
        // SAFETY: caller contract.
        let slice = unsafe { slice_options(slice)? };
        let plan = r
            .prepare(
                g,
                PrepareOpts {
                    matmul: MatmulKernel::Tiled,
                    slice,
                    cap_ns,
                },
            )
            .map_err(map_remote)?;
        // SAFETY: caller contract.
        unsafe { write_out(out_plan, plan.id()) }
    });
}

/// Free a plan in the host (init-time call). `VDK_STATUS_BUSY` while a job of
/// it is in flight.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_plan_destroy(remote: *mut VdkRemote, plan: u32) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, plan);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.destroy_plan(RemotePlan::from_id(plan))
            .map_err(map_remote)
    });
}

/// Copy the inputs to shared memory and start a job. Never waits.
/// `VDK_STATUS_BUSY` if a job is still unread. `*out_ticket` is never 0.
///
/// # Safety
/// `remote` live; `inputs` as for `vdk_plan_run`; `out_ticket` valid.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_submit(
    remote: *mut VdkRemote,
    plan: u32,
    inputs: *const VdkTensorView,
    n_inputs: usize,
    out_ticket: *mut u64,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, plan, inputs, n_inputs, out_ticket);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if out_ticket.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out_ticket is NULL"));
        }
        // SAFETY: caller contract (same as vdk_plan_run).
        let ins = unsafe { bind_inputs(inputs, n_inputs)? };
        let t = r
            .submit(RemotePlan::from_id(plan), &ins[..n_inputs])
            .map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_ticket, t.raw()) }
    });
}

/// Non-blocking: `*out_ready` = 1 when the job can be read. Returns
/// `VDK_STATUS_HOST_LOST` if the host died or hung, or the job's error.
///
/// # Safety
/// `remote` live; `out_ready` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_poll(
    remote: *mut VdkRemote,
    ticket: u64,
    out_ready: *mut u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, ticket, out_ready);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if out_ready.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out_ready is NULL"));
        }
        let ready = r.poll(RemoteTicket::from_raw(ticket)).map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_ready, u32::from(ready)) }
    });
}

/// Copy a finished job's outputs and retire the ticket. Never waits:
/// `VDK_STATUS_NOT_READY` if unfinished.
///
/// # Safety
/// `remote` live; `outputs` as for `vdk_plan_run`.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_read(
    remote: *mut VdkRemote,
    plan: u32,
    ticket: u64,
    outputs: *const VdkTensorViewMut,
    n_outputs: usize,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, plan, ticket, outputs, n_outputs);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        // SAFETY: caller contract (same as vdk_plan_run).
        let mut outs = unsafe { bind_outputs(outputs, n_outputs)? };
        r.read(
            RemotePlan::from_id(plan),
            RemoteTicket::from_raw(ticket),
            &mut outs[..n_outputs],
        )
        .map_err(map_remote)
    });
}

/// Non-blocking health check: `VDK_STATUS_OK` or `VDK_STATUS_HOST_LOST`.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_check(remote: *mut VdkRemote) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = remote;
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.check().map_err(map_remote)
    });
}

/// Whether the host has a GPU engine (`gpu_mode` and what the machine has).
/// `0`: the helper runs CPU-only.
///
/// # Safety
/// `remote` live; `out_has_gpu` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_has_gpu(
    remote: *mut VdkRemote,
    out_has_gpu: *mut u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, out_has_gpu);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if out_has_gpu.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out_has_gpu is NULL"));
        }
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_has_gpu, u32::from(r.has_gpu())) }
    });
}

/// Stop the old host if needed, start a new one, re-create every plan and
/// re-load every brain (plan and brain ids stay valid). If one fails the rest
/// are still tried and the first error is returned.
/// Init-time call (blocks up to the start-up and request timeouts).
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_respawn(remote: *mut VdkRemote) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = remote;
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.respawn().map_err(map_remote)
    });
}

/// Hard-kill the host process (as a crash would), for tests and demos. The
/// loss is then detected by the next calls like any other crash.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_kill_host(remote: *mut VdkRemote) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = remote;
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.kill_host();
        Ok(())
    });
}

#[cfg(feature = "remote")]
fn read_text(path: *const c_char, what: &str) -> Result<String, VdkStatus> {
    // SAFETY: non-null checked by callers; valid C string by contract.
    let p = unsafe { CStr::from_ptr(path) }
        .to_str()
        .map_err(|_| fail(VdkStatus::InvalidArgument, "path is not UTF-8"))?;
    std::fs::read_to_string(p).map_err(|e| {
        fail(
            VdkStatus::InvalidArgument,
            &format!("cannot read {what} file: {e}"),
        )
    })
}

/// Load a readable utility text brain (and, if `adapter_path` is not NULL, its
/// observation adapter) into the host, and size the host's CPU thinker for
/// `max_batch` rows and `max_trace` sampled traces. Both files are parsed and
/// checked here and in the host; a bad file returns
/// `VDK_STATUS_INVALID_ARGUMENT` with the plain, line-numbered message in
/// `vdk_last_error_message`. `VDK_STATUS_INVALID_ARGUMENT` also when the rows
/// do not fit `data_bytes`. Init-time call. `*out_brain` stays valid across
/// `vdk_remote_respawn`.
///
/// `threads` sizes the host thinker's worker threads: 1 = single-threaded, 0
/// = one per core of the host machine, n = n (capped like
/// `vdk_thinker_create`). The threads live in the helper process, so a game
/// whose engine forbids libraries from spawning threads in the tick still
/// gets a multi-core thinker; same ids, scores and traces as one thread.
///
/// `gpu_rows` (`1..=max_batch`; `0` = none) also prepares a GPU thinker in the
/// host, so `vdk_remote_think_gpu` runs the brain's layers on the host's GPU
/// with the same three ids. The helper owns the GPU; the game process never
/// touches it.
///
/// # Safety
/// `remote` live; `brain_path` a valid C string; `adapter_path` NULL or a
/// valid C string; `out_brain` valid for a write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vdk_remote_brain_load_file(
    remote: *mut VdkRemote,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    max_batch: u32,
    max_trace: u32,
    threads: u32,
    gpu_rows: u32,
    out_brain: *mut u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (
            remote,
            brain_path,
            adapter_path,
            max_batch,
            max_trace,
            threads,
            gpu_rows,
        );
        if !out_brain.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_brain.write(0) };
        }
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if brain_path.is_null() {
            return Err(fail(VdkStatus::NullPointer, "brain_path is NULL"));
        }
        if out_brain.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out_brain is NULL"));
        }
        let brain = read_text(brain_path, "brain")?;
        let adapter = if adapter_path.is_null() {
            None
        } else {
            Some(read_text(adapter_path, "adapter")?)
        };
        let b = r
            .load_brain_with(
                &brain,
                adapter.as_deref(),
                &RemoteBrainOptions {
                    max_batch,
                    max_trace,
                    threads,
                    gpu_rows,
                },
            )
            .map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_brain, b.id()) }
    });
}

/// Threads the host's thinker runs `brain` on (`vdk_thinker_threads` of the
/// host's thinker).
///
/// # Safety
/// `remote` live; `out_threads` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_brain_threads(
    remote: *mut VdkRemote,
    brain: u32,
    out_threads: *mut u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, brain, out_threads);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if out_threads.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out_threads is NULL"));
        }
        let t = r
            .brain_threads(RemoteBrain::from_id(brain))
            .ok_or_else(|| fail(VdkStatus::InvalidArgument, "unknown remote brain"))?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_threads, t) }
    });
}

/// Free a brain in the host. Init-time call.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_brain_destroy(remote: *mut VdkRemote, brain: u32) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, brain);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.unload_brain(RemoteBrain::from_id(brain))
            .map_err(map_remote)
    });
}

/// `vdk_thinker_think_cpu` in the host: same arguments (the row stride and
/// adapter were fixed by `vdk_remote_brain_load_file`), same ids, scores and
/// traces bit for bit. Stricter on buffers: `raw_or_features` must hold exactly
/// `batch_rows * stride` floats (in-process, a short buffer fails only the
/// missing rows). The client checks every returned decision is unchanged or
/// legal (verb unmasked, target and waypoint nominated or `VDK_NO_ID`), else
/// `VDK_STATUS_PROTOCOL_ERROR` and nothing is written. Waits for the host's answer, bounded by `request_timeout_ns`;
/// `VDK_STATUS_BUSY` while a GPU job is in flight; `VDK_STATUS_HOST_LOST` if
/// the host died. Allocates nothing on success. `out_decisions` is in/out.
/// Feed `*out_report` to `vdk_decisions_apply`.
///
/// # Safety
/// `remote` live; views valid for their `len` reads; `candidates` valid for
/// `batch_rows` reads; `out_decisions` valid for `batch_rows` reads/writes;
/// `out_traces` NULL (when `max_traces_out == 0`) or valid for
/// `max_traces_out` writes; `out_report` NULL or valid for a write. Output
/// buffers must not overlap any input.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vdk_remote_think_cpu(
    remote: *mut VdkRemote,
    brain: u32,
    state_version: u64,
    raw_or_features: VdkTensorView,
    candidates: *const VdkNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut VdkDecision,
    out_traces: *mut VdkTraceEntry,
    max_traces_out: usize,
    out_report: *mut VdkThinkReport,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (
            remote,
            brain,
            state_version,
            raw_or_features,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
        );
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        reset_think_report(out_report)?;
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        // SAFETY: caller contract on every buffer.
        let rows = unsafe {
            think_rows(
                raw_or_features,
                candidates,
                batch_rows as usize,
                out_decisions,
                out_traces,
                max_traces_out,
                ptr::null(),
            )?
        };
        let (rep, n) = r
            .think(
                RemoteBrain::from_id(brain),
                state_version,
                rows.raw,
                rows.cands,
                rows.decs,
                rows.traces,
            )
            .map_err(map_remote)?;
        // SAFETY: NULL or valid by contract (alignment checked above).
        unsafe { write_think_report(out_report, &rep, n) };
        Ok(())
    });
}

/// `vdk_thinker_think_gpu` in the host: `vdk_remote_think_cpu` with the brain's
/// layers on the host's GPU (the slot's GPU thinker from
/// `gpu_rows` of `vdk_remote_brain_load_file`, `batch_rows <= gpu_rows`), the same three
/// ids except where two verbs tie within GPU float noise; `used_gpu = 1`.
///
/// # Safety
/// As `vdk_remote_think_cpu`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vdk_remote_think_gpu(
    remote: *mut VdkRemote,
    brain: u32,
    state_version: u64,
    raw_or_features: VdkTensorView,
    candidates: *const VdkNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut VdkDecision,
    out_traces: *mut VdkTraceEntry,
    max_traces_out: usize,
    out_report: *mut VdkThinkReport,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (
            remote,
            brain,
            state_version,
            raw_or_features,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
        );
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        reset_think_report(out_report)?;
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        // SAFETY: caller contract on every buffer.
        let rows = unsafe {
            think_rows(
                raw_or_features,
                candidates,
                batch_rows as usize,
                out_decisions,
                out_traces,
                max_traces_out,
                ptr::null(),
            )?
        };
        let (rep, n) = r
            .think_gpu(
                RemoteBrain::from_id(brain),
                state_version,
                rows.raw,
                rows.cands,
                rows.decs,
                rows.traces,
            )
            .map_err(map_remote)?;
        // SAFETY: NULL or valid by contract (alignment checked above).
        unsafe { write_think_report(out_report, &rep, n) };
        Ok(())
    });
}

/// `vdk_thinker_think_life` in the host: `vdk_remote_think_cpu` on the
/// life path against life table `life` (`vdk_remote_life_create`).
/// `residents[r]` is row `r`'s resident, `pulse` the game's sim pulse. Same
/// ids, scores and traces as in-process on the same table history.
///
/// # Safety
/// As `vdk_remote_think_cpu`; `residents` valid for `batch_rows` reads.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vdk_remote_think_cpu_life(
    remote: *mut VdkRemote,
    brain: u32,
    life: u32,
    residents: *const u32,
    pulse: u64,
    state_version: u64,
    raw_or_features: VdkTensorView,
    candidates: *const VdkNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut VdkDecision,
    out_traces: *mut VdkTraceEntry,
    max_traces_out: usize,
    out_report: *mut VdkThinkReport,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (
            remote,
            brain,
            life,
            residents,
            pulse,
            state_version,
            raw_or_features,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
        );
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        reset_think_report(out_report)?;
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if residents.is_null() {
            return Err(fail(VdkStatus::NullPointer, "residents is NULL"));
        }
        // SAFETY: caller contract on every buffer.
        let rows = unsafe {
            think_rows(
                raw_or_features,
                candidates,
                batch_rows as usize,
                out_decisions,
                out_traces,
                max_traces_out,
                residents,
            )?
        };
        let (rep, n) = r
            .think_life(
                RemoteBrain::from_id(brain),
                RemoteLife::from_id(life),
                rows.residents,
                pulse,
                state_version,
                rows.raw,
                rows.cands,
                rows.decs,
                rows.traces,
            )
            .map_err(map_remote)?;
        // SAFETY: NULL or valid by contract (alignment checked above).
        unsafe { write_think_report(out_report, &rep, n) };
        Ok(())
    });
}

/// `vdk_thinker_think_budget` through the host: walk `crowd` over its
/// population (`candidates` and `decisions` hold `population` rows,
/// `raw_or_features` `population * stride` floats), deciding as many NPCs as
/// fit `budget_ns` (or exactly the crowd's fixed rows) in chunks of at most
/// the brain's `max_batch`, each one `vdk_remote_think_cpu`. The time
/// measured is the game's: the round trips included. Traces of all chunks
/// are written to `out_traces` in row order (`trace_count` says how many).
/// Feed `*out_report` to `vdk_budget_apply`. Same decisions as the in-process
/// filler in fixed-rows mode. Allocates nothing on success.
///
/// # Safety
/// `remote` and `crowd` live and not aliased during the call; buffers as
/// `vdk_remote_think_cpu` with `population` for `batch_rows`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vdk_remote_think_budget(
    remote: *mut VdkRemote,
    brain: u32,
    crowd: *mut VdkCrowd,
    budget_ns: u64,
    state_version: u64,
    raw_or_features: VdkTensorView,
    candidates: *const VdkNpcCandidates,
    decisions: *mut VdkDecision,
    out_traces: *mut VdkTraceEntry,
    max_traces_out: usize,
    out_report: *mut VdkBudgetReport,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (
            remote,
            brain,
            crowd,
            budget_ns,
            state_version,
            raw_or_features,
            candidates,
            decisions,
            out_traces,
            max_traces_out,
            out_report,
        );
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(VdkStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(VdkBudgetReport::default()) };
        }
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let cr = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(VdkStatus::NullPointer, "crowd is NULL"))?;
        let pop = cr.inner.population() as usize;
        // SAFETY: caller contract on every buffer.
        let rows = unsafe {
            think_rows(
                raw_or_features,
                candidates,
                pop,
                decisions,
                out_traces,
                max_traces_out,
                ptr::null(),
            )?
        };
        let rep = r
            .think_budget(
                RemoteBrain::from_id(brain),
                &mut cr.inner,
                budget_ns,
                state_version,
                rows.raw,
                rows.cands,
                rows.decs,
                rows.traces,
            )
            .map_err(map_remote)?;
        if !out_report.is_null() {
            // SAFETY: non-null, aligned and writable by contract; same
            // `#[repr(C)]` layout (const-asserted in lib.rs).
            unsafe { out_report.cast::<verdikt_core::BudgetReport>().write(rep) };
        }
        Ok(())
    });
}

/// Create a life table of `max_residents` residents in the host
/// (`vdk_life_create` there). Init-time call. Independent of the brain slots,
/// like `VdkLife` is of a brain: a hot-swapped brain keeps thinking against
/// the same residents. Re-created empty by `vdk_remote_respawn`.
///
/// # Safety
/// `remote` live; `out_life` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_life_create(
    remote: *mut VdkRemote,
    max_residents: u32,
    out_life: *mut u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, max_residents, out_life);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if out_life.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out_life is NULL"));
        }
        let l = r.life_create(max_residents).map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_life, l.id()) }
    });
}

/// Free a life table in the host. Init-time call.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_life_destroy(remote: *mut VdkRemote, life: u32) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, life);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.life_destroy(RemoteLife::from_id(life))
            .map_err(map_remote)
    });
}

/// `vdk_life_push_event` in the host: one small request, answered before it
/// returns. Allocates nothing on success.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_life_push_event(
    remote: *mut VdkRemote,
    life: u32,
    resident: u32,
    event_id: u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, life, resident, event_id);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.life_push_event(RemoteLife::from_id(life), resident, event_id)
            .map_err(map_remote)
    });
}

/// `vdk_life_clear` in the host.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_life_clear(
    remote: *mut VdkRemote,
    life: u32,
    resident: u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, life, resident);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.life_clear(RemoteLife::from_id(life), resident)
            .map_err(map_remote)
    });
}

/// `vdk_life_info` in the host: the resident's snapshot into `*out`.
///
/// # Safety
/// `remote` live; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_life_info(
    remote: *mut VdkRemote,
    life: u32,
    resident: u32,
    out: *mut VdkResidentInfo,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, life, resident, out);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if out.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(VdkStatus::InvalidArgument, "out is misaligned"));
        }
        let i = r
            .life_info(RemoteLife::from_id(life), resident)
            .map_err(map_remote)?;
        let o = VdkResidentInfo {
            goal_id: i.goal_id,
            goal_target_id: i.goal_target_id,
            plan: i.plan,
            plan_step: i.plan_step,
            interrupted: i.interrupted,
            progress: i.progress,
            pulses_on_goal: i.pulses_on_goal,
            deadline_pulse: i.deadline_pulse,
            memory: i.memory,
            memory_len: i.memory_len,
            reserved: 0,
        };
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out.write(o) };
        Ok(())
    });
}

/// Hot-swap slots through the host (`vdk_slots_create` + the host): load the
/// live pair from files into a host brain slot sized by `max_batch`,
/// `max_trace` and `threads` (as `vdk_remote_brain_load_file`) and
/// keep a copy here with the held-out replay rows for the stage check. The
/// game thinks with `vdk_remote_slots_live`. Init-time call.
///
/// # Safety
/// `remote` live; paths NUL-terminated; `replay_raw` valid for its `len`
/// float reads; `replay` valid for `replay_rows` reads; `out` valid for a
/// pointer write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vdk_remote_slots_create(
    remote: *mut VdkRemote,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    replay_raw: VdkTensorView,
    row_stride: usize,
    replay: *const VdkNpcCandidates,
    replay_rows: u32,
    max_batch: u32,
    max_trace: u32,
    threads: u32,
    out: *mut *mut VdkRemoteSlots,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (
            remote,
            brain_path,
            adapter_path,
            replay_raw,
            row_stride,
            replay,
            replay_rows,
            max_batch,
            max_trace,
            threads,
            out,
        );
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        if out.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if brain_path.is_null() || adapter_path.is_null() {
            return Err(fail(
                VdkStatus::NullPointer,
                "brain_path or adapter_path is NULL",
            ));
        }
        if replay.is_null() {
            return Err(fail(VdkStatus::NullPointer, "replay is NULL"));
        }
        if !replay.is_aligned() {
            return Err(fail(VdkStatus::InvalidArgument, "replay is misaligned"));
        }
        if replay_rows == 0 || replay_rows > verdikt_core::MAX_THINKER_BATCH {
            return Err(fail(
                VdkStatus::InvalidArgument,
                "replay_rows must be 1..=16777216",
            ));
        }
        let brain = read_text(brain_path, "brain")?;
        let adapter = read_text(adapter_path, "adapter")?;
        let one = [replay_raw];
        // SAFETY: valid 1-element stack array; caller contract on the view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        // SAFETY: non-null, aligned and valid for `replay_rows` reads by
        // contract; identical `#[repr(C)]` layout.
        let cands = unsafe {
            std::slice::from_raw_parts(replay.cast::<NpcCandidates>(), replay_rows as usize)
        };
        let inner = RemoteSlots::new(
            r,
            &brain,
            &adapter,
            ins[0],
            row_stride,
            cands,
            &RemoteBrainOptions {
                max_batch,
                max_trace,
                threads,
                gpu_rows: 0,
            },
        )
        .map_err(map_remote)?;
        let h = Box::into_raw(Box::new(VdkRemoteSlots { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// Free the slots. With a live `remote`, both host brain slots are unloaded
/// first (init-time call) and an unload failure is returned (the slots are
/// freed either way); with `remote` NULL only the local copy is freed (after
/// the remote handle is gone). NULL `slots` is a no-op.
///
/// # Safety
/// `slots` must be NULL or a handle from `vdk_remote_slots_create` not freed
/// before; `remote` NULL or the live handle the slots were created on.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_slots_destroy(
    remote: *mut VdkRemote,
    slots: *mut VdkRemoteSlots,
) -> VdkStatus {
    if slots.is_null() {
        return VdkStatus::Ok;
    }
    #[cfg(not(feature = "remote"))]
    {
        let _ = remote;
        // SAFETY: created by `Box::into_raw` in `vdk_remote_slots_create`.
        drop(unsafe { Box::from_raw(slots) });
        return VdkStatus::Ok;
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: created by `Box::into_raw` in `vdk_remote_slots_create`.
        let s = unsafe { Box::from_raw(slots) };
        if !remote.is_null() {
            // SAFETY: live by contract.
            let r = unsafe { &mut (*remote).inner };
            s.inner.unload(r).map_err(map_remote)?;
        }
        Ok(())
    });
}

/// `vdk_slots_stage_files` through the host: check the new pair against the
/// live one here (compatibility, held-out replay) and, if it passes, load it
/// into the host's inactive slot. Off the tick and off the pulse. On any
/// error nothing is staged and the live slot is untouched.
///
/// # Safety
/// `remote` and `slots` live; paths NUL-terminated; `out_report` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_slots_stage_files(
    remote: *mut VdkRemote,
    slots: *mut VdkRemoteSlots,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    out_report: *mut VdkStageReport,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, slots, brain_path, adapter_path, out_report);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(VdkStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(VdkStageReport::default()) };
        }
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(VdkStatus::NullPointer, "slots is NULL"))?;
        if brain_path.is_null() || adapter_path.is_null() {
            return Err(fail(
                VdkStatus::NullPointer,
                "brain_path or adapter_path is NULL",
            ));
        }
        let brain = read_text(brain_path, "brain")?;
        let adapter = read_text(adapter_path, "adapter")?;
        let rep = s
            .inner
            .stage_text(r, &brain, &adapter)
            .map_err(map_remote)?;
        if !out_report.is_null() {
            // SAFETY: as above.
            unsafe {
                out_report.write(VdkStageReport {
                    reserved_tail: Default::default(),
                    replay_rows: rep.replay_rows,
                    changed_rows: rep.changed_rows,
                    brain_version: rep.brain_version,
                    reserved: 0,
                })
            };
        }
        Ok(())
    });
}

/// `vdk_slots_flip` through the host: at a pulse boundary, make the staged
/// pair live. `*out_flipped` is 1 if it flipped, 0 if nothing was staged.
/// Sends nothing; allocates nothing.
///
/// # Safety
/// `slots` live; `out_flipped` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_slots_flip(
    slots: *mut VdkRemoteSlots,
    out_flipped: *mut u32,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (slots, out_flipped);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(VdkStatus::NullPointer, "slots is NULL"))?;
        let f = s.inner.flip();
        if !out_flipped.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { write_out(out_flipped, u32::from(f))? };
        }
        Ok(())
    });
}

/// The host brain slot the game thinks with (changes at every flip) and the
/// number of flips so far.
///
/// # Safety
/// `slots` live; `out_brain` valid for a write; `out_generation` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn vdk_remote_slots_live(
    slots: *const VdkRemoteSlots,
    out_brain: *mut u32,
    out_generation: *mut u64,
) -> VdkStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (slots, out_brain, out_generation);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { slots.as_ref() }
            .ok_or_else(|| fail(VdkStatus::NullPointer, "slots is NULL"))?;
        if out_brain.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out_brain is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { write_out(out_brain, s.inner.live().id())? };
        if !out_generation.is_null() {
            // SAFETY: as above.
            unsafe { write_out(out_generation, s.inner.generation())? };
        }
        Ok(())
    });
}

/// The validated row buffers of one remote think call.
#[cfg(feature = "remote")]
struct ThinkRows<'a> {
    raw: &'a [f32],
    cands: &'a [NpcCandidates],
    decs: &'a mut [Decision],
    traces: &'a mut [TraceEntry],
    residents: &'a [u32],
}

#[cfg(feature = "remote")]
/// Check NULLs, alignment, overflow and overlap of a think call's buffers
/// and turn them into slices. `residents` NULL = no life path.
///
/// # Safety
/// Caller contract of `vdk_remote_think_cpu` (and `residents` valid for
/// `rows` reads when not NULL).
unsafe fn think_rows<'a>(
    raw_or_features: VdkTensorView,
    candidates: *const VdkNpcCandidates,
    rows: usize,
    out_decisions: *mut VdkDecision,
    out_traces: *mut VdkTraceEntry,
    max_traces_out: usize,
    residents: *const u32,
) -> Result<ThinkRows<'a>, VdkStatus> {
    if candidates.is_null() || out_decisions.is_null() {
        return Err(fail(
            VdkStatus::NullPointer,
            "candidates or out_decisions is NULL",
        ));
    }
    if !candidates.is_aligned() || !out_decisions.is_aligned() || !residents.is_aligned() {
        return Err(fail(VdkStatus::InvalidArgument, "row buffer is misaligned"));
    }
    if max_traces_out > 0 {
        if out_traces.is_null() {
            return Err(fail(VdkStatus::NullPointer, "out_traces is NULL"));
        }
        if !out_traces.is_aligned() {
            return Err(fail(VdkStatus::InvalidArgument, "out_traces is misaligned"));
        }
    }
    if rows == 0 {
        return Err(fail(VdkStatus::ShapeMismatch, "batch_rows must be >= 1"));
    }
    let pair = [raw_or_features];
    // SAFETY: 1-element stack array; caller contract on the views.
    let ins = unsafe { bind_inputs(pair.as_ptr(), 1)? };
    let words = |n: usize, size: usize| n.checked_mul(size / 4);
    let overflow = || fail(VdkStatus::InvalidArgument, "batch_rows overflow");
    let cand_r = byte_range(
        candidates as usize,
        words(rows, std::mem::size_of::<VdkNpcCandidates>()).ok_or_else(overflow)?,
    )?;
    let dec_r = byte_range(
        out_decisions as usize,
        words(rows, std::mem::size_of::<VdkDecision>()).ok_or_else(overflow)?,
    )?;
    let raw_r = byte_range(ins[0].as_ptr() as usize, ins[0].len())?;
    let mut ins_r = [cand_r, raw_r, (0, 0), (0, 0)];
    let mut n_in = 2;
    if !residents.is_null() {
        ins_r[n_in] = byte_range(residents as usize, rows)?;
        n_in += 1;
    }
    let mut outs = no_overlap(dec_r, &ins_r[..n_in]);
    if max_traces_out > 0 {
        let tr = byte_range(
            out_traces as usize,
            words(max_traces_out, std::mem::size_of::<VdkTraceEntry>())
                .ok_or_else(|| fail(VdkStatus::InvalidArgument, "max_traces_out overflow"))?,
        )?;
        ins_r[n_in] = dec_r;
        n_in += 1;
        outs = outs && no_overlap(tr, &ins_r[..n_in]);
    }
    if !outs {
        return Err(fail(
            VdkStatus::InvalidArgument,
            "an output buffer overlaps an input",
        ));
    }
    // SAFETY: non-null, aligned, non-overlapping and valid by contract; the
    // Ekt* row types have the same `#[repr(C)]` layout as the core types
    // (const-asserted in lib.rs).
    let cands = unsafe { std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), rows) };
    let decs = unsafe { std::slice::from_raw_parts_mut(out_decisions.cast::<Decision>(), rows) };
    let traces: &mut [TraceEntry] = if max_traces_out == 0 {
        &mut []
    } else {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(out_traces.cast::<TraceEntry>(), max_traces_out) }
    };
    let residents: &[u32] = if residents.is_null() {
        &[]
    } else {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(residents, rows) }
    };
    Ok(ThinkRows {
        raw: ins[0],
        cands,
        decs,
        traces,
        residents,
    })
}

/// Check that `out_report` is NULL or aligned, and zero it.
#[cfg(feature = "remote")]
fn reset_think_report(out_report: *mut VdkThinkReport) -> Result<(), VdkStatus> {
    if !out_report.is_null() {
        if !out_report.is_aligned() {
            return Err(fail(VdkStatus::InvalidArgument, "out_report is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out_report.write(VdkThinkReport::default()) };
    }
    Ok(())
}

#[cfg(feature = "remote")]
/// Write a think report with `n` traces copied back.
///
/// # Safety
/// `out_report` NULL or aligned and valid for a write.
unsafe fn write_think_report(
    out_report: *mut VdkThinkReport,
    rep: &verdikt_core::ThinkReport,
    n: usize,
) {
    if out_report.is_null() {
        return;
    }
    let o = VdkThinkReport {
        reserved_tail: Default::default(),
        rows_processed: rep.rows_processed,
        rows_failed: rep.rows_failed,
        rows_no_legal: rep.rows_no_legal,
        trace_count: n as u32,
        used_gpu: rep.used_gpu,
        reserved: 0,
        measured_cpu_ns: rep.measured_cpu_ns,
        state_version: rep.state_version,
    };
    // SAFETY: non-null and writable by contract.
    unsafe { out_report.write(o) };
}

/// `true` when `out` overlaps none of `ins`.
#[cfg(feature = "remote")]
fn no_overlap(out: (usize, usize), ins: &[(usize, usize)]) -> bool {
    ins.iter().all(|&i| !overlaps(out, i))
}
