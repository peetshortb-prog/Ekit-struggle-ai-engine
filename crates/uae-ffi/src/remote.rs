//! Out-of-process mode (ABI 5): the GPU engine lives in a `uae-host` helper
//! process; these functions talk to it through fixed shared memory.
//!
//! * `uae_remote_create` / `uae_remote_plan_create` / `uae_remote_respawn`
//!   are init-time calls and may block (bounded by the timeouts in
//!   `UaeRemoteOptions`).
//! * `uae_remote_submit` / `uae_remote_poll` / `uae_remote_read` /
//!   `uae_remote_check` never wait for the host and allocate nothing on
//!   success. One job is in flight at a time.
//! * If the host crashes, hangs (no heartbeat) or is killed, every call
//!   returns `UAE_STATUS_HOST_LOST` until `uae_remote_respawn`, which starts a
//!   new host and re-creates every plan (plan ids stay valid; tickets from
//!   before the respawn return `UAE_STATUS_INVALID_TICKET`).
//! * `uae_remote_brain_load_file` parses a text brain (and adapter) in the
//!   host at load; `uae_remote_think_cpu` runs the same CPU thinker as
//!   `uae_thinker_think_cpu` in the host and waits for its answer (bounded by
//!   `request_timeout_ns`). Same file, same ids. Brains are re-loaded by
//!   `uae_remote_respawn`. (ABI 7)
//! * The whole pulse through the host (protocol 5): the host's thinker runs
//!   on worker threads of the helper process (`uae_remote_brain_load_file_threaded`;
//!   the game process spawns none), life tables live in the host
//!   (`uae_remote_life_*`, `uae_remote_think_cpu_life`), the crowd filler
//!   walks a `UaeCrowd` over the wire (`uae_remote_think_budget`) and a brain
//!   is hot-swapped with `uae_remote_slots_*`. Squads, replay logs and
//!   `uae_budget_apply` work on the decisions the game holds, so they are the
//!   in-process functions. After a host loss and `uae_remote_respawn` a life
//!   table comes back empty: residents start with no goal and no memory.
//! * Destroying the handle stops and reaps the host and deletes the shared
//!   file. The in-process API is unaffected.

use std::ffi::{c_char, CStr};
use std::path::PathBuf;
use std::ptr;
use std::time::Duration;

#[cfg(feature = "remote")]
use uae_core::gpu::{MatmulKernel, RingConfig};
#[cfg(feature = "remote")]
use uae_core::{Decision, NpcCandidates, TraceEntry};
#[cfg(feature = "remote")]
use uae_remote::proto::code;
#[cfg(feature = "remote")]
use uae_remote::{
    GpuMode, PrepareOpts, RemoteBrain, RemoteBrainOptions, RemoteEngine, RemoteError, RemoteLife,
    RemoteOptions, RemotePlan, RemoteSlots, RemoteTicket,
};

#[cfg(feature = "remote")]
use super::{
    bind_inputs, bind_outputs, byte_range, overlaps, set_last_error, slice_options, write_out,
};
use super::{
    fail, guard, UaeBudgetReport, UaeCrowd, UaeDecision, UaeEngineOptions, UaeGraph,
    UaeNpcCandidates, UaeResidentInfo, UaeRingConfig, UaeSliceOptions, UaeStageReport, UaeStatus,
    UaeTensorView, UaeTensorViewMut, UaeThinkReport, UaeTraceEntry, UAE_REMOTE_GPU_OFF,
    UAE_REMOTE_GPU_OPTIONAL, UAE_REMOTE_GPU_REQUIRED,
};

/// The status every `uae_remote_*` entry point returns in a build without
/// the `remote` cargo feature: the header and the symbols are the same, only
/// the helper process is missing.
#[cfg(not(feature = "remote"))]
fn not_built_remote() -> UaeStatus {
    fail(
        UaeStatus::HostSpawnFailed,
        "this uae_ffi was built without the helper process (cargo feature `remote`)",
    )
}

/// Opaque handle to a helper-process engine.
pub struct UaeRemote {
    #[cfg(feature = "remote")]
    inner: RemoteEngine,
}

/// Opaque hot-swap slots of a brain in the host (ABI 8, protocol 5).
pub struct UaeRemoteSlots {
    #[cfg(feature = "remote")]
    inner: RemoteSlots,
}

/// Settings for `uae_remote_create`. Fill with `uae_remote_options_default`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UaeRemoteOptions {
    /// Ring of the host's engine.
    pub ring: UaeRingConfig,
    /// Engine options of the host's engine.
    pub engine: UaeEngineOptions,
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
    /// NUL-terminated path of the `uae-host` executable, or NULL for
    /// `$UAE_HOST_PATH`, else `uae-host` next to the executable or in its
    /// parent directory.
    pub host_path: *const c_char,
    /// `UAE_REMOTE_GPU_REQUIRED` (0, the default: no adapter fails
    /// `uae_remote_create` with `UAE_STATUS_NO_ADAPTER`),
    /// `UAE_REMOTE_GPU_OPTIONAL` (1: use the GPU if there is one) or
    /// `UAE_REMOTE_GPU_OFF` (2: never touch it). Without a GPU the helper
    /// serves the CPU thinker, life, hot-swap and the budget filler; plans,
    /// jobs and GPU brains answer `UAE_STATUS_NO_ADAPTER`;
    /// `uae_remote_has_gpu` says which. (ABI 9)
    pub gpu_mode: u32,
}

#[cfg(feature = "remote")]
fn map_remote(e: RemoteError) -> UaeStatus {
    set_last_error(&e.to_string());
    match e {
        RemoteError::HostLost(_) => UaeStatus::HostLost,
        RemoteError::Busy => UaeStatus::Busy,
        RemoteError::NotReady => UaeStatus::NotReady,
        RemoteError::InvalidTicket => UaeStatus::InvalidTicket,
        RemoteError::InvalidArgument(_) => UaeStatus::InvalidArgument,
        RemoteError::Shape(_) => UaeStatus::ShapeMismatch,
        RemoteError::Spawn(_) => UaeStatus::HostSpawnFailed,
        RemoteError::Protocol(_) => UaeStatus::ProtocolError,
        RemoteError::Host { code: c, .. } => match c {
            code::SHAPE => UaeStatus::ShapeMismatch,
            code::CAPACITY => UaeStatus::CapacityExceeded,
            code::INVALID_ARGUMENT
            | code::UNKNOWN_PLAN
            | code::UNKNOWN_BRAIN
            | code::UNKNOWN_LIFE => UaeStatus::InvalidArgument,
            code::NO_ADAPTER => UaeStatus::NoAdapter,
            code::DEVICE => UaeStatus::DeviceError,
            code::BUSY => UaeStatus::Busy,
            code::NOT_READY => UaeStatus::NotReady,
            code::STALE => UaeStatus::InvalidTicket,
            _ => UaeStatus::ProtocolError,
        },
    }
}

#[cfg(feature = "remote")]
fn defaults() -> UaeRemoteOptions {
    let o = RemoteOptions::default();
    let ns = |d: Duration| d.as_nanos().min(u64::MAX as u128) as u64;
    UaeRemoteOptions {
        ring: UaeRingConfig {
            frames_in_flight: o.ring.frames_in_flight,
            max_dispatches: o.ring.max_dispatches,
            arena_bytes: o.ring.arena_bytes,
            upload_bytes: o.ring.upload_bytes,
            readback_bytes: o.ring.readback_bytes,
        },
        engine: UaeEngineOptions::default(),
        data_bytes: o.data_bytes as u64,
        tick_budget_ns: ns(o.tick_budget),
        startup_timeout_ns: ns(o.startup_timeout),
        request_timeout_ns: ns(o.request_timeout),
        heartbeat_timeout_ns: ns(o.heartbeat_timeout),
        host_path: ptr::null(),
        gpu_mode: UAE_REMOTE_GPU_REQUIRED,
    }
}

/// Fill `out` with the defaults (16 MiB data region, 1 ms tick budget, 60 s
/// startup/request timeouts, 3 s heartbeat timeout, default ring).
///
/// # Safety
/// `out` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_options_default(out: *mut UaeRemoteOptions) -> UaeStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = out;
        return not_built_remote();
    }
    // SAFETY: forwarded caller contract.
    #[cfg(feature = "remote")]
    return guard(|| unsafe { write_out(out, defaults()) });
}

/// Start a `uae-host` helper process and create its engine. Blocks until the
/// host is ready or `startup_timeout_ns` passes. `options` may be NULL for
/// the defaults. Errors: `UAE_STATUS_HOST_SPAWN_FAILED` (executable not
/// found or not startable), `UAE_STATUS_NO_ADAPTER`, `UAE_STATUS_HOST_LOST`
/// (the host died or timed out during start-up).
///
/// # Safety
/// `options` must be NULL or valid (with `host_path` NULL or a valid C
/// string); `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_create(
    options: *const UaeRemoteOptions,
    out: *mut *mut UaeRemote,
) -> UaeStatus {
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
        if o.engine.reserved != 0 {
            return Err(fail(UaeStatus::InvalidArgument, "reserved must be 0"));
        }
        let gpu = match o.gpu_mode {
            UAE_REMOTE_GPU_REQUIRED => GpuMode::Required,
            UAE_REMOTE_GPU_OPTIONAL => GpuMode::Optional,
            UAE_REMOTE_GPU_OFF => GpuMode::Off,
            _ => {
                return Err(fail(
                    UaeStatus::InvalidArgument,
                    "gpu_mode must be 0, 1 or 2",
                ))
            }
        };
        let data_bytes = usize::try_from(o.data_bytes)
            .map_err(|_| fail(UaeStatus::InvalidArgument, "data_bytes too large"))?;
        let host_path = if o.host_path.is_null() {
            None
        } else {
            // SAFETY: non-null, NUL-terminated by contract.
            let s = unsafe { CStr::from_ptr(o.host_path) };
            let s = s
                .to_str()
                .map_err(|_| fail(UaeStatus::InvalidArgument, "host_path is not UTF-8"))?;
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
        let h = Box::into_raw(Box::new(UaeRemote { inner }));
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
pub unsafe extern "C" fn uae_remote_destroy(remote: *mut UaeRemote) {
    if remote.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: from Box::into_raw in uae_remote_create; released once.
        drop(unsafe { Box::from_raw(remote) });
    }));
}

/// # Safety
/// `remote` must be NULL or a live handle.
#[cfg(feature = "remote")]
unsafe fn handle<'a>(remote: *mut UaeRemote) -> Result<&'a mut RemoteEngine, UaeStatus> {
    if remote.is_null() {
        return Err(fail(UaeStatus::NullPointer, "remote is NULL"));
    }
    // SAFETY: live and not aliased during the call (caller contract).
    Ok(unsafe { &mut (*remote).inner })
}

/// Compile `graph` in the host (tiled matmul). `slice` NULL and `cap_ns` 0:
/// one dispatch per op; `slice` set and `cap_ns` 0: sliced under the default
/// 2 ms dispatch cap; `cap_ns` > 0: capped (see `uae_plan_create_capped`).
/// Init-time call: blocks up to `request_timeout_ns`. The graph may be
/// destroyed afterwards; the plan id stays valid across respawns.
///
/// # Safety
/// `remote` and `graph` live handles; `slice` NULL or valid; `out_plan`
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_plan_create(
    remote: *mut UaeRemote,
    graph: *const UaeGraph,
    slice: *const UaeSliceOptions,
    cap_ns: u64,
    out_plan: *mut u32,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "graph is NULL"));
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

/// Free a plan in the host (init-time call). `UAE_STATUS_BUSY` while a job of
/// it is in flight.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_plan_destroy(remote: *mut UaeRemote, plan: u32) -> UaeStatus {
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
/// `UAE_STATUS_BUSY` if a job is still unread. `*out_ticket` is never 0.
///
/// # Safety
/// `remote` live; `inputs` as for `uae_plan_run`; `out_ticket` valid.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_submit(
    remote: *mut UaeRemote,
    plan: u32,
    inputs: *const UaeTensorView,
    n_inputs: usize,
    out_ticket: *mut u64,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "out_ticket is NULL"));
        }
        // SAFETY: caller contract (same as uae_plan_run).
        let ins = unsafe { bind_inputs(inputs, n_inputs)? };
        let t = r
            .submit(RemotePlan::from_id(plan), &ins[..n_inputs])
            .map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_ticket, t.raw()) }
    });
}

/// Non-blocking: `*out_ready` = 1 when the job can be read. Returns
/// `UAE_STATUS_HOST_LOST` if the host died or hung, or the job's error.
///
/// # Safety
/// `remote` live; `out_ready` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_poll(
    remote: *mut UaeRemote,
    ticket: u64,
    out_ready: *mut i32,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "out_ready is NULL"));
        }
        let ready = r.poll(RemoteTicket::from_raw(ticket)).map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_ready, ready as i32) }
    });
}

/// Copy a finished job's outputs and retire the ticket. Never waits:
/// `UAE_STATUS_NOT_READY` if unfinished.
///
/// # Safety
/// `remote` live; `outputs` as for `uae_plan_run`.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_read(
    remote: *mut UaeRemote,
    plan: u32,
    ticket: u64,
    outputs: *const UaeTensorViewMut,
    n_outputs: usize,
) -> UaeStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, plan, ticket, outputs, n_outputs);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        // SAFETY: caller contract (same as uae_plan_run).
        let mut outs = unsafe { bind_outputs(outputs, n_outputs)? };
        r.read(
            RemotePlan::from_id(plan),
            RemoteTicket::from_raw(ticket),
            &mut outs[..n_outputs],
        )
        .map_err(map_remote)
    });
}

/// Non-blocking health check: `UAE_STATUS_OK` or `UAE_STATUS_HOST_LOST`.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_check(remote: *mut UaeRemote) -> UaeStatus {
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
/// `0`: the helper runs CPU-only. (ABI 9)
///
/// # Safety
/// `remote` live; `out_has_gpu` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_has_gpu(
    remote: *mut UaeRemote,
    out_has_gpu: *mut u32,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "out_has_gpu is NULL"));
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
pub unsafe extern "C" fn uae_remote_respawn(remote: *mut UaeRemote) -> UaeStatus {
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
pub unsafe extern "C" fn uae_remote_kill_host(remote: *mut UaeRemote) -> UaeStatus {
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
fn read_text(path: *const c_char, what: &str) -> Result<String, UaeStatus> {
    // SAFETY: non-null checked by callers; valid C string by contract.
    let p = unsafe { CStr::from_ptr(path) }
        .to_str()
        .map_err(|_| fail(UaeStatus::InvalidArgument, "path is not UTF-8"))?;
    std::fs::read_to_string(p).map_err(|e| {
        fail(
            UaeStatus::InvalidArgument,
            &format!("cannot read {what} file: {e}"),
        )
    })
}

/// Load a readable utility text brain (and, if `adapter_path` is not NULL, its
/// observation adapter) into the host, and size the host's CPU thinker for
/// `max_batch` rows and `max_trace` sampled traces. Both files are parsed and
/// checked here and in the host; a bad file returns
/// `UAE_STATUS_INVALID_ARGUMENT` with the plain, line-numbered message in
/// `uae_last_error_message`. `UAE_STATUS_INVALID_ARGUMENT` also when the rows
/// do not fit `data_bytes`. Init-time call. `*out_brain` stays valid across
/// `uae_remote_respawn`. (ABI 7)
///
/// # Safety
/// `remote` live; `brain_path` a valid C string; `adapter_path` NULL or a
/// valid C string; `out_brain` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_brain_load_file(
    remote: *mut UaeRemote,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    max_batch: u32,
    max_trace: u32,
    out_brain: *mut u32,
) -> UaeStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (
            remote,
            brain_path,
            adapter_path,
            max_batch,
            max_trace,
            out_brain,
        );
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if brain_path.is_null() {
            return Err(fail(UaeStatus::NullPointer, "brain_path is NULL"));
        }
        if out_brain.is_null() {
            return Err(fail(UaeStatus::NullPointer, "out_brain is NULL"));
        }
        let brain = read_text(brain_path, "brain")?;
        let adapter = if adapter_path.is_null() {
            None
        } else {
            Some(read_text(adapter_path, "adapter")?)
        };
        let b = r
            .load_brain(&brain, adapter.as_deref(), max_batch, max_trace)
            .map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_brain, b.id()) }
    });
}

/// `uae_remote_brain_load_file` with the host thinker's worker threads:
/// `threads` 1 = single-threaded, 0 = one per core of the host machine, n =
/// n (capped like `uae_thinker_create_threaded`). The threads live in the
/// helper process, so a game whose engine forbids libraries from spawning
/// threads in the tick still gets a multi-core thinker. Same ids, scores and
/// traces as one thread. (ABI 8, protocol 5)
///
/// # Safety
/// As `uae_remote_brain_load_file`.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_brain_load_file_threaded(
    remote: *mut UaeRemote,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    max_batch: u32,
    max_trace: u32,
    threads: u32,
    out_brain: *mut u32,
) -> UaeStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (
            remote,
            brain_path,
            adapter_path,
            max_batch,
            max_trace,
            threads,
            out_brain,
        );
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if brain_path.is_null() {
            return Err(fail(UaeStatus::NullPointer, "brain_path is NULL"));
        }
        if out_brain.is_null() {
            return Err(fail(UaeStatus::NullPointer, "out_brain is NULL"));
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
                    gpu_rows: 0,
                },
            )
            .map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_brain, b.id()) }
    });
}

/// `uae_remote_brain_load_file_threaded` plus a GPU thinker in the host:
/// `gpu_rows` (`1..=max_batch`; `0` = none) prepares `uae_gpu_thinker_create`
/// there, so `uae_remote_think_gpu` runs the brain's layers on the host's GPU
/// with the same three ids. The helper owns the GPU; the game process never
/// touches it. (ABI 9, protocol 7)
///
/// # Safety
/// As `uae_remote_brain_load_file`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn uae_remote_brain_load_file_gpu(
    remote: *mut UaeRemote,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    max_batch: u32,
    max_trace: u32,
    threads: u32,
    gpu_rows: u32,
    out_brain: *mut u32,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "brain_path is NULL"));
        }
        if out_brain.is_null() {
            return Err(fail(UaeStatus::NullPointer, "out_brain is NULL"));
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

/// Threads the host's thinker runs `brain` on (`uae_thinker_threads` of the
/// host's thinker). (ABI 8)
///
/// # Safety
/// `remote` live; `out_threads` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_brain_threads(
    remote: *mut UaeRemote,
    brain: u32,
    out_threads: *mut u32,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "out_threads is NULL"));
        }
        let t = r
            .brain_threads(RemoteBrain::from_id(brain))
            .ok_or_else(|| fail(UaeStatus::InvalidArgument, "unknown remote brain"))?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_threads, t) }
    });
}

/// Free a brain in the host. Init-time call. (ABI 7)
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_brain_unload(remote: *mut UaeRemote, brain: u32) -> UaeStatus {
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

/// `uae_thinker_think_cpu` in the host: same arguments (the row stride and
/// adapter were fixed by `uae_remote_brain_load_file`), same ids, scores and
/// traces bit for bit. Stricter on buffers: `raw_or_features` must hold exactly
/// `batch_rows * stride` floats (in-process, a short buffer fails only the
/// missing rows). The client checks every returned decision is unchanged or
/// legal (verb unmasked, target and waypoint nominated or `UAE_NO_ID`), else
/// `UAE_STATUS_PROTOCOL_ERROR` and nothing is written. Waits for the host's answer, bounded by `request_timeout_ns`;
/// `UAE_STATUS_BUSY` while a GPU job is in flight; `UAE_STATUS_HOST_LOST` if
/// the host died. Allocates nothing on success. `out_decisions` is in/out.
/// Feed `*out_report` to `uae_decisions_apply`. (ABI 7)
///
/// # Safety
/// `remote` live; views valid for their `len` reads; `candidates` valid for
/// `batch_rows` reads; `out_decisions` valid for `batch_rows` reads/writes;
/// `out_traces` NULL (when `max_traces_out == 0`) or valid for
/// `max_traces_out` writes; `out_report` NULL or valid for a write. Output
/// buffers must not overlap any input.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn uae_remote_think_cpu(
    remote: *mut UaeRemote,
    brain: u32,
    state_version: u64,
    raw_or_features: UaeTensorView,
    candidates: *const UaeNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut UaeDecision,
    out_traces: *mut UaeTraceEntry,
    max_traces_out: usize,
    out_report: *mut UaeThinkReport,
) -> UaeStatus {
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

/// `uae_thinker_think_gpu` in the host: `uae_remote_think_cpu` with the brain's
/// layers on the host's GPU (the slot's GPU thinker from
/// `uae_remote_brain_load_file_gpu`, `batch_rows <= gpu_rows`), the same three
/// ids except where two verbs tie within GPU float noise; `used_gpu = 1`.
/// (ABI 9, protocol 7)
///
/// # Safety
/// As `uae_remote_think_cpu`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn uae_remote_think_gpu(
    remote: *mut UaeRemote,
    brain: u32,
    state_version: u64,
    raw_or_features: UaeTensorView,
    candidates: *const UaeNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut UaeDecision,
    out_traces: *mut UaeTraceEntry,
    max_traces_out: usize,
    out_report: *mut UaeThinkReport,
) -> UaeStatus {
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

/// `uae_thinker_think_life` in the host: `uae_remote_think_cpu` on the
/// life path against life table `life` (`uae_remote_life_create`).
/// `residents[r]` is row `r`'s resident, `pulse` the game's sim pulse. Same
/// ids, scores and traces as in-process on the same table history. (ABI 8,
/// protocol 5)
///
/// # Safety
/// As `uae_remote_think_cpu`; `residents` valid for `batch_rows` reads.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn uae_remote_think_cpu_life(
    remote: *mut UaeRemote,
    brain: u32,
    life: u32,
    residents: *const u32,
    pulse: u64,
    state_version: u64,
    raw_or_features: UaeTensorView,
    candidates: *const UaeNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut UaeDecision,
    out_traces: *mut UaeTraceEntry,
    max_traces_out: usize,
    out_report: *mut UaeThinkReport,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "residents is NULL"));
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

/// `uae_thinker_think_budget` through the host: walk `crowd` over its
/// population (`candidates` and `decisions` hold `population` rows,
/// `raw_or_features` `population * stride` floats), deciding as many NPCs as
/// fit `budget_ns` (or exactly the crowd's fixed rows) in chunks of at most
/// the brain's `max_batch`, each one `uae_remote_think_cpu`. The time
/// measured is the game's: the round trips included. Traces of all chunks
/// are written to `out_traces` in row order (`trace_count` says how many).
/// Feed `*out_report` to `uae_budget_apply`. Same decisions as the in-process
/// filler in fixed-rows mode. Allocates nothing on success. (ABI 8, protocol 5)
///
/// # Safety
/// `remote` and `crowd` live and not aliased during the call; buffers as
/// `uae_remote_think_cpu` with `population` for `batch_rows`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn uae_remote_think_budget(
    remote: *mut UaeRemote,
    brain: u32,
    crowd: *mut UaeCrowd,
    budget_ns: u64,
    state_version: u64,
    raw_or_features: UaeTensorView,
    candidates: *const UaeNpcCandidates,
    decisions: *mut UaeDecision,
    out_traces: *mut UaeTraceEntry,
    max_traces_out: usize,
    out_report: *mut UaeBudgetReport,
) -> UaeStatus {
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
                return Err(fail(UaeStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(UaeBudgetReport::default()) };
        }
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let cr = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "crowd is NULL"))?;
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
            unsafe { out_report.cast::<uae_core::BudgetReport>().write(rep) };
        }
        Ok(())
    });
}

/// Create a life table of `max_residents` residents in the host
/// (`uae_life_create` there). Init-time call. Independent of the brain slots,
/// like `UaeLife` is of a brain: a hot-swapped brain keeps thinking against
/// the same residents. Re-created empty by `uae_remote_respawn`. (ABI 8)
///
/// # Safety
/// `remote` live; `out_life` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_life_create(
    remote: *mut UaeRemote,
    max_residents: u32,
    out_life: *mut u32,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "out_life is NULL"));
        }
        let l = r.life_create(max_residents).map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_life, l.id()) }
    });
}

/// Free a life table in the host. Init-time call. (ABI 8)
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_life_destroy(remote: *mut UaeRemote, life: u32) -> UaeStatus {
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

/// `uae_life_push_event` in the host: one small request, answered before it
/// returns. Allocates nothing on success. (ABI 8)
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_life_push_event(
    remote: *mut UaeRemote,
    life: u32,
    resident: u32,
    event_id: u32,
) -> UaeStatus {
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

/// `uae_life_clear` in the host. (ABI 8)
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_life_clear(
    remote: *mut UaeRemote,
    life: u32,
    resident: u32,
) -> UaeStatus {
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

/// `uae_life_info` in the host: the resident's snapshot into `*out`. (ABI 8)
///
/// # Safety
/// `remote` live; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_life_info(
    remote: *mut UaeRemote,
    life: u32,
    resident: u32,
    out: *mut UaeResidentInfo,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(UaeStatus::InvalidArgument, "out is misaligned"));
        }
        let i = r
            .life_info(RemoteLife::from_id(life), resident)
            .map_err(map_remote)?;
        let o = UaeResidentInfo {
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

/// Hot-swap slots through the host (`uae_slots_create` + the host): load the
/// live pair from files into a host brain slot sized by `max_batch`,
/// `max_trace` and `threads` (as `uae_remote_brain_load_file_threaded`) and
/// keep a copy here with the held-out replay rows for the stage check. The
/// game thinks with `uae_remote_slots_live`. Init-time call. (ABI 8)
///
/// # Safety
/// `remote` live; paths NUL-terminated; `replay_raw` valid for its `len`
/// float reads; `replay` valid for `replay_rows` reads; `out` valid for a
/// pointer write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn uae_remote_slots_create(
    remote: *mut UaeRemote,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    replay_raw: UaeTensorView,
    row_stride: usize,
    replay: *const UaeNpcCandidates,
    replay_rows: u32,
    max_batch: u32,
    max_trace: u32,
    threads: u32,
    out: *mut *mut UaeRemoteSlots,
) -> UaeStatus {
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
            return Err(fail(UaeStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if brain_path.is_null() || adapter_path.is_null() {
            return Err(fail(
                UaeStatus::NullPointer,
                "brain_path or adapter_path is NULL",
            ));
        }
        if replay.is_null() {
            return Err(fail(UaeStatus::NullPointer, "replay is NULL"));
        }
        if !replay.is_aligned() {
            return Err(fail(UaeStatus::InvalidArgument, "replay is misaligned"));
        }
        if replay_rows == 0 || replay_rows > uae_core::MAX_THINKER_BATCH {
            return Err(fail(
                UaeStatus::InvalidArgument,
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
        let h = Box::into_raw(Box::new(UaeRemoteSlots { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// Free the slots. With a live `remote`, both host brain slots are unloaded
/// first (init-time call); with `remote` NULL only the local copy is freed
/// (after the remote handle is gone). NULL `slots` is a no-op. (ABI 8)
///
/// # Safety
/// `slots` must be NULL or a handle from `uae_remote_slots_create` not freed
/// before; `remote` NULL or the live handle the slots were created on.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_slots_destroy(
    remote: *mut UaeRemote,
    slots: *mut UaeRemoteSlots,
) {
    if slots.is_null() {
        return;
    }
    #[cfg(not(feature = "remote"))]
    {
        let _ = remote;
        // SAFETY: created by `Box::into_raw` in `uae_remote_slots_create`.
        drop(unsafe { Box::from_raw(slots) });
        return;
    }
    #[cfg(feature = "remote")]
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: created by `Box::into_raw` in `uae_remote_slots_create`.
        let s = unsafe { Box::from_raw(slots) };
        if !remote.is_null() {
            // SAFETY: live by contract.
            let r = unsafe { &mut (*remote).inner };
            if let Err(e) = s.inner.unload(r) {
                set_last_error(&e.to_string());
            }
        }
    }));
}

/// `uae_slots_stage_files` through the host: check the new pair against the
/// live one here (compatibility, held-out replay) and, if it passes, load it
/// into the host's inactive slot. Off the tick and off the pulse. On any
/// error nothing is staged and the live slot is untouched. (ABI 8)
///
/// # Safety
/// `remote` and `slots` live; paths NUL-terminated; `out_report` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_slots_stage_files(
    remote: *mut UaeRemote,
    slots: *mut UaeRemoteSlots,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    out_report: *mut UaeStageReport,
) -> UaeStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (remote, slots, brain_path, adapter_path, out_report);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(UaeStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(UaeStageReport::default()) };
        }
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "slots is NULL"))?;
        if brain_path.is_null() || adapter_path.is_null() {
            return Err(fail(
                UaeStatus::NullPointer,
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
                out_report.write(UaeStageReport {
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

/// `uae_slots_flip` through the host: at a pulse boundary, make the staged
/// pair live. `*out_flipped` is 1 if it flipped, 0 if nothing was staged.
/// Sends nothing; allocates nothing. (ABI 8)
///
/// # Safety
/// `slots` live; `out_flipped` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_slots_flip(
    slots: *mut UaeRemoteSlots,
    out_flipped: *mut u32,
) -> UaeStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (slots, out_flipped);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "slots is NULL"))?;
        let f = s.inner.flip();
        if !out_flipped.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { write_out(out_flipped, u32::from(f))? };
        }
        Ok(())
    });
}

/// The host brain slot the game thinks with (changes at every flip) and the
/// number of flips so far. (ABI 8)
///
/// # Safety
/// `slots` live; `out_brain` valid for a write; `out_generation` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_slots_live(
    slots: *const UaeRemoteSlots,
    out_brain: *mut u32,
    out_generation: *mut u64,
) -> UaeStatus {
    #[cfg(not(feature = "remote"))]
    {
        let _ = (slots, out_brain, out_generation);
        return not_built_remote();
    }
    #[cfg(feature = "remote")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { slots.as_ref() }
            .ok_or_else(|| fail(UaeStatus::NullPointer, "slots is NULL"))?;
        if out_brain.is_null() {
            return Err(fail(UaeStatus::NullPointer, "out_brain is NULL"));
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
/// Caller contract of `uae_remote_think_cpu` (and `residents` valid for
/// `rows` reads when not NULL).
unsafe fn think_rows<'a>(
    raw_or_features: UaeTensorView,
    candidates: *const UaeNpcCandidates,
    rows: usize,
    out_decisions: *mut UaeDecision,
    out_traces: *mut UaeTraceEntry,
    max_traces_out: usize,
    residents: *const u32,
) -> Result<ThinkRows<'a>, UaeStatus> {
    if candidates.is_null() || out_decisions.is_null() {
        return Err(fail(
            UaeStatus::NullPointer,
            "candidates or out_decisions is NULL",
        ));
    }
    if !candidates.is_aligned() || !out_decisions.is_aligned() || !residents.is_aligned() {
        return Err(fail(UaeStatus::InvalidArgument, "row buffer is misaligned"));
    }
    if max_traces_out > 0 {
        if out_traces.is_null() {
            return Err(fail(UaeStatus::NullPointer, "out_traces is NULL"));
        }
        if !out_traces.is_aligned() {
            return Err(fail(UaeStatus::InvalidArgument, "out_traces is misaligned"));
        }
    }
    if rows == 0 {
        return Err(fail(UaeStatus::ShapeMismatch, "batch_rows must be >= 1"));
    }
    let pair = [raw_or_features];
    // SAFETY: 1-element stack array; caller contract on the views.
    let ins = unsafe { bind_inputs(pair.as_ptr(), 1)? };
    let words = |n: usize, size: usize| n.checked_mul(size / 4);
    let overflow = || fail(UaeStatus::InvalidArgument, "batch_rows overflow");
    let cand_r = byte_range(
        candidates as usize,
        words(rows, std::mem::size_of::<UaeNpcCandidates>()).ok_or_else(overflow)?,
    )?;
    let dec_r = byte_range(
        out_decisions as usize,
        words(rows, std::mem::size_of::<UaeDecision>()).ok_or_else(overflow)?,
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
            words(max_traces_out, std::mem::size_of::<UaeTraceEntry>())
                .ok_or_else(|| fail(UaeStatus::InvalidArgument, "max_traces_out overflow"))?,
        )?;
        ins_r[n_in] = dec_r;
        n_in += 1;
        outs = outs && no_overlap(tr, &ins_r[..n_in]);
    }
    if !outs {
        return Err(fail(
            UaeStatus::InvalidArgument,
            "an output buffer overlaps an input",
        ));
    }
    // SAFETY: non-null, aligned, non-overlapping and valid by contract; the
    // Uae* row types have the same `#[repr(C)]` layout as the core types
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
fn reset_think_report(out_report: *mut UaeThinkReport) -> Result<(), UaeStatus> {
    if !out_report.is_null() {
        if !out_report.is_aligned() {
            return Err(fail(UaeStatus::InvalidArgument, "out_report is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out_report.write(UaeThinkReport::default()) };
    }
    Ok(())
}

#[cfg(feature = "remote")]
/// Write a think report with `n` traces copied back.
///
/// # Safety
/// `out_report` NULL or aligned and valid for a write.
unsafe fn write_think_report(
    out_report: *mut UaeThinkReport,
    rep: &uae_core::ThinkReport,
    n: usize,
) {
    if out_report.is_null() {
        return;
    }
    let o = UaeThinkReport {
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
