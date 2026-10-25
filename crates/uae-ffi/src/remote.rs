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
//! * Destroying the handle stops and reaps the host and deletes the shared
//!   file. The in-process API is unaffected.

use std::ffi::{c_char, CStr};
use std::path::PathBuf;
use std::ptr;
use std::time::Duration;

use uae_core::gpu::{MatmulKernel, RingConfig};
use uae_core::{Decision, NpcCandidates, TraceEntry};
use uae_remote::proto::code;
use uae_remote::{
    PrepareOpts, RemoteBrain, RemoteEngine, RemoteError, RemoteOptions, RemotePlan, RemoteTicket,
};

use super::{
    bind_inputs, bind_outputs, byte_range, fail, guard, overlaps, set_last_error, slice_options,
    write_out, UaeDecision, UaeEngineOptions, UaeGraph, UaeNpcCandidates, UaeRingConfig,
    UaeSliceOptions, UaeStatus, UaeTensorView, UaeTensorViewMut, UaeThinkReport, UaeTraceEntry,
};

/// Opaque handle to a helper-process engine.
pub struct UaeRemote {
    inner: RemoteEngine,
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
}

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
            code::INVALID_ARGUMENT | code::UNKNOWN_PLAN | code::UNKNOWN_BRAIN => {
                UaeStatus::InvalidArgument
            }
            code::NO_ADAPTER => UaeStatus::NoAdapter,
            code::DEVICE => UaeStatus::DeviceError,
            code::BUSY => UaeStatus::Busy,
            code::NOT_READY => UaeStatus::NotReady,
            code::STALE => UaeStatus::InvalidTicket,
            _ => UaeStatus::ProtocolError,
        },
    }
}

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
    }
}

/// Fill `out` with the defaults (16 MiB data region, 1 ms tick budget, 60 s
/// startup/request timeouts, 3 s heartbeat timeout, default ring).
///
/// # Safety
/// `out` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_options_default(out: *mut UaeRemoteOptions) -> UaeStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe { write_out(out, defaults()) })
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
    guard(|| {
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
    })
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
    guard(|| {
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
    })
}

/// Free a plan in the host (init-time call). `UAE_STATUS_BUSY` while a job of
/// it is in flight.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_plan_destroy(remote: *mut UaeRemote, plan: u32) -> UaeStatus {
    guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.destroy_plan(RemotePlan::from_id(plan))
            .map_err(map_remote)
    })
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
    guard(|| {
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
    })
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
    guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if out_ready.is_null() {
            return Err(fail(UaeStatus::NullPointer, "out_ready is NULL"));
        }
        let ready = r.poll(RemoteTicket::from_raw(ticket)).map_err(map_remote)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_ready, ready as i32) }
    })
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
    guard(|| {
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
    })
}

/// Non-blocking health check: `UAE_STATUS_OK` or `UAE_STATUS_HOST_LOST`.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_check(remote: *mut UaeRemote) -> UaeStatus {
    guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.check().map_err(map_remote)
    })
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
    guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.respawn().map_err(map_remote)
    })
}

/// Hard-kill the host process (as a crash would), for tests and demos. The
/// loss is then detected by the next calls like any other crash.
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_kill_host(remote: *mut UaeRemote) -> UaeStatus {
    guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.kill_host();
        Ok(())
    })
}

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
    guard(|| {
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
    })
}

/// Free a brain in the host. Init-time call. (ABI 7)
///
/// # Safety
/// `remote` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn uae_remote_brain_unload(remote: *mut UaeRemote, brain: u32) -> UaeStatus {
    guard(|| {
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        r.unload_brain(RemoteBrain::from_id(brain))
            .map_err(map_remote)
    })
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
    action_mask: UaeTensorView,
    candidates: *const UaeNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut UaeDecision,
    out_traces: *mut UaeTraceEntry,
    max_traces_out: usize,
    out_report: *mut UaeThinkReport,
) -> UaeStatus {
    guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(UaeStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(UaeThinkReport::default()) };
        }
        // SAFETY: caller contract.
        let r = unsafe { handle(remote)? };
        if candidates.is_null() || out_decisions.is_null() {
            return Err(fail(
                UaeStatus::NullPointer,
                "candidates or out_decisions is NULL",
            ));
        }
        if !candidates.is_aligned() || !out_decisions.is_aligned() {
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
        if batch_rows == 0 {
            return Err(fail(UaeStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let pair = [raw_or_features, action_mask];
        // SAFETY: 2-element stack array; caller contract on the views.
        let ins = unsafe { bind_inputs(pair.as_ptr(), 2)? };
        let b = batch_rows as usize;
        let words = |n: usize, size: usize| n.checked_mul(size / 4);
        let cand_r = byte_range(
            candidates as usize,
            words(b, std::mem::size_of::<UaeNpcCandidates>())
                .ok_or_else(|| fail(UaeStatus::InvalidArgument, "batch_rows overflow"))?,
        )?;
        let dec_r = byte_range(
            out_decisions as usize,
            words(b, std::mem::size_of::<UaeDecision>())
                .ok_or_else(|| fail(UaeStatus::InvalidArgument, "batch_rows overflow"))?,
        )?;
        let raw_r = byte_range(ins[0].as_ptr() as usize, ins[0].len())?;
        let mask_r = byte_range(ins[1].as_ptr() as usize, ins[1].len())?;
        let mut outs = no_overlap(dec_r, &[cand_r, raw_r, mask_r]);
        if max_traces_out > 0 {
            let tr = byte_range(
                out_traces as usize,
                words(max_traces_out, std::mem::size_of::<UaeTraceEntry>())
                    .ok_or_else(|| fail(UaeStatus::InvalidArgument, "max_traces_out overflow"))?,
            )?;
            outs = outs && no_overlap(tr, &[cand_r, raw_r, mask_r, dec_r]);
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
        let cands = unsafe { std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), b) };
        let decs = unsafe { std::slice::from_raw_parts_mut(out_decisions.cast::<Decision>(), b) };
        let traces: &mut [TraceEntry] = if max_traces_out == 0 {
            &mut []
        } else {
            // SAFETY: as above.
            unsafe {
                std::slice::from_raw_parts_mut(out_traces.cast::<TraceEntry>(), max_traces_out)
            }
        };
        let (rep, n) = r
            .think(
                RemoteBrain::from_id(brain),
                state_version,
                ins[0],
                ins[1],
                cands,
                decs,
                traces,
            )
            .map_err(map_remote)?;
        if !out_report.is_null() {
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
        Ok(())
    })
}

/// `true` when `out` overlaps none of `ins`.
fn no_overlap(out: (usize, usize), ins: &[(usize, usize)]) -> bool {
    ins.iter().all(|&i| !overlaps(out, i))
}
