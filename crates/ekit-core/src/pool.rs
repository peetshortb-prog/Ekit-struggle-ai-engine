//! Persistent worker threads for a multi-threaded [`CpuThinker`].
//!
//! The threads are created once, when the thinker is created, and park on a
//! condition variable between calls. A decision call wakes threads that
//! already exist; it never creates one (some engines forbid a library from
//! spawning threads during a frame). Each worker owns its own [`CpuThinker`]
//! workspace and decides one contiguous chunk of rows; the caller's thread
//! decides the first chunk with its own workspace. Rows are independent, so
//! the result is bit-identical to one thread.
//!
//! A call hands the workers raw pointers to the caller's borrowed inputs and
//! to disjoint chunks of the caller's output. That is sound because the
//! caller does not return, or unwind, before every worker has reported back
//! ([`Dispatch`] waits in its `Drop`).

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use crate::brain::Brain;
use crate::error::{CoreError, Result};
use crate::modes::ModeState;
use crate::thinker::RowStatus;
use crate::thinker::{
    CpuThinker, Decision, NpcCandidates, ObservationAdapter, ThinkReport, TraceEntry,
};

/// One call's inputs, as raw pointers into the caller's borrows.
#[derive(Clone, Copy)]
struct Job {
    brain: *const Brain,
    adapter: *const ObservationAdapter,
    raw: *const f32,
    raw_len: usize,
    /// Floats per raw row (the adapter's field count, or the feature count).
    per_row: usize,
    row_stride: usize,
    cands: *const NpcCandidates,
    /// The caller's output from row `first_row` on (rows before it are the
    /// caller's own chunk).
    out: *mut Decision,
    first_row: usize,
    total_rows: usize,
    chunk_rows: usize,
    state_version: u64,
}

// SAFETY: the pointers are only dereferenced by workers during the call
// that created them, while the caller blocks (see the module docs); the
// pointees are `Sync` plain data, and each worker writes a disjoint chunk.
unsafe impl Send for Job {}

impl Job {
    const fn empty() -> Self {
        Self {
            brain: std::ptr::null(),
            adapter: std::ptr::null(),
            raw: std::ptr::null(),
            raw_len: 0,
            per_row: 0,
            row_stride: 0,
            cands: std::ptr::null(),
            out: std::ptr::null_mut(),
            first_row: 0,
            total_rows: 0,
            chunk_rows: 0,
            state_version: 0,
        }
    }
}

struct State {
    generation: u64,
    job: Job,
    remaining: usize,
    shutdown: bool,
}

/// What one worker produced in the last call.
struct WorkerOut {
    result: Option<Result<ThinkReport>>,
    nonfinite_rows: u32,
    /// Capacity `max_trace`, reserved at creation: filling it never allocates.
    traces: Vec<TraceEntry>,
    /// The worker's rows' modes after the call (capacity `chunk_rows`).
    modes: Vec<ModeState>,
    /// The worker's rows' statuses after the call (capacity `chunk_rows`).
    status: Vec<RowStatus>,
}

struct Shared {
    state: Mutex<State>,
    go: Condvar,
    done: Condvar,
    outs: Vec<Mutex<WorkerOut>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The worker threads of one [`CpuThinker`].
pub(crate) struct ThinkPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for ThinkPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThinkPool")
            .field("workers", &self.handles.len())
            .finish()
    }
}

impl ThinkPool {
    /// Start `workers` threads, each with a workspace for `brain` sized for
    /// `chunk_rows` rows and `max_trace` traces.
    pub(crate) fn new(
        brain: &Brain,
        workers: usize,
        chunk_rows: u32,
        max_trace: u32,
    ) -> Result<Self> {
        let mut subs = Vec::new();
        let mut outs = Vec::new();
        for _ in 0..workers {
            subs.push(CpuThinker::new(brain, chunk_rows, max_trace)?);
            let mut traces = Vec::new();
            traces
                .try_reserve_exact(max_trace as usize)
                .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_trace"))?;
            let mut modes = Vec::new();
            modes
                .try_reserve_exact(chunk_rows as usize)
                .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_batch"))?;
            let mut status = Vec::new();
            status
                .try_reserve_exact(chunk_rows as usize)
                .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_batch"))?;
            outs.push(Mutex::new(WorkerOut {
                result: None,
                nonfinite_rows: 0,
                traces,
                modes,
                status,
            }));
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                generation: 0,
                job: Job::empty(),
                // Counts the workers down to parked (see the end of `new`).
                remaining: workers,
                shutdown: false,
            }),
            go: Condvar::new(),
            done: Condvar::new(),
            outs,
        });
        let mut pool = Self {
            shared: Arc::clone(&shared),
            handles: Vec::with_capacity(workers),
        };
        for (i, sub) in subs.into_iter().enumerate() {
            let sh = Arc::clone(&shared);
            let h = std::thread::Builder::new()
                .name(format!("ekt-thinker-{}", i + 1))
                .spawn(move || worker(sh, i, sub))
                .map_err(|_| CoreError::CapacityExceeded("could not start thinker threads"))?;
            // On an early return, `pool`'s Drop stops the threads started so far.
            pool.handles.push(h);
        }
        // Wait until every worker is up and parked: a thread's start-up work
        // (its name, thread-locals) allocates, and it belongs here, at
        // creation, not in the first decision call.
        {
            let mut st = lock(&shared.state);
            while st.remaining != 0 {
                st = shared.done.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        }
        // Lock each result slot once. On Apple targets std's Mutex boxes its
        // pthread mutex on first lock, which would otherwise be one heap
        // allocation per worker in the first decision call (macOS CI saw
        // "threaded think_batch allocated 3 times" with 3 workers).
        for m in &shared.outs {
            drop(lock(m));
        }
        Ok(pool)
    }

    pub(crate) fn workers(&self) -> usize {
        self.handles.len()
    }

    /// Hand rows `first_row..total_rows` to the workers in chunks of
    /// `chunk_rows` (worker `i` takes the `i`-th chunk; extra workers idle).
    /// The returned guard waits for every worker when dropped.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch<'a>(
        &'a self,
        brain: &'a Brain,
        adapter: Option<&'a ObservationAdapter>,
        raw: &'a [f32],
        per_row: usize,
        row_stride: usize,
        cands: &'a [NpcCandidates],
        out_tail: &'a mut [Decision],
        first_row: usize,
        chunk_rows: usize,
        state_version: u64,
    ) -> Dispatch<'a> {
        let job = Job {
            brain,
            adapter: adapter.map_or(std::ptr::null(), |a| a as *const _),
            raw: raw.as_ptr(),
            raw_len: raw.len(),
            per_row,
            row_stride,
            cands: cands.as_ptr(),
            out: out_tail.as_mut_ptr(),
            first_row,
            total_rows: cands.len(),
            chunk_rows,
            state_version,
        };
        {
            let mut st = lock(&self.shared.state);
            st.job = job;
            st.remaining = self.handles.len();
            st.generation = st.generation.wrapping_add(1);
        }
        self.shared.go.notify_all();
        Dispatch {
            pool: self,
            waited: false,
            _borrow: std::marker::PhantomData,
        }
    }
}

impl Drop for ThinkPool {
    fn drop(&mut self) {
        lock(&self.shared.state).shutdown = true;
        self.shared.go.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// One call in flight. [`Dispatch::wait`] (or `Drop`) blocks until every
/// worker is done, so the borrowed inputs outlive every use of them.
pub(crate) struct Dispatch<'a> {
    pool: &'a ThinkPool,
    waited: bool,
    _borrow: std::marker::PhantomData<&'a mut [Decision]>,
}

impl<'a> Dispatch<'a> {
    /// Wait for every worker, then call `each(worker_index, out)` in worker
    /// order.
    pub(crate) fn wait(mut self, mut each: impl FnMut(usize, &mut WorkerOutView<'_>)) {
        self.block();
        for (i, m) in self.pool.shared.outs.iter().enumerate() {
            let mut g = lock(m);
            let o = &mut *g;
            each(
                i,
                &mut WorkerOutView {
                    result: &mut o.result,
                    nonfinite_rows: o.nonfinite_rows,
                    traces: &o.traces,
                    modes: &o.modes,
                    status: &o.status,
                },
            );
        }
    }

    fn block(&mut self) {
        if self.waited {
            return;
        }
        let mut st = lock(&self.pool.shared.state);
        while st.remaining != 0 {
            st = self
                .pool
                .shared
                .done
                .wait(st)
                .unwrap_or_else(|p| p.into_inner());
        }
        self.waited = true;
    }
}

impl Drop for Dispatch<'_> {
    fn drop(&mut self) {
        self.block();
    }
}

/// A worker's results, read by the caller after [`Dispatch::wait`].
pub(crate) struct WorkerOutView<'a> {
    pub(crate) result: &'a mut Option<Result<ThinkReport>>,
    pub(crate) nonfinite_rows: u32,
    pub(crate) traces: &'a [TraceEntry],
    pub(crate) modes: &'a [ModeState],
    pub(crate) status: &'a [RowStatus],
}

fn worker(shared: Arc<Shared>, index: usize, mut sub: CpuThinker) {
    let mut seen = 0u64;
    {
        let mut st = lock(&shared.state);
        st.remaining -= 1;
        if st.remaining == 0 {
            shared.done.notify_all();
        }
    }
    loop {
        let job = {
            let mut st = lock(&shared.state);
            while st.generation == seen && !st.shutdown {
                st = shared.go.wait(st).unwrap_or_else(|p| p.into_inner());
            }
            if st.shutdown {
                return;
            }
            seen = st.generation;
            st.job
        };
        let start = job.first_row + index * job.chunk_rows;
        if start < job.total_rows {
            let rows = job.chunk_rows.min(job.total_rows - start);
            let r = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: valid while the caller blocks in `Dispatch` (module
                // docs); this worker's output rows are disjoint from every
                // other worker's and from the caller's own chunk.
                let (brain, adapter, raw, cands, out) = unsafe {
                    let raw_all = std::slice::from_raw_parts(job.raw, job.raw_len);
                    let off = (start * job.per_row).min(raw_all.len());
                    let end = ((start + rows) * job.per_row).min(raw_all.len());
                    (
                        &*job.brain,
                        job.adapter.as_ref(),
                        &raw_all[off..end],
                        std::slice::from_raw_parts(job.cands.add(start), rows),
                        std::slice::from_raw_parts_mut(job.out.add(start - job.first_row), rows),
                    )
                };
                sub.think_batch(
                    brain,
                    job.state_version,
                    adapter,
                    raw,
                    job.row_stride,
                    cands,
                    out,
                    rows as u32,
                )
            }));
            let mut o = lock(&shared.outs[index]);
            o.traces.clear();
            o.modes.clear();
            o.status.clear();
            match r {
                Ok(res) => {
                    o.nonfinite_rows = sub.nonfinite_rows();
                    // Within the capacity reserved at creation: no allocation.
                    o.traces.extend_from_slice(sub.traces());
                    o.modes.extend_from_slice(sub.row_modes());
                    o.status.extend_from_slice(sub.row_status());
                    o.result = Some(res);
                }
                Err(_) => {
                    o.nonfinite_rows = 0;
                    o.result = Some(Err(CoreError::InvalidShape(
                        "a thinker worker thread panicked",
                    )));
                }
            }
        } else {
            // Idle this call: nothing from an earlier call may count again.
            let mut o = lock(&shared.outs[index]);
            o.result = None;
            o.nonfinite_rows = 0;
            o.traces.clear();
            o.modes.clear();
            o.status.clear();
        }
        let mut st = lock(&shared.state);
        st.remaining -= 1;
        if st.remaining == 0 {
            shared.done.notify_all();
        }
    }
}
