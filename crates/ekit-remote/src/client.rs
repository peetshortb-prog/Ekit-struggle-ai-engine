//! The game side: [`RemoteEngine`].
//!
//! Blocking vs non-blocking:
//! * [`RemoteEngine::spawn`], [`RemoteEngine::prepare`],
//!   [`RemoteEngine::destroy_plan`] and [`RemoteEngine::respawn`] are
//!   init-time calls. They wait for the host's answer, bounded by
//!   [`RemoteOptions::startup_timeout`] / [`RemoteOptions::request_timeout`].
//! * [`RemoteEngine::load_brain`] parses a text brain (and adapter) in the
//!   host at load; [`RemoteEngine::think`] runs that brain's CPU thinker in
//!   the host and waits for the answer (bounded by
//!   [`RemoteOptions::request_timeout`]). It is the same `CpuThinker` and the
//!   same file as in-process, so the ids match. It allocates nothing on
//!   success, and is refused with `Busy` while a GPU job is in flight.
//! * The whole pulse runs through the host (protocol 5): the host's thinker
//!   may use worker threads ([`RemoteBrainOptions::threads`]; the game
//!   process spawns none), life tables live in the host
//!   ([`RemoteEngine::life_create`], [`RemoteEngine::think_life`],
//!   [`RemoteEngine::life_push_event`], [`RemoteEngine::life_info`]), the
//!   crowd filler walks a
//!   [`ekit_core::CrowdCursor`] over the wire ([`RemoteEngine::think_budget`])
//!   and a brain is hot-swapped with [`crate::RemoteSlots`]. Squads, replay
//!   logs and `apply_budget` work on the decisions the game holds, so they
//!   are the in-process ones. A life table lives in the host: after a host
//!   loss and [`RemoteEngine::respawn`] its residents start with no goal
//!   (the clock picks new ones on the next pulse); events are forgotten.
//! * [`RemoteEngine::submit`], [`RemoteEngine::poll`] and
//!   [`RemoteEngine::read`] are per-frame calls. They never wait for the
//!   host: they copy into or out of shared memory, check a few atomics and
//!   return. They perform no heap allocation on success.
//!
//! Host loss: every call first checks the child process
//! (`Child::try_wait`, non-blocking) and the host's heartbeat counter. A
//! process that exited (crash, panic, abort, kill) or whose heartbeat has
//! not moved for [`RemoteOptions::heartbeat_timeout`] (hang) is reported as
//! [`RemoteError::HostLost`]; a hung host is killed. From then on every call
//! returns `HostLost` until [`RemoteEngine::respawn`].

use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use ekit_core::gpu::{RingConfig, DEFAULT_TICK_BUDGET};
use ekit_core::{
    legal_slot, Brain, BudgetReport, CrowdCursor, Decision, Graph, NpcCandidates,
    ObservationAdapter, ResidentInfo, ThinkReport, TraceEntry, NO_ID,
};

use crate::host::FAULT_ENV;
pub use crate::proto::PrepareOpts;
use crate::proto::{
    cand_to_words, code, decision_from_words, decision_to_words, encode_graph, encode_prepare,
    gpu_mode, host_state, job_state, report_from_bytes, req, resident_from_bytes, trace_from_words,
    Bindings, InitMsg, Layout, LifeMsg, LoadBrainMsg, ThinkLayout, ThinkMsg, CAND_WORDS,
    DECISION_WORDS, MAGIC, MAX_BRAINS, MAX_LIVES, MAX_PLANS, MAX_RESIDENTS, PAGE, PROTOCOL_VERSION,
    REPORT_BYTES, RESIDENT_BYTES, THINK_MSG_BYTES, TRACE_WORDS,
};
use crate::shm::{new_path, Region, Shm};

/// Env var naming the `ekt-host` executable.
pub const HOST_PATH_ENV: &str = "EKT_HOST_PATH";
/// `adapter()` of a host that runs without a GPU.
const CPU_ONLY_NAME: &str = "none (CPU only)";

/// Why the host is considered lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LostReason {
    /// The process exited (crash, panic, abort or killed); its exit code if
    /// it has one (none when killed by a signal on Unix).
    Exited(Option<i32>),
    /// The heartbeat stopped for longer than `heartbeat_timeout`.
    Heartbeat,
    /// An init-time request was not answered in time.
    Timeout,
}

impl std::fmt::Display for LostReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LostReason::Exited(Some(c)) => write!(f, "host exited with code {c}"),
            LostReason::Exited(None) => {
                write!(f, "host terminated by a signal (killed or crashed)")
            }
            LostReason::Heartbeat => write!(f, "host heartbeat timed out"),
            LostReason::Timeout => write!(f, "host did not answer in time"),
        }
    }
}

/// Errors of the remote client.
#[derive(Debug, thiserror::Error)]
pub enum RemoteError {
    /// The host process is gone or hung; call [`RemoteEngine::respawn`].
    #[error("helper process lost: {0}")]
    HostLost(LostReason),
    /// A job is already in flight (one job at a time).
    #[error("a job is already in flight")]
    Busy,
    /// The job has not finished yet.
    #[error("job not finished")]
    NotReady,
    /// Unknown, already-read or pre-respawn ticket.
    #[error("invalid ticket")]
    InvalidTicket,
    /// Bad argument (unknown plan, too many plans, too big for the shared region ...).
    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),
    /// Input/output count or length does not match the plan.
    #[error("shape mismatch: {0}")]
    Shape(&'static str),
    /// The host reported an error (`code` is a `proto::code` value).
    #[error("host error {code}: {message}")]
    Host { code: u32, message: String },
    /// The host could not be started.
    #[error("cannot start helper process: {0}")]
    Spawn(String),
    /// The host sent something malformed.
    #[error("protocol error: {0}")]
    Protocol(&'static str),
}

pub type Result<T> = std::result::Result<T, RemoteError>;

/// Settings of a [`RemoteEngine`].
#[derive(Clone, Debug)]
pub struct RemoteOptions {
    /// `ekt-host` executable. `None`: `ekt-host` next to the current
    /// executable or in its parent directory; in a debug build (or with the
    /// `host-path-env` feature) `$EKT_HOST_PATH` first. A release build
    /// ignores the variable, so the environment cannot pick what it starts.
    pub host_path: Option<PathBuf>,
    /// Ring of the host's engine.
    pub ring: RingConfig,
    /// GPU timestamp timing in the host's engine.
    pub gpu_timing: bool,
    /// Whether the host must, may or must not create a GPU engine. With
    /// [`GpuMode::Off`] or an [`GpuMode::Optional`] host that found no adapter
    /// the helper serves the CPU thinker, life, hot-swap and the budget filler
    /// only: `prepare`, `submit` and a brain with `gpu_rows` answer
    /// `NO_ADAPTER`, and [`RemoteEngine::has_gpu`] is `false`. (protocol 7)
    pub gpu: GpuMode,
    /// `EngineOptions::max_binding_bytes` of the host's engine.
    pub max_binding_bytes: Option<u64>,
    /// Shared tensor region: the inputs plus outputs of the largest plan
    /// (rounded up to 4 KiB). Fixed at spawn.
    pub data_bytes: usize,
    /// Each of the request and response regions (graphs, messages).
    pub ctrl_bytes: usize,
    /// GPU budget per host tick (`GpuEngine::tick`).
    pub tick_budget: Duration,
    /// Max wait for the host to start and create its engine.
    pub startup_timeout: Duration,
    /// Max wait for an init-time request (prepare, destroy).
    pub request_timeout: Duration,
    /// A host whose heartbeat does not move for this long is declared lost
    /// (and killed).
    pub heartbeat_timeout: Duration,
    /// Test only: value of `EKT_HOST_FAULT` for the host (`panic`, `abort`,
    /// `hang` on the first submit). Obeyed only by a host built with the
    /// `test-fault` feature.
    #[doc(hidden)]
    pub test_fault: Option<String>,
}

impl Default for RemoteOptions {
    fn default() -> Self {
        Self {
            host_path: None,
            ring: RingConfig::default(),
            gpu_timing: false,
            gpu: GpuMode::Required,
            max_binding_bytes: None,
            data_bytes: 16 << 20,
            ctrl_bytes: 1 << 20,
            tick_budget: DEFAULT_TICK_BUDGET,
            startup_timeout: Duration::from_secs(60),
            request_timeout: Duration::from_secs(60),
            heartbeat_timeout: Duration::from_secs(3),
            test_fault: None,
        }
    }
}

/// Whether the host creates a GPU engine ([`RemoteOptions::gpu`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuMode {
    /// A GPU is needed; no adapter fails `spawn` with `NO_ADAPTER`.
    #[default]
    Required,
    /// Use the GPU if there is one, else run CPU-only.
    Optional,
    /// Never touch the GPU.
    Off,
}

/// A plan compiled in the host. Ids stay valid across [`RemoteEngine::respawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemotePlan(u32);

impl RemotePlan {
    pub fn id(self) -> u32 {
        self.0
    }
    pub fn from_id(id: u32) -> Self {
        Self(id)
    }
}

/// A submitted job. Tickets are never reused, so a ticket from before a
/// respawn is rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteTicket(u64);

impl RemoteTicket {
    pub fn raw(self) -> u64 {
        self.0
    }
    pub fn from_raw(v: u64) -> Self {
        Self(v)
    }
}

struct PlanRec {
    /// Full `PREPARE` payload, re-sent by `respawn`.
    msg: Vec<u8>,
    bind: Bindings,
}

/// Handle of a brain loaded into the host (`0..MAX_BRAINS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteBrain(u32);

impl RemoteBrain {
    pub fn id(self) -> u32 {
        self.0
    }
    pub fn from_id(id: u32) -> Self {
        Self(id)
    }
}

/// How a brain is loaded into the host ([`RemoteEngine::load_brain_with`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteBrainOptions {
    /// Rows the host's thinker is sized for (`1..`).
    pub max_batch: u32,
    /// Sampled trace slots per call.
    pub max_trace: u32,
    /// Worker threads of the host's thinker: `1` = single-threaded, `0` =
    /// one per core of the host machine, `n` = `n` (capped like
    /// `CpuThinker::with_threads`). The threads live in the helper process;
    /// the game process spawns none.
    pub threads: u32,
    /// Rows the host prepares a GPU thinker for (`ekit_core::gpu::GpuThinker`,
    /// `1..=max_batch`), so [`RemoteEngine::think_gpu`] can run the brain's
    /// layers on the host's GPU; `0` = none (the default).
    pub gpu_rows: u32,
}

impl Default for RemoteBrainOptions {
    fn default() -> Self {
        Self {
            max_batch: 1024,
            max_trace: 0,
            threads: 1,
            gpu_rows: 0,
        }
    }
}

/// Handle of a life table in the host (`0..MAX_LIVES`). Independent of the
/// brain slots, like [`ekit_core::LifeTable`] is of a brain: a hot-swapped
/// brain keeps thinking against the same residents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteLife(u32);

impl RemoteLife {
    pub fn id(self) -> u32 {
        self.0
    }
    pub fn from_id(id: u32) -> Self {
        Self(id)
    }
}

struct BrainRec {
    /// Full `LOAD_BRAIN` payload, re-sent by `respawn`.
    msg: Vec<u8>,
    actions: usize,
    stride: usize,
    max_batch: usize,
    max_trace: usize,
    /// Threads the host's thinker runs on (from the host's answer).
    threads: u32,
    /// Rows of the slot's GPU thinker in the host (`0` = none).
    gpu_rows: u32,
    /// Scratch for word <-> byte copies, sized at load.
    bytes: Vec<u8>,
    words: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Job {
    ticket: u64,
    plan: usize,
}

/// Owns the file and deletes it after the mapping is gone.
struct ShmFile {
    shm: Option<Shm>,
    path: PathBuf,
}

impl Drop for ShmFile {
    fn drop(&mut self) {
        self.shm = None;
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Client of a `ekt-host` helper process. Not `Sync`; use from one thread.
pub struct RemoteEngine {
    opts: RemoteOptions,
    child: Option<Child>,
    /// Held open: the host exits when it sees EOF on stdin.
    stdin: Option<ChildStdin>,
    lost: Option<LostReason>,
    next_req: u64,
    next_ticket: u64,
    pending_submit: Option<u64>,
    job: Option<Job>,
    plans: Vec<Option<PlanRec>>,
    brains: Vec<Option<BrainRec>>,
    /// `max_residents` of each life slot; re-created (empty) by `respawn`.
    lives: Vec<Option<u32>>,
    beat: u64,
    beat_at: Instant,
    adapter: String,
    last_host_ns: u64,
    respawns: u32,
    // Declared last: dropped after the host was stopped in `Drop`.
    file: ShmFile,
}

fn round_page(v: usize) -> usize {
    v.div_ceil(PAGE).max(1) * PAGE
}

impl RemoteEngine {
    /// Create the shared memory, start `ekt-host` and create its engine.
    pub fn spawn(opts: RemoteOptions) -> Result<Self> {
        let layout = Layout::new(
            round_page(opts.ctrl_bytes) as u64,
            round_page(opts.data_bytes) as u64,
        )
        .map_err(RemoteError::InvalidArgument)?;
        let path = new_path();
        let shm = Shm::create(&path, layout)
            .map_err(|e| RemoteError::Spawn(format!("shared memory {}: {e}", path.display())))?;
        let mut me = Self {
            opts,
            child: None,
            stdin: None,
            lost: None,
            next_req: 0,
            next_ticket: 0,
            pending_submit: None,
            job: None,
            plans: (0..MAX_PLANS).map(|_| None).collect(),
            brains: (0..MAX_BRAINS).map(|_| None).collect(),
            lives: (0..MAX_LIVES).map(|_| None).collect(),
            beat: 0,
            beat_at: Instant::now(),
            adapter: String::new(),
            last_host_ns: 0,
            respawns: 0,
            file: ShmFile {
                shm: Some(shm),
                path,
            },
        };
        me.start_host()?;
        Ok(me)
    }

    fn shm(&self) -> &Shm {
        // `file.shm` is only `None` inside `ShmFile::drop`.
        self.file.shm.as_ref().expect("shared memory mapped")
    }

    fn host_exe(&self) -> Result<PathBuf> {
        if let Some(p) = &self.opts.host_path {
            return Ok(p.clone());
        }
        if cfg!(any(debug_assertions, feature = "host-path-env")) {
            if let Some(p) = std::env::var_os(HOST_PATH_ENV) {
                return Ok(PathBuf::from(p));
            }
        }
        let name = format!("ekt-host{}", std::env::consts::EXE_SUFFIX);
        if let Ok(exe) = std::env::current_exe() {
            for dir in exe.ancestors().skip(1).take(2) {
                let p = dir.join(&name);
                if p.is_file() {
                    return Ok(p);
                }
            }
        }
        Err(RemoteError::Spawn(format!(
            "{name} not found next to the executable; set RemoteOptions::host_path \
             (or {HOST_PATH_ENV} in a debug build)"
        )))
    }

    fn start_host(&mut self) -> Result<()> {
        let h = self.shm().header();
        let l = self.shm().layout();
        // Fresh header for every host.
        for a in [
            &h.heartbeat,
            &h.req_seq,
            &h.resp_seq,
            &h.job_seq,
            &h.job_host_ns,
        ] {
            a.store(0, Ordering::Relaxed);
        }
        for a in [
            &h.host_state,
            &h.host_pid,
            &h.req_kind,
            &h.req_len,
            &h.resp_status,
            &h.resp_len,
            &h.job_state,
            &h.job_status,
            &h.shutdown,
        ] {
            a.store(0, Ordering::Relaxed);
        }
        h.version.store(PROTOCOL_VERSION, Ordering::Relaxed);
        h.ctrl_bytes.store(l.ctrl_bytes as u64, Ordering::Relaxed);
        h.data_bytes.store(l.data_bytes as u64, Ordering::Relaxed);
        h.magic.store(MAGIC, Ordering::Release);
        self.next_req = 0;
        self.pending_submit = None;
        self.job = None;

        let exe = self.host_exe()?;
        let mut cmd = Command::new(&exe);
        cmd.arg("--shm")
            .arg(&self.file.path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        match &self.opts.test_fault {
            Some(f) => cmd.env(FAULT_ENV, f),
            None => cmd.env_remove(FAULT_ENV),
        };
        let mut child = cmd
            .spawn()
            .map_err(|e| RemoteError::Spawn(format!("{}: {e}", exe.display())))?;
        self.stdin = child.stdin.take();
        self.child = Some(child);
        self.lost = None;

        let o = &self.opts;
        let mut msg = Vec::new();
        InitMsg {
            frames_in_flight: o.ring.frames_in_flight,
            max_dispatches: o.ring.max_dispatches,
            arena_bytes: o.ring.arena_bytes,
            upload_bytes: o.ring.upload_bytes,
            readback_bytes: o.ring.readback_bytes,
            gpu_timing: o.gpu_timing,
            gpu_mode: match o.gpu {
                GpuMode::Required => gpu_mode::REQUIRED,
                GpuMode::Optional => gpu_mode::OPTIONAL,
                GpuMode::Off => gpu_mode::OFF,
            },
            max_binding_bytes: o.max_binding_bytes.unwrap_or(0),
            tick_budget_ns: o.tick_budget.as_nanos().min(u64::MAX as u128) as u64,
        }
        .encode(&mut msg);
        let timeout = self.opts.startup_timeout;
        let res = self.request(req::INIT, &msg, timeout);
        match res {
            Ok(name) => {
                if self.shm().header().host_state.load(Ordering::Acquire) != host_state::READY {
                    self.stop_host();
                    return Err(RemoteError::Protocol("host answered INIT but is not ready"));
                }
                self.adapter = name;
                Ok(())
            }
            Err(e) => {
                self.stop_host();
                Err(e)
            }
        }
    }

    /// Ask the host to exit, then kill it if needed and reap it.
    fn stop_host(&mut self) {
        // The host deletes the shared file when its stdin closes, because that
        // is how it learns the client died. So the pipe stays open until the
        // host is gone: a hung host would otherwise see the close, delete the
        // file this client still maps, and the respawned host could not open
        // it (seen as `cannot open shared memory` on macOS).
        if let Some(mut c) = self.child.take() {
            self.shm().header().shutdown.store(1, Ordering::Release);
            let deadline = Instant::now() + Duration::from_millis(200);
            while Instant::now() < deadline {
                if !matches!(c.try_wait(), Ok(None)) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let _ = c.kill();
            let _ = c.wait();
        }
        self.stdin = None;
        self.pending_submit = None;
        self.job = None;
    }

    fn mark_lost(&mut self, why: LostReason) -> RemoteError {
        if self.lost.is_none() {
            self.lost = Some(why);
        }
        self.pending_submit = None;
        self.job = None;
        RemoteError::HostLost(self.lost.unwrap_or(why))
    }

    /// Non-blocking liveness check (process state + heartbeat).
    fn check_alive(&mut self) -> Result<()> {
        if let Some(why) = self.lost {
            return Err(RemoteError::HostLost(why));
        }
        let Some(child) = self.child.as_mut() else {
            return Err(self.mark_lost(LostReason::Exited(None)));
        };
        match child.try_wait() {
            Ok(None) => {}
            Ok(Some(st)) => return Err(self.mark_lost(LostReason::Exited(st.code()))),
            Err(_) => return Err(self.mark_lost(LostReason::Exited(None))),
        }
        let now = Instant::now();
        let hb = self.shm().header().heartbeat.load(Ordering::Relaxed);
        if hb != self.beat {
            self.beat = hb;
            self.beat_at = now;
        } else if now.duration_since(self.beat_at) > self.opts.heartbeat_timeout {
            if let Some(c) = self.child.as_mut() {
                let _ = c.kill();
            }
            return Err(self.mark_lost(LostReason::Heartbeat));
        }
        Ok(())
    }

    /// Write a request and wait (bounded) for its answer. Init-time only.
    fn request(&mut self, kind: u32, payload: &[u8], timeout: Duration) -> Result<String> {
        self.request_raw(kind, payload, payload.len() as u32, timeout)
    }

    /// `request` with an explicit (possibly lying) `req_len`.
    fn request_raw(
        &mut self,
        kind: u32,
        payload: &[u8],
        claimed_len: u32,
        timeout: Duration,
    ) -> Result<String> {
        let (status, len) = self.post_and_wait(kind, payload, claimed_len, timeout)?;
        let mut buf = vec![0u8; len];
        self.shm().read(Region::Response, 0, &mut buf);
        let msg = String::from_utf8_lossy(&buf).into_owned();
        if status == code::OK {
            Ok(msg)
        } else {
            Err(RemoteError::Host {
                code: status,
                message: msg,
            })
        }
    }

    /// Post a request and wait (bounded) for its answer; returns the status
    /// and the response length. Allocates nothing.
    fn post_and_wait(
        &mut self,
        kind: u32,
        payload: &[u8],
        claimed_len: u32,
        timeout: Duration,
    ) -> Result<(u32, usize)> {
        if let Some(why) = self.lost {
            return Err(RemoteError::HostLost(why));
        }
        // Collect an unanswered SUBMIT first (requests are serialised).
        if self.pending_submit.is_some() {
            let start = Instant::now();
            while self.pending_submit.is_some() {
                // A dead or hung host must not make us wait for the timeout.
                self.check_alive()?;
                self.take_submit_response()?;
                if start.elapsed() > timeout {
                    if let Some(c) = self.child.as_mut() {
                        let _ = c.kill();
                    }
                    return Err(self.mark_lost(LostReason::Timeout));
                }
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        self.next_req += 1;
        let seq = self.next_req;
        let shm = self.shm();
        if payload.len() > shm.layout().ctrl_bytes {
            return Err(RemoteError::InvalidArgument(
                "message larger than RemoteOptions::ctrl_bytes",
            ));
        }
        shm.write(Region::Request, 0, payload);
        let h = shm.header();
        h.req_kind.store(kind, Ordering::Relaxed);
        h.req_len.store(claimed_len, Ordering::Relaxed);
        h.req_seq.store(seq, Ordering::Release);
        let start = Instant::now();
        loop {
            if self.shm().header().resp_seq.load(Ordering::Acquire) == seq {
                break;
            }
            if let Some(c) = self.child.as_mut() {
                match c.try_wait() {
                    Ok(None) => {}
                    Ok(Some(st)) => return Err(self.mark_lost(LostReason::Exited(st.code()))),
                    Err(_) => return Err(self.mark_lost(LostReason::Exited(None))),
                }
            }
            if start.elapsed() > timeout {
                if let Some(c) = self.child.as_mut() {
                    let _ = c.kill();
                }
                return Err(self.mark_lost(LostReason::Timeout));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        let shm = self.shm();
        let h = shm.header();
        let status = h.resp_status.load(Ordering::Relaxed);
        let len = h.resp_len.load(Ordering::Relaxed) as usize;
        if len > shm.layout().ctrl_bytes {
            return Err(RemoteError::Protocol("response length out of range"));
        }
        // The host was busy with this request; restart the heartbeat window.
        self.beat_at = Instant::now();
        Ok((status, len))
    }

    /// If the pending SUBMIT has been answered, consume the answer.
    fn take_submit_response(&mut self) -> Result<()> {
        let Some(seq) = self.pending_submit else {
            return Ok(());
        };
        let h = self.shm().header();
        if h.resp_seq.load(Ordering::Acquire) != seq {
            return Ok(());
        }
        let status = h.resp_status.load(Ordering::Relaxed);
        self.pending_submit = None;
        if status != code::OK {
            self.job = None;
            return Err(RemoteError::Host {
                code: status,
                message: String::new(),
            });
        }
        Ok(())
    }

    /// Compile `graph` in the host into a free plan slot. Init-time call.
    pub fn prepare(&mut self, graph: &Graph, opts: PrepareOpts) -> Result<RemotePlan> {
        self.check_alive()?;
        let bind = Bindings::of(graph).map_err(RemoteError::InvalidArgument)?;
        if bind.bytes > self.shm().layout().data_bytes {
            return Err(RemoteError::InvalidArgument(
                "plan inputs + outputs exceed RemoteOptions::data_bytes",
            ));
        }
        let id = self
            .plans
            .iter()
            .position(Option::is_none)
            .ok_or(RemoteError::InvalidArgument("too many remote plans"))?;
        let mut g = Vec::new();
        encode_graph(graph, &mut g).map_err(|_| RemoteError::InvalidArgument("bad graph"))?;
        let mut msg = Vec::new();
        encode_prepare(id as u32, &opts, &g, &mut msg);
        let timeout = self.opts.request_timeout;
        self.request(req::PREPARE, &msg, timeout)?;
        self.plans[id] = Some(PlanRec { msg, bind });
        Ok(RemotePlan(id as u32))
    }

    /// Free a plan in the host. Init-time call. Fails with `Busy` while a job
    /// of this plan is in flight. After host loss the plan is only forgotten
    /// locally.
    pub fn destroy_plan(&mut self, plan: RemotePlan) -> Result<()> {
        let id = plan.0 as usize;
        if self.plans.get(id).is_none_or(Option::is_none) {
            return Err(RemoteError::InvalidArgument("unknown plan"));
        }
        if self.job.is_some_and(|j| j.plan == id) {
            return Err(RemoteError::Busy);
        }
        if self.lost.is_none() {
            let timeout = self.opts.request_timeout;
            match self.request(req::DESTROY_PLAN, &plan.0.to_le_bytes(), timeout) {
                Ok(_) | Err(RemoteError::HostLost(_)) => {}
                Err(e) => return Err(e),
            }
        }
        self.plans[id] = None;
        Ok(())
    }

    /// Start a job: copy `inputs` to shared memory and post `SUBMIT`. Never
    /// waits; one job at a time (`Busy` until the previous ticket was read).
    pub fn submit(&mut self, plan: RemotePlan, inputs: &[&[f32]]) -> Result<RemoteTicket> {
        self.check_alive()?;
        self.take_submit_response()?;
        if self.job.is_some() || self.pending_submit.is_some() {
            return Err(RemoteError::Busy);
        }
        let id = plan.0 as usize;
        let Some(Some(rec)) = self.plans.get(id) else {
            return Err(RemoteError::InvalidArgument("unknown plan"));
        };
        let b = rec.bind;
        if inputs.len() != b.n_in {
            return Err(RemoteError::Shape("wrong number of inputs"));
        }
        if inputs.iter().zip(&b.in_len).any(|(x, &n)| x.len() != n) {
            return Err(RemoteError::Shape("input length does not match the plan"));
        }
        let shm = self.shm();
        for (x, &off) in inputs.iter().zip(&b.in_off) {
            if !shm.write_f32(off, x) {
                return Err(RemoteError::InvalidArgument(
                    "input outside the data region",
                ));
            }
        }
        self.next_ticket += 1;
        let ticket = self.next_ticket;
        let mut msg = [0u8; 16];
        msg[..4].copy_from_slice(&plan.0.to_le_bytes());
        msg[8..].copy_from_slice(&ticket.to_le_bytes());
        self.next_req += 1;
        let seq = self.next_req;
        let shm = self.shm();
        shm.write(Region::Request, 0, &msg);
        let h = shm.header();
        h.req_kind.store(req::SUBMIT, Ordering::Relaxed);
        h.req_len.store(msg.len() as u32, Ordering::Relaxed);
        h.req_seq.store(seq, Ordering::Release);
        self.pending_submit = Some(seq);
        self.job = Some(Job { ticket, plan: id });
        Ok(RemoteTicket(ticket))
    }

    /// `Ok(true)` when the job's outputs are ready to `read`. Never waits.
    pub fn poll(&mut self, t: RemoteTicket) -> Result<bool> {
        self.check_alive()?;
        let Some(job) = self.job.filter(|j| j.ticket == t.0) else {
            return Err(RemoteError::InvalidTicket);
        };
        self.take_submit_response()?;
        if self.pending_submit.is_some() {
            return Ok(false);
        }
        let h = self.shm().header();
        let state = h.job_state.load(Ordering::Acquire);
        if h.job_seq.load(Ordering::Acquire) != job.ticket {
            return Ok(false);
        }
        match state {
            job_state::DONE => Ok(true),
            job_state::FAILED => {
                let c = h.job_status.load(Ordering::Relaxed);
                self.job = None;
                Err(RemoteError::Host {
                    code: c,
                    message: String::new(),
                })
            }
            _ => Ok(false),
        }
    }

    /// Copy a finished job's outputs. Never waits: `NotReady` if not done.
    /// Consumes the ticket.
    pub fn read(
        &mut self,
        plan: RemotePlan,
        t: RemoteTicket,
        outputs: &mut [&mut [f32]],
    ) -> Result<()> {
        if !self.poll(t)? {
            return Err(RemoteError::NotReady);
        }
        let id = plan.0 as usize;
        if self.job.is_none_or(|j| j.plan != id) {
            return Err(RemoteError::InvalidArgument(
                "ticket belongs to another plan",
            ));
        }
        let Some(Some(rec)) = self.plans.get(id) else {
            return Err(RemoteError::InvalidArgument("unknown plan"));
        };
        let b = rec.bind;
        if outputs.len() != b.n_out {
            return Err(RemoteError::Shape("wrong number of outputs"));
        }
        if outputs.iter().zip(&b.out_len).any(|(x, &n)| x.len() != n) {
            return Err(RemoteError::Shape("output length does not match the plan"));
        }
        let shm = self.shm();
        for (x, &off) in outputs.iter_mut().zip(&b.out_off) {
            if !shm.read_f32(off, x) {
                return Err(RemoteError::Protocol("output outside the data region"));
            }
        }
        self.last_host_ns = shm.header().job_host_ns.load(Ordering::Relaxed);
        self.job = None;
        Ok(())
    }

    /// Parse `brain_text` (and `adapter_text`, if any) here and in the host,
    /// and size the host's CPU thinker for `max_batch` rows and `max_trace`
    /// sampled traces. Init-time call. A bad file returns the plain,
    /// line-numbered error locally, before anything is sent.
    pub fn load_brain(
        &mut self,
        brain_text: &str,
        adapter_text: Option<&str>,
        max_batch: u32,
        max_trace: u32,
    ) -> Result<RemoteBrain> {
        self.load_brain_with(
            brain_text,
            adapter_text,
            &RemoteBrainOptions {
                max_batch,
                max_trace,
                ..RemoteBrainOptions::default()
            },
        )
    }

    /// [`Self::load_brain`] with every setting, the host thinker's threads
    /// among them ([`RemoteBrainOptions`]). (protocol 5)
    pub fn load_brain_with(
        &mut self,
        brain_text: &str,
        adapter_text: Option<&str>,
        o: &RemoteBrainOptions,
    ) -> Result<RemoteBrain> {
        let (max_batch, max_trace) = (o.max_batch, o.max_trace);
        self.check_alive()?;
        let brain = Brain::from_text(brain_text).map_err(|e| RemoteError::Host {
            code: code::INVALID_ARGUMENT,
            message: e.to_string(),
        })?;
        let stride = match adapter_text {
            Some(t) => ObservationAdapter::from_text(t, &brain)
                .map_err(|e| RemoteError::Host {
                    code: code::INVALID_ARGUMENT,
                    message: e.to_string(),
                })?
                .num_fields() as usize,
            None => brain.feature_count() as usize,
        };
        if max_batch == 0 {
            return Err(RemoteError::InvalidArgument("max_batch must be >= 1"));
        }
        let actions = brain.action_count() as usize;
        let (rows, traces) = (max_batch as usize, max_trace as usize);
        let lay = ThinkLayout::of(rows, stride, traces)
            .ok_or(RemoteError::InvalidArgument("max_batch too large"))?;
        if lay.bytes > self.shm().layout().data_bytes {
            return Err(RemoteError::InvalidArgument(
                "max_batch rows exceed RemoteOptions::data_bytes",
            ));
        }
        let id = self
            .brains
            .iter()
            .position(Option::is_none)
            .ok_or(RemoteError::InvalidArgument("too many remote brains"))?;
        let mut msg = Vec::new();
        LoadBrainMsg {
            brain_id: id as u32,
            max_batch,
            max_trace,
            threads: o.threads,
            gpu_rows: o.gpu_rows,
            brain_text: brain_text.to_owned(),
            adapter_text: adapter_text.map(str::to_owned),
        }
        .encode(&mut msg);
        let word_cap = (rows * CAND_WORDS)
            .max(rows * DECISION_WORDS)
            .max(traces * TRACE_WORDS);
        let timeout = self.opts.request_timeout;
        let answer = self.request(req::LOAD_BRAIN, &msg, timeout)?;
        // "features actions stride threads"; the thread count is informative only.
        let threads = answer
            .split_whitespace()
            .nth(3)
            .and_then(|t| t.parse().ok())
            .unwrap_or(1);
        self.brains[id] = Some(BrainRec {
            msg,
            actions,
            stride,
            max_batch: rows,
            max_trace: traces,
            threads,
            gpu_rows: o.gpu_rows,
            bytes: vec![0u8; word_cap * 4],
            words: vec![0u32; word_cap],
        });
        Ok(RemoteBrain(id as u32))
    }

    /// Threads the host's thinker runs this brain on (`None`: unknown brain).
    pub fn brain_threads(&self, brain: RemoteBrain) -> Option<u32> {
        self.brains
            .get(brain.0 as usize)
            .and_then(Option::as_ref)
            .map(|r| r.threads)
    }

    /// Create a life table of `max_residents` residents in the host
    /// ([`ekit_core::LifeTable::new`]). Init-time call. After a host loss
    /// [`Self::respawn`] re-creates it empty: residents start with no goal
    /// and no memory. (protocol 5)
    pub fn life_create(&mut self, max_residents: u32) -> Result<RemoteLife> {
        self.check_alive()?;
        if max_residents == 0 || max_residents > MAX_RESIDENTS {
            return Err(RemoteError::InvalidArgument(
                "max_residents must be 1..=MAX_RESIDENTS",
            ));
        }
        let id = self
            .lives
            .iter()
            .position(Option::is_none)
            .ok_or(RemoteError::InvalidArgument("too many remote life tables"))?;
        let msg = LifeMsg {
            life_id: id as u32,
            a: max_residents,
            b: 0,
        }
        .encode();
        let timeout = self.opts.request_timeout;
        self.request(req::LIFE_CREATE, &msg, timeout)?;
        self.lives[id] = Some(max_residents);
        Ok(RemoteLife(id as u32))
    }

    /// Free a life table in the host. Init-time call.
    pub fn life_destroy(&mut self, life: RemoteLife) -> Result<()> {
        let id = life.0 as usize;
        if self.lives.get(id).is_none_or(Option::is_none) {
            return Err(RemoteError::InvalidArgument("unknown life table"));
        }
        if self.lost.is_none() {
            let timeout = self.opts.request_timeout;
            let msg = LifeMsg {
                life_id: life.0,
                a: 0,
                b: 0,
            }
            .encode();
            match self.request(req::LIFE_DESTROY, &msg, timeout) {
                Ok(_) | Err(RemoteError::HostLost(_)) => {}
                Err(e) => return Err(e),
            }
        }
        self.lives[id] = None;
        Ok(())
    }

    /// Residents of a life table (`None`: unknown handle).
    pub fn life_max_residents(&self, life: RemoteLife) -> Option<u32> {
        self.lives.get(life.0 as usize).copied().flatten()
    }

    /// Free a brain in the host. Init-time call.
    pub fn unload_brain(&mut self, brain: RemoteBrain) -> Result<()> {
        let id = brain.0 as usize;
        if self.brains.get(id).is_none_or(Option::is_none) {
            return Err(RemoteError::InvalidArgument("unknown brain"));
        }
        if self.lost.is_none() {
            let timeout = self.opts.request_timeout;
            match self.request(req::UNLOAD_BRAIN, &brain.0.to_le_bytes(), timeout) {
                Ok(_) | Err(RemoteError::HostLost(_)) => {}
                Err(e) => return Err(e),
            }
        }
        self.brains[id] = None;
        Ok(())
    }

    /// Run the brain's CPU thinker in the host over `candidates.len()` rows.
    ///
    /// Same contract as [`ekit_core::CpuThinker::think_batch`]: `decisions` is
    /// in/out (rows that fail keep their last decision), `state_version` is
    /// echoed in the report for [`ekit_core::apply_decisions`], and up to
    /// `traces.len()` sampled traces are copied back. Waits for the host's
    /// answer, bounded by `request_timeout`. `Busy` while a GPU job is in
    /// flight. Allocates nothing on success.
    pub fn think(
        &mut self,
        brain: RemoteBrain,
        state_version: u64,
        raw_or_features: &[f32],
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
        traces: &mut [TraceEntry],
    ) -> Result<(ThinkReport, usize)> {
        self.think_impl(
            brain,
            None,
            false,
            state_version,
            raw_or_features,
            candidates,
            decisions,
            traces,
        )
    }

    /// [`Self::think`] with the brain's layers on the host's GPU
    /// ([`ekit_core::gpu::GpuThinker`]: the same three ids as the CPU thinker
    /// except where two verbs tie within GPU float noise). The brain must have
    /// been loaded with [`RemoteBrainOptions::gpu_rows`] `>= rows`. The
    /// helper owns the GPU, so the game process never touches it. Refused
    /// with `Busy` while a GPU job is in flight, like `think`. (protocol 7)
    pub fn think_gpu(
        &mut self,
        brain: RemoteBrain,
        state_version: u64,
        raw_or_features: &[f32],
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
        traces: &mut [TraceEntry],
    ) -> Result<(ThinkReport, usize)> {
        self.think_impl(
            brain,
            None,
            true,
            state_version,
            raw_or_features,
            candidates,
            decisions,
            traces,
        )
    }

    /// [`Self::think`] on the life path: the host runs
    /// [`ekit_core::CpuThinker::think_batch_life`] against `life`.
    /// `residents[r]` is row `r`'s resident, `pulse` the game's sim pulse.
    /// Same ids, scores and traces as in-process on the same table history.
    /// Allocates nothing on success. (protocol 5)
    #[allow(clippy::too_many_arguments)]
    pub fn think_life(
        &mut self,
        brain: RemoteBrain,
        life: RemoteLife,
        residents: &[u32],
        pulse: u64,
        state_version: u64,
        raw_or_features: &[f32],
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
        traces: &mut [TraceEntry],
    ) -> Result<(ThinkReport, usize)> {
        self.think_impl(
            brain,
            Some((life, residents, pulse)),
            false,
            state_version,
            raw_or_features,
            candidates,
            decisions,
            traces,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn think_impl(
        &mut self,
        brain: RemoteBrain,
        life: Option<(RemoteLife, &[u32], u64)>,
        gpu: bool,
        state_version: u64,
        raw_or_features: &[f32],
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
        traces: &mut [TraceEntry],
    ) -> Result<(ThinkReport, usize)> {
        self.check_alive()?;
        self.take_submit_response()?;
        if self.job.is_some() || self.pending_submit.is_some() {
            return Err(RemoteError::Busy);
        }
        let id = brain.0 as usize;
        let Some(Some(rec)) = self.brains.get_mut(id) else {
            return Err(RemoteError::InvalidArgument("unknown brain"));
        };
        let rows = candidates.len();
        if rows == 0 {
            return Err(RemoteError::Shape("rows must be >= 1"));
        }
        if rows > rec.max_batch {
            // Same status as the in-process thinker (CapacityExceeded).
            return Err(RemoteError::Host {
                code: code::CAPACITY,
                message: "rows exceed the brain's max_batch".into(),
            });
        }
        if gpu && rows > rec.gpu_rows as usize {
            return Err(RemoteError::Host {
                code: if rec.gpu_rows == 0 {
                    code::INVALID_ARGUMENT
                } else {
                    code::CAPACITY
                },
                message: if rec.gpu_rows == 0 {
                    "brain was loaded without a GPU thinker (gpu_rows = 0)".into()
                } else {
                    "rows exceed the brain's gpu_rows".into()
                },
            });
        }
        if decisions.len() != rows || raw_or_features.len() != rows * rec.stride {
            return Err(RemoteError::Shape(
                "raw or decisions length does not match the rows",
            ));
        }
        if let Some((l, res, _)) = life {
            if res.len() != rows {
                return Err(RemoteError::Shape(
                    "residents length does not match the rows",
                ));
            }
            let Some(Some(max)) = self.lives.get(l.0 as usize) else {
                return Err(RemoteError::InvalidArgument("unknown life table"));
            };
            if res.iter().any(|&r| r >= *max) {
                return Err(RemoteError::InvalidArgument("resident index out of range"));
            }
        }
        let Some(Some(rec)) = self.brains.get_mut(id) else {
            return Err(RemoteError::InvalidArgument("unknown brain"));
        };
        let lay = ThinkLayout::of(rows, rec.stride, rec.max_trace)
            .ok_or(RemoteError::InvalidArgument("layout overflow"))?;
        let file = self.file.shm.as_ref().expect("shared memory mapped");
        let mut ok = file.write_f32(lay.raw_off, raw_or_features);
        if let Some((_, res, _)) = life {
            ok = ok && put_words(file, lay.res_off, res, &mut rec.bytes);
        }
        for (i, c) in candidates.iter().enumerate() {
            cand_to_words(c, &mut rec.words[i * CAND_WORDS..(i + 1) * CAND_WORDS]);
        }
        ok = ok
            && put_words(
                file,
                lay.cand_off,
                &rec.words[..rows * CAND_WORDS],
                &mut rec.bytes,
            );
        for (i, d) in decisions.iter().enumerate() {
            decision_to_words(
                d,
                &mut rec.words[i * DECISION_WORDS..(i + 1) * DECISION_WORDS],
            );
        }
        ok = ok
            && put_words(
                file,
                lay.dec_off,
                &rec.words[..rows * DECISION_WORDS],
                &mut rec.bytes,
            );
        if !ok {
            return Err(RemoteError::InvalidArgument("rows outside the data region"));
        }
        let msg = ThinkMsg {
            brain_id: brain.0,
            rows: rows as u32,
            state_version,
            life: life.map(|(l, _, _)| l.0),
            pulse: life.map_or(0, |(_, _, p)| p),
            gpu,
        }
        .encode();
        let timeout = self.opts.request_timeout;
        let (status, len) =
            self.post_and_wait(req::THINK, &msg, THINK_MSG_BYTES as u32, timeout)?;
        if status != code::OK {
            // Error path: allocating the message is fine here.
            let mut buf = vec![0u8; len];
            self.shm().read(Region::Response, 0, &mut buf);
            return Err(RemoteError::Host {
                code: status,
                message: String::from_utf8_lossy(&buf).into_owned(),
            });
        }
        if len != REPORT_BYTES {
            return Err(RemoteError::Protocol("bad think report length"));
        }
        let mut rb = [0u8; REPORT_BYTES];
        self.shm().read(Region::Response, 0, &mut rb);
        let rep = report_from_bytes(&rb).map_err(RemoteError::Protocol)?;
        if rep.state_version != state_version
            || (u64::from(rep.rows_processed)
                + u64::from(rep.rows_failed)
                + u64::from(rep.rows_no_legal))
                != rows as u64
            || rep.trace_count as usize > rec_max_trace(&self.brains, id)
        {
            return Err(RemoteError::Protocol(
                "think report does not match the request",
            ));
        }
        let file = self.file.shm.as_ref().expect("shared memory mapped");
        let Some(Some(rec)) = self.brains.get_mut(id) else {
            return Err(RemoteError::InvalidArgument("unknown brain"));
        };
        if !get_words(
            file,
            lay.dec_off,
            rows * DECISION_WORDS,
            &mut rec.bytes,
            &mut rec.words,
        ) {
            return Err(RemoteError::Protocol("decisions outside the data region"));
        }
        // Do not trust the host: every row is either kept (old decision, verb_id
        // re-indexed) or a
        // legal verb aimed at a nominated legal target and waypoint (or NO_ID).
        // All rows are checked before any is written, so a bad answer changes nothing.
        let actions = rec.actions;
        for (i, (d, c)) in decisions.iter().zip(candidates).enumerate() {
            let got = decision_from_words(&rec.words[i * DECISION_WORDS..(i + 1) * DECISION_WORDS]);
            // A kept row carries its old decision with verb_id re-indexed
            // into this pulse's legal list (NO_ID when no longer listed).
            let kept = got.verb_id == legal_slot(c, d.action_id)
                && got.action_id == d.action_id
                && got.target_id == d.target_id
                && got.waypoint_id == d.waypoint_id
                && got.score.to_bits() == d.score.to_bits();
            if kept {
                continue;
            }
            // verb_id indexes this row's legal list and must name action_id.
            // An over-long list is a failed row, so no fresh answer is valid for it.
            let lc = c.legal_count as usize;
            let in_list = lc <= c.legal_verbs.len()
                && (got.verb_id as usize) < lc
                && c.legal_verbs[got.verb_id as usize] == got.action_id
                && (got.action_id as usize) < actions;
            let nominated = |id: u32, ids: &[u32], mask: u32| {
                id == NO_ID
                    || ids
                        .iter()
                        .enumerate()
                        .any(|(s, &x)| x == id && mask & (1 << s) != 0)
            };
            let ok = in_list
                && got.score.is_finite()
                && nominated(got.target_id, &c.target_ids, c.target_mask)
                && nominated(got.waypoint_id, &c.waypoint_ids, c.waypoint_mask);
            if !ok {
                return Err(RemoteError::Protocol("host returned an illegal decision"));
            }
        }
        for (i, d) in decisions.iter_mut().enumerate() {
            *d = decision_from_words(&rec.words[i * DECISION_WORDS..(i + 1) * DECISION_WORDS]);
        }
        let n_tr = (rep.trace_count as usize).min(traces.len());
        if !get_words(
            file,
            lay.trace_off,
            n_tr * TRACE_WORDS,
            &mut rec.bytes,
            &mut rec.words,
        ) {
            return Err(RemoteError::Protocol("traces outside the data region"));
        }
        for (i, t) in traces[..n_tr].iter_mut().enumerate() {
            *t = trace_from_words(&rec.words[i * TRACE_WORDS..(i + 1) * TRACE_WORDS]);
        }
        Ok((rep, n_tr))
    }

    /// One per-resident `LIFE_*` request; `info` reads the snapshot back.
    fn life_request(&mut self, kind: u32, m: LifeMsg) -> Result<Option<ResidentInfo>> {
        self.check_alive()?;
        let Some(Some(max)) = self.lives.get(m.life_id as usize) else {
            return Err(RemoteError::InvalidArgument("unknown life table"));
        };
        if m.a >= *max {
            return Err(RemoteError::InvalidArgument("resident index out of range"));
        }
        let timeout = self.opts.request_timeout;
        let bytes = m.encode();
        let (status, len) = self.post_and_wait(kind, &bytes, bytes.len() as u32, timeout)?;
        if status != code::OK {
            let mut buf = vec![0u8; len];
            self.shm().read(Region::Response, 0, &mut buf);
            return Err(RemoteError::Host {
                code: status,
                message: String::from_utf8_lossy(&buf).into_owned(),
            });
        }
        if kind != req::LIFE_INFO {
            return Ok(None);
        }
        if len != RESIDENT_BYTES {
            return Err(RemoteError::Protocol("bad resident info length"));
        }
        let mut rb = [0u8; RESIDENT_BYTES];
        self.shm().read(Region::Response, 0, &mut rb);
        resident_from_bytes(&rb)
            .map(Some)
            .map_err(RemoteError::Protocol)
    }

    /// [`ekit_core::LifeTable::push_event`] in the host. Waits for the host's
    /// answer (one small request). Allocates nothing on success. (protocol 5)
    pub fn life_push_event(
        &mut self,
        life: RemoteLife,
        resident: u32,
        event_id: u32,
    ) -> Result<()> {
        self.life_request(
            req::LIFE_EVENT,
            LifeMsg {
                life_id: life.0,
                a: resident,
                b: event_id,
            },
        )
        .map(|_| ())
    }

    /// [`ekit_core::LifeTable::clear`] in the host. (protocol 5)
    pub fn life_clear(&mut self, life: RemoteLife, resident: u32) -> Result<()> {
        self.life_request(
            req::LIFE_CLEAR,
            LifeMsg {
                life_id: life.0,
                a: resident,
                b: 0,
            },
        )
        .map(|_| ())
    }

    /// [`ekit_core::LifeTable::info`] of a resident in the host. (protocol 5)
    pub fn life_info(&mut self, life: RemoteLife, resident: u32) -> Result<ResidentInfo> {
        self.life_request(
            req::LIFE_INFO,
            LifeMsg {
                life_id: life.0,
                a: resident,
                b: 0,
            },
        )?
        .ok_or(RemoteError::Protocol("life info without a payload"))
    }

    /// [`ekit_core::CpuThinker::think_budget`] through the host: walk
    /// `cursor` over the population (`candidates.len()`), deciding as many
    /// NPCs as fit `budget_ns` (or exactly the cursor's fixed rows), in
    /// chunks of at most the brain's `max_batch`, each chunk one
    /// [`Self::think`]. The time measured is the game's: the round trip,
    /// including the copies. Traces of all chunks are written to `traces` in
    /// row order, at most the brain's `max_trace` in total as in-process (and
    /// at most `traces.len()`; `trace_count` says how many).
    /// Feed the report to [`ekit_core::apply_budget`]. Same decisions as the
    /// in-process filler in fixed-rows mode; in budgeted mode the same
    /// decisions for whichever rows were reached. A cursor in priority mode
    /// ([`CrowdCursor::with_priority`], `row_stride` = the brain's) works as
    /// in-process: the rows with the highest `priority + boost * age`, most
    /// important first, applied with [`ekit_core::apply_budget_rows`] and
    /// [`CrowdCursor::decided_rows`]. Allocates nothing on success.
    /// (protocol 5)
    #[allow(clippy::too_many_arguments)]
    pub fn think_budget(
        &mut self,
        brain: RemoteBrain,
        cursor: &mut CrowdCursor,
        budget_ns: u64,
        state_version: u64,
        raw_or_features: &[f32],
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
        traces: &mut [TraceEntry],
    ) -> Result<BudgetReport> {
        let t0 = Instant::now();
        self.check_alive()?;
        let pop = cursor.population() as usize;
        if candidates.len() != pop || decisions.len() != pop {
            return Err(RemoteError::Shape(
                "candidates and decisions must cover the cursor's population",
            ));
        }
        let Some(Some(rec)) = self.brains.get(brain.0 as usize) else {
            return Err(RemoteError::InvalidArgument("unknown brain"));
        };
        let (stride, max_batch) = (rec.stride, rec.max_batch);
        let trace_cap = traces.len().min(rec.max_trace);
        if raw_or_features.len() != pop * stride {
            return Err(RemoteError::Shape(
                "raw_or_features length does not match the population",
            ));
        }
        let fixed = cursor.fixed_rows() > 0;
        if !fixed && budget_ns == 0 {
            return Err(RemoteError::InvalidArgument(
                "budget_ns must be > 0 (or give the cursor fixed rows)",
            ));
        }
        let prioritized = cursor.is_prioritized();
        if prioritized && cursor.row_stride() != stride {
            return Err(RemoteError::Shape(
                "the priority cursor's row_stride differs from the brain's",
            ));
        }
        let planned = cursor.plan_rows() as usize;
        let mut rep = BudgetReport {
            first_row: if prioritized {
                u32::MAX
            } else {
                cursor.next_row()
            },
            budget_ns: if fixed { 0 } else { budget_ns },
            wall_clock: u32::from(!fixed),
            state_version,
            ..BudgetReport::default()
        };
        let mut done = 0usize;
        let mut pos = cursor.next_row() as usize;
        let mut n_tr = 0usize;
        // Priority mode (same steps as in-process): select, gather, chunks
        // over the cursor's scratch, scatter.
        let total = if prioritized {
            cursor.select(planned);
            cursor
                .gather(raw_or_features, candidates, decisions)
                .map_err(|_| RemoteError::Shape("priority gather: lengths differ"))?;
            pos = 0;
            cursor.selected()
        } else {
            planned
        };
        while done < total {
            let mut n = (total - done).min(max_batch);
            if !prioritized {
                n = n.min(pop - pos);
            }
            if !fixed {
                let left = budget_ns as f64 - t0.elapsed().as_nanos() as f64;
                n = n.min(cursor.rows_fitting(left) as usize);
                if done == 0 {
                    n = n.max(1);
                }
                if n == 0 {
                    break;
                }
            }
            let tc = Instant::now();
            let (r, k) = if prioritized {
                let (sraw, scands, sdecs) = cursor.scratch();
                self.think_impl(
                    brain,
                    None,
                    false,
                    state_version,
                    &sraw[pos * stride..(pos + n) * stride],
                    &scands[pos..pos + n],
                    &mut sdecs[pos..pos + n],
                    &mut traces[n_tr..trace_cap],
                )?
            } else {
                self.think_impl(
                    brain,
                    None,
                    false,
                    state_version,
                    &raw_or_features[pos * stride..(pos + n) * stride],
                    &candidates[pos..pos + n],
                    &mut decisions[pos..pos + n],
                    &mut traces[n_tr..trace_cap],
                )?
            };
            cursor.measure(
                n as u32,
                tc.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            );
            rep.rows_processed += r.rows_processed;
            rep.rows_failed += r.rows_failed;
            rep.rows_no_legal += r.rows_no_legal;
            rep.chunks += 1;
            n_tr += k;
            done += n;
            pos = if prioritized {
                pos + n
            } else {
                (pos + n) % pop
            };
        }
        if prioritized {
            cursor
                .scatter(done, decisions)
                .map_err(|_| RemoteError::Shape("priority scatter: lengths differ"))?;
        }
        let spent = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        rep.overrun = u32::from(cursor.finish(done as u32, planned as u32, budget_ns, spent));
        rep.rows_decided = done as u32;
        rep.trace_count = n_tr as u32;
        rep.next_row = cursor.next_row();
        rep.next_row_cap = cursor.row_cap();
        rep.spent_ns = spent;
        Ok(rep)
    }

    /// Non-blocking health check: `Ok` while the host is alive.
    pub fn check(&mut self) -> Result<()> {
        self.check_alive()
    }

    /// Whether the host was declared lost (and why).
    pub fn lost_reason(&self) -> Option<LostReason> {
        self.lost
    }

    /// Stop the old host (if any), start a new one on the same shared memory
    /// and re-create every plan (same [`RemotePlan`] ids). Outstanding
    /// tickets become invalid. Init-time call (blocks up to the timeouts).
    pub fn respawn(&mut self) -> Result<()> {
        self.stop_host();
        self.start_host()?;
        self.respawns += 1;
        let timeout = self.opts.request_timeout;
        // Re-create everything; one failed plan does not skip the brains. A
        // lost host stops the loop. The first error is returned.
        let mut first: Option<RemoteError> = None;
        let msgs: Vec<(u32, Vec<u8>)> = self
            .plans
            .iter()
            .flatten()
            .map(|r| (req::PREPARE, r.msg.clone()))
            .chain(
                self.brains
                    .iter()
                    .flatten()
                    .map(|r| (req::LOAD_BRAIN, r.msg.clone())),
            )
            .chain(self.lives.iter().enumerate().filter_map(|(i, l)| {
                l.map(|max| {
                    let m = LifeMsg {
                        life_id: i as u32,
                        a: max,
                        b: 0,
                    };
                    (req::LIFE_CREATE, m.encode().to_vec())
                })
            }))
            .collect();
        for (kind, msg) in msgs {
            if let Err(e) = self.request(kind, &msg, timeout) {
                let lost = matches!(e, RemoteError::HostLost(_));
                first.get_or_insert(e);
                if lost {
                    break;
                }
            }
        }
        match first {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Hard-kill the host (SIGKILL / TerminateProcess) without telling the
    /// client state machine, as a crash would. For tests and examples.
    pub fn kill_host(&mut self) {
        if let Some(c) = self.child.as_mut() {
            let _ = c.kill();
        }
    }

    /// OS process id of the current host.
    pub fn host_pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// Adapter of the host's engine, e.g. `"llvmpipe (Vulkan)"`, or
    /// `"none (CPU only)"` when the host runs without a GPU.
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    /// Whether the host has a GPU engine (see [`RemoteOptions::gpu`]).
    pub fn has_gpu(&self) -> bool {
        self.adapter != CPU_ONLY_NAME
    }

    /// Host wall time of the last job read (SUBMIT received to outputs written), ns.
    pub fn last_host_ns(&self) -> u64 {
        self.last_host_ns
    }

    /// Test only: send an arbitrary (malformed) request and wait for the
    /// answer. `claimed_len` is written as the request length.
    #[doc(hidden)]
    pub fn debug_raw_request(
        &mut self,
        kind: u32,
        payload: &[u8],
        claimed_len: u32,
    ) -> Result<String> {
        self.check_alive()?;
        let timeout = self.opts.request_timeout;
        self.request_raw(kind, payload, claimed_len, timeout)
    }

    /// Test only: fault injected into hosts started from now on.
    #[doc(hidden)]
    pub fn set_test_fault(&mut self, fault: Option<String>) {
        self.opts.test_fault = fault;
    }

    /// Number of successful respawns.
    pub fn respawns(&self) -> u32 {
        self.respawns
    }
}

fn rec_max_trace(brains: &[Option<BrainRec>], id: usize) -> usize {
    brains
        .get(id)
        .and_then(Option::as_ref)
        .map_or(0, |r| r.max_trace)
}

/// Copy `words` little-endian into the data region at `off` via `bytes`.
fn put_words(shm: &Shm, off: usize, words: &[u32], bytes: &mut [u8]) -> bool {
    let bb = &mut bytes[..words.len() * 4];
    for (c, w) in bb.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        c.copy_from_slice(&w.to_le_bytes());
    }
    shm.write(Region::Data, off, bb)
}

/// Copy `n` little-endian words out of the data region at `off`.
fn get_words(shm: &Shm, off: usize, n: usize, bytes: &mut [u8], words: &mut [u32]) -> bool {
    let bb = &mut bytes[..n * 4];
    if !shm.read(Region::Data, off, bb) {
        return false;
    }
    for (w, c) in words[..n].iter_mut().zip(bb.as_chunks::<4>().0) {
        *w = u32::from_le_bytes(*c);
    }
    true
}

impl Drop for RemoteEngine {
    fn drop(&mut self) {
        self.stop_host();
    }
}
