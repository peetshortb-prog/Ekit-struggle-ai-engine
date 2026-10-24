//! The game side: [`RemoteEngine`].
//!
//! Blocking vs non-blocking:
//! * [`RemoteEngine::spawn`], [`RemoteEngine::prepare`],
//!   [`RemoteEngine::destroy_plan`] and [`RemoteEngine::respawn`] are
//!   init-time calls. They wait for the host's answer, bounded by
//!   [`RemoteOptions::startup_timeout`] / [`RemoteOptions::request_timeout`].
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

use uae_core::gpu::{RingConfig, DEFAULT_TICK_BUDGET};
use uae_core::Graph;

use crate::host::FAULT_ENV;
pub use crate::proto::PrepareOpts;
use crate::proto::{
    code, encode_graph, encode_prepare, host_state, job_state, req, Bindings, InitMsg, Layout,
    MAGIC, MAX_PLANS, PAGE, PROTOCOL_VERSION,
};
use crate::shm::{new_path, Region, Shm};

/// Env var naming the `uae-host` executable.
pub const HOST_PATH_ENV: &str = "UAE_HOST_PATH";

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
    /// `uae-host` executable. `None`: `$UAE_HOST_PATH`, else `uae-host` next
    /// to the current executable or in its parent directory.
    pub host_path: Option<PathBuf>,
    /// Ring of the host's engine.
    pub ring: RingConfig,
    /// GPU timestamp timing in the host's engine.
    pub gpu_timing: bool,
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
    /// Test only: value of `UAE_HOST_FAULT` for the host (`panic`, `abort`,
    /// `hang` on the first submit).
    #[doc(hidden)]
    pub test_fault: Option<String>,
}

impl Default for RemoteOptions {
    fn default() -> Self {
        Self {
            host_path: None,
            ring: RingConfig::default(),
            gpu_timing: false,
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

/// Client of a `uae-host` helper process. Not `Sync`; use from one thread.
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
    /// Create the shared memory, start `uae-host` and create its engine.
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
        if let Some(p) = std::env::var_os(HOST_PATH_ENV) {
            return Ok(PathBuf::from(p));
        }
        let name = format!("uae-host{}", std::env::consts::EXE_SUFFIX);
        if let Ok(exe) = std::env::current_exe() {
            for dir in exe.ancestors().skip(1).take(2) {
                let p = dir.join(&name);
                if p.is_file() {
                    return Ok(p);
                }
            }
        }
        Err(RemoteError::Spawn(format!(
            "{name} not found; set {HOST_PATH_ENV} or RemoteOptions::host_path"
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
        let mut buf = vec![0u8; len];
        shm.read(Region::Response, 0, &mut buf);
        let msg = String::from_utf8_lossy(&buf).into_owned();
        // The host was busy with this request; restart the heartbeat window.
        self.beat_at = Instant::now();
        if status == code::OK {
            Ok(msg)
        } else {
            Err(RemoteError::Host {
                code: status,
                message: msg,
            })
        }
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
        for i in 0..self.plans.len() {
            let Some(msg) = self.plans[i].as_ref().map(|r| r.msg.clone()) else {
                continue;
            };
            self.request(req::PREPARE, &msg, timeout)?;
        }
        Ok(())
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

    /// Adapter of the host's engine, e.g. `"llvmpipe (Vulkan)"`.
    pub fn adapter(&self) -> &str {
        &self.adapter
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

impl Drop for RemoteEngine {
    fn drop(&mut self) {
        self.stop_host();
    }
}
