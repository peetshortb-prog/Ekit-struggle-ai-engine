//! The `uae-host` side: owns the `GpuEngine` and serves one client.
//!
//! Main loop (single thread): bump the heartbeat, handle a new request if
//! `req_seq` changed, advance the current job with `GpuEngine::tick` and
//! `poll_async`, then sleep briefly when idle. All per-plan buffers are
//! allocated at `PREPARE`; the per-frame job path (copy inputs, tick, poll,
//! read, copy outputs) allocates nothing in this crate.
//!
//! The host exits when the client asks (`SHUTDOWN` or the `shutdown` flag)
//! or when its stdin reaches EOF, i.e. when the client process is gone (a
//! watcher thread blocks on stdin), so it is never orphaned; it then also
//! deletes the shared file the dead client could not.
//!
//! Test-only fault injection: `UAE_HOST_FAULT=panic|abort|hang` makes the
//! host panic, abort or stop (without heartbeat) when it receives `SUBMIT`.

use std::io::Read;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use uae_core::gpu::{
    AsyncTicket, ContextOptions, EngineOptions, GpuContext, GpuEngine, GpuPlan, PlanOptions,
    RingConfig,
};
use uae_core::{Brain, CoreError, CpuThinker, Decision, NpcCandidates, ObservationAdapter};

use crate::proto::{
    cand_from_words, code, core_code, decision_from_words, decision_to_words, decode_prepare,
    host_state, job_state, report_to_bytes, req, trace_to_words, Bindings, InitMsg, LoadBrainMsg,
    Reader, ThinkLayout, CAND_WORDS, DECISION_WORDS, MAX_BINDINGS, MAX_BRAINS, MAX_PLANS,
    TRACE_WORDS,
};
use crate::shm::{Region, Shm};

/// Env var for test-only fault injection.
pub const FAULT_ENV: &str = "UAE_HOST_FAULT";

const IDLE_SLEEP: Duration = Duration::from_micros(200);
const GPU_WAIT_SLEEP: Duration = Duration::from_micros(50);

struct HostPlan {
    plan: GpuPlan,
    bind: Bindings,
    ins: Vec<Vec<f32>>,
    outs: Vec<Vec<f32>>,
}

/// One loaded brain: parsed once at `LOAD_BRAIN`, with every buffer the
/// `THINK` path needs sized for `max_batch` rows, so thinking allocates nothing.
struct HostBrain {
    brain: Brain,
    adapter: Option<ObservationAdapter>,
    thinker: CpuThinker,
    stride: usize,
    max_trace: usize,
    raw: Vec<f32>,
    mask: Vec<f32>,
    bytes: Vec<u8>,
    words: Vec<u32>,
    cands: Vec<NpcCandidates>,
    decs: Vec<Decision>,
}

struct Job {
    plan_id: usize,
    ticket: AsyncTicket,
    start: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    Panic,
    Abort,
    Hang,
}

struct Host {
    shm: Shm,
    engine: Option<GpuEngine>,
    budget: Duration,
    plans: Vec<Option<HostPlan>>,
    brains: Vec<Option<HostBrain>>,
    job: Option<Job>,
    req_buf: Vec<u8>,
    fault: Fault,
}

/// Entry point of the `uae-host` binary. Returns the process exit code.
pub fn host_main() -> i32 {
    let mut args = std::env::args_os().skip(1);
    let path = match (args.next(), args.next(), args.next()) {
        (Some(flag), Some(p), None) if flag == "--shm" => p,
        _ => {
            eprintln!("usage: uae-host --shm <path>  (started by uae-remote)");
            return 2;
        }
    };
    let shm = match Shm::open(path.as_ref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("uae-host: cannot open shared memory: {e}");
            return 2;
        }
    };
    // Exit as soon as the client goes away (its end of our stdin closes).
    // The client normally deletes the shared file; if it died, do it here.
    let orphan_path = std::path::PathBuf::from(&path);
    std::thread::spawn(move || {
        let mut buf = [0u8; 64];
        let mut stdin = std::io::stdin();
        loop {
            match stdin.read(&mut buf) {
                Ok(0) | Err(_) => {
                    let _ = std::fs::remove_file(&orphan_path);
                    std::process::exit(3)
                }
                Ok(_) => {}
            }
        }
    });
    let fault = match std::env::var(FAULT_ENV).as_deref() {
        Ok("panic") => Fault::Panic,
        Ok("abort") => Fault::Abort,
        Ok("hang") => Fault::Hang,
        _ => Fault::None,
    };
    let ctrl = shm.layout().ctrl_bytes;
    let h = shm.header();
    h.host_pid.store(std::process::id(), Ordering::Relaxed);
    let mut host = Host {
        shm,
        engine: None,
        budget: Duration::from_millis(1),
        plans: (0..MAX_PLANS).map(|_| None).collect(),
        brains: (0..MAX_BRAINS).map(|_| None).collect(),
        job: None,
        req_buf: Vec::with_capacity(ctrl),
        fault,
    };
    host.run();
    host.shm
        .header()
        .host_state
        .store(host_state::EXITED, Ordering::Release);
    0
}

impl Host {
    fn run(&mut self) {
        // The last answered request; a request posted before we started
        // (INIT) has a higher `req_seq` and is handled on the first pass.
        let mut handled = self.shm.header().resp_seq.load(Ordering::Acquire);
        loop {
            let h = self.shm.header();
            h.heartbeat.fetch_add(1, Ordering::Relaxed);
            if h.shutdown.load(Ordering::Acquire) != 0 {
                return;
            }
            let mut active = false;
            let seq = h.req_seq.load(Ordering::Acquire);
            if seq != handled {
                handled = seq;
                active = true;
                if !self.handle(seq) {
                    return;
                }
            }
            let mut waiting = false;
            if self.job.is_some() {
                active = true;
                waiting = self.progress();
            }
            if !active {
                std::thread::sleep(IDLE_SLEEP);
            } else if waiting {
                std::thread::sleep(GPU_WAIT_SLEEP);
            }
        }
    }

    fn respond(&self, seq: u64, status: u32, msg: &str) {
        let h = self.shm.header();
        let n = msg.len().min(self.shm.layout().ctrl_bytes);
        self.shm.write(Region::Response, 0, &msg.as_bytes()[..n]);
        h.resp_status.store(status, Ordering::Relaxed);
        h.resp_len.store(n as u32, Ordering::Relaxed);
        h.resp_seq.store(seq, Ordering::Release);
    }

    /// Handle request `seq`. Returns `false` to exit.
    fn handle(&mut self, seq: u64) -> bool {
        let h = self.shm.header();
        let kind = h.req_kind.load(Ordering::Relaxed);
        let len = h.req_len.load(Ordering::Relaxed) as usize;
        if len > self.shm.layout().ctrl_bytes {
            self.respond(
                seq,
                code::PROTOCOL,
                "request length exceeds the control region",
            );
            return true;
        }
        // Copy the payload out of shared memory before parsing it, so the
        // peer cannot change it under the parser. No reallocation: the
        // buffer has ctrl_bytes capacity.
        self.req_buf.clear();
        self.req_buf.resize(len, 0);
        self.shm.read(Region::Request, 0, &mut self.req_buf);
        let res = match kind {
            req::INIT => self.init(),
            req::PREPARE => self.prepare(),
            req::SUBMIT => self.submit(),
            req::DESTROY_PLAN => self.destroy(),
            req::LOAD_BRAIN => self.load_brain(),
            req::UNLOAD_BRAIN => self.unload_brain(),
            req::THINK => match self.think() {
                Ok(rep) => {
                    let h = self.shm.header();
                    self.shm.write(Region::Response, 0, &rep);
                    h.resp_status.store(code::OK, Ordering::Relaxed);
                    h.resp_len.store(rep.len() as u32, Ordering::Relaxed);
                    h.resp_seq.store(seq, Ordering::Release);
                    return true;
                }
                Err(e) => Err(e),
            },
            req::SHUTDOWN => {
                self.respond(seq, code::OK, "");
                return false;
            }
            _ => Err((code::PROTOCOL, "unknown request kind".into())),
        };
        match res {
            Ok(msg) => self.respond(seq, code::OK, &msg),
            Err((c, msg)) => self.respond(seq, c, &msg),
        }
        true
    }

    fn engine(&mut self) -> Result<&mut GpuEngine, (u32, String)> {
        self.engine
            .as_mut()
            .ok_or_else(|| (code::NOT_INITIALIZED, "engine not initialised".into()))
    }

    fn init(&mut self) -> Result<String, (u32, String)> {
        let h = self.shm.header();
        if self.engine.is_some() {
            return Err((code::PROTOCOL, "already initialised".into()));
        }
        let m = InitMsg::decode(&self.req_buf).map_err(proto_err)?;
        let ring = RingConfig {
            frames_in_flight: m.frames_in_flight,
            arena_bytes: m.arena_bytes,
            upload_bytes: m.upload_bytes,
            readback_bytes: m.readback_bytes,
            max_dispatches: m.max_dispatches,
        };
        let made = GpuContext::new_headless(&ContextOptions {
            timestamp_queries: m.gpu_timing,
            ..ContextOptions::default()
        })
        .and_then(|ctx| {
            GpuEngine::new_with(
                ctx,
                ring,
                EngineOptions {
                    gpu_timing: m.gpu_timing,
                    max_binding_bytes: (m.max_binding_bytes != 0).then_some(m.max_binding_bytes),
                },
            )
        });
        match made {
            Ok(e) => {
                let info = e.context().adapter_info();
                let name = format!("{} ({:?})", info.name, info.backend);
                self.engine = Some(e);
                self.budget = Duration::from_nanos(m.tick_budget_ns);
                h.host_state.store(host_state::READY, Ordering::Release);
                Ok(name)
            }
            Err(e) => {
                h.host_state.store(host_state::FAILED, Ordering::Release);
                Err(core_err(e))
            }
        }
    }

    fn prepare(&mut self) -> Result<String, (u32, String)> {
        let (id, o, g) = decode_prepare(&self.req_buf).map_err(proto_err)?;
        let id = id as usize;
        if id >= MAX_PLANS {
            return Err((code::UNKNOWN_PLAN, "plan id out of range".into()));
        }
        if self.job.as_ref().is_some_and(|j| j.plan_id == id) {
            return Err((code::BUSY, "plan slot has a job in flight".into()));
        }
        let bind = Bindings::of(&g).map_err(proto_err)?;
        if bind.bytes > self.shm.layout().data_bytes {
            return Err((
                code::CAPACITY,
                "plan tensors exceed the shared data region".into(),
            ));
        }
        let eng = self.engine()?;
        let po = PlanOptions { matmul: o.matmul };
        let plan = if o.cap_ns > 0 {
            eng.prepare_capped(&g, po, o.slice, Duration::from_nanos(o.cap_ns))
        } else if let Some(s) = o.slice {
            eng.prepare_sliced(&g, po, s)
        } else {
            eng.prepare_with(&g, po)
        }
        .map_err(core_err)?;
        self.plans[id] = Some(HostPlan {
            plan,
            ins: (0..bind.n_in).map(|i| vec![0.0; bind.in_len[i]]).collect(),
            outs: (0..bind.n_out)
                .map(|i| vec![0.0; bind.out_len[i]])
                .collect(),
            bind,
        });
        Ok(String::new())
    }

    fn submit(&mut self) -> Result<String, (u32, String)> {
        match self.fault {
            Fault::None => {}
            Fault::Panic => panic!("injected host panic ({FAULT_ENV}=panic)"),
            Fault::Abort => std::process::abort(),
            Fault::Hang => loop {
                std::thread::sleep(Duration::from_secs(1));
            },
        }
        let mut r = Reader::new(&self.req_buf);
        let id = r.u32().map_err(proto_err)? as usize;
        if r.u32().map_err(proto_err)? != 0 {
            return Err(proto_err("reserved field not 0"));
        }
        let ticket = r.u64().map_err(proto_err)?;
        r.finish().map_err(proto_err)?;
        if self.job.is_some() {
            return Err((code::BUSY, "a job is already in flight".into()));
        }
        let Some(eng) = self.engine.as_mut() else {
            return Err((code::NOT_INITIALIZED, "engine not initialised".into()));
        };
        let Some(p) = self.plans.get_mut(id).and_then(Option::as_mut) else {
            return Err((code::UNKNOWN_PLAN, "no such plan".into()));
        };
        for (i, buf) in p.ins.iter_mut().enumerate() {
            if !self.shm.read_f32(p.bind.in_off[i], buf) {
                return Err(proto_err("input outside the data region"));
            }
        }
        let mut ins: [&[f32]; MAX_BINDINGS] = [&[]; MAX_BINDINGS];
        for (slot, b) in ins.iter_mut().zip(&p.ins) {
            *slot = b;
        }
        let t = eng
            .submit_budgeted(&p.plan, &ins[..p.bind.n_in])
            .map_err(core_err)?;
        self.job = Some(Job {
            plan_id: id,
            ticket: t,
            start: Instant::now(),
        });
        let h = self.shm.header();
        h.job_seq.store(ticket, Ordering::Relaxed);
        h.job_status.store(code::OK, Ordering::Relaxed);
        h.job_state.store(job_state::RUNNING, Ordering::Release);
        Ok(String::new())
    }

    fn destroy(&mut self) -> Result<String, (u32, String)> {
        let mut r = Reader::new(&self.req_buf);
        let id = r.u32().map_err(proto_err)? as usize;
        r.finish().map_err(proto_err)?;
        if id >= MAX_PLANS {
            return Err((code::UNKNOWN_PLAN, "plan id out of range".into()));
        }
        if self.job.as_ref().is_some_and(|j| j.plan_id == id) {
            return Err((code::BUSY, "plan has a job in flight".into()));
        }
        self.plans[id] = None;
        Ok(String::new())
    }

    fn load_brain(&mut self) -> Result<String, (u32, String)> {
        let m = LoadBrainMsg::decode(&self.req_buf).map_err(proto_err)?;
        let id = m.brain_id as usize;
        if id >= MAX_BRAINS {
            return Err((code::UNKNOWN_BRAIN, "brain id out of range".into()));
        }
        // Parse and check here, at load, never on the THINK path.
        let brain = Brain::from_text(&m.brain_text).map_err(core_err)?;
        let adapter = match &m.adapter_text {
            Some(t) => Some(ObservationAdapter::from_text(t, &brain).map_err(core_err)?),
            None => None,
        };
        let rows = m.max_batch as usize;
        let stride = adapter
            .as_ref()
            .map_or(brain.feature_count() as usize, |a| a.num_fields() as usize);
        let a = brain.action_count() as usize;
        let lay = ThinkLayout::of(rows, stride, a, m.max_trace as usize)
            .filter(|l| l.bytes <= self.shm.layout().data_bytes)
            .ok_or_else(|| {
                (
                    code::CAPACITY,
                    "max_batch rows do not fit the shared data region".to_string(),
                )
            })?;
        let thinker = CpuThinker::new(&brain, m.max_batch, m.max_trace).map_err(core_err)?;
        let word_cap = (rows * CAND_WORDS)
            .max(rows * DECISION_WORDS)
            .max(m.max_trace as usize * TRACE_WORDS);
        let oom = || {
            (
                code::CAPACITY,
                "host could not allocate the brain's buffers".to_string(),
            )
        };
        let hb = HostBrain {
            raw: filled(lay.raw_len, 0.0f32).ok_or_else(oom)?,
            mask: filled(lay.mask_len, 0.0f32).ok_or_else(oom)?,
            bytes: filled(word_cap * 4, 0u8).ok_or_else(oom)?,
            words: filled(word_cap, 0u32).ok_or_else(oom)?,
            cands: filled(rows, NpcCandidates::default()).ok_or_else(oom)?,
            decs: filled(rows, Decision::default()).ok_or_else(oom)?,
            stride,
            max_trace: m.max_trace as usize,
            thinker,
            adapter,
            brain: brain.clone(),
        };
        self.brains[id] = Some(hb);
        Ok(format!(
            "{} {} {}",
            brain.feature_count(),
            brain.action_count(),
            stride
        ))
    }

    fn unload_brain(&mut self) -> Result<String, (u32, String)> {
        let mut r = Reader::new(&self.req_buf);
        let id = r.u32().map_err(proto_err)? as usize;
        r.finish().map_err(proto_err)?;
        if id >= MAX_BRAINS {
            return Err((code::UNKNOWN_BRAIN, "brain id out of range".into()));
        }
        self.brains[id] = None;
        Ok(String::new())
    }

    /// One CPU-thinker batch over rows in the data region. Allocates nothing.
    fn think(&mut self) -> Result<[u8; crate::proto::REPORT_BYTES], (u32, String)> {
        let mut r = Reader::new(&self.req_buf);
        let id = r.u32().map_err(proto_err)? as usize;
        let rows = r.u32().map_err(proto_err)? as usize;
        let state_version = r.u64().map_err(proto_err)?;
        r.finish().map_err(proto_err)?;
        if self.job.is_some() {
            return Err((code::BUSY, "a GPU job is using the data region".into()));
        }
        let Some(b) = self.brains.get_mut(id).and_then(Option::as_mut) else {
            return Err((code::UNKNOWN_BRAIN, "no such brain".into()));
        };
        if rows == 0 || rows > b.thinker.max_batch() as usize {
            return Err((
                code::CAPACITY,
                "rows must be between 1 and the brain's max_batch".into(),
            ));
        }
        let a = b.brain.action_count() as usize;
        let lay = ThinkLayout::of(rows, b.stride, a, b.max_trace)
            .ok_or_else(|| proto_err("layout overflow"))?;
        let shm = &self.shm;
        let read_words = |off: usize, n: usize, bytes: &mut [u8], words: &mut [u32]| -> bool {
            let bb = &mut bytes[..n * 4];
            if !shm.read(Region::Data, off, bb) {
                return false;
            }
            for (w, c) in words[..n].iter_mut().zip(bb.as_chunks::<4>().0) {
                *w = u32::from_le_bytes(*c);
            }
            true
        };
        if !shm.read_f32(lay.raw_off, &mut b.raw[..lay.raw_len])
            || !shm.read_f32(lay.mask_off, &mut b.mask[..lay.mask_len])
            || !read_words(lay.cand_off, rows * CAND_WORDS, &mut b.bytes, &mut b.words)
        {
            return Err(proto_err("think rows outside the data region"));
        }
        for (i, c) in b.cands[..rows].iter_mut().enumerate() {
            *c = cand_from_words(&b.words[i * CAND_WORDS..(i + 1) * CAND_WORDS]);
        }
        if !read_words(
            lay.dec_off,
            rows * DECISION_WORDS,
            &mut b.bytes,
            &mut b.words,
        ) {
            return Err(proto_err("decisions outside the data region"));
        }
        for (i, d) in b.decs[..rows].iter_mut().enumerate() {
            *d = decision_from_words(&b.words[i * DECISION_WORDS..(i + 1) * DECISION_WORDS]);
        }
        let rep = b
            .thinker
            .think_batch(
                &b.brain,
                state_version,
                b.adapter.as_ref(),
                &b.raw[..lay.raw_len],
                b.stride,
                &b.mask[..lay.mask_len],
                &b.cands[..rows],
                &mut b.decs[..rows],
                rows as u32,
            )
            .map_err(core_err)?;
        let write_words = |off: usize, words: &[u32], bytes: &mut [u8]| {
            let bb = &mut bytes[..words.len() * 4];
            for (c, w) in bb.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                c.copy_from_slice(&w.to_le_bytes());
            }
            shm.write(Region::Data, off, bb)
        };
        for (i, d) in b.decs[..rows].iter().enumerate() {
            decision_to_words(
                d,
                &mut b.words[i * DECISION_WORDS..(i + 1) * DECISION_WORDS],
            );
        }
        if !write_words(lay.dec_off, &b.words[..rows * DECISION_WORDS], &mut b.bytes) {
            return Err(proto_err("decisions outside the data region"));
        }
        let traces = b.thinker.traces();
        for (i, t) in traces.iter().enumerate() {
            trace_to_words(t, &mut b.words[i * TRACE_WORDS..(i + 1) * TRACE_WORDS]);
        }
        if !write_words(
            lay.trace_off,
            &b.words[..traces.len() * TRACE_WORDS],
            &mut b.bytes,
        ) {
            return Err(proto_err("traces outside the data region"));
        }
        Ok(report_to_bytes(&rep))
    }

    /// Advance the job. Returns `true` when waiting for the GPU.
    fn progress(&mut self) -> bool {
        let (Some(job), Some(eng)) = (self.job.as_ref(), self.engine.as_mut()) else {
            return false;
        };
        let (ticket, plan_id, start) = (job.ticket, job.plan_id, job.start);
        let Some(p) = self.plans[plan_id].as_mut() else {
            return false;
        };
        let h = self.shm.header();
        let fail = |eng: &mut GpuEngine, e: CoreError| {
            eprintln!("uae-host: job failed: {e}");
            let _ = eng.release_async(ticket);
            h.job_status.store(core_code(&e), Ordering::Relaxed);
            h.job_state.store(job_state::FAILED, Ordering::Release);
        };
        let rep = match eng.tick(self.budget) {
            Ok(r) => r,
            Err(e) => {
                fail(eng, e);
                self.job = None;
                return false;
            }
        };
        match eng.poll_async(ticket) {
            Ok(false) => rep.waiting_for_gpu || rep.dispatches == 0,
            Ok(true) => {
                let mut outs: [&mut [f32]; MAX_BINDINGS] = Default::default();
                for (slot, b) in outs.iter_mut().zip(p.outs.iter_mut()) {
                    *slot = b;
                }
                match eng.read_async(&p.plan, ticket, &mut outs[..p.bind.n_out]) {
                    Ok(()) => {
                        for (i, b) in p.outs.iter().enumerate() {
                            self.shm.write_f32(p.bind.out_off[i], b);
                        }
                        h.job_host_ns
                            .store(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        h.job_status.store(code::OK, Ordering::Relaxed);
                        h.job_state.store(job_state::DONE, Ordering::Release);
                    }
                    Err(e) => fail(eng, e),
                }
                self.job = None;
                false
            }
            Err(e) => {
                fail(eng, e);
                self.job = None;
                false
            }
        }
    }
}

/// `n` copies of `v`, or `None` if the memory is not there.
fn filled<T: Clone>(n: usize, v: T) -> Option<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).ok()?;
    out.resize(n, v);
    Some(out)
}

fn proto_err(m: &'static str) -> (u32, String) {
    (code::PROTOCOL, m.to_string())
}

fn core_err(e: CoreError) -> (u32, String) {
    (core_code(&e), e.to_string())
}
