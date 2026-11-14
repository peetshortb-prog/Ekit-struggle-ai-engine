//! Wire format shared by the client and `ekt-host`.
//!
//! The shared file is laid out as
//!
//! ```text
//! [0, HEADER_BYTES)                      Header (all fields atomic)
//! [req_off, req_off + ctrl_bytes)        request payload  (client writes)
//! [resp_off, resp_off + ctrl_bytes)      response payload (host writes)
//! [data_off, data_off + data_bytes)      tensor data of the one job in flight
//! ```
//!
//! Every offset is a multiple of the 4 KiB page size. Both sides treat the
//! other as untrusted: every length or offset read from the shared memory is
//! copied into a local first and validated against the local layout before it
//! is used, payloads are copied out of shared memory before they are parsed,
//! and no Rust reference ever points into the payload or data regions (only
//! raw-pointer copies), so a misbehaving peer can at worst produce wrong
//! numbers or a protocol error.

use std::sync::atomic::{AtomicU32, AtomicU64};

use ekit_core::gpu::{MatmulKernel, SliceOptions};
use ekit_core::{CoreError, Graph, Op, Shape, ValueId, MAX_RANK};

/// `"UAEHOST1"`.
pub const MAGIC: u64 = 0x5541_4548_4f53_5431;
/// Bumped on any change of the layout or the messages.
pub const PROTOCOL_VERSION: u32 = 10;
/// Page size used for alignment of every region.
pub const PAGE: usize = 4096;
/// Bytes reserved for [`Header`].
pub const HEADER_BYTES: usize = PAGE;
/// Largest accepted request/response region.
pub const MAX_CTRL_BYTES: usize = 16 << 20;
/// Largest accepted data region.
pub const MAX_DATA_BYTES: usize = 1 << 32;
/// Max inputs or outputs of a remote plan.
pub const MAX_BINDINGS: usize = 16;
/// Plan table size of the host (plan ids are `0..MAX_PLANS`).
pub const MAX_PLANS: usize = 64;
/// Max values (inputs + nodes) of a graph sent to the host.
pub const MAX_GRAPH_VALUES: usize = 1 << 16;
/// Brain table size of the host (brain ids are `0..MAX_BRAINS`).
pub const MAX_BRAINS: usize = 16;
/// Life table slots of the host (life ids are `0..MAX_LIVES`).
pub const MAX_LIVES: usize = 16;
/// Largest life table the host creates (`LifeTable::new`'s own bound; checked
/// here too, so a 12-byte message cannot make the host allocate).
pub const MAX_RESIDENTS: u32 = ekit_core::MAX_POPULATION;

/// Request kinds (`Header::req_kind`).
pub mod req {
    /// Create the engine. Must be the first request.
    pub const INIT: u32 = 1;
    /// Compile a graph into plan slot `plan_id`.
    pub const PREPARE: u32 = 2;
    /// Start a job: inputs are in the data region.
    pub const SUBMIT: u32 = 3;
    /// Free plan slot `plan_id`.
    pub const DESTROY_PLAN: u32 = 4;
    /// Exit cleanly.
    pub const SHUTDOWN: u32 = 5;
    /// Parse a text brain (and optional adapter) into brain slot `brain_id`
    /// and size its CPU thinker. Init-time. (protocol 2)
    pub const LOAD_BRAIN: u32 = 6;
    /// Run the CPU thinker of a brain slot over rows in the data region and
    /// answer with the report. Synchronous; refused while a GPU job is in
    /// flight, because both use the data region. (protocol 2)
    pub const THINK: u32 = 7;
    /// Free brain slot `brain_id`. (protocol 2)
    pub const UNLOAD_BRAIN: u32 = 8;
    /// Create a life table (`LifeTable::new`) in life slot `life_id`.
    /// Init-time. (protocol 5)
    pub const LIFE_CREATE: u32 = 9;
    /// Free life slot `life_id`. (protocol 5)
    pub const LIFE_DESTROY: u32 = 10;
    /// Record one event in a resident (`LifeTable::push_event`). (protocol 5)
    pub const LIFE_EVENT: u32 = 11;
    /// Forget a resident (`LifeTable::clear`). (protocol 5)
    pub const LIFE_CLEAR: u32 = 12;
    /// Snapshot of a resident (`LifeTable::info`); the response payload is
    /// the encoded `ResidentInfo`. (protocol 5)
    pub const LIFE_INFO: u32 = 13;
}

/// Host status codes (`Header::resp_status`, `Header::job_status`).
pub mod code {
    pub const OK: u32 = 0;
    pub const SHAPE: u32 = 1;
    pub const CAPACITY: u32 = 2;
    pub const INVALID_ARGUMENT: u32 = 3;
    pub const NO_ADAPTER: u32 = 4;
    pub const DEVICE: u32 = 5;
    pub const BUSY: u32 = 6;
    pub const NOT_READY: u32 = 7;
    pub const STALE: u32 = 8;
    /// Malformed message (bad length, unknown kind, inconsistent graph ...).
    pub const PROTOCOL: u32 = 9;
    /// Plan slot empty or out of range.
    pub const UNKNOWN_PLAN: u32 = 10;
    /// Request before a successful `INIT`.
    pub const NOT_INITIALIZED: u32 = 11;
    /// Brain slot empty or out of range.
    pub const UNKNOWN_BRAIN: u32 = 12;
    /// Life slot empty or out of range.
    pub const UNKNOWN_LIFE: u32 = 13;
}

/// `Header::host_state` values.
pub mod host_state {
    pub const STARTING: u32 = 0;
    pub const READY: u32 = 1;
    pub const FAILED: u32 = 2;
    pub const EXITED: u32 = 3;
}

/// `Header::job_state` values.
pub mod job_state {
    pub const IDLE: u32 = 0;
    pub const RUNNING: u32 = 1;
    pub const DONE: u32 = 2;
    pub const FAILED: u32 = 3;
}

/// Shared header. Only atomics, so concurrent access from both processes is
/// well defined; any bit pattern is a valid value.
///
/// Requests: the client writes the payload, `req_kind`, `req_len`, then
/// `req_seq` (Release). The host reads `req_seq` (Acquire), handles it and
/// answers with payload, `resp_status`, `resp_len`, then `resp_seq = req_seq`
/// (Release). At most one request is outstanding.
#[repr(C)]
pub struct Header {
    pub magic: AtomicU64,
    pub version: AtomicU32,
    pub _pad0: AtomicU32,
    pub ctrl_bytes: AtomicU64,
    pub data_bytes: AtomicU64,
    pub host_state: AtomicU32,
    pub host_pid: AtomicU32,
    /// Incremented by the host on every loop iteration.
    pub heartbeat: AtomicU64,
    pub req_seq: AtomicU64,
    pub req_kind: AtomicU32,
    pub req_len: AtomicU32,
    pub resp_seq: AtomicU64,
    pub resp_status: AtomicU32,
    pub resp_len: AtomicU32,
    /// Ticket of the current/last job.
    pub job_seq: AtomicU64,
    pub job_state: AtomicU32,
    pub job_status: AtomicU32,
    /// Host wall time from SUBMIT to outputs written, ns.
    pub job_host_ns: AtomicU64,
    /// Set by the client to ask the host to exit.
    pub shutdown: AtomicU32,
    pub _pad1: AtomicU32,
}

const _: () = assert!(std::mem::size_of::<Header>() <= HEADER_BYTES);
const _: () = assert!(std::mem::align_of::<Header>() <= PAGE);

/// Region sizes; every offset derives from these two numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub ctrl_bytes: usize,
    pub data_bytes: usize,
}

impl Layout {
    /// Validate sizes (page multiples, within limits, total without overflow).
    pub fn new(ctrl_bytes: u64, data_bytes: u64) -> Result<Self, &'static str> {
        let ok = |v: u64, max: usize| v > 0 && v.is_multiple_of(PAGE as u64) && v <= max as u64;
        if !ok(ctrl_bytes, MAX_CTRL_BYTES) {
            return Err("control region size invalid");
        }
        if !ok(data_bytes, MAX_DATA_BYTES) {
            return Err("data region size invalid");
        }
        let l = Layout {
            ctrl_bytes: usize::try_from(ctrl_bytes).map_err(|_| "control region too big")?,
            data_bytes: usize::try_from(data_bytes).map_err(|_| "data region too big")?,
        };
        l.total().ok_or("shared memory size overflows")?;
        Ok(l)
    }
    pub fn req_off(&self) -> usize {
        HEADER_BYTES
    }
    pub fn resp_off(&self) -> usize {
        HEADER_BYTES + self.ctrl_bytes
    }
    pub fn data_off(&self) -> usize {
        HEADER_BYTES + 2 * self.ctrl_bytes
    }
    pub fn total(&self) -> Option<usize> {
        self.ctrl_bytes
            .checked_mul(2)?
            .checked_add(HEADER_BYTES)?
            .checked_add(self.data_bytes)
    }
}

/// Map an engine error to a wire code.
pub fn core_code(e: &CoreError) -> u32 {
    match e {
        CoreError::InvalidShape(_)
        | CoreError::ShapeMismatch(_)
        | CoreError::LengthMismatch { .. } => code::SHAPE,
        CoreError::CapacityExceeded(_) => code::CAPACITY,
        CoreError::InvalidId(_)
        | CoreError::InvalidInput(_)
        | CoreError::InvalidBrain(_)
        | CoreError::InvalidAdapter(_)
        | CoreError::FileSyntax { .. }
        | CoreError::File { .. }
        | CoreError::Replay(_)
        | CoreError::InvalidRow { .. }
        // Stale state is decided by the client (`apply_decisions`), never by
        // the host, so it cannot come back over the wire.
        | CoreError::StaleState { .. } => code::INVALID_ARGUMENT,
        CoreError::NoAdapter(_) => code::NO_ADAPTER,
        CoreError::DeviceRequest(_) | CoreError::Device(_) | CoreError::Map(_) => code::DEVICE,
        CoreError::Busy => code::BUSY,
        CoreError::NotReady => code::NOT_READY,
        CoreError::StaleTicket => code::STALE,
        // `CoreError` is non-exhaustive.
        _ => code::INVALID_ARGUMENT,
    }
}

// ------------------------------------------------------------------ codec

/// Bounds-checked little-endian reader over a local copy of a payload.
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take<const N: usize>(&mut self) -> Result<[u8; N], &'static str> {
        let end = self.pos.checked_add(N).ok_or("truncated message")?;
        let s = self.buf.get(self.pos..end).ok_or("truncated message")?;
        self.pos = end;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }
    pub fn u32(&mut self) -> Result<u32, &'static str> {
        self.take::<4>().map(u32::from_le_bytes)
    }
    pub fn u64(&mut self) -> Result<u64, &'static str> {
        self.take::<8>().map(u64::from_le_bytes)
    }
    pub fn rest(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }
    pub fn finish(&self) -> Result<(), &'static str> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err("trailing bytes in message")
        }
    }
}

pub fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Engine settings carried by `INIT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitMsg {
    pub frames_in_flight: u32,
    pub max_dispatches: u32,
    pub arena_bytes: u64,
    pub upload_bytes: u64,
    pub readback_bytes: u64,
    pub gpu_timing: bool,
    /// `gpu_mode::*`: whether the host must, may or must not create a GPU
    /// engine. (protocol 7)
    pub gpu_mode: u32,
    pub max_binding_bytes: u64,
    pub tick_budget_ns: u64,
}

/// `InitMsg::gpu_mode` values.
pub mod gpu_mode {
    /// Create the GPU engine; no adapter fails `INIT` (the behaviour before protocol 7).
    pub const REQUIRED: u32 = 0;
    /// Create the GPU engine if an adapter exists, else run CPU-only.
    pub const OPTIONAL: u32 = 1;
    /// Never touch the GPU: the CPU thinker, life, hot-swap and the budget
    /// filler only. `PREPARE`, `SUBMIT` and a GPU thinker answer `NO_ADAPTER`.
    pub const OFF: u32 = 2;
}

impl InitMsg {
    pub fn encode(&self, out: &mut Vec<u8>) {
        put_u32(out, self.frames_in_flight);
        put_u32(out, self.max_dispatches);
        put_u64(out, self.arena_bytes);
        put_u64(out, self.upload_bytes);
        put_u64(out, self.readback_bytes);
        put_u32(out, self.gpu_timing as u32);
        put_u32(out, self.gpu_mode);
        put_u64(out, self.max_binding_bytes);
        put_u64(out, self.tick_budget_ns);
    }
    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        let mut r = Reader::new(buf);
        let m = InitMsg {
            frames_in_flight: r.u32()?,
            max_dispatches: r.u32()?,
            arena_bytes: r.u64()?,
            upload_bytes: r.u64()?,
            readback_bytes: r.u64()?,
            gpu_timing: match r.u32()? {
                0 => false,
                1 => true,
                _ => return Err("bad gpu_timing flag"),
            },
            gpu_mode: {
                let m = r.u32()?;
                if m > gpu_mode::OFF {
                    return Err("bad gpu_mode");
                }
                m
            },
            max_binding_bytes: r.u64()?,
            tick_budget_ns: r.u64()?,
        };
        r.finish()?;
        Ok(m)
    }
}

/// How a plan is compiled (carried by `PREPARE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrepareOpts {
    pub matmul: MatmulKernel,
    pub slice: Option<SliceOptions>,
    /// Per-dispatch cap, ns; 0 = none (or the default cap when `slice` is set).
    pub cap_ns: u64,
}

/// `PREPARE` header followed by the encoded graph.
pub fn encode_prepare(plan_id: u32, o: &PrepareOpts, graph: &[u8], out: &mut Vec<u8>) {
    put_u32(out, plan_id);
    put_u32(out, matches!(o.matmul, MatmulKernel::Tiled) as u32);
    put_u32(out, o.slice.is_some() as u32);
    let s = o.slice.unwrap_or(SliceOptions {
        max_elementwise_elems: 0,
        max_matmul_macs: 0,
    });
    put_u32(out, s.max_elementwise_elems);
    put_u64(out, s.max_matmul_macs);
    put_u64(out, o.cap_ns);
    out.extend_from_slice(graph);
}

/// Decode a `PREPARE` payload into `(plan_id, options, graph)`.
pub fn decode_prepare(buf: &[u8]) -> Result<(u32, PrepareOpts, Graph), &'static str> {
    let mut r = Reader::new(buf);
    let plan_id = r.u32()?;
    let matmul = match r.u32()? {
        0 => MatmulKernel::Naive,
        1 => MatmulKernel::Tiled,
        _ => return Err("bad matmul kernel"),
    };
    let has_slice = r.u32()?;
    let ew = r.u32()?;
    let macs = r.u64()?;
    let cap_ns = r.u64()?;
    let slice = match has_slice {
        0 => None,
        1 => Some(SliceOptions {
            max_elementwise_elems: ew,
            max_matmul_macs: macs,
        }),
        _ => return Err("bad slice flag"),
    };
    let graph = decode_graph(r.rest())?;
    Ok((
        plan_id,
        PrepareOpts {
            matmul,
            slice,
            cap_ns,
        },
        graph,
    ))
}

const TAG_INPUT: u32 = 0;
const TAG_NODE: u32 = 1;

/// Serialise a graph: values in id order (each an input with its shape or a
/// node with op and operands), then the outputs.
pub fn encode_graph(g: &Graph, out: &mut Vec<u8>) -> Result<(), CoreError> {
    put_u32(out, g.num_values() as u32);
    let inputs = g.inputs();
    let (mut ni, mut nn) = (0usize, 0usize);
    for v in 0..g.num_values() {
        if inputs.get(ni) == Some(&ValueId(v as u32)) {
            let s = g.value_shape(ValueId(v as u32))?;
            put_u32(out, TAG_INPUT);
            put_u32(out, s.dims().len() as u32);
            for &d in s.dims() {
                put_u32(out, d);
            }
            ni += 1;
        } else {
            let (op, a, b, o) = g
                .node(nn)
                .ok_or(CoreError::InvalidId("graph value without producer"))?;
            if o != ValueId(v as u32) {
                return Err(CoreError::InvalidId("graph values out of order"));
            }
            put_u32(out, TAG_NODE);
            put_u32(out, op as u32);
            put_u32(out, a.0);
            put_u32(out, b.0);
            nn += 1;
        }
    }
    put_u32(out, g.outputs().len() as u32);
    for o in g.outputs() {
        put_u32(out, o.0);
    }
    Ok(())
}

/// Rebuild a graph from untrusted bytes. Every count is bounded, every
/// operand checked by the normal `Graph` builder, and the rebuilt value ids
/// must match the encoded order.
pub fn decode_graph(buf: &[u8]) -> Result<Graph, &'static str> {
    let mut r = Reader::new(buf);
    let n = r.u32()? as usize;
    if n == 0 || n > MAX_GRAPH_VALUES {
        return Err("graph value count out of range");
    }
    let mut g = Graph::new();
    for v in 0..n {
        let id = match r.u32()? {
            TAG_INPUT => {
                if g.inputs().len() >= MAX_BINDINGS {
                    return Err("too many graph inputs");
                }
                let rank = r.u32()? as usize;
                if rank == 0 || rank > MAX_RANK {
                    return Err("bad input rank");
                }
                let mut dims = [0u32; MAX_RANK];
                for d in dims.iter_mut().take(rank) {
                    *d = r.u32()?;
                }
                let shape = Shape::new(&dims[..rank]).map_err(|_| "bad input shape")?;
                g.input(shape).map_err(|_| "bad input shape")?
            }
            TAG_NODE => {
                let op = r.u32()?;
                let a = ValueId(r.u32()?);
                let b = ValueId(r.u32()?);
                let res = match Op::from_code(op) {
                    Some(Op::Add) => g.add(a, b),
                    Some(Op::Mul) => g.mul(a, b),
                    Some(Op::MatMul) => g.matmul(a, b),
                    // Unary nodes are encoded with b == a (Graph::node).
                    Some(u) if a == b => g.unary(u, a),
                    Some(_) => return Err("unary node with two operands"),
                    None => return Err("bad op"),
                };
                res.map_err(|_| "invalid node")?
            }
            _ => return Err("bad value tag"),
        };
        if id != ValueId(v as u32) {
            return Err("graph value ids out of order");
        }
    }
    let no = r.u32()? as usize;
    if no == 0 || no > MAX_BINDINGS {
        return Err("output count out of range");
    }
    for _ in 0..no {
        g.mark_output(ValueId(r.u32()?))
            .map_err(|_| "invalid output")?;
    }
    r.finish()?;
    Ok(g)
}

/// Element counts of a graph's inputs and outputs, and the data-region
/// layout of one job (inputs then outputs, each 4-byte aligned).
#[derive(Clone, Copy, Debug)]
pub struct Bindings {
    pub n_in: usize,
    pub n_out: usize,
    pub in_len: [usize; MAX_BINDINGS],
    pub out_len: [usize; MAX_BINDINGS],
    pub in_off: [usize; MAX_BINDINGS],
    pub out_off: [usize; MAX_BINDINGS],
    /// Total bytes the job needs in the data region.
    pub bytes: usize,
}

impl Bindings {
    pub fn of(g: &Graph) -> Result<Self, &'static str> {
        let (ins, outs) = (g.inputs(), g.outputs());
        if ins.len() > MAX_BINDINGS || outs.len() > MAX_BINDINGS {
            return Err("more than 16 inputs or outputs");
        }
        let mut b = Bindings {
            n_in: ins.len(),
            n_out: outs.len(),
            in_len: [0; MAX_BINDINGS],
            out_len: [0; MAX_BINDINGS],
            in_off: [0; MAX_BINDINGS],
            out_off: [0; MAX_BINDINGS],
            bytes: 0,
        };
        let mut off = 0usize;
        let mut place = |v: ValueId, len: &mut usize, o: &mut usize| -> Result<(), &'static str> {
            let n = g.value_shape(v).map_err(|_| "bad value")?.numel();
            *len = n;
            *o = off;
            off = n
                .checked_mul(4)
                .and_then(|b| off.checked_add(b))
                .ok_or("tensor sizes overflow")?;
            Ok(())
        };
        for (i, &v) in ins.iter().enumerate() {
            place(v, &mut b.in_len[i], &mut b.in_off[i])?;
        }
        for (i, &v) in outs.iter().enumerate() {
            place(v, &mut b.out_len[i], &mut b.out_off[i])?;
        }
        b.bytes = off;
        Ok(b)
    }
}

// ------------------------------------------------------------- thinker

use ekit_core::{
    Decision, NpcCandidates, ThinkReport, TraceEntry, MAX_LEGAL_VERBS, MAX_TARGETS,
    TARGET_FEATURE_SLOTS,
};

/// `u32` words of one [`NpcCandidates`] on the wire (field order of the struct).
pub const CAND_WORDS: usize = 6
    + 1
    + 1
    + 2 * MAX_TARGETS
    + 1
    + 8
    + 8
    + 1
    + 1
    + MAX_LEGAL_VERBS
    + TARGET_FEATURE_SLOTS
    + 2
    + 4;
/// `u32` words of one [`Decision`].
pub const DECISION_WORDS: usize = 5;
/// `u32` words of one [`TraceEntry`] (its fields before the mode fields,
/// which the protocol does not carry yet).
pub const TRACE_WORDS: usize = 11;
/// Bytes of an encoded [`ThinkReport`] (the `THINK` response payload).
pub const REPORT_BYTES: usize = 6 * 4 + 2 * 8;

/// Encode candidates into `out` (`CAND_WORDS` words).
pub fn cand_to_words(c: &NpcCandidates, out: &mut [u32]) {
    let mut i = 0;
    let mut put = |v: u32| {
        out[i] = v;
        i += 1;
    };
    for v in [
        c.npc_id,
        c.interrupt,
        c.trace_sample,
        c.goal_id,
        c.plan_step,
        c.goal_age_pulses,
        c.style_id,
        c.last_verb_id,
    ] {
        put(v);
    }
    c.target_ids.iter().for_each(|&v| put(v));
    c.target_scores.iter().for_each(|&v| put(v.to_bits()));
    put(c.target_mask);
    c.waypoint_ids.iter().for_each(|&v| put(v));
    c.waypoint_costs.iter().for_each(|&v| put(v.to_bits()));
    put(c.waypoint_mask);
    put(c.legal_count);
    c.legal_verbs.iter().for_each(|&v| put(v));
    c.target_features.iter().for_each(|&v| put(v.to_bits()));
    put(c.verb_age_pulses);
    put(c.prev_verb_id);
    put(c.variety_seed);
    put(c.mode_id);
    put(c.mode_age_pulses);
    c.reserved2.iter().for_each(|&v| put(v));
}

/// Decode candidates from `w` (`CAND_WORDS` words). Any bit pattern is a valid value.
pub fn cand_from_words(w: &[u32]) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: w[0],
        interrupt: w[1],
        trace_sample: w[2],
        goal_id: w[3],
        plan_step: w[4],
        goal_age_pulses: w[5],
        style_id: w[6],
        last_verb_id: w[7],
        ..NpcCandidates::default()
    };
    let mut i = 8;
    for v in c.target_ids.iter_mut() {
        *v = w[i];
        i += 1;
    }
    for v in c.target_scores.iter_mut() {
        *v = f32::from_bits(w[i]);
        i += 1;
    }
    c.target_mask = w[i];
    i += 1;
    for v in c.waypoint_ids.iter_mut() {
        *v = w[i];
        i += 1;
    }
    for v in c.waypoint_costs.iter_mut() {
        *v = f32::from_bits(w[i]);
        i += 1;
    }
    c.waypoint_mask = w[i];
    i += 1;
    c.legal_count = w[i];
    i += 1;
    for v in c.legal_verbs.iter_mut() {
        *v = w[i];
        i += 1;
    }
    for v in c.target_features.iter_mut() {
        *v = f32::from_bits(w[i]);
        i += 1;
    }
    c.verb_age_pulses = w[i];
    c.prev_verb_id = w[i + 1];
    c.variety_seed = w[i + 2];
    c.mode_id = w[i + 3];
    c.mode_age_pulses = w[i + 4];
    c.reserved2.copy_from_slice(&w[i + 5..i + 6]);
    c
}

/// Encode a decision into `out` (`DECISION_WORDS` words).
pub fn decision_to_words(d: &Decision, out: &mut [u32]) {
    out[0] = d.verb_id;
    out[1] = d.action_id;
    out[2] = d.target_id;
    out[3] = d.waypoint_id;
    out[4] = d.score.to_bits();
}

/// Decode a decision from `w` (`DECISION_WORDS` words).
pub fn decision_from_words(w: &[u32]) -> Decision {
    Decision {
        verb_id: w[0],
        action_id: w[1],
        target_id: w[2],
        waypoint_id: w[3],
        score: f32::from_bits(w[4]),
    }
}

/// Encode a trace entry into `out` (`TRACE_WORDS` words).
pub fn trace_to_words(t: &TraceEntry, out: &mut [u32]) {
    out.copy_from_slice(&[
        t.npc_id,
        t.goal_id,
        t.plan_step,
        t.action_id,
        t.target_id,
        t.waypoint_id,
        t.score.to_bits(),
        t.top_feature_id,
        t.reason,
        t.goal_age_pulses,
        t.style_id,
    ]);
}

/// Decode a trace entry from `w` (`TRACE_WORDS` words).
pub fn trace_from_words(w: &[u32]) -> TraceEntry {
    TraceEntry {
        reserved_tail2: Default::default(),
        npc_id: w[0],
        goal_id: w[1],
        plan_step: w[2],
        action_id: w[3],
        target_id: w[4],
        waypoint_id: w[5],
        score: f32::from_bits(w[6]),
        top_feature_id: w[7],
        reason: w[8],
        goal_age_pulses: w[9],
        style_id: w[10],
        // Not carried by the protocol yet (protocol 6): 0.
        mode_id: 0,
        mode_from_id: 0,
        mode_transition: 0,
    }
}

/// Encode a report into `out`.
pub fn report_to_bytes(r: &ThinkReport) -> [u8; REPORT_BYTES] {
    let mut o = [0u8; REPORT_BYTES];
    for (i, v) in [
        r.rows_processed,
        r.rows_failed,
        r.rows_no_legal,
        r.trace_count,
        r.used_gpu,
        0,
    ]
    .iter()
    .enumerate()
    {
        o[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    o[24..32].copy_from_slice(&r.measured_cpu_ns.to_le_bytes());
    o[32..40].copy_from_slice(&r.state_version.to_le_bytes());
    o
}

/// Decode a report from untrusted bytes.
pub fn report_from_bytes(b: &[u8]) -> Result<ThinkReport, &'static str> {
    if b.len() != REPORT_BYTES {
        return Err("bad think report length");
    }
    let u = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    Ok(ThinkReport {
        reserved_tail3: Default::default(),
        // Not carried by the protocol yet: 0, as from an older library.
        rows_nonfinite: 0,
        used_threads: 0,
        think_options: 0,
        rows_processed: u(0),
        rows_failed: u(1),
        rows_no_legal: u(2),
        trace_count: u(3),
        used_gpu: u(4),
        reserved: 0,
        measured_cpu_ns: q(24),
        state_version: q(32),
    })
}

/// `LOAD_BRAIN` message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadBrainMsg {
    pub brain_id: u32,
    pub max_batch: u32,
    pub max_trace: u32,
    /// Worker threads of the host's thinker (`CpuThinker::with_threads`):
    /// `1` = single-threaded, `0` = one per core of the host machine.
    /// (protocol 5)
    pub threads: u32,
    /// Rows the slot's GPU thinker is prepared for (`GpuThinker::new`,
    /// `1..=max_batch`); `0` = no GPU thinker, a GPU `THINK` is refused.
    /// (protocol 7)
    pub gpu_rows: u32,
    pub brain_text: String,
    pub adapter_text: Option<String>,
}

impl LoadBrainMsg {
    pub fn encode(&self, out: &mut Vec<u8>) {
        put_u32(out, self.brain_id);
        put_u32(out, self.max_batch);
        put_u32(out, self.max_trace);
        put_u32(out, self.threads);
        put_u32(out, self.gpu_rows);
        put_u32(out, self.adapter_text.is_some() as u32);
        put_u32(out, self.brain_text.len() as u32);
        put_u32(
            out,
            self.adapter_text.as_ref().map_or(0, |a| a.len()) as u32,
        );
        out.extend_from_slice(self.brain_text.as_bytes());
        if let Some(a) = &self.adapter_text {
            out.extend_from_slice(a.as_bytes());
        }
    }
    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        let mut r = Reader::new(buf);
        let brain_id = r.u32()?;
        let max_batch = r.u32()?;
        let max_trace = r.u32()?;
        let threads = r.u32()?;
        let gpu_rows = r.u32()?;
        let has_adapter = match r.u32()? {
            0 => false,
            1 => true,
            _ => return Err("bad adapter flag"),
        };
        let bl = r.u32()? as usize;
        let al = r.u32()? as usize;
        let rest = r.rest();
        if bl.checked_add(al) != Some(rest.len()) || (!has_adapter && al != 0) {
            return Err("brain/adapter lengths do not match the message");
        }
        let brain_text = std::str::from_utf8(&rest[..bl])
            .map_err(|_| "brain text is not UTF-8")?
            .to_owned();
        let adapter_text = if has_adapter {
            Some(
                std::str::from_utf8(&rest[bl..])
                    .map_err(|_| "adapter text is not UTF-8")?
                    .to_owned(),
            )
        } else {
            None
        };
        Ok(Self {
            brain_id,
            max_batch,
            max_trace,
            threads,
            gpu_rows,
            brain_text,
            adapter_text,
        })
    }
}

/// Data-region layout of one `THINK` (all offsets in bytes, 4-byte aligned):
/// raw rows, candidates (with their legal lists), decisions (in/out), the
/// rows' resident indices (life path only; the space is always reserved),
/// traces (out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkLayout {
    pub raw_off: usize,
    pub raw_len: usize,
    pub cand_off: usize,
    pub dec_off: usize,
    pub res_off: usize,
    pub trace_off: usize,
    pub bytes: usize,
}

impl ThinkLayout {
    /// Layout for `rows` rows of `stride` raw floats and `max_trace` trace
    /// slots. `None` on overflow.
    pub fn of(rows: usize, stride: usize, max_trace: usize) -> Option<Self> {
        let raw_len = rows.checked_mul(stride)?;
        let cand_off = raw_len.checked_mul(4)?;
        let dec_off = cand_off.checked_add(rows.checked_mul(CAND_WORDS * 4)?)?;
        let res_off = dec_off.checked_add(rows.checked_mul(DECISION_WORDS * 4)?)?;
        let trace_off = res_off.checked_add(rows.checked_mul(4)?)?;
        let bytes = trace_off.checked_add(max_trace.checked_mul(TRACE_WORDS * 4)?)?;
        Some(Self {
            raw_off: 0,
            raw_len,
            cand_off,
            dec_off,
            res_off,
            trace_off,
            bytes,
        })
    }
}

/// `THINK` request payload (fixed size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkMsg {
    pub brain_id: u32,
    pub rows: u32,
    pub state_version: u64,
    /// Life path (`CpuThinker::think_batch_life`) against this life slot: the
    /// rows' resident indices are at `ThinkLayout::res_off` and `pulse` is
    /// the game's sim pulse.
    pub life: Option<u32>,
    pub pulse: u64,
    /// The brain slot's GPU thinker runs the layers (`GpuThinker::think_batch`,
    /// the same three ids); not with `life` (goals stay on the CPU path).
    /// (protocol 7)
    pub gpu: bool,
}

/// Bytes of an encoded [`ThinkMsg`].
pub const THINK_MSG_BYTES: usize = 32;
/// `ThinkMsg` flag bits (word 4 of the message).
const THINK_FLAG_LIFE: u32 = 1;
const THINK_FLAG_GPU: u32 = 2;

impl ThinkMsg {
    pub fn encode(&self) -> [u8; THINK_MSG_BYTES] {
        let mut o = [0u8; THINK_MSG_BYTES];
        o[..4].copy_from_slice(&self.brain_id.to_le_bytes());
        o[4..8].copy_from_slice(&self.rows.to_le_bytes());
        o[8..16].copy_from_slice(&self.state_version.to_le_bytes());
        let flags = if self.life.is_some() {
            THINK_FLAG_LIFE
        } else {
            0
        } | if self.gpu { THINK_FLAG_GPU } else { 0 };
        o[16..20].copy_from_slice(&flags.to_le_bytes());
        o[20..24].copy_from_slice(&self.life.unwrap_or(0).to_le_bytes());
        o[24..32].copy_from_slice(&self.pulse.to_le_bytes());
        o
    }
    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        let mut r = Reader::new(buf);
        let brain_id = r.u32()?;
        let rows = r.u32()?;
        let state_version = r.u64()?;
        let flags = r.u32()?;
        let life_id = r.u32()?;
        if flags & !(THINK_FLAG_LIFE | THINK_FLAG_GPU) != 0 {
            return Err("bad think flags");
        }
        let gpu = flags & THINK_FLAG_GPU != 0;
        let life = if flags & THINK_FLAG_LIFE != 0 {
            Some(life_id)
        } else if life_id != 0 {
            return Err("life id without the life flag");
        } else {
            None
        };
        if gpu && life.is_some() {
            return Err("gpu think with life (goals stay on the CPU)");
        }
        let pulse = r.u64()?;
        if life.is_none() && pulse != 0 {
            return Err("pulse without the life flag");
        }
        r.finish()?;
        Ok(Self {
            brain_id,
            rows,
            state_version,
            life,
            pulse,
            gpu,
        })
    }
}

// ---------------------------------------------------------------- life

use ekit_core::{ResidentInfo, MEMORY_LEN, PLAN_LEN};

/// Payload of every `LIFE_*` request (12 bytes): the life slot and, by kind,
/// `LIFE_CREATE`: `a` = `max_residents`; `LIFE_EVENT`: `a` = resident, `b` =
/// event id; `LIFE_CLEAR` / `LIFE_INFO`: `a` = resident. Unused fields are 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LifeMsg {
    pub life_id: u32,
    pub a: u32,
    pub b: u32,
}

pub const LIFE_MSG_BYTES: usize = 12;

impl LifeMsg {
    pub fn encode(&self) -> [u8; LIFE_MSG_BYTES] {
        let mut o = [0u8; LIFE_MSG_BYTES];
        o[..4].copy_from_slice(&self.life_id.to_le_bytes());
        o[4..8].copy_from_slice(&self.a.to_le_bytes());
        o[8..].copy_from_slice(&self.b.to_le_bytes());
        o
    }
    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        let mut r = Reader::new(buf);
        let m = Self {
            life_id: r.u32()?,
            a: r.u32()?,
            b: r.u32()?,
        };
        r.finish()?;
        Ok(m)
    }
}

/// Bytes of an encoded [`ResidentInfo`] (the `LIFE_INFO` response payload).
pub const RESIDENT_BYTES: usize = 4 * (2 + PLAN_LEN + 2 + 1 + 1) + 8 + 4 * (MEMORY_LEN + 2);

/// Encode a resident snapshot.
pub fn resident_to_bytes(r: &ResidentInfo) -> [u8; RESIDENT_BYTES] {
    let mut o = [0u8; RESIDENT_BYTES];
    let mut i = 0usize;
    let mut put = |v: u32, o: &mut [u8]| {
        o[i..i + 4].copy_from_slice(&v.to_le_bytes());
        i += 4;
    };
    put(r.goal_id, &mut o);
    put(r.goal_target_id, &mut o);
    for &p in &r.plan {
        put(p, &mut o);
    }
    put(r.plan_step, &mut o);
    put(r.interrupted, &mut o);
    put(r.progress.to_bits(), &mut o);
    put(r.pulses_on_goal, &mut o);
    let lo = r.deadline_pulse as u32;
    let hi = (r.deadline_pulse >> 32) as u32;
    put(lo, &mut o);
    put(hi, &mut o);
    for &m in &r.memory {
        put(m, &mut o);
    }
    put(r.memory_len, &mut o);
    put(0, &mut o);
    o
}

/// Decode a resident snapshot from untrusted bytes. The only check the
/// client can make is the length and `memory_len <= MEMORY_LEN`; the host's
/// values are otherwise taken as they are (they are its own table).
pub fn resident_from_bytes(b: &[u8]) -> Result<ResidentInfo, &'static str> {
    if b.len() != RESIDENT_BYTES {
        return Err("bad resident info length");
    }
    let mut r = Reader::new(b);
    let mut info = ResidentInfo {
        goal_id: r.u32()?,
        goal_target_id: r.u32()?,
        ..ResidentInfo::default()
    };
    for p in info.plan.iter_mut() {
        *p = r.u32()?;
    }
    info.plan_step = r.u32()?;
    info.interrupted = r.u32()?;
    info.progress = f32::from_bits(r.u32()?);
    info.pulses_on_goal = r.u32()?;
    let lo = r.u32()?;
    let hi = r.u32()?;
    info.deadline_pulse = u64::from(lo) | (u64::from(hi) << 32);
    for m in info.memory.iter_mut() {
        *m = r.u32()?;
    }
    info.memory_len = r.u32()?;
    if info.memory_len as usize > MEMORY_LEN {
        return Err("resident memory_len out of range");
    }
    if r.u32()? != 0 {
        return Err("reserved field not 0");
    }
    r.finish()?;
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinker_codecs_roundtrip_and_reject_bad_loads() {
        let mut c = NpcCandidates {
            npc_id: 7,
            interrupt: 1,
            trace_sample: 1,
            goal_id: 3,
            plan_step: 2,
            goal_age_pulses: 9,
            last_verb_id: u32::MAX,
            verb_age_pulses: 12,
            prev_verb_id: 2,
            target_mask: 0b101,
            waypoint_mask: 0b11,
            ..NpcCandidates::default()
        };
        c.target_ids[2] = 44;
        c.target_scores[2] = -1.5;
        c.waypoint_ids[1] = 55;
        c.waypoint_costs[1] = f32::NAN;
        c.legal_count = 2;
        c.legal_verbs[..2].copy_from_slice(&[3, 1]);
        c.target_features[9] = -2.5;
        let mut w = [0u32; CAND_WORDS];
        cand_to_words(&c, &mut w);
        let d = cand_from_words(&w);
        assert_eq!(d.target_ids, c.target_ids);
        assert_eq!(d.target_scores, c.target_scores);
        assert_eq!(d.waypoint_costs[1].to_bits(), c.waypoint_costs[1].to_bits());
        assert_eq!(
            (d.last_verb_id, d.target_mask, d.waypoint_mask),
            (u32::MAX, 0b101, 0b11)
        );
        assert_eq!(
            (d.legal_count, d.legal_verbs),
            (c.legal_count, c.legal_verbs)
        );
        assert_eq!(d.target_features, c.target_features);
        assert_eq!((d.verb_age_pulses, d.prev_verb_id), (12, 2));
        assert_eq!(CAND_WORDS * 4, std::mem::size_of::<NpcCandidates>());
        assert_eq!(TRACE_WORDS * 4, std::mem::offset_of!(TraceEntry, mode_id));
        assert_eq!(DECISION_WORDS * 4, std::mem::size_of::<Decision>());

        let rep = ThinkReport {
            reserved_tail3: Default::default(),
            used_threads: 0,
            think_options: 0,
            rows_nonfinite: 0,
            rows_processed: 3,
            rows_failed: 1,
            rows_no_legal: 2,
            trace_count: 1,
            used_gpu: 0,
            reserved: 0,
            measured_cpu_ns: 1234,
            state_version: u64::MAX - 1,
        };
        // `ThinkReport` has no `==` (it holds a timing): compare the
        // encodings, which carry every field.
        let back = report_from_bytes(&report_to_bytes(&rep)).unwrap();
        assert_eq!(report_to_bytes(&back), report_to_bytes(&rep));
        assert_eq!(back.measured_cpu_ns, 1234);
        assert!(report_from_bytes(&[0u8; 8]).is_err());

        let m = LoadBrainMsg {
            brain_id: 1,
            max_batch: 64,
            max_trace: 8,
            threads: 0,
            gpu_rows: 64,
            brain_text: "brain".into(),
            adapter_text: Some("adapter".into()),
        };
        let mut buf = Vec::new();
        m.encode(&mut buf);
        assert_eq!(LoadBrainMsg::decode(&buf).unwrap(), m);
        for cut in 0..buf.len() {
            assert!(LoadBrainMsg::decode(&buf[..cut]).is_err());
        }
        let mut bad = buf.clone();
        bad[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(LoadBrainMsg::decode(&bad).is_err());
        assert!(ThinkLayout::of(usize::MAX, 2, 1).is_none());
        let lay = ThinkLayout::of(3, 2, 4).unwrap();
        assert_eq!(lay.res_off, lay.dec_off + 3 * DECISION_WORDS * 4);
        assert_eq!(lay.trace_off, lay.res_off + 12);

        let tm = ThinkMsg {
            brain_id: 2,
            rows: 9,
            state_version: 77,
            life: Some(3),
            pulse: u64::MAX - 3,
            gpu: false,
        };
        assert_eq!(ThinkMsg::decode(&tm.encode()).unwrap(), tm);
        let plain = ThinkMsg {
            life: None,
            pulse: 0,
            ..tm
        };
        assert_eq!(ThinkMsg::decode(&plain.encode()).unwrap(), plain);
        let gpu = ThinkMsg { gpu: true, ..plain };
        assert_eq!(ThinkMsg::decode(&gpu.encode()).unwrap(), gpu);
        let gpu_life = ThinkMsg { gpu: true, ..tm };
        assert!(ThinkMsg::decode(&gpu_life.encode()).is_err());
        let pulse_no_life = ThinkMsg { life: None, ..tm };
        assert!(ThinkMsg::decode(&pulse_no_life.encode()).is_err());
        let mut bad = tm.encode();
        bad[16] = 4; // unknown flag bit
        assert!(ThinkMsg::decode(&bad).is_err());
        let mut bad = tm.encode();
        bad[16] = 0; // life id without the flag
        assert!(ThinkMsg::decode(&bad).is_err());
        assert!(ThinkMsg::decode(&tm.encode()[..31]).is_err());

        let lm = LifeMsg {
            life_id: 1,
            a: 5,
            b: 9,
        };
        assert_eq!(LifeMsg::decode(&lm.encode()).unwrap(), lm);
        assert!(LifeMsg::decode(&lm.encode()[..8]).is_err());

        let mut ri = ResidentInfo {
            goal_id: 3,
            goal_target_id: 44,
            plan_step: 2,
            interrupted: 1,
            progress: 0.75,
            pulses_on_goal: 12,
            deadline_pulse: u64::MAX - 7,
            memory_len: 3,
            ..ResidentInfo::default()
        };
        ri.plan[1] = 6;
        ri.memory[..3].copy_from_slice(&[1, 2, 3]);
        assert_eq!(RESIDENT_BYTES, std::mem::size_of::<ResidentInfo>());
        assert_eq!(resident_from_bytes(&resident_to_bytes(&ri)).unwrap(), ri);
        let mut bad = resident_to_bytes(&ri);
        let ml = RESIDENT_BYTES - 8;
        bad[ml..ml + 4].copy_from_slice(&99u32.to_le_bytes());
        assert!(resident_from_bytes(&bad).is_err());
        assert!(resident_from_bytes(&bad[..RESIDENT_BYTES - 4]).is_err());
    }

    fn sample() -> Graph {
        let mut g = Graph::new();
        let a = g.input(Shape::matrix(4, 3).unwrap()).unwrap();
        let b = g.input(Shape::matrix(3, 5).unwrap()).unwrap();
        let bias = g.input(Shape::new(&[5]).unwrap()).unwrap();
        let m = g.matmul_bias_relu(a, b, bias).unwrap();
        let c = g.input(Shape::matrix(4, 5).unwrap()).unwrap();
        let y = g.add(m, c).unwrap();
        let z = g.mul(y, c).unwrap();
        g.mark_output(z).unwrap();
        g.mark_output(m).unwrap();
        g
    }

    #[test]
    fn graph_roundtrip() {
        let g = sample();
        let mut buf = Vec::new();
        encode_graph(&g, &mut buf).unwrap();
        let h = decode_graph(&buf).unwrap();
        assert_eq!(h.num_values(), g.num_values());
        assert_eq!(h.inputs(), g.inputs());
        assert_eq!(h.outputs(), g.outputs());
        for i in 0..g.num_nodes() {
            assert_eq!(h.node(i), g.node(i));
        }
        for v in 0..g.num_values() {
            let v = ValueId(v as u32);
            assert_eq!(h.value_shape(v).unwrap(), g.value_shape(v).unwrap());
        }
    }

    #[test]
    fn row_ops_roundtrip_and_validation() {
        let mut g = Graph::new();
        let x = g.input(Shape::new(&[3, 7]).unwrap()).unwrap();
        for op in [
            Op::Relu,
            Op::Softmax,
            Op::SumLast,
            Op::MaxLast,
            Op::SumAll,
            Op::MaxAll,
        ] {
            let v = g.unary(op, x).unwrap();
            g.mark_output(v).unwrap();
        }
        let mut buf = Vec::new();
        encode_graph(&g, &mut buf).unwrap();
        let h = decode_graph(&buf).unwrap();
        for i in 0..g.num_nodes() {
            assert_eq!(h.node(i), g.node(i));
        }
        for v in 0..g.num_values() {
            let v = ValueId(v as u32);
            assert_eq!(h.value_shape(v).unwrap(), g.value_shape(v).unwrap());
        }
        // A unary node whose second operand differs is rejected; so is an
        // unknown op code. Layout: count, input (tag, rank, 2 dims), then
        // the first node's tag, op, a, b.
        let b_at = 4 * (1 + 4 + 3);
        let mut bad = buf.clone();
        bad[b_at..b_at + 4].copy_from_slice(&5u32.to_le_bytes());
        assert!(decode_graph(&bad).is_err());
        let mut bad = buf.clone();
        bad[b_at - 8..b_at - 4].copy_from_slice(&42u32.to_le_bytes());
        assert_eq!(decode_graph(&bad).err(), Some("bad op"));
    }

    #[test]
    fn layout_validation() {
        assert!(Layout::new(4096, 4096).is_ok());
        assert!(Layout::new(0, 4096).is_err());
        assert!(Layout::new(4097, 4096).is_err());
        assert!(Layout::new(4096, u64::MAX - 4095).is_err());
        assert!(Layout::new(MAX_CTRL_BYTES as u64 + 4096, 4096).is_err());
        let l = Layout::new(8192, 4096).unwrap();
        assert_eq!(l.data_off(), 4096 + 2 * 8192);
        assert_eq!(l.total(), Some(4096 + 2 * 8192 + 4096));
    }

    /// Deterministic xorshift, no external crates.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Fuzz-ish: truncations, bit flips, random words and random bytes must
    /// produce `Ok` or `Err`, never a panic, hang or huge allocation.
    #[test]
    fn malformed_messages_never_panic() {
        let mut valid = Vec::new();
        encode_prepare(
            3,
            &PrepareOpts {
                matmul: MatmulKernel::Tiled,
                slice: Some(SliceOptions {
                    max_elementwise_elems: 64,
                    max_matmul_macs: 4096,
                }),
                cap_ns: 500_000,
            },
            &{
                let mut b = Vec::new();
                encode_graph(&sample(), &mut b).unwrap();
                b
            },
            &mut valid,
        );
        assert!(decode_prepare(&valid).is_ok());
        let mut init = Vec::new();
        InitMsg {
            frames_in_flight: 2,
            max_dispatches: 256,
            arena_bytes: 1 << 20,
            upload_bytes: 1 << 20,
            readback_bytes: 1 << 20,
            gpu_timing: true,
            gpu_mode: gpu_mode::OPTIONAL,
            max_binding_bytes: 0,
            tick_budget_ns: 1_000_000,
        }
        .encode(&mut init);
        assert!(InitMsg::decode(&init).is_ok());

        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut ok, mut err) = (0u32, 0u32);
        let mut tally = |r: bool| if r { ok += 1 } else { err += 1 };
        for cut in 0..valid.len() {
            tally(decode_prepare(&valid[..cut]).is_ok());
        }
        for cut in 0..init.len() {
            tally(InitMsg::decode(&init[..cut]).is_ok());
        }
        for _ in 0..20_000 {
            let mut m = valid.clone();
            for _ in 0..1 + rng.next() % 4 {
                let i = (rng.next() as usize) % m.len();
                match rng.next() % 3 {
                    0 => m[i] ^= 1 << (rng.next() % 8),
                    1 => m[i] = rng.next() as u8,
                    _ => {
                        // Overwrite an aligned word with an extreme value.
                        let w = (i / 4) * 4;
                        let v = [0u32, 1, 4, 16, 17, 0xFFFF, u32::MAX][rng.next() as usize % 7];
                        if w + 4 <= m.len() {
                            m[w..w + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            tally(decode_prepare(&m).is_ok());
            let mut n = init.clone();
            let i = (rng.next() as usize) % n.len();
            n[i] = rng.next() as u8;
            tally(InitMsg::decode(&n).is_ok());
        }
        for _ in 0..5_000 {
            let len = (rng.next() % 256) as usize;
            let m: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            tally(decode_prepare(&m).is_ok());
            tally(decode_graph(&m).is_ok());
            tally(InitMsg::decode(&m).is_ok());
        }
        println!("malformed-message fuzz: {ok} accepted, {err} rejected, 0 panics");
        assert!(err > 0);
    }
}
