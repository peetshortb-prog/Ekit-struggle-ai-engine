//! Wire format shared by the client and `uae-host`.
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

use uae_core::gpu::{MatmulKernel, SliceOptions};
use uae_core::{CoreError, Graph, Op, Shape, ValueId, MAX_RANK};

/// `"UAEHOST1"`.
pub const MAGIC: u64 = 0x5541_4548_4f53_5431;
/// Bumped on any change of the layout or the messages.
pub const PROTOCOL_VERSION: u32 = 1;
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
        CoreError::InvalidId(_) | CoreError::InvalidBrain(_) | CoreError::InvalidAdapter(_) => {
            code::INVALID_ARGUMENT
        }
        CoreError::NoAdapter(_) => code::NO_ADAPTER,
        CoreError::DeviceRequest(_) | CoreError::Device(_) | CoreError::Map(_) => code::DEVICE,
        CoreError::Busy => code::BUSY,
        CoreError::NotReady => code::NOT_READY,
        CoreError::StaleTicket => code::STALE,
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
    pub max_binding_bytes: u64,
    pub tick_budget_ns: u64,
}

impl InitMsg {
    pub fn encode(&self, out: &mut Vec<u8>) {
        put_u32(out, self.frames_in_flight);
        put_u32(out, self.max_dispatches);
        put_u64(out, self.arena_bytes);
        put_u64(out, self.upload_bytes);
        put_u64(out, self.readback_bytes);
        put_u32(out, self.gpu_timing as u32);
        put_u32(out, 0);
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
            max_binding_bytes: {
                if r.u32()? != 0 {
                    return Err("reserved field not 0");
                }
                r.u64()?
            },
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

#[cfg(test)]
mod tests {
    use super::*;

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
