//! Minimal static compute graph.
//!
//! A [`Graph`] is built once (shape-checked at build time) and executed many
//! times. Values and nodes are stored structure-of-arrays style: parallel
//! vectors indexed by [`ValueId`] / node index. Values are numbered in
//! topological order by construction (an op can only reference values that
//! already exist), so executors simply walk nodes in order.

use crate::cpu;
use crate::error::{CoreError, Result};
use crate::tensor::{Shape, TensorId, TensorStore};

/// Operation performed by a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    /// Element-wise addition of two equal-shaped tensors, or last-axis
    /// broadcast addition of a `[n]` / `[1, .., 1, n]` bias vector onto a
    /// `[.., n]` tensor.
    Add = 0,
    /// Element-wise multiplication of two equal-shaped tensors.
    Mul = 1,
    /// Row-major matrix multiply `[m,k] x [k,n] -> [m,n]`.
    MatMul = 2,
    /// Element-wise `max(x, 0)` (`x < 0 ? 0 : x`, so NaN and -0.0 pass
    /// through unchanged).
    Relu = 3,
    /// Numerically stable softmax along the last axis:
    /// `exp(x - max(row)) / sum(exp(x - max(row)))`. Same shape as the input.
    Softmax = 4,
    /// Sum along the last axis; the output keeps the rank with the last
    /// dimension 1 (`[.., n] -> [.., 1]`).
    SumLast = 5,
    /// Maximum along the last axis (`[.., n] -> [.., 1]`).
    MaxLast = 6,
    /// Sum of every element (`-> [1]`).
    SumAll = 7,
    /// Maximum of every element (`-> [1]`).
    MaxAll = 8,
}

impl Op {
    /// Every op, in code order.
    pub const ALL: [Op; 9] = [
        Op::Add,
        Op::Mul,
        Op::MatMul,
        Op::Relu,
        Op::Softmax,
        Op::SumLast,
        Op::MaxLast,
        Op::SumAll,
        Op::MaxAll,
    ];

    /// The op with numeric code `code` (`op as u32`), if any.
    pub fn from_code(code: u32) -> Option<Op> {
        Self::ALL.get(code as usize).copied()
    }

    /// Whether the op takes one operand. Unary nodes store their operand as
    /// both `lhs` and `rhs` (see [`Graph::node`]).
    pub fn is_unary(self) -> bool {
        !matches!(self, Op::Add | Op::Mul | Op::MatMul)
    }

    /// Whether the op reduces along the last axis or over every element.
    pub fn is_reduction(self) -> bool {
        matches!(self, Op::SumLast | Op::MaxLast | Op::SumAll | Op::MaxAll)
    }
}

/// Handle to a value (graph input or node output).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValueId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Producer {
    Input,
    Node,
}

/// A static dataflow graph.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    // values (SOA)
    value_shapes: Vec<Shape>,
    value_producer: Vec<Producer>,
    // nodes (SOA)
    node_op: Vec<Op>,
    node_lhs: Vec<ValueId>,
    node_rhs: Vec<ValueId>,
    node_out: Vec<ValueId>,
    // interface
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
}

/// Whether `bias` is a 1-row/1D vector matching the last axis of `a` (`[n]`
/// or `[1, .., 1, n]` where `n = a.dims()[a.rank() - 1]`).
pub(crate) fn is_bias_for(a: Shape, bias: Shape) -> bool {
    let last = a.dims()[a.rank() - 1];
    bias.dims()[bias.rank() - 1] == last && bias.numel() == last as usize
}

impl Graph {
    /// Empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    fn push_value(&mut self, shape: Shape, producer: Producer) -> Result<ValueId> {
        let id = u32::try_from(self.value_shapes.len())
            .map_err(|_| CoreError::CapacityExceeded("graph values"))?;
        self.value_shapes.push(shape);
        self.value_producer.push(producer);
        Ok(ValueId(id))
    }

    fn shape_of(&self, v: ValueId) -> Result<Shape> {
        self.value_shapes
            .get(v.0 as usize)
            .copied()
            .ok_or(CoreError::InvalidId("value id"))
    }

    /// Declare a graph input. Inputs are bound positionally in declaration order.
    pub fn input(&mut self, shape: Shape) -> Result<ValueId> {
        let v = self.push_value(shape, Producer::Input)?;
        self.inputs.push(v);
        Ok(v)
    }

    fn push_node(&mut self, op: Op, a: ValueId, b: ValueId) -> Result<ValueId> {
        let sa = self.shape_of(a)?;
        let sb = self.shape_of(b)?;
        let out_shape = match op {
            Op::Add => {
                if sa != sb && !is_bias_for(sa, sb) {
                    return Err(CoreError::ShapeMismatch(
                        "add needs equal shapes or a last-axis bias",
                    ));
                }
                sa
            }
            Op::Mul => {
                if sa != sb {
                    return Err(CoreError::ShapeMismatch(
                        "element-wise op needs equal shapes",
                    ));
                }
                sa
            }
            Op::Relu | Op::Softmax => sa,
            Op::SumLast | Op::MaxLast => {
                let mut dims = [1u32; crate::tensor::MAX_RANK];
                dims[..sa.rank()].copy_from_slice(sa.dims());
                dims[sa.rank() - 1] = 1;
                Shape::new(&dims[..sa.rank()])?
            }
            Op::SumAll | Op::MaxAll => Shape::new(&[1])?,
            Op::MatMul => {
                if sa.rank() != 2 || sb.rank() != 2 {
                    return Err(CoreError::ShapeMismatch("matmul needs rank-2 operands"));
                }
                let (m, k) = (sa.dims()[0], sa.dims()[1]);
                let (k2, n) = (sb.dims()[0], sb.dims()[1]);
                if k != k2 {
                    return Err(CoreError::ShapeMismatch("matmul inner dimensions differ"));
                }
                Shape::matrix(m, n)?
            }
        };
        let out = self.push_value(out_shape, Producer::Node)?;
        self.node_op.push(op);
        self.node_lhs.push(a);
        self.node_rhs.push(b);
        self.node_out.push(out);
        Ok(out)
    }

    /// `a + b` (equal shapes, or `b` broadcast along the last axis of `a`).
    pub fn add(&mut self, a: ValueId, b: ValueId) -> Result<ValueId> {
        self.push_node(Op::Add, a, b)
    }

    /// Broadcast-add a 1-row/1D `bias` vector (`[n]` or `[1, .., 1, n]`) onto
    /// the last axis `n` of `a` (`[.., n]`). Rejects a non-bias `bias` shape
    /// even when it equals `a`'s shape with more than one row.
    pub fn add_bias(&mut self, a: ValueId, bias: ValueId) -> Result<ValueId> {
        let sa = self.shape_of(a)?;
        let sb = self.shape_of(bias)?;
        if !is_bias_for(sa, sb) {
            return Err(CoreError::ShapeMismatch(
                "bias must have 1 row matching the last dimension of a",
            ));
        }
        self.push_node(Op::Add, a, bias)
    }

    /// MLP hidden layer `relu(a @ b + bias)`. Appends [`Op::MatMul`],
    /// [`Self::add_bias`] and [`Op::Relu`]; [`crate::gpu::GpuEngine::prepare`]
    /// fuses the three into one matmul dispatch when the intermediates are not
    /// used elsewhere.
    pub fn matmul_bias_relu(&mut self, a: ValueId, b: ValueId, bias: ValueId) -> Result<ValueId> {
        let mm = self.matmul(a, b)?;
        let biased = self.add_bias(mm, bias)?;
        self.relu(biased)
    }

    /// `a * b` (element-wise)
    pub fn mul(&mut self, a: ValueId, b: ValueId) -> Result<ValueId> {
        self.push_node(Op::Mul, a, b)
    }

    /// `a @ b`
    pub fn matmul(&mut self, a: ValueId, b: ValueId) -> Result<ValueId> {
        self.push_node(Op::MatMul, a, b)
    }

    /// Append a one-operand op (see [`Op::is_unary`]). Errors with
    /// [`CoreError::InvalidId`] for a two-operand op.
    pub fn unary(&mut self, op: Op, a: ValueId) -> Result<ValueId> {
        if !op.is_unary() {
            return Err(CoreError::InvalidId("op takes two operands"));
        }
        self.push_node(op, a, a)
    }

    /// `max(a, 0)` element-wise.
    pub fn relu(&mut self, a: ValueId) -> Result<ValueId> {
        self.unary(Op::Relu, a)
    }

    /// Softmax along the last axis (max-subtracted, so large inputs do not
    /// overflow).
    pub fn softmax(&mut self, a: ValueId) -> Result<ValueId> {
        self.unary(Op::Softmax, a)
    }

    /// Sum along the last axis, `[.., n] -> [.., 1]`.
    pub fn sum_last(&mut self, a: ValueId) -> Result<ValueId> {
        self.unary(Op::SumLast, a)
    }

    /// Maximum along the last axis, `[.., n] -> [.., 1]`.
    pub fn max_last(&mut self, a: ValueId) -> Result<ValueId> {
        self.unary(Op::MaxLast, a)
    }

    /// Sum of all elements, `-> [1]`.
    pub fn sum_all(&mut self, a: ValueId) -> Result<ValueId> {
        self.unary(Op::SumAll, a)
    }

    /// Maximum of all elements, `-> [1]`.
    pub fn max_all(&mut self, a: ValueId) -> Result<ValueId> {
        self.unary(Op::MaxAll, a)
    }

    /// Mark a value as a graph output. Outputs are returned in marking order.
    pub fn mark_output(&mut self, v: ValueId) -> Result<()> {
        self.shape_of(v)?;
        self.outputs.push(v);
        Ok(())
    }

    /// Number of values (inputs + node outputs).
    pub fn num_values(&self) -> usize {
        self.value_shapes.len()
    }

    /// Number of nodes.
    pub fn num_nodes(&self) -> usize {
        self.node_op.len()
    }

    /// Input value ids in binding order.
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    /// Output value ids in result order.
    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
    }

    /// Shape of a value.
    pub fn value_shape(&self, v: ValueId) -> Result<Shape> {
        self.shape_of(v)
    }

    /// Node `i` as `(op, lhs, rhs, out)`. For unary ops `rhs == lhs`.
    pub fn node(&self, i: usize) -> Option<(Op, ValueId, ValueId, ValueId)> {
        Some((
            *self.node_op.get(i)?,
            self.node_lhs[i],
            self.node_rhs[i],
            self.node_out[i],
        ))
    }

    /// Total element count across all values (used to size executors).
    pub fn total_elements(&self) -> usize {
        self.value_shapes.iter().map(Shape::numel).sum()
    }

    /// Check that `inputs` / `outputs` slices match the graph interface.
    pub fn check_bindings(&self, inputs: &[&[f32]], outputs: &[&mut [f32]]) -> Result<()> {
        self.check_inputs(inputs)?;
        self.check_outputs(outputs)
    }

    /// Check that `inputs` match the graph's declared inputs.
    pub fn check_inputs(&self, inputs: &[&[f32]]) -> Result<()> {
        if inputs.len() != self.inputs.len() {
            return Err(CoreError::LengthMismatch {
                expected: self.inputs.len(),
                got: inputs.len(),
            });
        }
        for (v, data) in self.inputs.iter().zip(inputs) {
            let n = self.value_shapes[v.0 as usize].numel();
            if data.len() != n {
                return Err(CoreError::LengthMismatch {
                    expected: n,
                    got: data.len(),
                });
            }
        }
        Ok(())
    }

    /// Check that `outputs` match the graph's marked outputs.
    pub fn check_outputs(&self, outputs: &[&mut [f32]]) -> Result<()> {
        if outputs.len() != self.outputs.len() {
            return Err(CoreError::LengthMismatch {
                expected: self.outputs.len(),
                got: outputs.len(),
            });
        }
        for (v, data) in self.outputs.iter().zip(outputs.iter()) {
            let n = self.value_shapes[v.0 as usize].numel();
            if data.len() != n {
                return Err(CoreError::LengthMismatch {
                    expected: n,
                    got: data.len(),
                });
            }
        }
        Ok(())
    }
}

/// Executes a [`Graph`] on the CPU with the reference kernels. All scratch
/// memory is allocated in [`CpuExecutor::new`]; [`CpuExecutor::run`] does not
/// allocate.
#[derive(Debug)]
pub struct CpuExecutor {
    store: TensorStore,
}

impl CpuExecutor {
    /// Size scratch storage for `graph`.
    pub fn new(graph: &Graph) -> Result<Self> {
        Ok(Self {
            store: TensorStore::with_capacity(graph.num_values(), graph.total_elements())?,
        })
    }

    /// Run the graph. `inputs` / `outputs` are bound positionally.
    pub fn run(
        &mut self,
        graph: &Graph,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
    ) -> Result<()> {
        graph.check_bindings(inputs, outputs)?;
        if self.store.element_capacity() < graph.total_elements() {
            return Err(CoreError::CapacityExceeded(
                "executor sized for a smaller graph",
            ));
        }
        self.store.clear();
        let mut next_input = 0usize;
        let mut next_node = 0usize;
        // Values are in topological order; store TensorId == ValueId.
        for (vi, (&shape, &producer)) in graph
            .value_shapes
            .iter()
            .zip(&graph.value_producer)
            .enumerate()
        {
            match producer {
                Producer::Input => {
                    self.store.insert(shape, inputs[next_input])?;
                    next_input += 1;
                }
                Producer::Node => {
                    let (op, a, b, out) =
                        graph.node(next_node).ok_or(CoreError::InvalidId("node"))?;
                    debug_assert_eq!(out.0 as usize, vi);
                    next_node += 1;
                    let a_shape = self.store.shape(TensorId(a.0))?;
                    let b_shape = self.store.shape(TensorId(b.0))?;
                    let a_off = self.store.offset(TensorId(a.0))? as usize;
                    let b_off = self.store.offset(TensorId(b.0))? as usize;
                    let a_len = a_shape.numel();
                    let b_len = b_shape.numel();
                    let id = self.store.insert_zeroed(shape)?;
                    let (prefix, dst) = self.store.split_last_mut(id)?;
                    let src_a = &prefix[a_off..a_off + a_len];
                    let src_b = &prefix[b_off..b_off + b_len];
                    let last = a_shape.dims()[a_shape.rank() - 1] as usize;
                    match op {
                        Op::Add if a_shape == b_shape => cpu::add(src_a, src_b, dst)?,
                        Op::Add => cpu::add_bias(src_a, src_b, dst)?,
                        Op::Mul => cpu::mul(src_a, src_b, dst)?,
                        Op::Relu => cpu::relu(src_a, dst)?,
                        Op::Softmax => cpu::softmax_rows(src_a, dst, last)?,
                        Op::SumLast => cpu::sum_rows(src_a, dst, last)?,
                        Op::MaxLast => cpu::max_rows(src_a, dst, last)?,
                        Op::SumAll => cpu::sum_rows(src_a, dst, a_len)?,
                        Op::MaxAll => cpu::max_rows(src_a, dst, a_len)?,
                        Op::MatMul => {
                            let m = a_shape.dims()[0] as usize;
                            let k = a_shape.dims()[1] as usize;
                            let n = shape.dims()[1] as usize;
                            cpu::matmul(src_a, src_b, dst, m, k, n)?
                        }
                    }
                }
            }
        }
        for (v, dst) in graph.outputs.iter().zip(outputs.iter_mut()) {
            dst.copy_from_slice(self.store.data(TensorId(v.0))?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_validates_shapes() {
        let mut g = Graph::new();
        let a = g.input(Shape::matrix(2, 3).unwrap()).unwrap();
        let b = g.input(Shape::matrix(2, 2).unwrap()).unwrap();
        let bias3 = g.input(Shape::new(&[3]).unwrap()).unwrap();
        let bias13 = g.input(Shape::matrix(1, 3).unwrap()).unwrap();
        let bias31 = g.input(Shape::matrix(3, 1).unwrap()).unwrap();
        assert!(g.add(a, b).is_err());
        assert!(g.add_bias(a, a).is_err());
        assert!(g.add(a, bias31).is_err());
        assert!(g.add_bias(a, bias31).is_err());
        let s0 = g.add(a, bias3).unwrap();
        let s1 = g.add_bias(a, bias13).unwrap();
        assert_eq!(g.value_shape(s0).unwrap(), g.value_shape(a).unwrap());
        assert_eq!(g.value_shape(s1).unwrap(), g.value_shape(a).unwrap());
        assert!(g.matmul(a, b).is_err());
        assert!(g.matmul(b, a).is_ok());
        assert!(g.add(a, ValueId(99)).is_err());
    }

    #[test]
    fn unary_shapes_and_codes() {
        let mut g = Graph::new();
        let a = g.input(Shape::new(&[2, 3, 5]).unwrap()).unwrap();
        let v = g.input(Shape::new(&[7]).unwrap()).unwrap();
        let s = g.sum_last(a).unwrap();
        assert_eq!(g.value_shape(s).unwrap().dims(), &[2, 3, 1]);
        let m = g.max_last(v).unwrap();
        assert_eq!(g.value_shape(m).unwrap().dims(), &[1]);
        let t = g.sum_all(a).unwrap();
        assert_eq!(g.value_shape(t).unwrap().dims(), &[1]);
        let sm = g.softmax(a).unwrap();
        assert_eq!(g.value_shape(sm).unwrap(), g.value_shape(a).unwrap());
        assert_eq!(g.node(0).unwrap().1, g.node(0).unwrap().2);
        assert!(g.unary(Op::Add, a).is_err());
        assert!(g.relu(ValueId(999)).is_err());
        for op in Op::ALL {
            assert_eq!(Op::from_code(op as u32), Some(op));
        }
        assert_eq!(Op::from_code(9), None);
    }

    #[test]
    fn cpu_executor_chain() {
        // out = (a @ b) * c + c
        let mut g = Graph::new();
        let a = g.input(Shape::matrix(2, 3).unwrap()).unwrap();
        let b = g.input(Shape::matrix(3, 2).unwrap()).unwrap();
        let c = g.input(Shape::matrix(2, 2).unwrap()).unwrap();
        let ab = g.matmul(a, b).unwrap();
        let abc = g.mul(ab, c).unwrap();
        let out = g.add(abc, c).unwrap();
        g.mark_output(out).unwrap();
        g.mark_output(ab).unwrap();

        let mut ex = CpuExecutor::new(&g).unwrap();
        let mut o0 = [0.0f32; 4];
        let mut o1 = [0.0f32; 4];
        ex.run(
            &g,
            &[
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                &[1.0, 2.0, 3.0, 4.0],
            ],
            &mut [&mut o0, &mut o1],
        )
        .unwrap();
        assert_eq!(o1, [58.0, 64.0, 139.0, 154.0]);
        assert_eq!(o0, [59.0, 130.0, 420.0, 620.0]);
        // wrong binding count is an error, not a panic
        assert!(ex.run(&g, &[], &mut [&mut o0, &mut o1]).is_err());
    }
}
