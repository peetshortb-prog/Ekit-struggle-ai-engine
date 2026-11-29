//! The GPU profile: the brain's layers on the GPU, returning the same three
//! ids (verb, target, waypoint) as the CPU thinker.
//!
//! The brain's layers run on the GPU; everything that decides runs on the CPU
//! with the CPU thinker's own code: the adapter, the masks, the life clocks,
//! the switch cost, the target terms, the softmax, the supervisor, the
//! verb/target/waypoint pick and the trace. Only the MLP logits come from the
//! GPU, so the decisions are the CPU thinker's except where two verbs tie
//! within the GPU's floating-point noise (the engine's known limit: GPU sums
//! are not bit-identical).
//!
//! One [`GpuThinker`] is prepared per brain and batch size at load (the plan,
//! the staging buffers); a call pads a smaller batch and runs one GPU pass per
//! style present in the batch (rows of equal style are gathered together,
//! because a style is a weight slice). Its own code allocates nothing per
//! call; wgpu's per-submission bookkeeping is what any plan run costs.

use crate::brain::{Brain, MAX_LEGAL_VERBS, NO_ID};
use crate::error::{CoreError, Result};
use crate::gpu::engine::{GpuEngine, GpuPlan};
use crate::thinker::{CpuThinker, Decision, NpcCandidates, ObservationAdapter, ThinkReport};

/// The GPU side of a CPU thinker: the brain's layers as a prepared plan, with
/// the staging buffers for `rows` rows. See the module docs.
pub struct GpuThinker {
    plan: GpuPlan,
    rows: u32,
    features: usize,
    actions: usize,
    styles: u32,
    /// `(in, out)` of every layer, as the plan was built.
    layer_sig: Vec<(u32, u32)>,
    /// Adapted features of the call, `[rows, features]`.
    feat: Vec<f32>,
    /// One style group's features, padded to `rows` rows.
    group: Vec<f32>,
    /// One style group's logits back from the GPU, `[rows, actions]`.
    out: Vec<f32>,
    /// The call's logits in row order, `[rows, actions]`.
    logits: Vec<f32>,
    /// Style of each row (`u8::MAX` = a row the thinker will fail).
    style: Vec<u8>,
    /// Rows of the current group, in order.
    members: Vec<u32>,
    /// GPU passes of the last call (styles present).
    passes: u32,
}

impl GpuThinker {
    /// Prepare the brain's logits graph for `rows` rows on `engine`. `rows`
    /// is the most a call may carry (`1..=brain.max_batch(ring)`).
    pub fn new(engine: &GpuEngine, brain: &Brain, rows: u32) -> Result<Self> {
        if rows == 0 {
            return Err(CoreError::InvalidShape("rows must be >= 1"));
        }
        let f = brain.input_count() as usize;
        let a = brain.action_count() as usize;
        let n = rows as usize;
        let graph = brain.build_logits_graph(rows)?;
        let plan = engine.prepare(&graph)?;
        Ok(Self {
            plan,
            rows,
            features: f,
            actions: a,
            styles: brain.style_count(),
            layer_sig: (0..brain.num_layers())
                .map(|l| brain.layer_shape(l).unwrap_or((0, 0)))
                .collect(),
            feat: filled(n * f)?,
            group: filled(n * f)?,
            out: filled(n * a)?,
            logits: filled(n * a)?,
            style: vec![0u8; n],
            members: vec![0u32; n],
            passes: 0,
        })
    }

    /// Rows this GPU thinker was prepared for.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// The prepared plan (its dispatch count, cap and grid).
    pub fn plan(&self) -> &GpuPlan {
        &self.plan
    }

    /// GPU passes the last call made (one per style present in the batch).
    pub fn passes(&self) -> u32 {
        self.passes
    }

    /// [`CpuThinker::think_batch`] with the layers on the GPU: same arguments,
    /// same report fields (`used_gpu = 1`; `measured_cpu_ns` is the whole call,
    /// the GPU wait included). `thinker` must be the brain's (same shape) and
    /// `batch_rows <= self.rows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn think_batch(
        &mut self,
        engine: &mut GpuEngine,
        brain: &Brain,
        thinker: &mut CpuThinker,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        let b = batch_rows as usize;
        let (f, a) = (self.features, self.actions);
        if batch_rows == 0 || batch_rows > self.rows {
            return Err(CoreError::CapacityExceeded(
                "batch_rows must be 1..=GpuThinker::rows()",
            ));
        }
        let same_layers = brain.num_layers() == self.layer_sig.len()
            && (0..self.layer_sig.len()).all(|l| brain.layer_shape(l) == Some(self.layer_sig[l]));
        // The graph was built for one input width: a brain with a different
        // set of response curves needs a new GpuThinker.
        if brain.input_count() as usize != f
            || brain.action_count() as usize != a
            || brain.style_count() != self.styles
            || !same_layers
        {
            return Err(CoreError::ShapeMismatch(
                "brain shape differs from the brain this GpuThinker was prepared for",
            ));
        }
        // The GPU groups rows by style before the mode step has run, so a
        // mode that picks a style would score with the wrong slice.
        if brain.modes().modes.iter().any(|m| m.style != NO_ID) {
            return Err(CoreError::InvalidBrain(
                "a mode with a 'style' line is CPU-only: use the CPU thinker",
            ));
        }
        if batch_rows > thinker.max_batch() {
            return Err(CoreError::CapacityExceeded(
                "batch_rows exceeds the thinker's max_batch",
            ));
        }
        if candidates.len() != b {
            return Err(CoreError::LengthMismatch {
                expected: b,
                got: candidates.len(),
            });
        }
        if out_decisions.len() != b {
            return Err(CoreError::LengthMismatch {
                expected: b,
                got: out_decisions.len(),
            });
        }
        if let Some(ad) = adapter {
            if row_stride != ad.num_fields() as usize {
                return Err(CoreError::LengthMismatch {
                    expected: ad.num_fields() as usize,
                    got: row_stride,
                });
            }
        }
        // Step 1 as the CPU thinker does it: adapted features (zeros for a row
        // that fails) and the style each row is scored with.
        let interrupt_style = brain.interrupt_style();
        let fc = brain.feature_count() as usize;
        for (r, cand) in candidates.iter().enumerate() {
            let dst = &mut self.feat[r * f..(r + 1) * f];
            let ok = match adapter {
                Some(ad) => raw_or_features
                    .get(r * row_stride..(r + 1) * row_stride)
                    .is_some_and(|row| ad.adapt_row(row, &mut dst[..fc]).is_ok()),
                None => match raw_or_features.get(r * fc..(r + 1) * fc) {
                    Some(src) if src.iter().all(|x| x.is_finite()) => {
                        dst[..fc].copy_from_slice(src);
                        true
                    }
                    _ => false,
                },
            };
            if ok {
                brain.expand_inputs(dst);
            }
            let st = if cand.interrupt != 0 && interrupt_style != NO_ID {
                interrupt_style
            } else {
                cand.style_id
            };
            let ok = ok && cand.legal_count as usize <= MAX_LEGAL_VERBS && st < self.styles;
            if ok {
                self.style[r] = st as u8;
            } else {
                // The thinker fails the row and scores it with style 0 on zeros.
                dst.fill(0.0);
                self.style[r] = 0;
            }
        }
        // One GPU pass per style present: gather, run, scatter.
        self.passes = 0;
        let n = self.rows as usize;
        for st in 0..self.styles {
            let mut m = 0usize;
            for r in 0..b {
                if u32::from(self.style[r]) == st {
                    self.members[m] = r as u32;
                    m += 1;
                }
            }
            if m == 0 {
                continue;
            }
            for (k, &r) in self.members[..m].iter().enumerate() {
                let r = r as usize;
                self.group[k * f..(k + 1) * f].copy_from_slice(&self.feat[r * f..(r + 1) * f]);
            }
            self.group[m * f..n * f].fill(0.0);
            let mut bound: [&[f32]; 16] = [&[]; 16];
            let n_in = brain.bind_logits_inputs(st, &self.group, self.rows, &mut bound)?;
            engine.run(&self.plan, &bound[..n_in], &mut [&mut self.out])?;
            for (k, &r) in self.members[..m].iter().enumerate() {
                let r = r as usize;
                self.logits[r * a..(r + 1) * a].copy_from_slice(&self.out[k * a..(k + 1) * a]);
            }
            self.passes += 1;
        }
        thinker.think_batch_with_logits(
            brain,
            state_version,
            adapter,
            raw_or_features,
            row_stride,
            candidates,
            out_decisions,
            batch_rows,
            &self.logits[..b * a],
        )
    }
}

fn filled(n: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| CoreError::CapacityExceeded("not enough memory for the GPU thinker"))?;
    v.resize(n, 0.0);
    Ok(v)
}
