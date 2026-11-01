//! GPU side: headless `wgpu` context, fixed ring buffer, WGSL kernels and the
//! graph executor.

mod chunk;
mod context;
mod engine;
mod kernels;
mod ring;
mod think;

pub use context::{ContextOptions, GpuContext};
pub use engine::{
    AsyncTicket, CutoffReport, EngineOptions, FrameTicket, GpuEngine, GpuPlan, PlanOptions,
    SliceOptions, TickCostModel, TickReport, WarmupReport, CUTOFF_SIZES, DEFAULT_DISPATCH_CAP,
    DEFAULT_TICK_BUDGET, MAX_DISPATCH_CAP, TICK_KERNELS, WARMUP_GRAPHS,
};
pub use kernels::{MatmulKernel, KERNELS_WGSL};
pub use ring::{RingConfig, RingStats};
pub use think::GpuThinker;
