//! GPU side: headless `wgpu` context, fixed ring buffer, WGSL kernels and the
//! graph executor.
//!
//! Without the `gpu` cargo feature only the plain option and report types
//! ([`options`]) stay; everything that needs a device is compiled out and
//! the CPU thinker is the whole engine.

#[cfg(feature = "gpu")]
mod chunk;
#[cfg(feature = "gpu")]
mod context;
#[cfg(feature = "gpu")]
mod engine;
#[cfg(feature = "gpu")]
mod kernels;
pub mod options;
#[cfg(feature = "gpu")]
mod ring;
#[cfg(feature = "gpu")]
mod think;

#[cfg(feature = "gpu")]
pub use context::{ContextOptions, GpuContext};
#[cfg(feature = "gpu")]
pub use engine::{AsyncTicket, FrameTicket, GpuEngine, GpuPlan};
#[cfg(feature = "gpu")]
pub use kernels::KERNELS_WGSL;
pub use options::{
    CutoffReport, EngineOptions, MatmulKernel, PlanOptions, RingConfig, RingStats, SliceOptions,
    TickCostModel, TickReport, WarmupReport, CUTOFF_SIZES, DEFAULT_DISPATCH_CAP,
    DEFAULT_TICK_BUDGET, MAX_DISPATCH_CAP, TICK_KERNELS, WARMUP_GRAPHS,
};
#[cfg(feature = "gpu")]
pub use think::GpuThinker;
