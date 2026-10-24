//! GPU side: headless `wgpu` context, fixed ring buffer, WGSL kernels and the
//! graph executor.

mod chunk;
mod context;
mod engine;
mod kernels;
mod ring;

pub use context::{ContextOptions, GpuContext};
pub use engine::{AsyncTicket, EngineOptions, FrameTicket, GpuEngine, GpuPlan, PlanOptions};
pub use kernels::{MatmulKernel, KERNELS_WGSL};
pub use ring::{RingConfig, RingStats};
