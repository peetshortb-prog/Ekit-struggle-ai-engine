//! Optional out-of-process mode for the Zephyr.
//!
//! A `zai-host` helper process owns the [`zephyr_ai_core::gpu::GpuEngine`]; the
//! game links [`RemoteEngine`] (or the `zai_remote_*` C functions of
//! `zephyr-ai-ffi`), which talks to it over a fixed-size shared-memory file. If the
//! host crashes, hangs or is killed, the game's calls return
//! [`RemoteError::HostLost`] instead of hanging or crashing, and
//! [`RemoteEngine::respawn`] starts a new host and re-creates every plan.
//!
//! The CPU thinker runs in the host too, and with it the whole pulse
//! (protocol 5): threads in the helper rather than the game process, life
//! tables, the budget filler, hot-swap (see [`client`] and [`swap`]).
//!
//! In-process mode (`zephyr-ai-core` directly) is unchanged and remains the
//! default; this crate is opt-in.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod client;
pub mod host;
pub mod proto;
pub mod shm;
pub mod swap;

pub use client::{
    GpuMode, LostReason, PrepareOpts, RemoteBrain, RemoteBrainOptions, RemoteEngine, RemoteError,
    RemoteLife, RemoteOptions, RemotePlan, RemoteTicket,
};
pub use swap::RemoteSlots;
