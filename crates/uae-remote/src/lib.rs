//! Optional out-of-process mode for the Ultimate AI Engine.
//!
//! A `uae-host` helper process owns the [`uae_core::gpu::GpuEngine`]; the
//! game links [`RemoteEngine`] (or the `uae_remote_*` C functions of
//! `uae-ffi`), which talks to it over a fixed-size shared-memory file. If the
//! host crashes, hangs or is killed, the game's calls return
//! [`RemoteError::HostLost`] instead of hanging or crashing, and
//! [`RemoteEngine::respawn`] starts a new host and re-creates every plan.
//!
//! In-process mode (`uae-core` directly) is unchanged and remains the
//! default; this crate is opt-in.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod client;
pub mod host;
pub mod proto;
pub mod shm;

pub use client::{
    LostReason, PrepareOpts, RemoteBrain, RemoteEngine, RemoteError, RemoteOptions, RemotePlan,
    RemoteTicket,
};
