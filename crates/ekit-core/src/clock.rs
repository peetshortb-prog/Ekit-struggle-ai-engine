//! The wall clock the thinker reports its own CPU time with.
//!
//! Everywhere `std` has a clock this is [`std::time::Instant`]. On
//! `wasm32-unknown-unknown` (a browser or engine embedding with no WASI)
//! `std` has none and `Instant::now` panics, so there the clock reads zero:
//! `measured_cpu_ns` is 0 and a time budget (`think_budget`) is not enforced
//! (use fixed rows). Decisions never read the clock, so they are unchanged.

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub(crate) use std::time::Instant;

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub(crate) use no_clock::Instant;

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod no_clock {
    use std::time::Duration;

    /// A clock that never moves.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Instant;

    impl Instant {
        pub(crate) fn now() -> Self {
            Instant
        }

        pub(crate) fn elapsed(&self) -> Duration {
            Duration::ZERO
        }
    }
}
