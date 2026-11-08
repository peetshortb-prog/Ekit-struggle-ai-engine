//! The wall clock the thinker reports its own CPU time with.
//!
//! Decisions never read the clock: it only feeds `measured_cpu_ns`, the
//! replay checker's `wall_ns`, and the time budget of `think_budget`.
//!
//! The clock is, in order:
//! 1. the game's own source, when one was installed with [`set_clock_source`]
//!    (the C ABI's `ekt_set_clock`): a console title passes its SDK's tick
//!    counter;
//! 2. otherwise [`std::time::Instant`], except where `std` has no clock or
//!    must not be asked for one: `wasm32-unknown-unknown` (no WASI, where
//!    `Instant::now` panics) and builds with the `external-clock` feature
//!    (a console port of `std` may not implement time). There the clock
//!    reads zero: `measured_cpu_ns` is 0 and a time budget (`think_budget`)
//!    is not enforced (use fixed rows).

use std::sync::atomic::{AtomicPtr, Ordering};
use std::time::Duration;

/// The game's clock, as a `fn() -> u64` (nanoseconds, monotonic) cast to a
/// pointer; null for none.
static SOURCE: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// Install the game's monotonic nanosecond clock (`None` removes it). It must
/// never go backwards; its epoch does not matter. Takes effect for clock
/// readings started after the call.
pub fn set_clock_source(source: Option<fn() -> u64>) {
    let p = source.map_or(std::ptr::null_mut(), |f| f as *mut ());
    SOURCE.store(p, Ordering::Release);
}

fn source() -> Option<fn() -> u64> {
    let p = SOURCE.load(Ordering::Acquire);
    if p.is_null() {
        return None;
    }
    // SAFETY: the only non-null values stored are `fn() -> u64` pointers
    // (see `set_clock_source`); function pointers and data pointers have the
    // same size on every target Rust supports.
    Some(unsafe { std::mem::transmute::<*mut (), fn() -> u64>(p) })
}

#[cfg(not(any(
    all(target_family = "wasm", target_os = "unknown"),
    feature = "external-clock"
)))]
pub(crate) type StdInstant = std::time::Instant;

/// No `std` clock on this build: it never moves.
#[cfg(any(
    all(target_family = "wasm", target_os = "unknown"),
    feature = "external-clock"
))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct StdInstant;

#[cfg(any(
    all(target_family = "wasm", target_os = "unknown"),
    feature = "external-clock"
))]
impl StdInstant {
    fn now() -> Self {
        StdInstant
    }

    fn elapsed(&self) -> Duration {
        Duration::ZERO
    }
}

/// A clock reading: the game's source when installed, `std` otherwise.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Instant {
    /// Read from the game's source: nanoseconds and the source itself.
    Game(u64, fn() -> u64),
    Std(StdInstant),
}

impl Instant {
    pub(crate) fn now() -> Self {
        match source() {
            Some(f) => Instant::Game(f(), f),
            None => Instant::Std(StdInstant::now()),
        }
    }

    pub(crate) fn elapsed(&self) -> Duration {
        match *self {
            Instant::Game(t0, f) => Duration::from_nanos(f().saturating_sub(t0)),
            Instant::Std(t) => t.elapsed(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_game_clock_is_read_when_installed() {
        static T: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1000);
        fn fake() -> u64 {
            T.fetch_add(250, Ordering::Relaxed)
        }
        // Only this test installs a source in the unit-test binary.
        set_clock_source(Some(fake));
        let t0 = Instant::now();
        assert!(matches!(t0, Instant::Game(1000, _)));
        assert_eq!(t0.elapsed(), Duration::from_nanos(250));
        set_clock_source(None);
        assert!(matches!(Instant::now(), Instant::Std(_)));
    }
}
