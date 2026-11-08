//! The floating-point environment the decision maths needs.
//!
//! Bit-identical decisions assume IEEE 754 defaults: subnormal numbers kept
//! (no flush-to-zero, no denormals-are-zero) and round-to-nearest-even. Game
//! hosts often change these CPU modes for speed (FTZ/DAZ in x86 MXCSR, FZ in
//! the Arm FPCR), and the modes belong to the thread, so a host that sets them
//! would make the same brain decide differently on two machines whenever an
//! intermediate is subnormal.
//!
//! [`FpGuard`] puts the defaults in place for the length of a decision call
//! and restores the host's modes when it drops. Reading the control register
//! is a few cycles; it is written only when the host's modes differ. Every
//! public decision entry point holds one, and so does every worker thread
//! (each runs its chunk through the same entry points).
//!
//! Ordering: LLVM does not model the float mode as state, so it may move
//! float maths across a mode switch it sees as pure. The register accesses
//! are therefore not `nomem` (each acts as a memory clobber, so loads and
//! stores stay on their side), a compiler fence follows the switch, and the
//! guarded decision bodies are `#[inline(never)]` calls whose float inputs
//! all come from memory, so none of their maths can be hoisted above the
//! switch or sunk below the restore.

use std::sync::atomic::{compiler_fence, Ordering};

/// Holds IEEE-default float modes on this thread until dropped.
#[must_use = "the defaults last only while the guard lives"]
pub struct FpGuard {
    #[cfg_attr(
        any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    saved: Option<u64>,
}

impl FpGuard {
    /// Switch this thread to the defaults (if it is not there already).
    #[inline]
    pub fn new() -> Self {
        let saved = imp::enter();
        // Keep the guarded body after the switch (module docs).
        compiler_fence(Ordering::SeqCst);
        Self { saved }
    }

    /// Whether this guard had to change the host's modes.
    pub fn changed(&self) -> bool {
        self.saved.is_some()
    }
}

impl Default for FpGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for FpGuard {
    #[inline]
    fn drop(&mut self) {
        // Keep the guarded body before the restore (module docs).
        compiler_fence(Ordering::SeqCst);
        if let Some(s) = self.saved {
            imp::restore(s);
        }
    }
}

/// Set the host-style "fast" modes on this thread (flush-to-zero and
/// denormals-are-zero, or the Arm equivalent). For tests that prove the
/// guard works; returns the previous register value to give to
/// [`restore_modes`]. `None` on targets without a known control register.
#[doc(hidden)]
pub fn set_fast_modes_for_test() -> Option<u64> {
    imp::set_fast()
}

/// Put back a register value returned by [`set_fast_modes_for_test`].
#[doc(hidden)]
pub fn restore_modes(saved: u64) {
    imp::restore(saved)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod imp {
    use core::arch::asm;
    // MXCSR: FTZ = bit 15, DAZ = bit 6, rounding control = bits 13-14.
    const FTZ: u32 = 1 << 15;
    const DAZ: u32 = 1 << 6;
    const RC: u32 = 0b11 << 13;

    #[inline]
    fn read() -> u32 {
        let mut v: u32 = 0;
        // SAFETY: stmxcsr stores the 32-bit MXCSR to the given address.
        unsafe { asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags)) };
        v
    }
    #[inline]
    fn write(v: u32) {
        // SAFETY: ldmxcsr loads MXCSR; only mode bits from a value read
        // with stmxcsr (or that value with mode bits cleared) are written.
        unsafe { asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, preserves_flags)) };
    }
    #[inline]
    pub fn enter() -> Option<u64> {
        let v = read();
        if v & (FTZ | DAZ | RC) == 0 {
            return None;
        }
        write(v & !(FTZ | DAZ | RC));
        Some(v as u64)
    }
    #[inline]
    pub fn restore(v: u64) {
        write(v as u32)
    }
    pub fn set_fast() -> Option<u64> {
        let v = read();
        write(v | FTZ | DAZ);
        Some(v as u64)
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod imp {
    use core::arch::asm;
    // FPCR: FZ = bit 24, RMode = bits 22-23, FZ16 = bit 19; with FEAT_AFP,
    // AH = bit 1 and FIZ = bit 0 (RES0 without it, so clearing is safe).
    const FZ: u64 = 1 << 24;
    const RMODE: u64 = 0b11 << 22;
    const FZ16: u64 = 1 << 19;
    const AH_FIZ: u64 = 0b11;
    const MODES: u64 = FZ | RMODE | FZ16 | AH_FIZ;

    #[inline]
    fn read() -> u64 {
        let v: u64;
        // SAFETY: reading FPCR has no side effects. Not `nomem`: as on x86,
        // the access must not be reordered with the float maths around it.
        unsafe { asm!("mrs {}, fpcr", out(reg) v, options(nostack, preserves_flags)) };
        v
    }
    #[inline]
    fn write(v: u64) {
        // SAFETY: writes back a value read from FPCR, with mode bits cleared
        // or set; no other bits are changed. Not `nomem`: with it LLVM may
        // move loads and float maths across the mode switch (module docs).
        unsafe { asm!("msr fpcr, {}", in(reg) v, options(nostack, preserves_flags)) };
    }
    #[inline]
    pub fn enter() -> Option<u64> {
        let v = read();
        if v & MODES == 0 {
            return None;
        }
        write(v & !MODES);
        Some(v)
    }
    #[inline]
    pub fn restore(v: u64) {
        write(v)
    }
    pub fn set_fast() -> Option<u64> {
        let v = read();
        write(v | FZ);
        Some(v)
    }
}

#[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod imp {
    // No known control register: assume the platform default (and the
    // golden replays in CI say whether that holds there). Miri runs no
    // inline assembly and always computes with IEEE defaults.
    #[inline]
    pub fn enter() -> Option<u64> {
        None
    }
    #[inline]
    pub fn restore(_: u64) {}
    pub fn set_fast() -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;

    fn half_min() -> f32 {
        black_box(f32::MIN_POSITIVE) * black_box(0.5f32)
    }

    #[test]
    fn defaults_keep_subnormals() {
        let _g = FpGuard::new();
        assert!(half_min() > 0.0);
    }

    #[test]
    fn guard_undoes_flush_to_zero_and_restores_it() {
        let Some(saved) = set_fast_modes_for_test() else {
            return;
        };
        // With the host's fast modes a subnormal result flushes to zero.
        let flushed = half_min();
        {
            let g = FpGuard::new();
            assert!(g.changed());
            assert!(half_min() > 0.0, "guard must restore IEEE subnormals");
        }
        // The host's modes are back after the guard.
        assert_eq!(half_min(), flushed);
        restore_modes(saved);
        assert!(half_min() > 0.0);
    }
}
