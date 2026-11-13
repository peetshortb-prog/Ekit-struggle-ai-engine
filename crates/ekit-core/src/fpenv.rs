//! The floating-point environment the decision maths needs.
//!
//! Bit-identical decisions assume IEEE 754 defaults: subnormal numbers kept
//! (no flush-to-zero, no denormals-are-zero) and round-to-nearest-even. Game
//! hosts often change these CPU modes for speed (FTZ/DAZ in x86 MXCSR, FZ in
//! the Arm FPCR), and the modes belong to the thread, so a host that sets them
//! would make the same brain decide differently on two machines whenever an
//! intermediate is subnormal.
//!
//! The maths also computes through overflow and NaN on purpose (a row whose
//! weighted sum overflows decides the supervisor's fallback). Some hosts
//! unmask floating-point exceptions on their threads (`_controlfp_s`,
//! `feenableexcept`); there such a row would raise a hardware trap that no
//! `catch_unwind` sees, and the process would die inside the call.
//!
//! [`FpGuard`] puts the defaults in place for the length of a decision call
//! (default modes, every exception masked) and puts the host's control and
//! status registers back exactly when it drops, sticky exception flags
//! included: the host sees neither the engine's modes nor the flags its
//! maths raised. Reading a register is a few cycles; one is written only
//! when it differs from what is wanted. Every public decision entry point
//! holds a guard, and so does every worker thread (each runs its chunk
//! through the same entry points).
//!
//! [`FpGuard::mask_exceptions`] is the guard for every other call into the
//! library (explain, perception, loading ...): it masks the exceptions and
//! restores the host's state the same way, but leaves the float modes as
//! the host set them, so no result of those calls changes.
//!
//! Registers: MXCSR on x86_64; MXCSR and the x87 environment on 32-bit x86
//! (64-bit integer conversions go through the x87 unit there); FPCR and
//! FPSR on AArch64. A core that does not implement trapping (the FPCR
//! trap-enable bits read as zero) needs no masking and gets none.
//!
//! Ordering: LLVM does not model the float mode as state, so it may move
//! float maths across a mode switch it sees as pure. The register accesses
//! are therefore not `nomem` (each acts as a memory clobber, so loads and
//! stores stay on their side), a compiler fence follows the switch, and the
//! guarded decision bodies are `#[inline(never)]` calls whose float inputs
//! all come from memory, so none of their maths can be hoisted above the
//! switch or sunk below the restore.

use std::sync::atomic::{compiler_fence, Ordering};

/// Holds IEEE-default float modes, with every float exception masked, on
/// this thread until dropped.
#[must_use = "the defaults last only while the guard lives"]
pub struct FpGuard {
    saved: imp::Saved,
    changed: bool,
}

impl FpGuard {
    /// Switch this thread to the defaults (if it is not there already).
    #[inline]
    pub fn new() -> Self {
        Self::enter(true)
    }

    /// Mask every float exception but keep the host's float modes
    /// (flush-to-zero, rounding): for calls that are not decision calls,
    /// whose results must stay what they were while a trapping host must
    /// still not take a trap inside them.
    #[inline]
    pub fn mask_exceptions() -> Self {
        Self::enter(false)
    }

    #[inline]
    fn enter(default_modes: bool) -> Self {
        let (saved, changed) = imp::enter(default_modes);
        // Keep the guarded body after the switch (module docs).
        compiler_fence(Ordering::SeqCst);
        Self { saved, changed }
    }

    /// Whether this guard had to change the host's modes or exception masks.
    pub fn changed(&self) -> bool {
        self.changed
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
        imp::leave(&self.saved);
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

/// Unmask the invalid, divide-by-zero and overflow exceptions on this
/// thread, as a host with trapping maths does. For tests; returns the
/// previous register value to give to [`restore_modes`]. `None` on targets
/// without a known control register and on cores that do not implement
/// trapping (nothing to unmask).
#[doc(hidden)]
pub fn unmask_exceptions_for_test() -> Option<u64> {
    imp::unmask()
}

/// Put back a register value returned by [`set_fast_modes_for_test`] or
/// [`unmask_exceptions_for_test`].
#[doc(hidden)]
pub fn restore_modes(saved: u64) {
    imp::restore(saved)
}

/// Everything of this thread's float state a host can observe: the control
/// words (modes and exception masks) and the sticky exception flags. For
/// tests that prove a call leaves it as it found it. All zero on targets
/// without a known control register.
#[doc(hidden)]
pub fn host_state_for_test() -> [u64; 2] {
    imp::state()
}

/// MXCSR, shared by x86_64 and 32-bit x86 (SSE is the float unit of both).
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), not(miri)))]
mod mxcsr {
    use core::arch::asm;
    // FTZ = bit 15, DAZ = bit 6, rounding control = bits 13-14, the six
    // exception masks = bits 7-12 (the sticky flags are bits 0-5).
    pub const FTZ: u32 = 1 << 15;
    pub const DAZ: u32 = 1 << 6;
    const RC: u32 = 0b11 << 13;
    const MASKS: u32 = 0b11_1111 << 7;
    /// The invalid, divide-by-zero and overflow masks.
    pub const MASK_IZO: u32 = (1 << 7) | (1 << 9) | (1 << 10);

    #[inline]
    pub fn read() -> u32 {
        let mut v: u32 = 0;
        // SAFETY: stmxcsr stores the 32-bit MXCSR to the given address.
        unsafe { asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags)) };
        v
    }
    #[inline]
    pub fn write(v: u32) {
        // SAFETY: ldmxcsr loads MXCSR; only a value read with stmxcsr, or
        // that value with mode, mask or flag bits changed, is written (no
        // reserved bit is ever set). Loading a flag whose exception is
        // unmasked raises nothing: SSE exceptions are raised by the
        // operation, not by the flag.
        unsafe { asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, preserves_flags)) };
    }
    /// Every exception masked and, with `default_modes`, the default
    /// modes. Returns the host's value and whether it had to be changed.
    #[inline]
    pub fn enter(default_modes: bool) -> (u32, bool) {
        let v = read();
        let modes = if default_modes { FTZ | DAZ | RC } else { 0 };
        let want = (v | MASKS) & !modes;
        if v != want {
            write(want);
        }
        (v, v != want)
    }
    /// The host's value back, flags included (the guarded maths may have
    /// raised some even when `enter` wrote nothing).
    #[inline]
    pub fn leave(saved: u32) {
        if read() != saved {
            write(saved);
        }
    }
    pub fn set_fast() -> u64 {
        let v = read();
        write(v | FTZ | DAZ);
        u64::from(v)
    }
    pub fn unmask() -> u64 {
        let v = read();
        write(v & !MASK_IZO);
        u64::from(v)
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod imp {
    use super::mxcsr;

    pub type Saved = u32;

    #[inline]
    pub fn enter(default_modes: bool) -> (Saved, bool) {
        mxcsr::enter(default_modes)
    }
    #[inline]
    pub fn leave(saved: &Saved) {
        mxcsr::leave(*saved)
    }
    pub fn restore(v: u64) {
        mxcsr::write(v as u32)
    }
    pub fn set_fast() -> Option<u64> {
        Some(mxcsr::set_fast())
    }
    pub fn unmask() -> Option<u64> {
        Some(mxcsr::unmask())
    }
    pub fn state() -> [u64; 2] {
        [u64::from(mxcsr::read()), 0]
    }
}

#[cfg(all(target_arch = "x86", not(miri)))]
mod imp {
    use super::mxcsr;
    use core::arch::asm;

    /// The x87 environment as `fnstenv` stores it in 32-bit protected mode:
    /// control word, status word, tag word and the last-instruction
    /// pointers, 4 bytes each.
    #[repr(C, align(4))]
    #[derive(Clone, Copy)]
    pub struct X87Env([u32; 7]);

    // x87 control word: the six exception masks = bits 0-5, rounding
    // control = bits 10-11. Precision control (bits 8-9) is left as the
    // host has it: the engine's x87 use is integer loads and stores, which
    // it does not affect.
    const X87_MASKS: u16 = 0b11_1111;
    const X87_RC: u16 = 0b11 << 10;

    pub type Saved = (u32, X87Env);

    #[inline]
    fn x87_env() -> X87Env {
        let mut env = X87Env([0; 7]);
        // SAFETY: fnstenv stores the 28-byte environment to the given
        // address and then masks every x87 exception; `env` is 28 bytes.
        unsafe { asm!("fnstenv [{}]", in(reg) &mut env, options(nostack, preserves_flags)) };
        env
    }
    #[inline]
    fn x87_load_env(env: &X87Env) {
        // SAFETY: fldenv loads an environment stored by fnstenv on this
        // thread at the same x87 stack depth (the guard's scope), so the
        // tag word still describes the stack.
        unsafe { asm!("fldenv [{}]", in(reg) env, options(nostack, preserves_flags)) };
    }
    #[inline]
    fn x87_load_cw(cw: u16) {
        // SAFETY: fldcw loads the control word; only the stored word with
        // every mask bit set and the rounding bits cleared is written, so
        // no pending exception can fire.
        unsafe { asm!("fldcw [{}]", in(reg) &cw, options(nostack, preserves_flags)) };
    }

    #[inline]
    pub fn enter(default_modes: bool) -> (Saved, bool) {
        let (sse, sse_changed) = mxcsr::enter(default_modes);
        // fnstenv has masked every exception already: only a rounding mode
        // other than nearest still needs a write.
        let env = x87_env();
        let cw = env.0[0] as u16;
        let rc = if default_modes { X87_RC } else { 0 };
        let want = (cw | X87_MASKS) & !rc;
        if cw & rc != 0 {
            x87_load_cw(want);
        }
        ((sse, env), sse_changed || cw != want)
    }
    #[inline]
    pub fn leave(saved: &Saved) {
        // Control and status words as the host had them: its masks and
        // rounding, and its own sticky flags instead of the engine's.
        x87_load_env(&saved.1);
        mxcsr::leave(saved.0)
    }
    pub fn restore(v: u64) {
        mxcsr::write(v as u32)
    }
    pub fn set_fast() -> Option<u64> {
        Some(mxcsr::set_fast())
    }
    pub fn unmask() -> Option<u64> {
        Some(mxcsr::unmask())
    }
    pub fn state() -> [u64; 2] {
        let env = x87_env();
        // Reading the environment masked every exception: put it back.
        x87_load_env(&env);
        [
            u64::from(mxcsr::read()),
            u64::from(env.0[0] as u16) | u64::from(env.0[1] as u16) << 16,
        ]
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
    // The trap enables: IOE, DZE, OFE, UFE, IXE = bits 8-12, IDE = bit 15.
    // A set bit traps (the opposite sense of an x86 mask). RES0 on a core
    // without trapping, where they read as zero whatever is written.
    const TRAPS: u64 = (0b1_1111 << 8) | (1 << 15);
    /// Invalid, divide-by-zero and overflow.
    const TRAP_IZO: u64 = 0b111 << 8;

    /// The host's FPCR and FPSR.
    pub type Saved = (u64, u64);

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
        // SAFETY: writes back a value read from FPCR, with mode or trap
        // bits cleared or set; no other bits are changed. Not `nomem`: with
        // it LLVM may move loads and float maths across the mode switch
        // (module docs).
        unsafe { asm!("msr fpcr, {}", in(reg) v, options(nostack, preserves_flags)) };
    }
    #[inline]
    fn read_status() -> u64 {
        let v: u64;
        // SAFETY: reading FPSR has no side effects. Not `nomem`, as `read`.
        unsafe { asm!("mrs {}, fpsr", out(reg) v, options(nostack, preserves_flags)) };
        v
    }
    #[inline]
    fn write_status(v: u64) {
        // SAFETY: writes back a value read from FPSR on this thread. The
        // cumulative flags are status only: setting one raises nothing.
        unsafe { asm!("msr fpsr, {}", in(reg) v, options(nostack, preserves_flags)) };
    }
    #[inline]
    pub fn enter(default_modes: bool) -> (Saved, bool) {
        let v = read();
        let modes = if default_modes { MODES } else { 0 };
        let want = v & !(modes | TRAPS);
        if v != want {
            write(want);
        }
        ((v, read_status()), v != want)
    }
    #[inline]
    pub fn leave(saved: &Saved) {
        if read() != saved.0 {
            write(saved.0);
        }
        // The host's own sticky flags instead of the ones this call raised.
        if read_status() != saved.1 {
            write_status(saved.1);
        }
    }
    pub fn restore(v: u64) {
        write(v)
    }
    pub fn set_fast() -> Option<u64> {
        let v = read();
        write(v | FZ);
        Some(v)
    }
    pub fn unmask() -> Option<u64> {
        let v = read();
        write(v | TRAP_IZO);
        if read() & TRAP_IZO == TRAP_IZO {
            Some(v)
        } else {
            // This core does not trap: the bits did not stick.
            write(v);
            None
        }
    }
    pub fn state() -> [u64; 2] {
        [read(), read_status()]
    }
}

#[cfg(any(
    miri,
    not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64"))
))]
mod imp {
    // No known control register: assume the platform default (and the
    // golden replays in CI say whether that holds there). Miri runs no
    // inline assembly and always computes with IEEE defaults.
    pub type Saved = ();

    #[inline]
    pub fn enter(_default_modes: bool) -> (Saved, bool) {
        ((), false)
    }
    #[inline]
    pub fn leave(_: &Saved) {}
    pub fn restore(_: u64) {}
    pub fn set_fast() -> Option<u64> {
        None
    }
    pub fn unmask() -> Option<u64> {
        None
    }
    pub fn state() -> [u64; 2] {
        [0; 2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;

    fn half_min() -> f32 {
        black_box(f32::MIN_POSITIVE) * black_box(0.5f32)
    }

    /// Finite operands whose product overflows: raises the overflow (and
    /// inexact) exception.
    #[inline(never)]
    fn overflow() -> f32 {
        black_box(3.0e38f32) * black_box(3.0e38f32)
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

    #[test]
    fn guard_masks_unmasked_exceptions_and_puts_the_host_state_back() {
        let Some(saved) = unmask_exceptions_for_test() else {
            return;
        };
        let host = host_state_for_test();
        {
            let g = FpGuard::new();
            assert!(g.changed());
            // Without the guard this multiply is a hardware trap here.
            assert!(overflow().is_infinite());
        }
        // Masks unmasked again, and no flag of the overflow left behind.
        assert_eq!(host_state_for_test(), host);
        restore_modes(saved);
    }

    #[test]
    fn the_exception_only_guard_keeps_the_host_modes() {
        let Some(saved) = set_fast_modes_for_test() else {
            return;
        };
        let Some(_) = unmask_exceptions_for_test() else {
            restore_modes(saved);
            return;
        };
        let host = host_state_for_test();
        {
            let g = FpGuard::mask_exceptions();
            assert!(g.changed());
            assert!(overflow().is_infinite());
            assert_eq!(half_min(), 0.0, "the host's flush-to-zero must stay on");
        }
        assert_eq!(host_state_for_test(), host);
        restore_modes(saved);
    }

    #[test]
    fn guard_leaves_no_sticky_flags_with_default_modes() {
        let host = host_state_for_test();
        {
            let g = FpGuard::new();
            assert!(!g.changed());
            assert!(overflow().is_infinite());
            if host != [0; 2] {
                assert_ne!(host_state_for_test(), host, "the overflow raised no flag");
            }
        }
        assert_eq!(host_state_for_test(), host);
    }
}
