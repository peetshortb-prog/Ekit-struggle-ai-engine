//! Deterministic math for the decision path.
//!
//! A decision is a pure function of its inputs, and the engine promises that
//! the same inputs give the same bits on every machine: Windows, macOS and
//! Linux, x86_64 and ARM. IEEE 754 fixes the result of `+ - * /`, `sqrt`,
//! comparisons and conversions exactly, but not of `exp`, which every
//! platform's maths library computes its own way. So the decision path never
//! calls the platform's `exp`: it calls [`exp`] here, built only from the
//! exactly specified operations and integer bit manipulation. No fused
//! multiply-add is used (Rust never fuses on its own), and `f32::round` is
//! exact by definition.
//!
//! The contract is versioned: [`DECISION_MATH_VERSION`] is written into every
//! replay file, so a file recorded under other math says so instead of
//! silently failing to match. Golden replays recorded on one platform are
//! re-decided bit for bit on the others in CI (`tests/golden.rs`).

/// Version of the decision function. `1`: the platform's `exp` (replay
/// files before this module). `2`: [`exp`] here. `3`: the supervisor falls
/// back to the safe action when an interrupt's survive action is not legal,
/// forces safe and survive actions with no target nominated, and the brain
/// gained `consider`, per-action `switch_cost` and `keep_bonus`. Bumped
/// whenever any change could alter a decision's bits for the same inputs.
pub const DECISION_MATH_VERSION: u32 = 3;

const LOG2E: f32 = std::f32::consts::LOG2_E;
// ln(2) split so that `k * LN2_HI` is exact for every |k| <= 128: LN2_HI has
// its low 12 mantissa bits clear (Cody and Waite).
const LN2_HI: f32 = f32::from_bits(0x3f31_7000); // 0.693_115_234_375
const LN2_LO: f32 = 3.194_618_3e-5; // ln(2) - LN2_HI, rounded to f32
/// Above this, `e^x` overflows f32.
const EXP_MAX: f32 = 88.722_83;
/// Below this, `e^x` is under f32's smallest normal; [`exp`] returns 0
/// rather than a subnormal, the same on every platform.
const EXP_MIN: f32 = -87.336_54;

/// `e^x` in f32, the same bits on every IEEE 754 platform. Error within 2 ulp
/// of the true value for normal results; `+inf` above `88.72`, `0` below
/// `-87.34`, `NaN` for `NaN`.
#[inline]
pub fn exp(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > EXP_MAX {
        return f32::INFINITY;
    }
    if x < EXP_MIN {
        return 0.0;
    }
    // x = k ln2 + r, |r| <= ln2 / 2.
    let kf = (x * LOG2E).round();
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    // e^r by its Taylor series to r^7 / 7! (|r| <= 0.347: truncation below
    // 2e-8 relative), Horner form.
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
    // Scale by 2^k through the exponent bits. k is in -126..=128 here; 128
    // is split so the intermediate power stays representable.
    let k = kf as i32;
    if k > 127 {
        p * pow2(127) * 2.0
    } else {
        p * pow2(k)
    }
}

/// The one NaN the decision path writes: `0x7fc0_0000` (positive, quiet,
/// zero payload).
pub const CANONICAL_NAN_BITS: u32 = 0x7fc0_0000;

/// `x`, or the canonical NaN ([`CANONICAL_NAN_BITS`]) if `x` is any NaN.
///
/// IEEE 754 fixes every finite and infinite result bit for bit but leaves a
/// generated NaN's sign and payload to the hardware: x86 makes `0xffc0_0000`,
/// ARM `0x7fc0_0000`, and WebAssembly may give either sign. No decision
/// depends on those bits (every branch on a score asks `is_finite` or
/// compares, and a comparison with NaN is false whatever its bits), but a
/// score the engine hands out (`row_scores`, a decision's `score`) is read
/// bit for bit by replays and digests, so a NaN it hands out is this one on
/// every platform. Done with integer operations, so no compiler may treat it
/// as float arithmetic and drop it. Finite and infinite values pass through
/// unchanged, so no non-NaN bit changes.
#[inline]
pub fn canonical_nan(x: f32) -> f32 {
    let b = x.to_bits();
    if b & 0x7fff_ffff > 0x7f80_0000 {
        f32::from_bits(CANONICAL_NAN_BITS)
    } else {
        x
    }
}

/// `2^k` for `k` in `-126..=127`, exactly.
#[inline]
fn pow2(k: i32) -> f32 {
    f32::from_bits(((k + 127) as u32) << 23)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_to_the_true_exp() {
        // Sweep the whole useful range against f64's exp, rounded to f32.
        let mut worst = 0.0f64;
        let mut x = -87.0f32;
        while x < 88.5 {
            let got = f64::from(exp(x));
            let want = f64::from(x).exp();
            let ulp = f64::from(f32::EPSILON) * want;
            let err = (got - want).abs() / ulp;
            worst = worst.max(err);
            x += 0.00731;
        }
        assert!(worst <= 2.0, "worst error {worst} ulp");
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(-0.0), 1.0);
        assert_eq!(exp(100.0), f32::INFINITY);
        assert_eq!(exp(-100.0), 0.0);
        assert!(exp(f32::NAN).is_nan());
        assert_eq!(exp(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp(f32::NEG_INFINITY), 0.0);
    }

    #[test]
    fn every_nan_becomes_the_canonical_one_and_nothing_else_changes() {
        for bits in [
            0x7fc0_0000u32,
            0xffc0_0000,
            0x7f80_0001,
            0xff80_0001,
            0x7fff_ffff,
            0xffff_ffff,
            0x7fa5_5a5a,
        ] {
            assert_eq!(
                canonical_nan(f32::from_bits(bits)).to_bits(),
                CANONICAL_NAN_BITS,
                "{bits:#010x}"
            );
        }
        for bits in [
            0u32,
            0x8000_0000,
            0x0000_0001,
            0x3f80_0000,
            0xbf80_0000,
            0x7f7f_ffff,
            0x7f80_0000,
            0xff80_0000,
        ] {
            assert_eq!(canonical_nan(f32::from_bits(bits)).to_bits(), bits);
        }
    }

    #[test]
    fn monotonic_on_a_fine_grid() {
        let mut prev = exp(-20.0);
        let mut x = -20.0f32;
        while x < 20.0 {
            x += 0.0001;
            let e = exp(x);
            assert!(e >= prev, "exp not monotonic at {x}");
            prev = e;
        }
    }

    /// Exact bits, fixed here once: any platform that computes a different
    /// bit for these inputs breaks the cross-platform promise, and CI runs
    /// this on Linux x86_64, macOS ARM and Windows x86_64.
    #[test]
    fn the_same_bits_on_every_platform() {
        let cases: [(f32, u32); 10] = [
            (-30.0, 0x29d2_b706),
            (-7.5, 0x3a10_fcdd),
            (-1.0, 0x3ebc_5ab2),
            (-0.333_333_34, 0x3f37_6e98),
            (-0.001, 0x3f7f_be7f),
            (0.000_1, 0x3f80_0347),
            (0.5, 0x3fd3_094c),
            (1.0, 0x402d_f854),
            (3.25, 0x41ce_529e),
            (40.0, 0x5c51_106a),
        ];
        for (x, bits) in cases {
            assert_eq!(
                exp(x).to_bits(),
                bits,
                "exp({x}) = {:#010x}",
                exp(x).to_bits()
            );
        }
    }
}
