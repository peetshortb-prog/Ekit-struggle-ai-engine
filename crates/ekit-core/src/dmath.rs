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

// ---------------------------------------------------------------------------
// f64 helpers for the census generator (`crate::census`). Not on the
// decision path: a decision never calls them, so DECISION_MATH_VERSION does
// not cover them. Same rules as `exp` above: only `+ - * /`, `sqrt`,
// comparisons, conversions, `round` and integer bit manipulation, no fused
// multiply-add, so every IEEE 754 platform gets the same bits.

const LOG2E_64: f64 = std::f64::consts::LOG2_E;
// ln(2) split as in fdlibm: LN2_HI_64 has its low 32 mantissa bits clear,
// so `k * LN2_HI_64` is exact for every |k| < 2^20.
const LN2_HI_64: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000); // 6.93147180369123816490e-01
const LN2_LO_64: f64 = f64::from_bits(0x3dea_39ef_3579_3c76); // 1.90821492927058770002e-10
/// Above this, `e^x` overflows f64.
const EXP64_MAX: f64 = 709.782_712_893_384;
/// Below this, `e^x` is under f64's smallest normal; [`exp64`] returns 0.
const EXP64_MIN: f64 = -708.396_418_532_264;

/// `e^x` in f64, the same bits on every IEEE 754 platform (census sampling;
/// see `docs/census.md`). `x = k ln2 + r` with `k = round(x log2(e))`
/// (Cody and Waite, ln2 split into `LN2_HI_64` + `LN2_LO_64`), `e^r` by
/// its Taylor series to `r^13 / 13!` in Horner form, then scaled by `2^k`
/// through the exponent bits. Within a few ulp of the true value; `+inf`
/// above `709.78`, `0` below `-708.39`, `NaN` for `NaN`.
pub fn exp64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > EXP64_MAX {
        return f64::INFINITY;
    }
    if x < EXP64_MIN {
        return 0.0;
    }
    let kf = (x * LOG2E_64).round();
    let r = (x - kf * LN2_HI_64) - kf * LN2_LO_64;
    let mut p = 1.0 / 6_227_020_800.0; // 1/13!
    for d in [
        479_001_600.0, // 12!
        39_916_800.0,
        3_628_800.0,
        362_880.0,
        40_320.0,
        5_040.0,
        720.0,
        120.0,
        24.0,
        6.0,
        2.0,
        1.0,
        1.0, // 0!
    ] {
        p = p * r + 1.0 / d;
    }
    // k is in -1022..=1024 here; split the extremes so every power of two
    // used is a normal number.
    let k = kf as i32;
    if k > 1023 {
        p * pow2_64(1023) * 2.0
    } else if k < -1021 {
        p * pow2_64(k + 64) * pow2_64(-64)
    } else {
        p * pow2_64(k)
    }
}

/// Natural logarithm in f64, the same bits on every IEEE 754 platform
/// (census sampling). `x = m 2^e` with `m` in `[sqrt(1/2), sqrt(2))` from the
/// bits, `ln m = 2 atanh(s)`, `s = (m - 1) / (m + 1)` (`|s| <= 0.1716`), by
/// its series to `s^23 / 23` in Horner form, plus `e ln2` (split). Within a
/// few ulp; `-inf` for `0`, `+inf` for `+inf`, NaN for negative or NaN.
pub fn ln64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::from_bits(0x7ff8_0000_0000_0000);
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return x;
    }
    let mut bits = x.to_bits();
    let mut e: i64 = 0;
    if bits >> 52 == 0 {
        // Subnormal: scale into the normal range (exact).
        bits = (x * pow2_64(54)).to_bits();
        e = -54;
    }
    e += ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = 1.0 / 23.0;
    for d in [21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
        p = p * s2 + 1.0 / d;
    }
    // 2 atanh(s) = 2s + 2s * s2 * p
    let lnm = 2.0 * s + 2.0 * s * (s2 * p);
    let ef = e as f64;
    ef * LN2_HI_64 + (lnm + ef * LN2_LO_64)
}

/// `2^k` for `k` in `-1022..=1023`, exactly.
#[inline]
fn pow2_64(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Miri interprets far slower than native code and never finished the
    /// full sweeps in CI: under Miri each sweep takes every 256th point.
    const SWEEP: u16 = if cfg!(miri) { 256 } else { 1 };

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
            x += 0.00731 * f32::from(SWEEP);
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
            x += 0.0001 * f32::from(SWEEP);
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

    /// True values computed offline (Python `decimal`, 60 digits, from
    /// each argument's exact binary value, then rounded to the nearest
    /// `f64`): `(x, ln x)` and `(x, exp x)`.
    const TRUE_LN: [(f64, f64); 14] = [
        (1e-300, -690.775_527_898_213_7),
        (1e-10, -23.025_850_929_940_457),
        (0.5, -std::f64::consts::LN_2),
        (0.75, -0.287_682_072_451_780_9),
        (0.982_560_000_000_000_2, -0.017_593_868_401_047_746),
        (0.9999, -0.000_100_005_000_333_347_32),
        (1.0001, 9.999_500_033_329_732e-5),
        (1.25, 0.223_143_551_314_209_76),
        (1.5, 0.405_465_108_108_164_4),
        (1.9999, 0.693_097_179_309_903_7),
        (3.0, 1.098_612_288_668_109_8),
        (1e10, 23.025_850_929_940_457),
        (1e300, 690.775_527_898_213_7),
        (f64::MIN_POSITIVE / 8.0, -710.475_860_073_944),
    ];
    const TRUE_EXP: [(f64, f64); 10] = [
        (-700.0, 9.859_676_543_759_77e-305),
        (-10.0, 4.539_992_976_248_485_4e-5),
        (-1.0, 0.367_879_441_171_442_33),
        (-1e-5, 0.999_990_000_049_999_8),
        (0.5, 1.648_721_270_700_128_2),
        (1.0, std::f64::consts::E),
        (2.5, 12.182_493_960_703_473),
        (10.0, 22_026.465_794_806_718),
        (100.0, 2.688_117_141_816_135_6e43),
        (700.0, 1.014_232_054_735_004_5e304),
    ];

    /// The engine against the offline table, within 4 ulp of the true value
    /// (the bound the sweep below uses).
    #[test]
    fn exp64_and_ln64_are_close_to_tabled_true_values() {
        for (x, want) in TRUE_LN {
            let ulp = f64::EPSILON * want.abs();
            assert!((ln64(x) - want).abs() <= 4.0 * ulp, "ln64({x})");
        }
        for (x, want) in TRUE_EXP {
            assert!(
                (exp64(x) - want).abs() <= 4.0 * f64::EPSILON * want,
                "exp64({x})"
            );
        }
    }

    /// The engine against std's `exp` and `ln` over a sweep. Not under
    /// Miri: Miri deliberately adds a small random error to the results of
    /// the host's float functions (non-deterministic floats; off with
    /// `-Zmiri-deterministic-floats`), so std's value is no reference there
    /// (seeds 1, 2 and 5 moved it past the 4-ulp bound while the engine's
    /// bits were the same). Under Miri the tabled test above checks
    /// accuracy, and `exp64_and_ln64_give_the_same_bits_on_every_platform`
    /// the bits.
    #[test]
    #[cfg_attr(miri, ignore = "std's float functions are inexact under Miri")]
    fn exp64_and_ln64_are_close_to_the_true_values() {
        let mut worst_e = 0.0f64;
        let mut worst_l = 0.0f64;
        let mut x = -700.0f64;
        while x < 700.0 {
            let got = exp64(x);
            let want = x.exp();
            worst_e = worst_e.max((got - want).abs() / (f64::EPSILON * want));
            x += 0.137_31 * f64::from(SWEEP);
        }
        let mut x = 1e-300f64;
        while x < 1e300 {
            let got = ln64(x);
            let want = x.ln();
            let ulp = f64::EPSILON * want.abs().max(f64::MIN_POSITIVE);
            worst_l = worst_l.max((got - want).abs() / ulp);
            x *= 1.000_731_3f64.powi(i32::from(SWEEP));
            if x > 0.5 && x < 2.0 {
                x *= 1.000_01f64.powi(i32::from(SWEEP));
            }
        }
        // Near 1, where ln is small: absolute error.
        let mut x = 0.5f64;
        while x < 2.0 {
            assert!(
                (ln64(x) - x.ln()).abs() <= 4.0 * f64::EPSILON * x.ln().abs(),
                "ln64({x})"
            );
            x += 0.000_377 * f64::from(SWEEP);
        }
        assert!(worst_e <= 4.0, "exp64 worst {worst_e} ulp");
        assert!(worst_l <= 4.0, "ln64 worst {worst_l} ulp");
        assert_eq!(exp64(0.0), 1.0);
        assert_eq!(ln64(1.0), 0.0);
        assert_eq!(exp64(1000.0), f64::INFINITY);
        assert_eq!(exp64(-1000.0), 0.0);
        assert_eq!(ln64(0.0), f64::NEG_INFINITY);
        assert!(ln64(-1.0).is_nan());
        assert!((ln64(f64::MIN_POSITIVE / 8.0) - (f64::MIN_POSITIVE / 8.0).ln()).abs() < 1e-12);
    }

    /// Exact bits, fixed once (see `the_same_bits_on_every_platform`).
    #[test]
    fn exp64_and_ln64_give_the_same_bits_on_every_platform() {
        let e: [(f64, u64); 6] = [
            (-30.0, 0x3d3a_56e0_c2ac_7f75),
            (-1.0, 0x3fd7_8b56_362c_ef38),
            (0.5, 0x3ffa_6129_8e1e_069c),
            (1.0, 0x4005_bf0a_8b14_576a),
            (3.25, 0x4039_ca53_b781_114b),
            (-708.0, 0x0017_c8ab_2288_c9ac),
        ];
        let l: [(f64, u64); 6] = [
            (1e-310, 0xc086_4e69_394d_9508),
            (0.1, 0xc002_6bb1_bbb5_5515),
            (0.999_999, 0xbeb0_c6f8_2d74_d230),
            (2.0, 0x3fe6_2e42_fefa_39ef),
            (10.0, 0x4002_6bb1_bbb5_5516),
            (1e300, 0x4085_9634_47f8_7fb5),
        ];
        let got: Vec<String> = e
            .iter()
            .map(|&(x, _)| format!("exp64({x:?}) = {:#018x}", exp64(x).to_bits()))
            .chain(
                l.iter()
                    .map(|&(x, _)| format!("ln64({x:?}) = {:#018x}", ln64(x).to_bits())),
            )
            .collect();
        let want: Vec<String> = e
            .iter()
            .map(|&(x, b)| format!("exp64({x:?}) = {b:#018x}"))
            .chain(l.iter().map(|&(x, b)| format!("ln64({x:?}) = {b:#018x}")))
            .collect();
        assert_eq!(got, want);
    }
}
