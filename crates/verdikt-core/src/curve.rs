//! Response curves: a feature's value reshaped before it is weighed.
//!
//! A linear utility (`bias + sum(feature * weight)`) cannot say "fear kicks
//! in above 0.7 and saturates"; a curve can. A curve is written on the
//! feature line of an action, style or goal block:
//!
//! ```text
//! action flee
//!   feature threat_level 3.0 curve logistic mid=0.7 k=8
//!   feature hp_ratio -2.0 curve clamp lo=0 hi=1
//!   feature ammo_ratio 1.0 curve step at=0.2
//!   feature cover_dist 1.0 curve points 0:0 2:0.2 6:1
//! ```
//!
//! A feature line may also end in `times <feature>`: the (curved) value is
//! multiplied by another feature, usually a per-NPC parameter the game
//! supplies, so one brain plays brave and timid NPCs differently:
//!
//! ```text
//!   feature threat_level -2.0 times bravery
//!   feature threat_level 3.0 curve logistic mid=0.7 k=8 times caution
//! ```
//!
//! Inside the brain each distinct `(feature, curve, times)` triple is one extra input
//! column after the game's features: the thinker fills the base columns from
//! the row (or the adapter) and the curved columns from them, and the scoring
//! stays one matrix multiply on every path (CPU, GPU, host). A brain without
//! curves has no extra columns and scores exactly as before.

use crate::error::{CoreError, Result};

/// Most curves one brain may declare (distinct `(feature, curve)` pairs).
pub const MAX_CURVES: usize = 64;
/// Most points of a `points` curve.
pub const MAX_CURVE_POINTS: usize = 8;
/// Largest magnitude of any curve parameter.
const MAX_PARAM: f32 = 1_000_000.0;

/// The shape of a curve: `y = shape(x)`.
#[derive(Clone, Debug, PartialEq)]
pub enum CurveKind {
    /// `y = min(max(x, lo), hi)`.
    Clamp {
        /// Lower bound.
        lo: f32,
        /// Upper bound.
        hi: f32,
    },
    /// `y = 1` when `x >= at`, else `0`.
    Step {
        /// Threshold.
        at: f32,
    },
    /// `y = 1 / (1 + exp(-k * (x - mid)))`.
    Logistic {
        /// Midpoint (`y = 0.5`).
        mid: f32,
        /// Steepness; negative flips the curve.
        k: f32,
    },
    /// Piecewise linear through `(x, y)` points with strictly increasing `x`,
    /// held flat outside the first and last point.
    Points(Vec<(f32, f32)>),
}

/// A derived input column: one of the brain's features, optionally reshaped
/// by a curve, optionally multiplied by another feature (`times`).
///
/// `feature threat_level -2.0 curve logistic mid=0.5 k=8 times bravery` is
/// the column `logistic(threat_level) * bravery`. At least one of `kind` and
/// `times` is set.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    /// Feature id (`0..feature_count`) the column reads.
    pub feature: u32,
    /// Its shape, or `None` for the raw value (a `times`-only column).
    pub kind: Option<CurveKind>,
    /// A feature id the shaped value is multiplied by (a per-NPC parameter
    /// such as `bravery`), or `None`.
    pub times: Option<u32>,
}

impl Curve {
    /// The column's value for one row of base features. A non-finite input
    /// stays non-finite so the row fails the thinker's finiteness check.
    #[inline]
    pub fn value(&self, row: &[f32]) -> f32 {
        let x = row[self.feature as usize];
        let y = match &self.kind {
            Some(k) => k.apply(x),
            None => x,
        };
        match self.times {
            Some(t) => y * row[t as usize],
            None => y,
        }
    }
}

impl CurveKind {
    /// Apply the curve to `x`. A non-finite `x` returns `x` unchanged so the
    /// row fails the thinker's finiteness check as it would without a curve.
    #[inline]
    pub fn apply(&self, x: f32) -> f32 {
        if !x.is_finite() {
            return x;
        }
        match self {
            CurveKind::Clamp { lo, hi } => x.max(*lo).min(*hi),
            CurveKind::Step { at } => {
                if x >= *at {
                    1.0
                } else {
                    0.0
                }
            }
            CurveKind::Logistic { mid, k } => 1.0 / (1.0 + crate::dmath::exp(-k * (x - mid))),
            CurveKind::Points(pts) => {
                let (x0, y0) = pts[0];
                if x <= x0 {
                    return y0;
                }
                let (xn, yn) = pts[pts.len() - 1];
                if x >= xn {
                    return yn;
                }
                for w in pts.windows(2) {
                    let (xa, ya) = w[0];
                    let (xb, yb) = w[1];
                    if x <= xb {
                        return ya + (yb - ya) * ((x - xa) / (xb - xa));
                    }
                }
                yn
            }
        }
    }

    /// Check the parameters: finite, bounded, points strictly increasing.
    pub fn validate(&self) -> Result<()> {
        let ok = |v: f32| v.is_finite() && v.abs() <= MAX_PARAM;
        match self {
            CurveKind::Clamp { lo, hi } => {
                if !ok(*lo) || !ok(*hi) || lo >= hi {
                    return Err(CoreError::InvalidBrain("clamp curve needs finite lo < hi"));
                }
            }
            CurveKind::Step { at } => {
                if !ok(*at) {
                    return Err(CoreError::InvalidBrain("step curve needs a finite 'at'"));
                }
            }
            CurveKind::Logistic { mid, k } => {
                if !ok(*mid) || !ok(*k) || *k == 0.0 {
                    return Err(CoreError::InvalidBrain(
                        "logistic curve needs finite mid and k != 0",
                    ));
                }
            }
            CurveKind::Points(pts) => {
                if pts.len() < 2 || pts.len() > MAX_CURVE_POINTS {
                    return Err(CoreError::InvalidBrain("points curve needs 2 to 8 points"));
                }
                for w in pts.windows(2) {
                    if w[0].0 >= w[1].0 {
                        return Err(CoreError::InvalidBrain(
                            "points curve x values must strictly increase",
                        ));
                    }
                }
                if pts.iter().any(|&(x, y)| !ok(x) || !ok(y)) {
                    return Err(CoreError::InvalidBrain("points curve value out of range"));
                }
            }
        }
        Ok(())
    }

    /// The curve as it is written in a brain file, after the word `curve`.
    pub fn to_text(&self) -> String {
        match self {
            CurveKind::Clamp { lo, hi } => format!("clamp lo={lo:?} hi={hi:?}"),
            CurveKind::Step { at } => format!("step at={at:?}"),
            CurveKind::Logistic { mid, k } => format!("logistic mid={mid:?} k={k:?}"),
            CurveKind::Points(pts) => {
                let mut s = String::from("points");
                for (x, y) in pts {
                    s.push_str(&format!(" {x:?}:{y:?}"));
                }
                s
            }
        }
    }

    /// Parse the words after `curve` on a feature line. Errors are plain
    /// sentences; the caller adds the line number.
    pub fn parse_words<'a>(
        words: impl Iterator<Item = &'a str>,
    ) -> std::result::Result<Self, String> {
        let words: Vec<&str> = words.collect();
        let Some((&kind, rest)) = words.split_first() else {
            return Err("'curve' needs a kind: clamp, step, logistic or points".into());
        };
        let num = |s: &str| -> std::result::Result<f32, String> {
            s.parse::<f32>()
                .map_err(|_| format!("'{s}' is not a number"))
        };
        let keyed = |keys: &[&str]| -> std::result::Result<Vec<f32>, String> {
            if rest.len() != keys.len() {
                return Err(format!(
                    "'{kind}' takes {}",
                    keys.iter()
                        .map(|k| format!("{k}=<number>"))
                        .collect::<Vec<_>>()
                        .join(" ")
                ));
            }
            keys.iter()
                .zip(rest)
                .map(|(k, w)| {
                    let v = w
                        .strip_prefix(k)
                        .and_then(|t| t.strip_prefix('='))
                        .ok_or_else(|| format!("expected {k}=<number>, got '{w}'"))?;
                    num(v)
                })
                .collect()
        };
        let kind = match kind {
            "clamp" => {
                let v = keyed(&["lo", "hi"])?;
                CurveKind::Clamp { lo: v[0], hi: v[1] }
            }
            "step" => {
                let v = keyed(&["at"])?;
                CurveKind::Step { at: v[0] }
            }
            "logistic" => {
                let v = keyed(&["mid", "k"])?;
                CurveKind::Logistic { mid: v[0], k: v[1] }
            }
            "points" => {
                let mut pts = Vec::with_capacity(rest.len());
                for w in rest {
                    let (x, y) = w
                        .split_once(':')
                        .ok_or_else(|| format!("a point is x:y, got '{w}'"))?;
                    pts.push((num(x)?, num(y)?));
                }
                CurveKind::Points(pts)
            }
            other => {
                return Err(format!(
                    "unknown curve '{other}' (clamp, step, logistic or points)"
                ))
            }
        };
        kind.validate().map_err(|e| match e {
            CoreError::InvalidBrain(m) => m.to_owned(),
            e => e.to_string(),
        })?;
        Ok(kind)
    }

    /// Binary form: `kind` tag then the parameters, for [`Brain::to_bytes`].
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        let (tag, params): (u32, Vec<f32>) = match self {
            CurveKind::Clamp { lo, hi } => (0, vec![*lo, *hi]),
            CurveKind::Step { at } => (1, vec![*at]),
            CurveKind::Logistic { mid, k } => (2, vec![*mid, *k]),
            CurveKind::Points(pts) => (3, pts.iter().flat_map(|&(x, y)| [x, y]).collect()),
        };
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&(params.len() as u32).to_le_bytes());
        for p in params {
            out.extend_from_slice(&p.to_bits().to_le_bytes());
        }
    }

    /// Inverse of [`CurveKind::encode`]; validates.
    pub(crate) fn decode(tag: u32, params: &[f32]) -> Result<Self> {
        let kind = match (tag, params.len()) {
            (0, 2) => CurveKind::Clamp {
                lo: params[0],
                hi: params[1],
            },
            (1, 1) => CurveKind::Step { at: params[0] },
            (2, 2) => CurveKind::Logistic {
                mid: params[0],
                k: params[1],
            },
            (3, n) if n >= 4 && n.is_multiple_of(2) && n / 2 <= MAX_CURVE_POINTS => {
                CurveKind::Points(params.chunks(2).map(|c| (c[0], c[1])).collect())
            }
            _ => return Err(CoreError::InvalidBrain("malformed curve")),
        };
        kind.validate()?;
        Ok(kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_do_what_they_say() {
        let c = CurveKind::Clamp { lo: 0.0, hi: 1.0 };
        assert_eq!(c.apply(-2.0), 0.0);
        assert_eq!(c.apply(0.25), 0.25);
        assert_eq!(c.apply(9.0), 1.0);
        let s = CurveKind::Step { at: 0.5 };
        assert_eq!(s.apply(0.49), 0.0);
        assert_eq!(s.apply(0.5), 1.0);
        let l = CurveKind::Logistic { mid: 0.5, k: 10.0 };
        assert!((l.apply(0.5) - 0.5).abs() < 1e-6);
        assert!(l.apply(0.0) < 0.01 && l.apply(1.0) > 0.99);
        let p = CurveKind::Points(vec![(0.0, 0.0), (2.0, 0.2), (6.0, 1.0)]);
        assert_eq!(p.apply(-1.0), 0.0);
        assert!((p.apply(1.0) - 0.1).abs() < 1e-6);
        assert!((p.apply(4.0) - 0.6).abs() < 1e-6);
        assert_eq!(p.apply(7.0), 1.0);
        assert!(p.apply(f32::NAN).is_nan());
    }

    #[test]
    fn text_round_trips_and_errors_are_plain() {
        for text in [
            "clamp lo=0.0 hi=1.0",
            "step at=0.2",
            "logistic mid=0.7 k=8.0",
            "points 0.0:0.0 2.0:0.2 6.0:1.0",
        ] {
            let k = CurveKind::parse_words(text.split_whitespace()).unwrap();
            assert_eq!(k.to_text(), text);
            let mut buf = Vec::new();
            k.encode(&mut buf);
            let tag = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let n = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
            let params: Vec<f32> = (0..n)
                .map(|i| {
                    f32::from_bits(u32::from_le_bytes(
                        buf[8 + i * 4..12 + i * 4].try_into().unwrap(),
                    ))
                })
                .collect();
            assert_eq!(CurveKind::decode(tag, &params).unwrap(), k);
        }
        let e = CurveKind::parse_words("logistic mid=0.5".split_whitespace()).unwrap_err();
        assert!(e.contains("mid=<number> k=<number>"), "{e}");
        let e = CurveKind::parse_words("points 1:0 0:1".split_whitespace()).unwrap_err();
        assert!(e.contains("strictly increase"), "{e}");
        let e = CurveKind::parse_words("sigmoid mid=0.5 k=1".split_whitespace()).unwrap_err();
        assert!(e.contains("unknown curve"), "{e}");
        let e = CurveKind::parse_words("clamp lo=1 hi=0".split_whitespace()).unwrap_err();
        assert!(e.contains("lo < hi"), "{e}");
    }
}
