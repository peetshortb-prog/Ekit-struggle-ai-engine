//! CPU reference kernels. These are the ground truth the GPU kernels are
//! tested against; they favour obviousness over speed.

use crate::error::{CoreError, Result};

fn check_elementwise(a: &[f32], b: &[f32], out: &[f32]) -> Result<()> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err(CoreError::ShapeMismatch(
            "element-wise operands differ in length",
        ));
    }
    Ok(())
}

/// `out[i] = a[i] + b[i]`
pub fn add(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    check_elementwise(a, b, out)?;
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        *o = x + y;
    }
    Ok(())
}

/// Broadcast-add `bias` (`cols` elements) along the last axis of `a`:
/// `out[r * cols + c] = a[r * cols + c] + bias[c]`.
pub fn add_bias(a: &[f32], bias: &[f32], out: &mut [f32]) -> Result<()> {
    let cols = bias.len();
    if cols == 0 || a.len() != out.len() || !a.len().is_multiple_of(cols) {
        return Err(CoreError::ShapeMismatch(
            "add_bias operand lengths do not match the bias length",
        ));
    }
    for (orow, arow) in out.chunks_exact_mut(cols).zip(a.chunks_exact(cols)) {
        for ((o, &x), &b) in orow.iter_mut().zip(arow).zip(bias) {
            *o = x + b;
        }
    }
    Ok(())
}

/// Fused `out[m×n] = relu(a[m×k] · b[k×n] + bias[n])`. Preserves NaN and
/// `-0.0` like [`relu`].
pub fn matmul_bias_relu(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    if bias.len() != n {
        return Err(CoreError::ShapeMismatch(
            "matmul_bias_relu bias length does not match n",
        ));
    }
    matmul(a, b, out, m, k, n)?;
    for (orow, _) in out.chunks_exact_mut(n).zip(0..m) {
        for (o, &bi) in orow.iter_mut().zip(bias) {
            let v = *o + bi;
            *o = if v < 0.0 { 0.0 } else { v };
        }
    }
    Ok(())
}

/// `out[i] = a[i] * b[i]`
pub fn mul(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    check_elementwise(a, b, out)?;
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        *o = x * y;
    }
    Ok(())
}

/// Row-major `out[m×n] = a[m×k] · b[k×n]`.
pub fn matmul(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
    let ok = m.checked_mul(k) == Some(a.len())
        && k.checked_mul(n) == Some(b.len())
        && m.checked_mul(n) == Some(out.len());
    if !ok {
        return Err(CoreError::ShapeMismatch(
            "matmul operand lengths do not match m,k,n",
        ));
    }
    // Row-major i-t-j order: each `b` row and `out` row is walked
    // contiguously, so the inner loop vectorizes. Every output element still
    // accumulates its k terms in the same order (t = 0, 1, ..), so results
    // are bit-identical to the plain triple loop.
    for (orow, arow) in out.chunks_exact_mut(n).zip(a.chunks_exact(k)) {
        orow.fill(0.0);
        for (&x, brow) in arow.iter().zip(b.chunks_exact(n)) {
            for (o, &y) in orow.iter_mut().zip(brow) {
                *o += x * y;
            }
        }
    }
    Ok(())
}

fn rows_of(len: usize, out_len: usize, cols: usize) -> Result<()> {
    if cols == 0 || !len.is_multiple_of(cols) || len / cols != out_len {
        return Err(CoreError::ShapeMismatch(
            "row op operand lengths do not match the row length",
        ));
    }
    Ok(())
}

/// `out[i] = if a[i] < 0 { 0 } else { a[i] }`: NaN and -0.0 pass through.
pub fn relu(a: &[f32], out: &mut [f32]) -> Result<()> {
    if a.len() != out.len() {
        return Err(CoreError::ShapeMismatch("relu operands differ in length"));
    }
    for (o, &x) in out.iter_mut().zip(a) {
        *o = if x < 0.0 { 0.0 } else { x };
    }
    Ok(())
}

/// Sum of each row of `cols` elements (accumulated in `f64`, rounded once).
pub fn sum_rows(a: &[f32], out: &mut [f32], cols: usize) -> Result<()> {
    rows_of(a.len(), out.len(), cols)?;
    for (o, row) in out.iter_mut().zip(a.chunks_exact(cols)) {
        *o = row.iter().map(|&x| f64::from(x)).sum::<f64>() as f32;
    }
    Ok(())
}

/// Maximum of each row of `cols` elements, folded with [`f32::max`] from
/// the row's first element. `f32::max` ignores a NaN operand, so a row is
/// NaN only if all of it is NaN.
pub fn max_rows(a: &[f32], out: &mut [f32], cols: usize) -> Result<()> {
    rows_of(a.len(), out.len(), cols)?;
    for (o, row) in out.iter_mut().zip(a.chunks_exact(cols)) {
        *o = row_max(row);
    }
    Ok(())
}

fn row_max(row: &[f32]) -> f32 {
    row.iter().copied().fold(row[0], f32::max)
}

/// Softmax of each row of `cols` elements: `exp(x - m) / sum(exp(x - m))`
/// with `m` the row maximum ([`max_rows`] semantics), the sum accumulated
/// in `f64`. `-inf` entries give 0; a row that is all `-inf` gives NaN
/// (`-inf - -inf`), as does a row containing `+inf` or NaN where it hits
/// the arithmetic.
pub fn softmax_rows(a: &[f32], out: &mut [f32], cols: usize) -> Result<()> {
    if cols == 0 || a.len() != out.len() || !a.len().is_multiple_of(cols) {
        return Err(CoreError::ShapeMismatch(
            "softmax operand lengths do not match the row length",
        ));
    }
    for (orow, row) in out.chunks_exact_mut(cols).zip(a.chunks_exact(cols)) {
        let m = row_max(row);
        // One exp per element: store it, sum in f64, then normalise in place.
        // Same values as summing and dividing fresh exps (the stored f32 exp
        // converts to f64 exactly), so results are bit-identical.
        let mut s = 0.0f64;
        for (o, &x) in orow.iter_mut().zip(row) {
            // The engine's own exp: the same bits on every platform.
            let e = crate::dmath::exp(x - m);
            *o = e;
            s += f64::from(e);
        }
        for o in orow.iter_mut() {
            *o = (f64::from(*o) / s) as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elementwise() {
        let mut o = [0.0; 3];
        add(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0], &mut o).unwrap();
        assert_eq!(o, [11.0, 22.0, 33.0]);
        mul(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0], &mut o).unwrap();
        assert_eq!(o, [10.0, 40.0, 90.0]);
        assert!(add(&[1.0], &[1.0, 2.0], &mut o).is_err());

        let mut bo = [0.0; 6];
        add_bias(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[10.0, -5.0, 0.5], &mut bo).unwrap();
        assert_eq!(bo, [11.0, -3.0, 3.5, 14.0, 0.0, 6.5]);
        assert!(add_bias(&[1.0, 2.0, 3.0], &[1.0, 2.0], &mut o).is_err());
        assert!(add_bias(&[1.0, 2.0, 3.0], &[], &mut o).is_err());
    }

    #[test]
    fn matmul_2x3_3x2() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut o = [0.0; 4];
        matmul(&a, &b, &mut o, 2, 3, 2).unwrap();
        assert_eq!(o, [58.0, 64.0, 139.0, 154.0]);
        assert!(matmul(&a, &b, &mut o, 3, 3, 2).is_err());

        matmul_bias_relu(&a, &b, &[-60.0, -64.0], &mut o, 2, 3, 2).unwrap();
        assert_eq!(o, [0.0, 0.0, 79.0, 90.0]);
        assert!(matmul_bias_relu(&a, &b, &[1.0], &mut o, 2, 3, 2).is_err());
    }

    #[test]
    fn row_ops() {
        let a = [1.0, -2.0, 3.0, -0.0, f32::NAN, 0.5];
        let mut o = [0.0; 6];
        relu(&a, &mut o).unwrap();
        assert_eq!(&o[..3], &[1.0, 0.0, 3.0]);
        assert!(o[3] == 0.0 && o[3].is_sign_negative());
        assert!(o[4].is_nan());
        let mut r = [0.0; 2];
        sum_rows(&a[..4], &mut r, 2).unwrap();
        assert_eq!(r, [-1.0, 3.0]);
        max_rows(&a[..4], &mut r, 2).unwrap();
        assert_eq!(r, [1.0, 3.0]);
        let mut one = [0.0];
        max_rows(&[f32::NAN, 2.0, f32::NAN], &mut one, 3).unwrap();
        assert_eq!(one, [2.0]);
        max_rows(&[f32::NAN; 3], &mut one, 3).unwrap();
        assert!(one[0].is_nan());
        assert!(sum_rows(&a, &mut r, 4).is_err());
        assert!(max_rows(&a, &mut r, 0).is_err());
        // Large inputs do not overflow; -inf entries get 0.
        let x = [1000.0, 1000.0, f32::NEG_INFINITY, 0.0];
        let mut s = [0.0; 4];
        softmax_rows(&x, &mut s, 4).unwrap();
        assert_eq!(&s[..3], &[0.5, 0.5, 0.0]);
        assert!(s[3] < 1e-30);
        softmax_rows(&[f32::NEG_INFINITY; 2], &mut s[..2], 2).unwrap();
        assert!(s[0].is_nan());
    }
}
