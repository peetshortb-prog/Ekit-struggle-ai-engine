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
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for t in 0..k {
                acc += a[i * k + t] * b[t * n + j];
            }
            out[i * n + j] = acc;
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
    }

    #[test]
    fn matmul_2x3_3x2() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut o = [0.0; 4];
        matmul(&a, &b, &mut o, 2, 3, 2).unwrap();
        assert_eq!(o, [58.0, 64.0, 139.0, 154.0]);
        assert!(matmul(&a, &b, &mut o, 3, 3, 2).is_err());
    }
}
