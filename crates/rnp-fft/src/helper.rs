//! Sample frequencies, and moving the zero frequency to the middle.
//!
//! Ported from `numpy/fft/_helper.py`.

use crate::error::{AxisCheck, FftError};
use crate::transforms::normalize_axis;

/// `numpy.fft.fftfreq`: the frequency of each number in the result of a complex
/// transform of `n` points with sample spacing `d`, in cycles per unit of `d`.
///
/// They are `0, 1, ..., -2, -1`, divided by `n * d`; the first of the negative
/// ones is `-(n / 2)`. Fails with [`FftError::ZeroDivision`] if `n * d` is zero.
///
/// ```
/// assert_eq!(rnp_fft::fftfreq(5, 0.1)?, [0.0, 2.0, 4.0, -4.0, -2.0]);
/// # Ok::<(), rnp_fft::FftError>(())
/// ```
pub fn fftfreq(n: usize, d: f64) -> Result<Vec<f64>, FftError> {
    let step = frequency_step(n, d)?;
    let positive = n.div_ceil(2) as i64;
    let negative = (n / 2) as i64;
    Ok((0..positive)
        .chain(-negative..0)
        .map(|k| k as f64 * step)
        .collect())
}

/// `numpy.fft.rfftfreq`: the frequency of each number in the result of a real
/// transform of `n` points with sample spacing `d`, in cycles per unit of `d`.
///
/// They are `0, 1, ..., n / 2`, divided by `n * d`. Fails with
/// [`FftError::ZeroDivision`] if `n * d` is zero.
///
/// ```
/// assert_eq!(rnp_fft::rfftfreq(5, 0.1)?, [0.0, 2.0, 4.0]);
/// # Ok::<(), rnp_fft::FftError>(())
/// ```
pub fn rfftfreq(n: usize, d: f64) -> Result<Vec<f64>, FftError> {
    let step = frequency_step(n, d)?;
    Ok((0..=(n / 2) as i64).map(|k| k as f64 * step).collect())
}

fn frequency_step(n: usize, d: f64) -> Result<f64, FftError> {
    let width = n as f64 * d;
    if width == 0.0 {
        Err(FftError::ZeroDivision)
    } else {
        Ok(1.0 / width)
    }
}

/// Which element of an axis of `n` ends up at place `i` after [`fftshift`].
///
/// This is all there is to know for shifting arrays: `n / 2`, the number of
/// places the elements move up, is what NumPy passes to `numpy.roll`.
///
/// # Panics
/// If `i` is not less than `n`.
#[inline]
pub fn fftshift_index(n: usize, i: usize) -> usize {
    assert!(
        i < n,
        "index {i} is out of bounds for an axis of length {n}"
    );
    let split = n / 2;
    if i < split {
        i + (n - split)
    } else {
        i - split
    }
}

/// Which element of an axis of `n` ends up at place `i` after [`ifftshift`].
///
/// This is the inverse of [`fftshift_index`].
///
/// # Panics
/// If `i` is not less than `n`.
#[inline]
pub fn ifftshift_index(n: usize, i: usize) -> usize {
    assert!(
        i < n,
        "index {i} is out of bounds for an axis of length {n}"
    );
    let split = n / 2;
    if i < n - split {
        i + split
    } else {
        i - (n - split)
    }
}

/// `numpy.fft.fftshift` for one dimension: moves the zero frequency from the
/// start to the middle, at index `n / 2`.
///
/// ```
/// let f = rnp_fft::fftfreq(5, 0.2)?;
/// assert_eq!(rnp_fft::fftshift(&f), [-2.0, -1.0, 0.0, 1.0, 2.0]);
/// # Ok::<(), rnp_fft::FftError>(())
/// ```
pub fn fftshift<T: Clone>(x: &[T]) -> Vec<T> {
    let (low, high) = x.split_at(x.len() - x.len() / 2);
    [high, low].concat()
}

/// `numpy.fft.ifftshift` for one dimension: undoes [`fftshift`].
///
/// Both are the same if the length is even.
pub fn ifftshift<T: Clone>(x: &[T]) -> Vec<T> {
    let (low, high) = x.split_at(x.len() / 2);
    [high, low].concat()
}

/// `numpy.fft.fftshift` for an array in C order, over all axes or the given ones.
///
/// Negative axes count from the end. An axis that is given more than once is
/// shifted as many times. NumPy cannot shift arrays without any axes; here they
/// stay as they are.
pub fn fftshiftn<T: Clone>(
    x: &[T],
    shape: &[usize],
    axes: Option<&[isize]>,
) -> Result<Vec<T>, FftError> {
    shift_axes(x, shape, axes, |n| n - n / 2)
}

/// `numpy.fft.ifftshift` for an array in C order. See [`fftshiftn`].
pub fn ifftshiftn<T: Clone>(
    x: &[T],
    shape: &[usize],
    axes: Option<&[isize]>,
) -> Result<Vec<T>, FftError> {
    shift_axes(x, shape, axes, |n| n / 2)
}

/// Rotates each axis such that element `first(n)` becomes the first one.
fn shift_axes<T: Clone>(
    x: &[T],
    shape: &[usize],
    axes: Option<&[isize]>,
    first: impl Fn(usize) -> usize,
) -> Result<Vec<T>, FftError> {
    let len = shape.iter().try_fold(1usize, |n, &len| n.checked_mul(len));
    if len != Some(x.len()) {
        return Err(FftError::OutOfBounds);
    }
    let mut starts = vec![0; shape.len()];
    let mut shift = |axis: usize| {
        let n = shape[axis];
        if n > 0 {
            starts[axis] = (starts[axis] + first(n)) % n;
        }
    };
    match axes {
        None => (0..shape.len()).for_each(&mut shift),
        Some(axes) => {
            for &axis in axes {
                shift(normalize_axis(axis, shape.len(), AxisCheck::Index)?);
            }
        }
    }
    let mut out = Vec::with_capacity(x.len());
    if !x.is_empty() {
        push_rotated(x, shape, &starts, &mut out);
    }
    Ok(out)
}

/// Appends the array `x`, which is not empty, with every axis rotated.
fn push_rotated<T: Clone>(x: &[T], shape: &[usize], starts: &[usize], out: &mut Vec<T>) {
    if starts.iter().all(|&start| start == 0) {
        return out.extend_from_slice(x);
    }
    let row = x.len() / shape[0];
    let (low, high) = x.split_at(starts[0] * row);
    if shape.len() == 1 {
        out.extend_from_slice(high);
        out.extend_from_slice(low);
    } else {
        for part in high.chunks_exact(row).chain(low.chunks_exact(row)) {
            push_rotated(part, &shape[1..], &starts[1..], out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_describe_the_shifts() {
        for n in 0..20 {
            let x: Vec<usize> = (0..n).collect();
            let shifted: Vec<usize> = (0..n).map(|i| fftshift_index(n, i)).collect();
            assert_eq!(fftshift(&x), shifted);
            assert_eq!(fftshiftn(&x, &[n], None).unwrap(), shifted);
            let unshifted: Vec<usize> = (0..n).map(|i| ifftshift_index(n, i)).collect();
            assert_eq!(ifftshift(&x), unshifted);
            assert_eq!(ifftshiftn(&x, &[n], Some(&[-1])).unwrap(), unshifted);
            assert_eq!(ifftshift(&shifted), x);
            assert_eq!(fftshift(&unshifted), x);
            for i in 0..n {
                assert_eq!(fftshift_index(n, ifftshift_index(n, i)), i);
            }
        }
    }

    #[test]
    #[should_panic(expected = "index 3 is out of bounds for an axis of length 3")]
    fn index_out_of_bounds() {
        fftshift_index(3, 3);
    }
}
