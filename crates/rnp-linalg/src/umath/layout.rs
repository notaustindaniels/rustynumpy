//! Copying between strided operands and packed matrices in column-major order:
//! `linearize_matrix`, `delinearize_matrix` and `nan_matrix`.

use crate::scalar::{Real, Scalar};
use crate::view::{Mat, Vct};
use rnp_math::Float;

/// How the elements of a matrix are laid out in memory. Steps are in bytes, which are
/// not necessarily a multiple of the size of an element (think of a field of a
/// structured array).
#[derive(Clone, Copy)]
pub(super) struct Layout {
    rows: usize,
    cols: usize,
    row_step: isize,
    col_step: isize,
}

impl Layout {
    /// A matrix with the core steps at the beginning of `steps`.
    pub fn matrix(rows: usize, cols: usize, steps: &[isize]) -> Layout {
        Layout {
            rows,
            cols,
            row_step: steps[0],
            col_step: steps[1],
        }
    }

    /// A vector as a matrix with one column.
    pub fn vector(len: usize, step: isize) -> Layout {
        Layout {
            rows: len,
            cols: 1,
            row_step: step,
            col_step: 0,
        }
    }

    /// The first `cols` columns.
    pub fn columns(self, cols: usize) -> Layout {
        Layout { cols, ..self }
    }

    /// Copies the operand to a matrix, which must not be smaller.
    ///
    /// # Safety
    /// All elements the layout describes must be readable and aligned.
    pub unsafe fn read<T: Scalar>(self, src: *const u8, dst: Mat<'_, T>) {
        let dst = dst.sub(0, 0, self.rows, self.cols);
        let size = size_of::<T>() as isize;
        // SAFETY: the view is as large as the layout; the caller vouches for `src`.
        unsafe {
            copy::<T>(
                self,
                src,
                dst.as_ptr() as *mut u8,
                size,
                dst.ld() as isize * size,
            );
        }
    }

    /// Copies a matrix, which must not be smaller, to the operand.
    ///
    /// # Safety
    /// All elements the layout describes must be writable and aligned.
    pub unsafe fn write<T: Scalar>(self, dst: *mut u8, src: Mat<'_, T>) {
        let src = src.sub(0, 0, self.rows, self.cols);
        let size = size_of::<T>() as isize;
        let packed = Layout {
            row_step: size,
            col_step: src.ld() as isize * size,
            ..self
        };
        // SAFETY: the view is as large as the layout; the caller vouches for `dst`.
        unsafe {
            copy::<T>(
                packed,
                src.as_ptr() as *const u8,
                dst,
                self.row_step,
                self.col_step,
            );
        }
    }

    /// [`Layout::read`] for a vector.
    ///
    /// # Safety
    /// See there.
    pub unsafe fn read_slice<T: Scalar>(self, src: *const u8, dst: &mut [T]) {
        // SAFETY: forwarded.
        unsafe { self.read(src, Mat::new(dst, self.rows, 1, self.rows)) }
    }

    /// [`Layout::write`] for a vector.
    ///
    /// # Safety
    /// See there.
    pub unsafe fn write_slice<T: Scalar>(self, dst: *mut u8, src: &[T]) {
        assert!(src.len() >= self.rows);
        for (i, x) in src[..self.rows].iter().enumerate() {
            // SAFETY: the caller vouches for `dst`.
            unsafe { *(dst.wrapping_offset(i as isize * self.row_step) as *mut T) = *x };
        }
    }

    /// Fills the operand with NaN, in both parts if complex.
    ///
    /// # Safety
    /// All elements the layout describes must be writable and aligned.
    pub unsafe fn write_nan<T: Scalar>(self, dst: *mut u8) {
        let nan = T::new(T::Real::NAN, T::Real::NAN);
        for j in 0..self.cols as isize {
            for i in 0..self.rows as isize {
                let p = dst.wrapping_offset(i * self.row_step + j * self.col_step);
                // SAFETY: the caller vouches for `dst`.
                unsafe { *(p as *mut T) = nan };
            }
        }
    }
}

/// Copies the elements `src` describes to a matrix with other steps.
///
/// # Safety
/// All elements of both must be valid and aligned, and may not overlap.
unsafe fn copy<T: Scalar>(
    layout: Layout,
    src: *const u8,
    dst: *mut u8,
    row_step: isize,
    col_step: isize,
) {
    /// Rows that are copied at a time when this is a transposition, so that neither side
    /// jumps over more cache lines than there is room for.
    const STRIP: usize = 16;
    let Layout { rows, cols, .. } = layout;
    let size = size_of::<T>() as isize;
    // Repeated outputs must be written in order.
    let distinct = row_step != 0 && col_step != 0;
    let strip = if layout.row_step == size && row_step == size || !distinct || cols < STRIP {
        rows.max(1)
    } else {
        STRIP
    };
    for start in (0..rows).step_by(strip) {
        let len = strip.min(rows - start);
        for j in 0..cols as isize {
            let first = start as isize;
            let from = src.wrapping_offset(first * layout.row_step + j * layout.col_step);
            let to = dst.wrapping_offset(first * row_step + j * col_step);
            // SAFETY: rows `start..start + len` of column `j` are valid.
            unsafe {
                if layout.row_step == size && row_step == size {
                    core::ptr::copy_nonoverlapping(from as *const T, to as *mut T, len);
                    continue;
                }
                for i in 0..len as isize {
                    let from = from.wrapping_offset(i * layout.row_step) as *const T;
                    *(to.wrapping_offset(i * row_step) as *mut T) = *from;
                }
            }
        }
    }
}

/// Makes `a` the identity matrix (`identity_matrix`).
pub(super) fn identity<T: Scalar>(a: Mat<'_, T>) {
    a.fill(T::zero(), T::one());
}

/// Reads a scalar operand.
///
/// # Safety
/// `p` must point to a readable and aligned value.
pub(super) unsafe fn value<R: Real>(p: *const u8) -> R {
    // SAFETY: forwarded.
    unsafe { *(p as *const R) }
}

/// Sum of the squared magnitudes (`abs2`).
pub(super) fn sum_of_squares<T: Scalar>(x: Vct<'_, T>) -> T::Real {
    (0..x.len()).fold(T::Real::ZERO, |sum, i| sum + x.at(i).norm_sqr())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_with_all_kinds_of_steps() {
        for (rows, cols) in [(0, 3), (3, 0), (1, 1), (2, 5), (40, 33), (17, 70)] {
            let src: Vec<f64> = (0..rows * cols).map(|x| x as f64).collect();
            // Row-major, both directions reversed.
            let step = 8 * cols as isize;
            let first = (rows * cols) as isize - 1;
            let layout = Layout {
                rows,
                cols,
                row_step: -step,
                col_step: -8,
            };
            let mut buf = vec![0.0; rows * cols];
            let a = Mat::packed(&mut buf, rows, cols);
            let end = src.as_ptr().wrapping_offset(first) as *const u8;
            unsafe { layout.read(end, a) };
            for i in 0..rows {
                for j in 0..cols {
                    assert_eq!(a.at(i, j), first as f64 - (i * cols + j) as f64);
                }
            }
            let mut dst = vec![-1.0f64; rows * cols];
            let layout = Layout {
                rows,
                cols,
                row_step: step,
                col_step: 8,
            };
            unsafe { layout.write(dst.as_mut_ptr() as *mut u8, a) };
            assert!(dst.iter().zip(src.iter().rev()).all(|(x, y)| x == y));
        }
    }

    #[test]
    fn repeated_elements() {
        let mut x = [3.0f32];
        let layout = Layout {
            rows: 20,
            cols: 20,
            row_step: 0,
            col_step: 0,
        };
        let mut buf = vec![0.0f32; 400];
        let a = Mat::packed(&mut buf, 20, 20);
        unsafe { layout.read(x.as_ptr() as *const u8, a) };
        assert_eq!(a.at(19, 19), 3.0);
        // The last element wins.
        a.set(19, 19, 4.0);
        unsafe { layout.write(x.as_mut_ptr() as *mut u8, a) };
        assert_eq!(x, [4.0]);
    }
}
