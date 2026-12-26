//! Matrix and vector views that may overlap.
//!
//! LAPACK constantly works on several blocks of one matrix at the same time:
//! `A22 -= A21 * A12`, with all three inside the same array. `&mut [T]` cannot
//! express that, so [`Mat`] and [`Vct`] behave like a two-dimensional
//! `&[Cell<T>]` instead: views are `Copy`, may alias, and never hand out
//! references to elements. Every access is bounds checked, which keeps the
//! LAPACK layer free of `unsafe`; the BLAS kernels check shapes once and then
//! work on raw pointers.

use core::cell::Cell;
use core::fmt;
use core::marker::PhantomData;

/// A column-major matrix view: element `(i, j)` lives at `ptr + i + j * ld`.
///
/// Like `&[Cell<T>]` it is `Copy`, allows writes through shared copies and stays
/// on one thread.
pub struct Mat<'a, T> {
    ptr: *mut T,
    rows: usize,
    cols: usize,
    ld: usize,
    _life: PhantomData<&'a [Cell<T>]>,
}

/// A vector view: element `i` lives at `ptr + i * inc`.
///
/// Like `&[Cell<T>]` it is `Copy`, allows writes through shared copies and stays
/// on one thread.
pub struct Vct<'a, T> {
    ptr: *mut T,
    len: usize,
    inc: usize,
    _life: PhantomData<&'a [Cell<T>]>,
}

impl<T> Clone for Mat<'_, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Mat<'_, T> {}
impl<T> Clone for Vct<'_, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Vct<'_, T> {}

/// Number of elements a column-major matrix spans, or `None` on overflow.
fn span(rows: usize, cols: usize, ld: usize) -> Option<usize> {
    if rows == 0 || cols == 0 {
        return Some(0);
    }
    (cols - 1).checked_mul(ld)?.checked_add(rows)
}

/// Whether two views have no element in common.
///
/// This is exact for blocks of the same matrix. Views with different leading dimensions
/// count as overlapping if one starts before the other one ends.
pub(crate) fn disjoint<T: Copy, U: Copy>(a: Mat<'_, T>, b: Mat<'_, U>) -> bool {
    fn bytes<T: Copy>(x: Mat<'_, T>) -> usize {
        span(x.rows, x.cols, x.ld)
            .unwrap_or(usize::MAX)
            .saturating_mul(size_of::<T>())
    }
    let (pa, pb) = (a.ptr as usize, b.ptr as usize);
    let (la, lb) = (bytes(a), bytes(b));
    if la == 0 || lb == 0 || pa.saturating_add(la) <= pb || pb.saturating_add(lb) <= pa {
        return true;
    }
    let size = size_of::<T>();
    let distance = pa.abs_diff(pb);
    if size != size_of::<U>() || a.ld != b.ld || !distance.is_multiple_of(size) {
        return false;
    }
    let (rows, cols, later) = if pa <= pb {
        (a.rows, a.cols, b.rows)
    } else {
        (b.rows, b.cols, a.rows)
    };
    // Where the later view starts, seen from the earlier one. Its rows may continue in
    // the next column.
    let (i, j) = (distance / size % a.ld, distance / size / a.ld);
    let meets = i < rows && j < cols;
    let wraps = i + later > a.ld && j + 1 < cols;
    !meets && !wraps
}

impl<'a, T: Copy> Mat<'a, T> {
    /// Views `data` as a `rows` x `cols` matrix whose columns start `ld` apart.
    ///
    /// # Panics
    /// If `ld < rows` or `data` is too short.
    #[inline]
    pub fn new(data: &'a mut [T], rows: usize, cols: usize, ld: usize) -> Mat<'a, T> {
        assert!(
            ld >= rows,
            "leading dimension {ld} is smaller than the row count {rows}"
        );
        let need = span(rows, cols, ld).expect("matrix size overflows");
        assert!(
            data.len() >= need,
            "matrix needs {need} elements, got {}",
            data.len()
        );
        Mat {
            ptr: data.as_mut_ptr(),
            rows,
            cols,
            ld,
            _life: PhantomData,
        }
    }

    /// Views `data` as a matrix without padding between columns.
    #[inline]
    pub fn packed(data: &'a mut [T], rows: usize, cols: usize) -> Mat<'a, T> {
        Mat::new(data, rows, cols, rows)
    }

    /// Builds a view from a raw pointer.
    ///
    /// # Safety
    /// For all `i < rows` and `j < cols`, `ptr + i + j * ld` must be valid for
    /// reads and writes during `'a`, and may only be accessed through views
    /// derived from this one while they are in use. `ld >= rows` must hold.
    #[inline]
    pub unsafe fn from_raw(ptr: *mut T, rows: usize, cols: usize, ld: usize) -> Mat<'a, T> {
        debug_assert!(ld >= rows);
        Mat {
            ptr,
            rows,
            cols,
            ld,
            _life: PhantomData,
        }
    }

    /// Number of rows.
    #[inline(always)]
    pub fn rows(self) -> usize {
        self.rows
    }
    /// Number of columns.
    #[inline(always)]
    pub fn cols(self) -> usize {
        self.cols
    }
    /// Distance between the starts of two columns, in elements.
    #[inline(always)]
    pub fn ld(self) -> usize {
        self.ld
    }
    /// Pointer to element `(0, 0)`.
    #[inline(always)]
    pub fn as_ptr(self) -> *mut T {
        self.ptr
    }

    /// Element `(i, j)`.
    #[inline(always)]
    #[track_caller]
    pub fn at(self, i: usize, j: usize) -> T {
        assert!(i < self.rows && j < self.cols, "matrix index out of bounds");
        // SAFETY: the index was checked against the shape the view vouches for.
        unsafe { *self.ptr.add(i + j * self.ld) }
    }

    /// Overwrites element `(i, j)`.
    #[inline(always)]
    #[track_caller]
    pub fn set(self, i: usize, j: usize, x: T) {
        assert!(i < self.rows && j < self.cols, "matrix index out of bounds");
        // SAFETY: as in `at`.
        unsafe { *self.ptr.add(i + j * self.ld) = x }
    }

    /// The `rows` x `cols` block whose top left corner is `(i, j)`.
    #[inline(always)]
    #[track_caller]
    pub fn sub(self, i: usize, j: usize, rows: usize, cols: usize) -> Mat<'a, T> {
        assert!(
            i <= self.rows && rows <= self.rows - i && j <= self.cols && cols <= self.cols - j,
            "matrix block out of bounds"
        );
        let ptr = if rows == 0 || cols == 0 {
            // An empty block may start one past the end; do not form that address.
            self.ptr
        } else {
            // SAFETY: element (i, j) is inside the view.
            unsafe { self.ptr.add(i + j * self.ld) }
        };
        Mat {
            ptr,
            rows,
            cols,
            ld: self.ld,
            _life: PhantomData,
        }
    }

    /// Column `j`.
    #[inline(always)]
    #[track_caller]
    pub fn col(self, j: usize) -> Vct<'a, T> {
        let m = self.sub(0, j, self.rows, 1);
        Vct {
            ptr: m.ptr,
            len: self.rows,
            inc: 1,
            _life: PhantomData,
        }
    }

    /// Row `i`.
    #[inline(always)]
    #[track_caller]
    pub fn row(self, i: usize) -> Vct<'a, T> {
        let m = self.sub(i, 0, 1, self.cols);
        Vct {
            ptr: m.ptr,
            len: self.cols,
            inc: self.ld.max(1),
            _life: PhantomData,
        }
    }

    /// `len` elements of column `j`, starting at row `i`.
    #[inline(always)]
    #[track_caller]
    pub fn col_at(self, i: usize, j: usize, len: usize) -> Vct<'a, T> {
        let m = self.sub(i, j, len, 1);
        Vct {
            ptr: m.ptr,
            len,
            inc: 1,
            _life: PhantomData,
        }
    }

    /// `len` elements of row `i`, starting at column `j`.
    #[inline(always)]
    #[track_caller]
    pub fn row_at(self, i: usize, j: usize, len: usize) -> Vct<'a, T> {
        let m = self.sub(i, j, 1, len);
        Vct {
            ptr: m.ptr,
            len,
            inc: self.ld.max(1),
            _life: PhantomData,
        }
    }

    /// The main diagonal.
    #[inline]
    pub fn diag(self) -> Vct<'a, T> {
        Vct {
            ptr: self.ptr,
            len: self.rows.min(self.cols),
            inc: self.ld + 1,
            _life: PhantomData,
        }
    }

    /// Sets every element off the diagonal to `off` and the diagonal to `diag`
    /// (`xLASET` with `UPLO = 'A'`).
    pub fn fill(self, off: T, diag: T) {
        for j in 0..self.cols {
            self.col(j).fill(off);
            if j < self.rows {
                self.set(j, j, diag);
            }
        }
    }

    /// Copies all elements of `src`, which must have the same shape (`xLACPY`
    /// with `UPLO = 'A'`).
    #[track_caller]
    pub fn copy_from(self, src: Mat<'_, T>) {
        assert!(
            self.rows == src.rows && self.cols == src.cols,
            "shape mismatch"
        );
        for j in 0..self.cols {
            self.col(j).copy_from(src.col(j));
        }
    }
}

impl<'a, T: Copy> Vct<'a, T> {
    /// Views a slice.
    #[inline(always)]
    pub fn new(data: &'a mut [T]) -> Vct<'a, T> {
        Vct {
            ptr: data.as_mut_ptr(),
            len: data.len(),
            inc: 1,
            _life: PhantomData,
        }
    }

    /// Builds a view from a raw pointer.
    ///
    /// # Safety
    /// For all `i < len`, `ptr + i * inc` must be valid for reads and writes
    /// during `'a`, and may only be accessed through views derived from this one
    /// while they are in use. `inc` must not be zero.
    #[inline]
    pub unsafe fn from_raw(ptr: *mut T, len: usize, inc: usize) -> Vct<'a, T> {
        debug_assert!(inc > 0);
        Vct {
            ptr,
            len,
            inc,
            _life: PhantomData,
        }
    }

    /// Number of elements.
    #[inline(always)]
    pub fn len(self) -> usize {
        self.len
    }
    /// Whether there are no elements.
    #[inline(always)]
    pub fn is_empty(self) -> bool {
        self.len == 0
    }
    /// Distance between two elements.
    #[inline(always)]
    pub fn inc(self) -> usize {
        self.inc
    }
    /// Pointer to the first element.
    #[inline(always)]
    pub fn as_ptr(self) -> *mut T {
        self.ptr
    }

    /// Element `i`.
    #[inline(always)]
    #[track_caller]
    pub fn at(self, i: usize) -> T {
        assert!(i < self.len, "vector index out of bounds");
        // SAFETY: the index was checked against the length the view vouches for.
        unsafe { *self.ptr.add(i * self.inc) }
    }

    /// Overwrites element `i`.
    #[inline(always)]
    #[track_caller]
    pub fn set(self, i: usize, x: T) {
        assert!(i < self.len, "vector index out of bounds");
        // SAFETY: as in `at`.
        unsafe { *self.ptr.add(i * self.inc) = x }
    }

    /// `len` elements starting at `i`.
    #[inline(always)]
    #[track_caller]
    pub fn sub(self, i: usize, len: usize) -> Vct<'a, T> {
        assert!(
            i <= self.len && len <= self.len - i,
            "vector range out of bounds"
        );
        // SAFETY: element `i` is inside the view unless the range is empty.
        let ptr = if len == 0 {
            self.ptr
        } else {
            unsafe { self.ptr.add(i * self.inc) }
        };
        Vct {
            ptr,
            len,
            inc: self.inc,
            _life: PhantomData,
        }
    }

    /// Sets every element to `x`.
    #[inline]
    pub fn fill(self, x: T) {
        for i in 0..self.len {
            // SAFETY: `i` is in range.
            unsafe { *self.ptr.add(i * self.inc) = x }
        }
    }

    /// Copies all elements of `src`, which must have the same length.
    #[inline]
    #[track_caller]
    pub fn copy_from(self, src: Vct<'_, T>) {
        assert_eq!(self.len, src.len, "length mismatch");
        if self.inc == 1 && src.inc == 1 {
            // SAFETY: both ranges are valid; `copy` allows them to overlap.
            unsafe { core::ptr::copy(src.ptr, self.ptr, self.len) }
        } else {
            for i in 0..self.len {
                // SAFETY: `i` is in range for both views.
                unsafe { *self.ptr.add(i * self.inc) = *src.ptr.add(i * src.inc) }
            }
        }
    }
}

impl<T: Copy + fmt::Debug> fmt::Debug for Mat<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{} x {}", self.rows, self.cols)?;
        for i in 0..self.rows {
            let row: Vec<T> = (0..self.cols).map(|j| self.at(i, j)).collect();
            writeln!(f, "{row:?}")?;
        }
        Ok(())
    }
}

impl<T: Copy + fmt::Debug> fmt::Debug for Vct<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries((0..self.len).map(|i| self.at(i)))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_of_blocks() {
        // All pairs of blocks in a small buffer, including blocks whose rows continue in
        // the next column of the other one.
        const LD: usize = 4;
        let mut data = [0u8; 24];
        let start = data.as_mut_ptr();
        let mut blocks = Vec::new();
        for offset in 0..12 {
            for rows in 0..=LD {
                for cols in 0..3 {
                    let elements: Vec<usize> = (0..cols)
                        .flat_map(|j| (0..rows).map(move |i| offset + i + j * LD))
                        .collect();
                    // SAFETY: the last element is number 11 + 3 + 4.
                    let view = unsafe { Mat::from_raw(start.add(offset), rows, cols, LD) };
                    blocks.push((view, elements));
                }
            }
        }
        for (a, inside_a) in &blocks {
            for (b, inside_b) in &blocks {
                let common = inside_a.iter().any(|x| inside_b.contains(x));
                assert_eq!(disjoint(*a, *b), !common, "{inside_a:?} {inside_b:?}");
            }
        }
    }

    #[test]
    fn overlap_of_different_types() {
        let mut data = [0u32; 16];
        let start = data.as_mut_ptr();
        // SAFETY: both views lie in the buffer, and nothing is accessed.
        let (a, b, c) = unsafe {
            (
                Mat::from_raw(start, 2, 3, 3),
                Mat::from_raw(start.add(7).cast::<u16>(), 2, 1, 3),
                Mat::from_raw(start.add(8).cast::<u16>(), 2, 1, 3),
            )
        };
        assert!(!disjoint(a, b) && !disjoint(b, a));
        assert!(disjoint(a, c) && disjoint(c, a));
    }
}
