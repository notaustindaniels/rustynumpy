//! Matrix and vector views for code that indexes and slices a lot (LAPACK's
//! `A(I, J)`, `A(I+1:M, J)`, ..).
//!
//! Views are plain `Copy` handles over raw memory, like the pointer and leading
//! dimension of Fortran code: several of them may cover the same elements.
//! Making and slicing one is safe and checks bounds in debug builds; touching
//! elements is `unsafe`.

use super::scalar::BlasScalar;
use super::{Diag, Side, Trans, Uplo};

/// A strided vector.
#[derive(Clone, Copy, Debug)]
pub struct Vector<T> {
    ptr: *mut T,
    len: usize,
    inc: isize,
}

/// A strided matrix.
#[derive(Clone, Copy, Debug)]
pub struct Mat<T> {
    ptr: *mut T,
    rows: usize,
    cols: usize,
    rs: isize,
    cs: isize,
}

/// A matrix operand that may have to be conjugated: what [`Mat::h`] returns.
/// A plain [`Mat`] converts into it.
#[derive(Clone, Copy, Debug)]
pub struct Op<T> {
    mat: Mat<T>,
    conj: bool,
}

impl<T: Copy> Vector<T> {
    /// `len` elements, `inc` apart, starting at `ptr`.
    #[inline]
    pub fn new(ptr: *mut T, len: usize, inc: isize) -> Self {
        Vector { ptr, len, inc }
    }
    /// A contiguous vector over a slice.
    #[inline]
    pub fn from_slice(x: &mut [T]) -> Self {
        Vector { ptr: x.as_mut_ptr(), len: x.len(), inc: 1 }
    }
    /// Pointer to the first element.
    #[inline]
    pub fn ptr(self) -> *mut T {
        self.ptr
    }
    /// Number of elements.
    #[inline]
    pub fn len(self) -> usize {
        self.len
    }
    /// True if there are no elements.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len == 0
    }
    /// Distance between neighbours, in elements.
    #[inline]
    pub fn inc(self) -> isize {
        self.inc
    }
    /// Pointer to element `i`.
    #[inline]
    pub fn at_ptr(self, i: usize) -> *mut T {
        debug_assert!(i < self.len, "index {i} of a vector of {}", self.len);
        self.ptr.wrapping_offset(i as isize * self.inc)
    }
    /// `len` elements starting at `start`.
    #[inline]
    pub fn sub(self, start: usize, len: usize) -> Self {
        debug_assert!(
            start <= self.len && len <= self.len - start,
            "{len} elements from {start} of a vector of {}",
            self.len
        );
        let ptr = self.ptr.wrapping_offset(start as isize * self.inc);
        Vector { ptr, len, inc: self.inc }
    }
    /// Everything from `start` on.
    #[inline]
    pub fn from(self, start: usize) -> Self {
        debug_assert!(start <= self.len, "element {start} of a vector of {}", self.len);
        self.sub(start, self.len - start)
    }
    /// The elements in the opposite order.
    #[inline]
    pub fn reversed(self) -> Self {
        let last = self.len.saturating_sub(1) as isize;
        Vector { ptr: self.ptr.wrapping_offset(last * self.inc), len: self.len, inc: -self.inc }
    }
    /// The vector as a matrix with one column.
    #[inline]
    pub fn as_column(self) -> Mat<T> {
        Mat::new(self.ptr, self.len, 1, self.inc, 1.max(self.len as isize))
    }
    /// The vector as a matrix with one row.
    #[inline]
    pub fn as_row(self) -> Mat<T> {
        self.as_column().t()
    }
}

/// All methods need valid, aligned elements in the whole view; those that write
/// need distinct elements that do not overlap the other operands.
impl<T: BlasScalar> Vector<T> {
    /// Element `i`.
    #[inline]
    pub unsafe fn at(self, i: usize) -> T {
        *self.at_ptr(i)
    }
    /// Overwrite element `i`.
    #[inline]
    pub unsafe fn set(self, i: usize, v: T) {
        self.at_ptr(i).write(v)
    }
    /// Set all elements to `v`.
    pub unsafe fn fill(self, v: T) {
        for i in 0..self.len {
            self.set(i, v);
        }
    }
    /// `self = x`
    pub unsafe fn copy_from(self, x: Vector<T>) {
        same_len(self.len, x.len);
        super::copy(self.len, x.ptr, x.inc, self.ptr, self.inc)
    }
    /// The elements in a `Vec`.
    pub unsafe fn to_vec(self) -> Vec<T> {
        (0..self.len).map(|i| self.at(i)).collect()
    }
    /// Replace every element by its conjugate (`?lacgv`).
    pub unsafe fn conjugate(self) {
        if T::IS_COMPLEX {
            for i in 0..self.len {
                self.set(i, self.at(i).conj());
            }
        }
    }
    /// `self *= alpha`
    pub unsafe fn scal(self, alpha: T) {
        super::scal(self.len, alpha, self.ptr, self.inc)
    }
    /// `self *= alpha` for a real `alpha`.
    pub unsafe fn scal_real(self, alpha: T::Real) {
        super::scal_real(self.len, alpha, self.ptr, self.inc)
    }
    /// `self += alpha * x`
    pub unsafe fn axpy(self, alpha: T, x: Vector<T>) {
        same_len(self.len, x.len);
        super::axpy(self.len, alpha, x.ptr, x.inc, self.ptr, self.inc)
    }
    /// `sum(self[i] * y[i])`
    pub unsafe fn dotu(self, y: Vector<T>) -> T {
        same_len(self.len, y.len);
        super::dotu(self.len, self.ptr, self.inc, y.ptr, y.inc)
    }
    /// `sum(conj(self[i]) * y[i])`
    pub unsafe fn dotc(self, y: Vector<T>) -> T {
        same_len(self.len, y.len);
        super::dotc(self.len, self.ptr, self.inc, y.ptr, y.inc)
    }
    /// Euclidean norm; see [`super::nrm2`].
    pub unsafe fn nrm2(self) -> T::Real {
        super::nrm2(self.len, self.ptr, self.inc)
    }
    /// `sum(|re| + |im|)`
    pub unsafe fn asum(self) -> T::Real {
        super::asum(self.len, self.ptr, self.inc)
    }
    /// Index of the first element with the largest `|re| + |im|`; see
    /// [`super::iamax`].
    pub unsafe fn iamax(self) -> usize {
        super::iamax(self.len, self.ptr, self.inc)
    }
    /// Exchange the elements of two vectors.
    pub unsafe fn swap(self, other: Vector<T>) {
        same_len(self.len, other.len);
        super::swap(self.len, self.ptr, self.inc, other.ptr, other.inc)
    }
    /// `(self, y) = (c * self + s * y, c * y - s * self)`
    pub unsafe fn rot(self, y: Vector<T>, c: T::Real, s: T::Real) {
        same_len(self.len, y.len);
        super::rot(self.len, self.ptr, self.inc, y.ptr, y.inc, c, s)
    }
    /// `self = alpha * a * x + beta * self`
    pub unsafe fn gemv(self, alpha: T, a: impl Into<Op<T>>, x: Vector<T>, beta: T) {
        let Op { mat: a, conj } = a.into();
        same_len(self.len, a.rows);
        same_len(x.len, a.cols);
        super::gemv_conj(
            conj, a.rows, a.cols, alpha, a.ptr, a.rs, a.cs, false, x.ptr, x.inc, beta, self.ptr,
            self.inc,
        )
    }
    /// `self = op(a) * self` for a triangular `a`.
    pub unsafe fn trmv(self, uplo: Uplo, trans: Trans, diag: Diag, a: Mat<T>) {
        same_len(self.len, a.order());
        super::trmv(uplo, trans, diag, self.len, a.ptr, a.rs, a.cs, self.ptr, self.inc)
    }
    /// `self = op(a)^-1 * self` for a triangular `a`.
    pub unsafe fn trsv(self, uplo: Uplo, trans: Trans, diag: Diag, a: Mat<T>) {
        same_len(self.len, a.order());
        super::trsv(uplo, trans, diag, self.len, a.ptr, a.rs, a.cs, self.ptr, self.inc)
    }
    /// `self = alpha * a * x + beta * self` for a Hermitian (or real symmetric)
    /// `a` of which the triangle `uplo` is read.
    pub unsafe fn hemv(self, uplo: Uplo, alpha: T, a: Mat<T>, x: Vector<T>, beta: T) {
        same_len(self.len, a.order());
        same_len(self.len, x.len);
        super::hemv(
            uplo, self.len, alpha, a.ptr, a.rs, a.cs, x.ptr, x.inc, beta, self.ptr, self.inc,
        )
    }
}

#[inline]
#[track_caller]
fn same_len(a: usize, b: usize) {
    debug_assert_eq!(a, b, "operands do not fit together");
}

impl<T: Copy> Mat<T> {
    /// `rows` by `cols` elements with `(i, j)` at `ptr + i * rs + j * cs`.
    #[inline]
    pub fn new(ptr: *mut T, rows: usize, cols: usize, rs: isize, cs: isize) -> Self {
        Mat { ptr, rows, cols, rs, cs }
    }
    /// A column-major matrix with leading dimension `ld >= rows`.
    #[inline]
    pub fn col_major(ptr: *mut T, rows: usize, cols: usize, ld: usize) -> Self {
        debug_assert!(ld >= rows, "leading dimension {ld} for {rows} rows");
        Mat { ptr, rows, cols, rs: 1, cs: ld as isize }
    }
    /// A column-major matrix over a slice, with leading dimension `ld`.
    ///
    /// Panics if the slice is too short.
    pub fn from_slice(a: &mut [T], rows: usize, cols: usize, ld: usize) -> Self {
        assert!(ld >= rows, "leading dimension {ld} for {rows} rows");
        let needed = if rows == 0 || cols == 0 {
            Some(0)
        } else {
            (cols - 1).checked_mul(ld).and_then(|n| n.checked_add(rows))
        };
        assert!(needed.is_some_and(|n| n <= a.len()), "slice too short for the matrix");
        Mat::col_major(a.as_mut_ptr(), rows, cols, ld)
    }
    /// Pointer to element `(0, 0)`.
    #[inline]
    pub fn ptr(self) -> *mut T {
        self.ptr
    }
    /// Number of rows.
    #[inline]
    pub fn rows(self) -> usize {
        self.rows
    }
    /// Number of columns.
    #[inline]
    pub fn cols(self) -> usize {
        self.cols
    }
    /// Distance between rows, in elements.
    #[inline]
    pub fn rs(self) -> isize {
        self.rs
    }
    /// Distance between columns, in elements.
    #[inline]
    pub fn cs(self) -> isize {
        self.cs
    }
    /// True if there are no elements.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.rows == 0 || self.cols == 0
    }
    /// Rows of a square matrix.
    #[inline]
    #[track_caller]
    pub fn order(self) -> usize {
        debug_assert_eq!(self.rows, self.cols, "matrix is not square");
        self.rows
    }
    #[inline]
    fn address(self, i: usize, j: usize) -> *mut T {
        self.ptr.wrapping_offset(i as isize * self.rs + j as isize * self.cs)
    }
    /// Pointer to element `(i, j)`.
    #[inline]
    #[track_caller]
    pub fn at_ptr(self, i: usize, j: usize) -> *mut T {
        debug_assert!(
            i < self.rows && j < self.cols,
            "element ({i}, {j}) of a {} by {} matrix",
            self.rows,
            self.cols
        );
        self.address(i, j)
    }
    /// The `rows` by `cols` block whose first element is `(i, j)`. An empty
    /// block may start one past the end.
    #[inline]
    #[track_caller]
    pub fn sub(self, i: usize, j: usize, rows: usize, cols: usize) -> Self {
        debug_assert!(
            i <= self.rows && rows <= self.rows - i && j <= self.cols && cols <= self.cols - j,
            "block of {rows} by {cols} at ({i}, {j}) of a {} by {} matrix",
            self.rows,
            self.cols
        );
        Mat { ptr: self.address(i, j), rows, cols, ..self }
    }
    /// Everything below and to the right of `(i, j)`, inclusive.
    #[inline]
    #[track_caller]
    pub fn from(self, i: usize, j: usize) -> Self {
        debug_assert!(i <= self.rows && j <= self.cols, "block starts outside of the matrix");
        self.sub(i, j, self.rows - i, self.cols - j)
    }
    /// Split into `(self[..i, ..], self[i.., ..])`.
    #[inline]
    #[track_caller]
    pub fn split_rows(self, i: usize) -> (Self, Self) {
        (self.sub(0, 0, i, self.cols), self.from(i, 0))
    }
    /// Split into `(self[.., ..j], self[.., j..])`.
    #[inline]
    #[track_caller]
    pub fn split_cols(self, j: usize) -> (Self, Self) {
        (self.sub(0, 0, self.rows, j), self.from(0, j))
    }
    /// Row `i`.
    #[inline]
    #[track_caller]
    pub fn row(self, i: usize) -> Vector<T> {
        debug_assert!(i < self.rows, "row {i} of {}", self.rows);
        Vector::new(self.address(i, 0), self.cols, self.cs)
    }
    /// Column `j`.
    #[inline]
    #[track_caller]
    pub fn col(self, j: usize) -> Vector<T> {
        debug_assert!(j < self.cols, "column {j} of {}", self.cols);
        Vector::new(self.address(0, j), self.rows, self.rs)
    }
    /// The main diagonal.
    #[inline]
    pub fn diag(self) -> Vector<T> {
        Vector::new(self.ptr, self.rows.min(self.cols), self.rs.wrapping_add(self.cs))
    }
    /// The transposed matrix.
    #[inline]
    pub fn t(self) -> Self {
        Mat { ptr: self.ptr, rows: self.cols, cols: self.rows, rs: self.cs, cs: self.rs }
    }
    /// The conjugate transposed matrix, as an operand.
    #[inline]
    pub fn h(self) -> Op<T> {
        Op { mat: self.t(), conj: true }
    }
    /// The conjugated matrix, as an operand.
    #[inline]
    pub fn conj(self) -> Op<T> {
        Op { mat: self, conj: true }
    }
    /// The operand `op(self)`.
    #[inline]
    pub fn op(self, trans: Trans) -> Op<T> {
        let mat = if trans.is_transposed() { self.t() } else { self };
        Op { mat, conj: trans.is_conj() }
    }
}

impl<T: Copy> Op<T> {
    /// Number of rows.
    pub fn rows(self) -> usize {
        self.mat.rows
    }
    /// Number of columns.
    pub fn cols(self) -> usize {
        self.mat.cols
    }
    /// The matrix without the conjugation, and whether there is one.
    pub fn parts(self) -> (Mat<T>, bool) {
        (self.mat, self.conj)
    }
}

impl<T> From<Mat<T>> for Op<T> {
    #[inline]
    fn from(mat: Mat<T>) -> Self {
        Op { mat, conj: false }
    }
}

/// All methods need valid, aligned elements wherever they read or write; those
/// that write need distinct elements that do not overlap the other operands.
impl<T: BlasScalar> Mat<T> {
    /// Element `(i, j)`.
    #[inline]
    #[track_caller]
    pub unsafe fn at(self, i: usize, j: usize) -> T {
        *self.at_ptr(i, j)
    }
    /// Overwrite element `(i, j)`.
    #[inline]
    #[track_caller]
    pub unsafe fn set(self, i: usize, j: usize, v: T) {
        self.at_ptr(i, j).write(v)
    }
    /// Set all elements to `off`, those on the main diagonal to `diag`
    /// (`?laset` for a full matrix).
    pub unsafe fn fill(self, off: T, diag: T) {
        for j in 0..self.cols {
            for i in 0..self.rows {
                self.set(i, j, if i == j { diag } else { off });
            }
        }
    }
    /// `self = a`
    pub unsafe fn copy_from(self, a: Mat<T>) {
        same_len(self.rows, a.rows);
        same_len(self.cols, a.cols);
        // Along columns, unless rows are the contiguous direction.
        let (to, from) = if self.cs.unsigned_abs() < self.rs.unsigned_abs() {
            (self.t(), a.t())
        } else {
            (self, a)
        };
        for j in 0..to.cols {
            to.col(j).copy_from(from.col(j));
        }
    }
    /// `self *= beta`; a zero `beta` overwrites without reading.
    pub unsafe fn scale(self, beta: T) {
        super::scale_matrix(self.rows, self.cols, beta, self.ptr, self.rs, self.cs)
    }
    /// `self = alpha * a * b + beta * self`
    pub unsafe fn gemm(self, alpha: T, a: impl Into<Op<T>>, b: impl Into<Op<T>>, beta: T) {
        let (a, b) = (a.into(), b.into());
        same_len(self.rows, a.mat.rows);
        same_len(self.cols, b.mat.cols);
        same_len(a.mat.cols, b.mat.rows);
        super::gemm(
            self.rows, self.cols, a.mat.cols, alpha, a.mat.ptr, a.mat.rs, a.mat.cs, a.conj,
            b.mat.ptr, b.mat.rs, b.mat.cs, b.conj, beta, self.ptr, self.rs, self.cs,
        )
    }
    /// `self += alpha * x * y^T`
    pub unsafe fn geru(self, alpha: T, x: Vector<T>, y: Vector<T>) {
        self.ger(alpha, x, y, false)
    }
    /// `self += alpha * x * y^H`
    pub unsafe fn gerc(self, alpha: T, x: Vector<T>, y: Vector<T>) {
        self.ger(alpha, x, y, true)
    }
    unsafe fn ger(self, alpha: T, x: Vector<T>, y: Vector<T>, conj_y: bool) {
        same_len(self.rows, x.len);
        same_len(self.cols, y.len);
        super::ger(
            self.rows, self.cols, alpha, x.ptr, x.inc, y.ptr, y.inc, conj_y, self.ptr, self.rs,
            self.cs,
        )
    }
    /// `self += alpha * x * y^H + conj(alpha) * y * x^H` in the triangle `uplo`.
    pub unsafe fn her2(self, uplo: Uplo, alpha: T, x: Vector<T>, y: Vector<T>) {
        same_len(self.order(), x.len);
        same_len(self.rows, y.len);
        super::her2(uplo, self.rows, alpha, x.ptr, x.inc, y.ptr, y.inc, self.ptr, self.rs, self.cs)
    }
    /// `self = alpha * a * a^H + beta * self` in the triangle `uplo`; pass
    /// `Trans::ConjTrans` for `a^H * a`.
    pub unsafe fn herk(self, uplo: Uplo, trans: Trans, alpha: T::Real, a: Mat<T>, beta: T::Real) {
        let k = if trans.is_transposed() { a.rows } else { a.cols };
        same_len(self.order(), if trans.is_transposed() { a.cols } else { a.rows });
        super::herk(
            uplo, trans, self.rows, k, alpha, a.ptr, a.rs, a.cs, beta, self.ptr, self.rs, self.cs,
        )
    }
    /// `self = alpha * a * b^H + conj(alpha) * b * a^H + beta * self` in the
    /// triangle `uplo`; pass `Trans::ConjTrans` for `a^H * b` and `b^H * a`.
    pub unsafe fn her2k(
        self,
        uplo: Uplo,
        trans: Trans,
        alpha: T,
        a: Mat<T>,
        b: Mat<T>,
        beta: T::Real,
    ) {
        let k = if trans.is_transposed() { a.rows } else { a.cols };
        same_len(self.order(), if trans.is_transposed() { a.cols } else { a.rows });
        same_len(a.rows, b.rows);
        same_len(a.cols, b.cols);
        super::her2k(
            uplo, trans, self.rows, k, alpha, a.ptr, a.rs, a.cs, b.ptr, b.rs, b.cs, beta, self.ptr,
            self.rs, self.cs,
        )
    }
    /// `self = alpha * op(a) * self` or `alpha * self * op(a)` for a triangular
    /// `a`.
    pub unsafe fn trmm(
        self,
        side: Side,
        uplo: Uplo,
        trans: Trans,
        diag: Diag,
        alpha: T,
        a: Mat<T>,
    ) {
        same_len(a.order(), if side == Side::Left { self.rows } else { self.cols });
        super::trmm(
            side, uplo, trans, diag, self.rows, self.cols, alpha, a.ptr, a.rs, a.cs, self.ptr,
            self.rs, self.cs,
        )
    }
    /// `self = alpha * op(a)^-1 * self` or `alpha * self * op(a)^-1` for a
    /// triangular `a`.
    pub unsafe fn trsm(
        self,
        side: Side,
        uplo: Uplo,
        trans: Trans,
        diag: Diag,
        alpha: T,
        a: Mat<T>,
    ) {
        same_len(a.order(), if side == Side::Left { self.rows } else { self.cols });
        super::trsm(
            side, uplo, trans, diag, self.rows, self.cols, alpha, a.ptr, a.rs, a.cs, self.ptr,
            self.rs, self.cs,
        )
    }
}
