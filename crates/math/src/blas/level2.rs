//! Matrix-vector operations (level 2 of `f2c_blas.c`: `?gemv`, `?ger`, `?geru`,
//! `?gerc`, `?symv`, `?hemv`, `?syr2`, `?her2`, `?trmv`, `?trsv`).
//!
//! The conventions of [`super::level1`] apply; element `(i, j)` of a matrix is
//! at `a + i * rsa + j * csa`.

use std::mem::MaybeUninit;

use super::kernel;
use super::level1::{add_scaled, copy, gather, inner, scale_vector, scatter};
use super::scalar::BlasScalar;
use super::scratch::Scratch;
use super::{Diag, Trans, Uplo};
use crate::parallel::{self, SyncPtr};

/// Matrix elements (in real numbers) that are worth a thread of their own.
const ELEMENTS_PER_CHUNK: usize = 1 << 17;
/// Rows a column-wise product works on at a time, to keep `y` in cache.
const ROW_BLOCK: usize = 4096;
/// Order of the triangles handled without `gemv`.
const TRIANGLE: usize = 48;

fn numbers<T: BlasScalar>(m: usize, n: usize) -> usize {
    m.saturating_mul(n).saturating_mul(if T::IS_COMPLEX { 2 } else { 1 })
}

/// `y = alpha * op(A) * x + beta * y`, where `A` itself is `m` by `n`.
///
/// `y` is not read if `beta` is zero. The result does not depend on the number
/// of threads.
pub unsafe fn gemv<T: BlasScalar>(
    trans: Trans,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    x: *const T,
    incx: isize,
    beta: T,
    y: *mut T,
    incy: isize,
) {
    if trans.is_transposed() {
        gemv_conj(trans.is_conj(), n, m, alpha, a, csa, rsa, false, x, incx, beta, y, incy)
    } else {
        gemv_conj(trans.is_conj(), m, n, alpha, a, rsa, csa, false, x, incx, beta, y, incy)
    }
}

/// `y = alpha * op(A) * op(x) + beta * y`, where `op` conjugates if the flag is
/// set and `A` is `m` by `n`.
pub unsafe fn gemv_conj<T: BlasScalar>(
    conj_a: bool,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    conj_x: bool,
    x: *const T,
    incx: isize,
    beta: T,
    y: *mut T,
    incy: isize,
) {
    if m == 0 {
        return;
    }
    scale_vector(m, beta, y, incy);
    if n == 0 || alpha == T::ZERO {
        return;
    }
    let by_rows = csa.unsigned_abs() == 1 && (rsa.unsigned_abs() != 1 || n > m);
    if by_rows || m == 1 {
        let gathered = (incx != 1 || csa != 1).then(|| Scratch::<T>::new(n));
        let (mut a, mut x) = (a, x);
        if csa == -1 {
            // Read the rows backwards, and `x` too.
            a = a.offset(1 - n as isize);
            let space = gathered.as_ref().map_or(std::ptr::null_mut(), |s| s.ptr());
            gather(n, x.offset((n as isize - 1) * incx), -incx, false, space);
            x = space;
        } else if let Some(space) = &gathered {
            gather(n, x, incx, false, space.ptr());
            x = space.ptr();
        }
        if csa.unsigned_abs() != 1 {
            // A single strided row.
            *y += alpha * dot_conj(n, a, csa, conj_a, x, conj_x);
            return;
        }
        let (a, x, y) = (SyncPtr::from_const(a), SyncPtr::from_const(x), SyncPtr::new(y));
        split(m, numbers::<T>(1, n), 4, |rows| {
            let i = rows.start as isize;
            let (a, y) = (a.get().offset(i * rsa), y.get().offset(i * incy));
            rows_times_vector(conj_a, rows.len(), n, alpha, a, rsa, conj_x, x.get(), y, incy);
        });
        return;
    }

    // Column by column: y += (alpha * x[j]) * A[:, j]. For complex numbers
    // y += alpha * (A * x) instead, as by rows and in OpenBLAS: a product with
    // inf or NaN then has the same parts, whatever the memory layout.
    let (mut a, mut rsa, mut y, mut incy) = (a, rsa, y, incy);
    if rsa == -1 {
        let last = m as isize - 1;
        (a, rsa) = (a.offset(last * rsa), 1);
        (y, incy) = (y.offset(last * incy), -incy);
    }
    let factors = Scratch::<T>::new(n);
    for j in 0..n {
        let v = (*x.offset(j as isize * incx)).conj_if(conj_x);
        factors.ptr().add(j).write(if T::IS_COMPLEX { v } else { alpha * v });
    }
    let contiguous = (incy != 1).then(|| Scratch::<T>::new(m));
    let target = match &contiguous {
        Some(space) => {
            gather(m, y, incy, false, space.ptr());
            space.ptr()
        }
        None => y,
    };
    let (pa, pt, pf) =
        (SyncPtr::from_const(a), SyncPtr::new(target), SyncPtr::from_const(factors.ptr()));
    split(m, numbers::<T>(1, n), 64, |rows| {
        let sums = T::IS_COMPLEX.then(|| Scratch::<T>::new(rows.len().min(ROW_BLOCK)));
        let mut i = rows.start;
        while i < rows.end {
            let len = (rows.end - i).min(ROW_BLOCK);
            let (a, y) = (pa.get().offset(i as isize * rsa), pt.get().add(i));
            if let Some(sums) = &sums {
                scale_vector(len, T::ZERO, sums.ptr(), 1);
                columns_times_vector(conj_a, len, n, a, rsa, csa, pf.get(), sums.ptr());
                (kernel::current::<T>().axpy[0])(len, &alpha, false, &sums.ptr().cast_const(), y);
            } else {
                columns_times_vector(conj_a, len, n, a, rsa, csa, pf.get(), y);
            }
            i += len;
        }
    });
    if contiguous.is_some() {
        scatter(m, target, y, incy);
    }
}

/// Call `f` for parts of `0..len`, on several threads if that is worth it.
/// `cost` is the number of matrix elements per index. Parts start at multiples
/// of `unit`.
fn split(len: usize, cost: usize, unit: usize, f: impl Fn(std::ops::Range<usize>) + Sync) {
    if len.saturating_mul(cost) < 2 * ELEMENTS_PER_CHUNK {
        return f(0..len);
    }
    let units = len.div_ceil(unit);
    let min = ELEMENTS_PER_CHUNK.div_ceil(cost.saturating_mul(unit).max(1));
    parallel::for_each_range(units, min, |r| f(r.start * unit..(r.end * unit).min(len)));
}

/// Dot product of a strided row and a contiguous vector.
unsafe fn dot_conj<T: BlasScalar>(
    n: usize,
    a: *const T,
    csa: isize,
    conj_a: bool,
    x: *const T,
    conj_x: bool,
) -> T {
    // conj(a) * conj(x) = conj(a * x)
    if conj_x { inner(n, a, csa, !conj_a, x, 1).conj() } else { inner(n, a, csa, conj_a, x, 1) }
}

/// `y += alpha * op(A) * op(x)` for contiguous rows and `x`.
unsafe fn rows_times_vector<T: BlasScalar>(
    conj_a: bool,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    conj_x: bool,
    x: *const T,
    y: *mut T,
    incy: isize,
) {
    let kernels = kernel::current::<T>();
    let mut i = 0;
    while i < m {
        let width = if i + 4 <= m { 4 } else { 1 };
        let rows: [*const T; 4] =
            std::array::from_fn(|r| a.wrapping_offset((i + r) as isize * rsa));
        let mut sums = [T::ZERO; 4];
        let f = kernels.dots[(width == 4) as usize];
        f(n, rows.as_ptr(), conj_a, x, conj_x, sums.as_mut_ptr());
        for (r, &sum) in sums[..width].iter().enumerate() {
            *y.offset((i + r) as isize * incy) += alpha * sum;
        }
        i += width;
    }
}

/// `y += op(A) * factors` for a contiguous `y`.
unsafe fn columns_times_vector<T: BlasScalar>(
    conj_a: bool,
    m: usize,
    n: usize,
    a: *const T,
    rsa: isize,
    csa: isize,
    factors: *const T,
    y: *mut T,
) {
    let kernels = kernel::current::<T>();
    let gathered = (rsa != 1).then(|| Scratch::<T>::new(4 * m));
    let mut j = 0;
    while j < n {
        let (width, f) = match n - j {
            1 => (1, kernels.axpy[0]),
            2 | 3 => (2, kernels.axpy[1]),
            _ => (4, kernels.axpy[2]),
        };
        let mut cols: [*const T; 4] =
            std::array::from_fn(|c| a.wrapping_offset((j + c) as isize * csa));
        if let Some(space) = &gathered {
            for (c, col) in cols[..width].iter_mut().enumerate() {
                let to = space.ptr().add(c * m);
                gather(m, *col, rsa, false, to);
                *col = to;
            }
        }
        f(m, factors.add(j), conj_a, cols.as_ptr(), y);
        j += width;
    }
}

/// `A += alpha * x * y^T`, or `A += alpha * x * y^H` if `conj_y`. `A` is `m` by
/// `n`.
pub unsafe fn ger<T: BlasScalar>(
    m: usize,
    n: usize,
    alpha: T,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
    conj_y: bool,
    a: *mut T,
    rsa: isize,
    csa: isize,
) {
    if m == 0 || n == 0 || alpha == T::ZERO {
        return;
    }
    let by_rows = csa == 1 && (rsa != 1 || n > m);
    // A += line * factors^T along the contiguous direction.
    let (len, lines, line, inc_line, conj_line, factor, inc_factor, conj_factor, along, across) =
        if by_rows {
            (n, m, y, incy, conj_y, x, incx, false, csa, rsa)
        } else {
            (m, n, x, incx, false, y, incy, conj_y, rsa, csa)
        };
    let gathered = (inc_line != 1).then(|| Scratch::<T>::new(len));
    let line = match &gathered {
        Some(space) => {
            gather(len, line, inc_line, false, space.ptr());
            space.ptr().cast_const()
        }
        None => line,
    };
    let (pa, pl, pf) = (SyncPtr::new(a), SyncPtr::from_const(line), SyncPtr::from_const(factor));
    split(lines, numbers::<T>(1, len), 1, |range| {
        for j in range.start as isize..range.end as isize {
            let f = alpha * (*pf.get().offset(j * inc_factor)).conj_if(conj_factor);
            add_scaled(len, f, conj_line, pl.get(), 1, pa.get().offset(j * across), along);
        }
    });
}

/// `A += alpha * x * y^T`
pub unsafe fn geru<T: BlasScalar>(
    m: usize,
    n: usize,
    alpha: T,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
    a: *mut T,
    rsa: isize,
    csa: isize,
) {
    ger(m, n, alpha, x, incx, y, incy, false, a, rsa, csa)
}

/// `A += alpha * x * y^H`
pub unsafe fn gerc<T: BlasScalar>(
    m: usize,
    n: usize,
    alpha: T,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
    a: *mut T,
    rsa: isize,
    csa: isize,
) {
    ger(m, n, alpha, x, incx, y, incy, true, a, rsa, csa)
}

/// `y = alpha * A * x + beta * y` for a symmetric `A` of which only the triangle
/// `uplo` is read.
pub unsafe fn symv<T: BlasScalar>(
    uplo: Uplo,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    x: *const T,
    incx: isize,
    beta: T,
    y: *mut T,
    incy: isize,
) {
    symmetric_times_vector(false, uplo, n, alpha, a, rsa, csa, x, incx, beta, y, incy)
}

/// `y = alpha * A * x + beta * y` for a Hermitian `A` of which only the triangle
/// `uplo` is read. The imaginary parts of the diagonal are taken as zero.
pub unsafe fn hemv<T: BlasScalar>(
    uplo: Uplo,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    x: *const T,
    incx: isize,
    beta: T,
    y: *mut T,
    incy: isize,
) {
    symmetric_times_vector(true, uplo, n, alpha, a, rsa, csa, x, incx, beta, y, incy)
}

unsafe fn symmetric_times_vector<T: BlasScalar>(
    hermitian: bool,
    uplo: Uplo,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    x: *const T,
    incx: isize,
    beta: T,
    y: *mut T,
    incy: isize,
) {
    if n == 0 {
        return;
    }
    scale_vector(n, beta, y, incy);
    if alpha == T::ZERO {
        return;
    }
    let hermitian = hermitian && T::IS_COMPLEX;
    // The upper triangle of A is the lower one of A^T, which is A or conj(A).
    // Prefer the form whose columns are contiguous.
    let turn = csa == 1 && rsa != 1;
    let a = Symmetric {
        n,
        a: SyncPtr::from_const(a),
        rs: if turn { csa } else { rsa },
        cs: if turn { rsa } else { csa },
        lower: (uplo == Uplo::Lower) != turn,
        hermitian,
        conj: turn && hermitian,
    };

    // y += alpha * (A * x), so that `alpha` is applied once, at the end.
    // The number of parts depends on `n` only, and so does the result.
    let parts = if numbers::<T>(n, n) / 2 >= 2 * ELEMENTS_PER_CHUNK { SYMV_PARTS } else { 1 };
    let space = Scratch::<T>::new((1 + parts) * n);
    let (px, sums) = (SyncPtr::new(space.ptr()), SyncPtr::new(space.ptr().add(n)));
    gather(n, x, incx, false, px.get());
    parallel::for_each_range(parts, 1, |range| {
        for part in range {
            let sum = sums.get().add(part * n);
            std::slice::from_raw_parts_mut(sum.cast::<MaybeUninit<T>>(), n)
                .fill(MaybeUninit::new(T::ZERO));
            let (first, last) =
                (part_start(n, a.lower, part, parts), part_start(n, a.lower, part + 1, parts));
            a.add_columns(first, last, px.get(), sum);
        }
    });
    for part in 0..parts {
        add_scaled(n, alpha, false, sums.get().add(part * n), 1, y, incy);
    }
}

/// Parts a large symmetric product is cut into.
const SYMV_PARTS: usize = 8;

/// First column of `part`, chosen so that all parts have about the same number
/// of elements of the triangle. Multiples of four, except for the end.
fn part_start(n: usize, lower: bool, part: usize, parts: usize) -> usize {
    if part == 0 {
        return 0;
    }
    if part == parts {
        return n;
    }
    // The first j columns of an upper triangle hold about j^2 / 2 elements.
    let columns = |share: f64| (n as f64 * share.sqrt()) as usize;
    let share = part as f64 / parts as f64;
    (if lower { n - columns(1.0 - share) } else { columns(share) }) / 4 * 4
}

/// A symmetric or Hermitian matrix given by a triangle.
#[derive(Clone, Copy)]
struct Symmetric<T> {
    n: usize,
    a: SyncPtr<T>,
    rs: isize,
    cs: isize,
    lower: bool,
    hermitian: bool,
    /// The stored elements are the conjugates of the matrix elements.
    conj: bool,
}

impl<T: BlasScalar> Symmetric<T> {
    fn ptr(&self, i: usize, j: usize) -> *const T {
        self.a.get().wrapping_offset(i as isize * self.rs + j as isize * self.cs)
    }

    /// `y += A * x`, restricted to the stored elements of columns
    /// `first..last` and their mirror images.
    unsafe fn add_columns(&self, first: usize, last: usize, x: *const T, y: *mut T) {
        let kernels = kernel::current::<T>();
        let (conj, mirror) = (self.conj, self.conj != self.hermitian);
        let space = (self.rs != 1).then(|| Scratch::<T>::new(4 * self.n));
        let mut j = first;
        while j < last {
            let width = (last - j).min(4);
            // The square on the diagonal.
            for c in j..j + width {
                let d = *self.ptr(c, c);
                let d = if self.hermitian { T::from_real(d.real()) } else { d };
                *y.add(c) += d * *x.add(c);
                let others = if self.lower { c + 1..j + width } else { j..c };
                for i in others {
                    let v = *self.ptr(i, c);
                    *y.add(i) += v.conj_if(conj) * *x.add(c);
                    *y.add(c) += v.conj_if(mirror) * *x.add(i);
                }
            }
            // The rows below or above it.
            let (i, rows) = if self.lower { (j + width, self.n - j - width) } else { (0, j) };
            if rows > 0 {
                let mut cols: [*const T; 4] = std::array::from_fn(|c| self.ptr(i, j + c));
                if let Some(space) = &space {
                    for (c, col) in cols[..width].iter_mut().enumerate() {
                        let to = space.ptr().add(c * rows);
                        gather(rows, *col, self.rs, false, to);
                        *col = to;
                    }
                }
                let (from, to) = (x.add(i), y.add(i));
                if width == 4 {
                    let mut sums = [T::ZERO; 4];
                    let out = sums.as_mut_ptr();
                    (kernels.symv4)(rows, cols.as_ptr(), x.add(j), conj, to, from, mirror, out);
                    for (c, sum) in sums.into_iter().enumerate() {
                        *y.add(j + c) += sum;
                    }
                } else {
                    for c in 0..width {
                        let col = cols[c];
                        add_scaled(rows, *x.add(j + c), conj, col, 1, to, 1);
                        *y.add(j + c) += inner(rows, col, 1, mirror, from, 1);
                    }
                }
            }
            j += width;
        }
    }
}

/// Write columns `first..first + cols` of the `n` by `n` symmetric or Hermitian
/// matrix whose lower triangle is `op(a)` to `out`.
pub(super) unsafe fn expand<T: BlasScalar>(
    hermitian: bool,
    conj: bool,
    n: usize,
    first: usize,
    cols: usize,
    a: *const T,
    rs: isize,
    cs: isize,
    out: *mut T,
    rso: isize,
    cso: isize,
) {
    let at = |i: usize, j: usize| a.offset(i as isize * rs + j as isize * cs);
    for c in 0..cols {
        let j = first + c;
        let out = out.offset(c as isize * cso);
        for i in 0..j {
            out.offset(i as isize * rso).write((*at(j, i)).conj_if(conj != hermitian));
        }
        let d = *at(j, j);
        out.offset(j as isize * rso).write(if hermitian { T::from_real(d.real()) } else { d });
        for i in j + 1..n {
            out.offset(i as isize * rso).write((*at(i, j)).conj_if(conj));
        }
    }
}

/// `A += alpha * x * y^T + alpha * y * x^T`, touching only the triangle `uplo`.
pub unsafe fn syr2<T: BlasScalar>(
    uplo: Uplo,
    n: usize,
    alpha: T,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
    a: *mut T,
    rsa: isize,
    csa: isize,
) {
    rank_two(false, uplo, n, alpha, x, incx, y, incy, a, rsa, csa)
}

/// `A += alpha * x * y^H + conj(alpha) * y * x^H`, touching only the triangle
/// `uplo`. The diagonal becomes real.
pub unsafe fn her2<T: BlasScalar>(
    uplo: Uplo,
    n: usize,
    alpha: T,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
    a: *mut T,
    rsa: isize,
    csa: isize,
) {
    rank_two(true, uplo, n, alpha, x, incx, y, incy, a, rsa, csa)
}

unsafe fn rank_two<T: BlasScalar>(
    hermitian: bool,
    uplo: Uplo,
    n: usize,
    alpha: T,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
    a: *mut T,
    rsa: isize,
    csa: isize,
) {
    if n == 0 || alpha == T::ZERO {
        return;
    }
    let hermitian = hermitian && T::IS_COMPLEX;
    // Work on A^T if its columns are contiguous and those of A are not. For a
    // Hermitian A that is conj(A), so every operand is conjugated.
    let turn = csa == 1 && rsa != 1;
    let (rs, cs) = if turn { (csa, rsa) } else { (rsa, csa) };
    let lower = (uplo == Uplo::Lower) != turn;
    let conj = turn && hermitian;
    let alpha = alpha.conj_if(conj);

    let space = Scratch::<T>::new(3 * n);
    let (px, py, column) = (space.ptr(), space.ptr().add(n), space.ptr().add(2 * n));
    gather(n, x, incx, conj, px);
    gather(n, y, incy, conj, py);
    let kernels = kernel::current::<T>();
    for j in 0..n {
        let factors =
            [alpha * (*py.add(j)).conj_if(hermitian), (alpha * *px.add(j)).conj_if(hermitian)];
        let (first, len) = if lower { (j, n - j) } else { (0, j + 1) };
        let vectors = [px.add(first).cast_const(), py.add(first).cast_const()];
        let target = a.offset(first as isize * rs + j as isize * cs);
        let f = kernels.axpy[1];
        if rs == 1 {
            f(len, factors.as_ptr(), false, vectors.as_ptr(), target);
        } else {
            gather(len, target, rs, false, column);
            f(len, factors.as_ptr(), false, vectors.as_ptr(), column);
            scatter(len, column, target, rs);
        }
        if hermitian {
            let d = a.offset(j as isize * (rs + cs));
            *d = T::from_real((*d).real());
        }
    }
}

/// `x = op(A) * x` for a triangular `A`.
pub unsafe fn trmv<T: BlasScalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: usize,
    a: *const T,
    rsa: isize,
    csa: isize,
    x: *mut T,
    incx: isize,
) {
    Triangle::new(uplo, trans, diag, a, rsa, csa).in_place(n, x, incx, |t, n, x| t.multiply(n, x))
}

/// `x = op(A)^-1 * x` for a triangular `A`, which is not checked for zeros on
/// the diagonal.
pub unsafe fn trsv<T: BlasScalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: usize,
    a: *const T,
    rsa: isize,
    csa: isize,
    x: *mut T,
    incx: isize,
) {
    Triangle::new(uplo, trans, diag, a, rsa, csa).in_place(n, x, incx, |t, n, x| t.solve(n, x))
}

/// `op(A)` with the transposition moved into the strides.
#[derive(Clone, Copy)]
pub(super) struct Triangle<T> {
    pub a: *const T,
    pub rs: isize,
    pub cs: isize,
    pub lower: bool,
    pub conj: bool,
    pub unit: bool,
}

impl<T: BlasScalar> Triangle<T> {
    pub fn new(uplo: Uplo, trans: Trans, diag: Diag, a: *const T, rsa: isize, csa: isize) -> Self {
        let turn = trans.is_transposed();
        let (rs, cs) = if turn { (csa, rsa) } else { (rsa, csa) };
        let lower = (uplo == Uplo::Lower) != turn;
        Triangle { a, rs, cs, lower, conj: trans.is_conj(), unit: diag == Diag::Unit }
    }

    pub fn ptr(&self, i: usize, j: usize) -> *const T {
        // Wrapping, because empty ranges may start just outside.
        self.a.wrapping_offset(i as isize * self.rs + j as isize * self.cs)
    }
    pub unsafe fn at(&self, i: usize, j: usize) -> T {
        (*self.ptr(i, j)).conj_if(self.conj)
    }
    /// The triangle that starts at row and column `i`.
    unsafe fn from(&self, i: usize) -> Self {
        Triangle { a: self.ptr(i, i), ..*self }
    }

    /// Run `f` on a contiguous copy of `x`.
    unsafe fn in_place(self, n: usize, x: *mut T, incx: isize, f: impl Fn(Self, usize, *mut T)) {
        if n == 0 {
            return;
        }
        if incx == 1 {
            return f(self, n, x);
        }
        let space = Scratch::<T>::new(n);
        copy(n, x, incx, space.ptr(), 1);
        f(self, n, space.ptr());
        scatter(n, space.ptr(), x, incx);
    }

    /// `x[rows] += alpha * A[rows, cols] * x[cols]` for disjoint ranges.
    unsafe fn update(&self, alpha: T, rows: (usize, usize), cols: (usize, usize), x: *mut T) {
        let (i, m) = rows;
        let (j, n) = cols;
        let a = self.ptr(i, j);
        let (from, to) = (x.add(j), x.add(i));
        gemv_conj(self.conj, m, n, alpha, a, self.rs, self.cs, false, from, 1, T::ONE, to, 1);
    }

    unsafe fn multiply(self, n: usize, x: *mut T) {
        let blocks = n.div_ceil(TRIANGLE);
        for step in 0..blocks {
            // Lower: from the last block up, so that inputs are still intact.
            let b = if self.lower { blocks - 1 - step } else { step };
            let j = b * TRIANGLE;
            let nb = (n - j).min(TRIANGLE);
            let rest = if self.lower { (j + nb, n - j - nb) } else { (0, j) };
            if rest.1 > 0 {
                self.update(T::ONE, rest, (j, nb), x);
            }
            self.from(j).multiply_small(nb, x.add(j));
        }
    }

    unsafe fn solve(self, n: usize, x: *mut T) {
        let blocks = n.div_ceil(TRIANGLE);
        for step in 0..blocks {
            let b = if self.lower { step } else { blocks - 1 - step };
            let j = b * TRIANGLE;
            let nb = (n - j).min(TRIANGLE);
            self.from(j).solve_small(nb, x.add(j));
            let rest = if self.lower { (j + nb, n - j - nb) } else { (0, j) };
            if rest.1 > 0 {
                self.update(-T::ONE, rest, (j, nb), x);
            }
        }
    }

    unsafe fn multiply_small(&self, n: usize, x: *mut T) {
        for step in 0..n {
            let j = if self.lower { n - 1 - step } else { step };
            let xj = *x.add(j);
            let scaled = if self.unit { xj } else { xj * self.at(j, j) };
            if self.rs == 1 {
                // Column j times x[j], into the finished part of x.
                let (i, len) = if self.lower { (j + 1, n - j - 1) } else { (0, j) };
                add_scaled(len, xj, self.conj, self.ptr(i, j), 1, x.add(i), 1);
                *x.add(j) = scaled;
            } else {
                // Row j times the part of x that is still intact.
                let (i, len) = if self.lower { (0, j) } else { (j + 1, n - j - 1) };
                *x.add(j) = scaled + inner(len, self.ptr(j, i), self.cs, self.conj, x.add(i), 1);
            }
        }
    }

    unsafe fn solve_small(&self, n: usize, x: *mut T) {
        for step in 0..n {
            let j = if self.lower { step } else { n - 1 - step };
            let divide = |v: T| if self.unit { v } else { v.safe_div(self.at(j, j)) };
            if self.rs == 1 {
                let xj = divide(*x.add(j));
                *x.add(j) = xj;
                let (i, len) = if self.lower { (j + 1, n - j - 1) } else { (0, j) };
                add_scaled(len, -xj, self.conj, self.ptr(i, j), 1, x.add(i), 1);
            } else {
                let (i, len) = if self.lower { (0, j) } else { (j + 1, n - j - 1) };
                let sum = inner(len, self.ptr(j, i), self.cs, self.conj, x.add(i), 1);
                *x.add(j) = divide(*x.add(j) - sum);
            }
        }
    }
}
