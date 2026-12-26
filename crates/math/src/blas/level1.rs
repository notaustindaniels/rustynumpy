//! Vector operations (level 1 of `f2c_blas.c`: `?dot`, `?axpy`, `?scal`,
//! `?copy`, `?swap`, `?nrm2`, `?asum`, `i?amax`, `?rot`).
//!
//! A vector is a pointer to its *first* element and a stride in elements, which
//! may be negative (Fortran's convention for negative increments is different:
//! there the pointer is to the element with the lowest address).
//!
//! # Safety
//! All functions need every element they touch to be in bounds and aligned.
//! Vectors that are written must have distinct elements and must not overlap
//! the other operands. Strides of vectors that are only read may be zero.

use super::kernel;
use super::scalar::{BlasScalar, RealScalar};
use super::scratch::Scratch;

/// Elements copied at a time from strided vectors.
const GATHER: usize = 512;

/// Copy a strided vector to contiguous memory.
#[inline]
pub(super) unsafe fn gather<T: BlasScalar>(
    n: usize,
    x: *const T,
    incx: isize,
    conj: bool,
    out: *mut T,
) {
    if T::IS_COMPLEX && conj {
        for i in 0..n {
            out.add(i).write((*x.offset(i as isize * incx)).conj());
        }
    } else if incx == 1 {
        std::ptr::copy_nonoverlapping(x, out, n);
    } else {
        for i in 0..n {
            out.add(i).write(*x.offset(i as isize * incx));
        }
    }
}

/// Copy contiguous memory to a strided vector.
#[inline]
pub(super) unsafe fn scatter<T: BlasScalar>(n: usize, src: *const T, y: *mut T, incy: isize) {
    copy(n, src, 1, y, incy)
}

/// `sum(x[i] * y[i])`, with `x` conjugated if `conj_x`.
///
/// If the imaginary part is inf or NaN, the real part becomes NaN. That is an
/// accident of OpenBLAS, which puts its result together as `re + im * i` with a
/// complex `i`, and so it is what `numpy.dot` returns.
pub unsafe fn dot<T: BlasScalar>(
    n: usize,
    x: *const T,
    incx: isize,
    conj_x: bool,
    y: *const T,
    incy: isize,
) -> T {
    let sum = inner(n, x, incx, conj_x, y, incy);
    if !T::IS_COMPLEX {
        return sum;
    }
    T::from_parts(sum.real() + sum.imag() * T::Real::ZERO, sum.imag())
}

/// [`dot`] with a real part that does not depend on the imaginary part.
pub(super) unsafe fn inner<T: BlasScalar>(
    n: usize,
    x: *const T,
    incx: isize,
    conj_x: bool,
    y: *const T,
    incy: isize,
) -> T {
    let mut sum = T::ZERO;
    if n == 0 {
        return sum;
    }
    let f = kernel::current::<T>().dot;
    if incx == 1 && incy == 1 {
        f(n, &x, conj_x, y, false, &mut sum);
        return sum;
    }
    let space = Scratch::<T>::new(2 * n.min(GATHER));
    let (p, q) = (space.ptr(), space.ptr().add(n.min(GATHER)));
    for i in (0..n).step_by(GATHER) {
        let len = (n - i).min(GATHER);
        let mut x = x.offset(i as isize * incx);
        let mut y = y.offset(i as isize * incy);
        if incx != 1 {
            gather(len, x, incx, false, p);
            x = p;
        }
        if incy != 1 {
            gather(len, y, incy, false, q);
            y = q;
        }
        let mut part = T::ZERO;
        f(len, &x, conj_x, y, false, &mut part);
        sum += part;
    }
    sum
}

/// `sum(x[i] * y[i])`
pub unsafe fn dotu<T: BlasScalar>(
    n: usize,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
) -> T {
    dot(n, x, incx, false, y, incy)
}

/// `sum(conj(x[i]) * y[i])`
pub unsafe fn dotc<T: BlasScalar>(
    n: usize,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
) -> T {
    dot(n, x, incx, true, y, incy)
}

/// `y += alpha * x`. Does nothing if `alpha` is zero, like the reference.
pub unsafe fn axpy<T: BlasScalar>(
    n: usize,
    alpha: T,
    x: *const T,
    incx: isize,
    y: *mut T,
    incy: isize,
) {
    if n == 0 || alpha == T::ZERO {
        return;
    }
    add_scaled(n, alpha, false, x, incx, y, incy)
}

/// `y += alpha * op(x)`, also if `alpha` is zero.
pub(super) unsafe fn add_scaled<T: BlasScalar>(
    n: usize,
    alpha: T,
    conj_x: bool,
    x: *const T,
    incx: isize,
    y: *mut T,
    incy: isize,
) {
    if incy == 1 && (incx == 1 || n >= 16) {
        let f = kernel::current::<T>().axpy[0];
        if incx == 1 {
            return f(n, &alpha, conj_x, &x, y);
        }
        let space = Scratch::<T>::new(n.min(GATHER));
        for i in (0..n).step_by(GATHER) {
            let len = (n - i).min(GATHER);
            gather(len, x.offset(i as isize * incx), incx, false, space.ptr());
            f(len, &alpha, conj_x, &space.ptr().cast_const(), y.add(i));
        }
        return;
    }
    for i in 0..n as isize {
        *y.offset(i * incy) += alpha * (*x.offset(i * incx)).conj_if(conj_x);
    }
}

/// `x *= alpha`. A zero `alpha` multiplies too: NaN and inf give NaN.
///
/// If `alpha` is 1, nothing changes. If one part of a complex `alpha` is zero, only the other
/// one is used, except in contiguous blocks of 128 bytes. This decides about the signs of
/// zeros, and is what OpenBLAS does on CPUs with AVX2: LAPACK looks at the sign of zeros in
/// some places, for example to choose that of a reflector.
pub unsafe fn scal<T: BlasScalar>(n: usize, alpha: T, x: *mut T, incx: isize) {
    if alpha == T::ONE {
        return;
    }
    let zero = T::Real::ZERO;
    if T::IS_COMPLEX && (alpha.imag() == zero || alpha.real() == zero) {
        let whole = if incx == 1 { n - n % (128 / size_of::<T>()) } else { 0 };
        if whole > 0 {
            (kernel::current::<T>().scal)(whole, alpha, x);
        }
        for i in whole as isize..n as isize {
            let p = x.offset(i * incx);
            let v = *p;
            *p = if alpha.imag() == zero {
                v.scale(alpha.real())
            } else {
                T::from_parts(-(alpha.imag() * v.imag()), alpha.imag() * v.real())
            };
        }
        return;
    }
    if incx == 1 {
        return (kernel::current::<T>().scal)(n, alpha, x);
    }
    for i in 0..n as isize {
        *x.offset(i * incx) *= alpha;
    }
}

/// `x *= alpha` for a real `alpha` (`csscal`, `zdscal`).
pub unsafe fn scal_real<T: BlasScalar>(n: usize, alpha: T::Real, x: *mut T, incx: isize) {
    if incx == 1 {
        let numbers = if T::IS_COMPLEX { 2 * n } else { n };
        return (kernel::current::<T>().scal_real)(numbers, alpha, x.cast());
    }
    for i in 0..n as isize {
        let p = x.offset(i * incx);
        *p = (*p).scale(alpha);
    }
}

/// `y = x`
pub unsafe fn copy<T: BlasScalar>(n: usize, x: *const T, incx: isize, y: *mut T, incy: isize) {
    if incx == 1 && incy == 1 {
        return std::ptr::copy_nonoverlapping(x, y, n);
    }
    for i in 0..n as isize {
        y.offset(i * incy).write(*x.offset(i * incx));
    }
}

/// Exchange `x` and `y`.
pub unsafe fn swap<T: BlasScalar>(n: usize, x: *mut T, incx: isize, y: *mut T, incy: isize) {
    if incx == 1 && incy == 1 {
        return std::ptr::swap_nonoverlapping(x, y, n);
    }
    for i in 0..n as isize {
        std::ptr::swap(x.offset(i * incx), y.offset(i * incy));
    }
}

/// `sum(|re| + |im|)`
pub unsafe fn asum<T: BlasScalar>(n: usize, x: *const T, incx: isize) -> T::Real {
    if incx == 1 {
        let numbers = if T::IS_COMPLEX { 2 * n } else { n };
        return (kernel::current::<T>().asum)(numbers, x.cast());
    }
    let mut sum = T::Real::ZERO;
    for i in 0..n as isize {
        sum += (*x.offset(i * incx)).abs1();
    }
    sum
}

/// Euclidean norm, without avoidable overflow or underflow.
///
/// NaN if an element is NaN, else infinite if one is. Vectors whose plain sum
/// of squares overflows or loses precision are summed again after scaling, so
/// the overflow or underflow flag can be raised although the result is fine.
pub unsafe fn nrm2<T: BlasScalar>(n: usize, x: *const T, incx: isize) -> T::Real {
    if n == 0 {
        return T::Real::ZERO;
    }
    if n == 1 && !T::IS_COMPLEX {
        return (*x).abs();
    }
    let sum = inner(n, x, incx, true, x, incx).real();
    // Squares below the normal range have lost at most `n * 2^-1074` together,
    // which does not matter next to this bound.
    let safe = T::Real::MIN_POSITIVE / (T::Real::EPSILON * T::Real::EPSILON);
    if sum >= safe && sum <= T::Real::MAX {
        return sum.sqrt();
    }
    let mut largest = T::Real::ZERO;
    for i in 0..n as isize {
        let v = *x.offset(i * incx);
        for part in [v.real().abs(), v.imag().abs()] {
            // Keeps a NaN once it is there.
            if part > largest || part.is_nan() {
                largest = part;
            }
        }
        if largest.is_nan() {
            return largest;
        }
    }
    if largest == T::Real::ZERO || largest.is_infinite() {
        return largest;
    }
    // Scaling by a power of two is exact. The largest element ends up in
    // [1, 2) or, for subnormal numbers, not far below; both squares are safe.
    let mut up = T::Real::ONE;
    let two = T::Real::from_f64_real(2.0);
    let half = T::Real::from_f64_real(0.5);
    let mut scaled = largest;
    while scaled < T::Real::ONE && up < T::Real::MAX * half {
        scaled *= two;
        up *= two;
    }
    while scaled >= two {
        scaled *= half;
        up *= half;
    }
    let mut sum = T::Real::ZERO;
    let space = Scratch::<T>::new(n.min(GATHER));
    for i in (0..n).step_by(GATHER) {
        let len = (n - i).min(GATHER);
        gather(len, x.offset(i as isize * incx), incx, false, space.ptr());
        scal_real(len, up, space.ptr(), 1);
        sum += inner(len, space.ptr(), 1, true, space.ptr(), 1).real();
    }
    sum.sqrt() / up
}

/// Index of the first element with the largest `|re| + |im|`; 0 if there are
/// no elements.
///
/// As in the reference, NaNs are skipped unless the first element is NaN,
/// which then is the answer.
pub unsafe fn iamax<T: BlasScalar>(n: usize, x: *const T, incx: isize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut best = 0;
    let mut largest = (*x).abs1();
    if largest.is_nan() {
        return 0;
    }
    if incx != 1 {
        for i in 1..n {
            let v = (*x.offset(i as isize * incx)).abs1();
            if v > largest {
                largest = v;
                best = i;
            }
        }
        return best;
    }
    let f = kernel::current::<T>().max_abs1;
    for i in (0..n).step_by(GATHER) {
        let len = (n - i).min(GATHER);
        let top = f(len, x.add(i), largest);
        if top > largest {
            largest = top;
            best = i + find_abs1(len, x.add(i), top);
        }
    }
    best
}

/// Index of the first element whose `abs1` is `value`, which must exist.
unsafe fn find_abs1<T: BlasScalar>(n: usize, x: *const T, value: T::Real) -> usize {
    /// Elements looked at before the first branch, so that LLVM can use vectors.
    const STEP: usize = 16;
    let mut i = 0;
    while i + STEP <= n {
        let mut found = false;
        for j in 0..STEP {
            found |= (*x.add(i + j)).abs1() == value;
        }
        if found {
            break;
        }
        i += STEP;
    }
    (i..n).find(|&j| (*x.add(j)).abs1() == value).unwrap_or(0)
}

/// Plane rotation with real `c` and `s`:
/// `(x, y) = (c * x + s * y, c * y - s * x)` (`drot`, `zdrot`).
pub unsafe fn rot<T: BlasScalar>(
    n: usize,
    x: *mut T,
    incx: isize,
    y: *mut T,
    incy: isize,
    c: T::Real,
    s: T::Real,
) {
    if incx == 1 && incy == 1 {
        let numbers = if T::IS_COMPLEX { 2 * n } else { n };
        return (kernel::current::<T>().rot)(numbers, x.cast(), y.cast(), c, s);
    }
    for i in 0..n as isize {
        let (p, q) = (x.offset(i * incx), y.offset(i * incy));
        let (a, b) = (*p, *q);
        *p = a.scale(c) + b.scale(s);
        *q = b.scale(c) - a.scale(s);
    }
}

/// `C *= beta` for a matrix; a zero `beta` overwrites `C` without reading it.
pub unsafe fn scale_matrix<T: BlasScalar>(
    m: usize,
    n: usize,
    beta: T,
    c: *mut T,
    rs: isize,
    cs: isize,
) {
    if beta == T::ONE {
        return;
    }
    // Go along contiguous lines if there are any.
    let (m, n, rs, cs) = if cs.unsigned_abs() < rs.unsigned_abs() || m == 1 {
        (n, m, cs, rs)
    } else {
        (m, n, rs, cs)
    };
    for j in 0..n as isize {
        scale_vector(m, beta, c.offset(j * cs), rs);
    }
}

/// `y *= beta`; a zero `beta` overwrites `y` without reading it.
pub(super) unsafe fn scale_vector<T: BlasScalar>(n: usize, beta: T, y: *mut T, incy: isize) {
    if beta == T::ZERO {
        for i in 0..n as isize {
            y.offset(i * incy).write(T::ZERO);
        }
    } else if beta != T::ONE {
        scal(n, beta, y, incy);
    }
}
