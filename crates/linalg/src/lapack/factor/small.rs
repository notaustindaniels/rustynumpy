//! LU and Cholesky factorisations of matrices with few columns
//! (`f2c_{s,d,c,z}_lapack.c`: `?getf2`, `?potf2`), which round like OpenBLAS.
//!
//! Rounding decides whether a singular matrix such as `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]`
//! is reported as singular, and whether a semidefinite one has a Cholesky factor. To
//! agree with NumPy, the operations are those of OpenBLAS in the same order: both
//! algorithms are left-looking (a column gets all of its updates at once, as
//! products of matrices and vectors), sums are formed before they are
//! subtracted, and products are fused where OpenBLAS does it. That depends on
//! the instruction set, there as here:
//!
//! * Dot products with a row of the matrix, and up to 3 rows at the end of a product, are
//!   C code in OpenBLAS, which gets fused operations from the compiler in the version for
//!   AVX-512 only (the constant `ROWS` below).
//! * The other rows, in multiples of 4, are written with fused operations from AVX2 on
//!   (`BLOCKS`).
//!
//! The results agree to the last bit for a few columns; `tests/k_lapack/rounding.rs` has
//! the sizes. For more columns OpenBLAS has further variants, which are not copied: there
//! the results differ by rounding errors.

use rustynumpy_math::blas::cpu;
use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Vector};

use crate::lapack::util::safmin;

/// `a * b + c`, with one rounding if `FUSED`.
#[inline(always)]
fn add_product<R: RealScalar, const FUSED: bool>(a: R, b: R, c: R) -> R {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// True for `f32`, whose kernels in OpenBLAS differ from those for `f64`.
#[inline(always)]
fn is_single<T: BlasScalar>() -> bool {
    !T::IS_COMPLEX && T::Real::DIGITS < 30
}

/// Four sums of real products that make up a sum of complex ones: `re * re`,
/// `im * im`, `re * im` and `im * re`.
#[derive(Clone, Copy)]
struct Parts<R>([R; 4]);

impl<R: RealScalar> Parts<R> {
    #[inline(always)]
    fn add<T: BlasScalar<Real = R>, const FUSED: bool>(self, a: T, b: T) -> Self {
        let Parts([rr, ii, ri, ir]) = self;
        Parts([
            add_product::<R, FUSED>(a.real(), b.real(), rr),
            add_product::<R, FUSED>(a.imag(), b.imag(), ii),
            add_product::<R, FUSED>(a.real(), b.imag(), ri),
            add_product::<R, FUSED>(a.imag(), b.real(), ir),
        ])
    }
    #[inline(always)]
    fn sum<T: BlasScalar<Real = R>>(self) -> T {
        let Parts([rr, ii, ri, ir]) = self;
        T::from_parts(rr - ii, ri + ir)
    }
}

/// `sum(x[i] * y[i])`, where one of the vectors is a row.
#[inline(always)]
unsafe fn dot<T: BlasScalar, const FUSED: bool>(x: Vector<T>, y: Vector<T>) -> T {
    let n = x.len();
    if T::IS_COMPLEX {
        let mut parts = Parts([T::Real::ZERO; 4]);
        for i in 0..n {
            parts = parts.add::<T, FUSED>(x.at(i), y.at(i));
        }
        return parts.sum();
    }
    let at = |i: usize| (x.at(i).real(), y.at(i).real());
    if is_single::<T>() {
        // Pairs of products, added up in double precision.
        let mut sum = 0.0;
        for i in (0..n & !1).step_by(2) {
            let ((x0, y0), (x1, y1)) = (at(i), at(i + 1));
            sum += add_product::<_, FUSED>(x0, y0, x1 * y1).to_f64();
        }
        if n % 2 == 1 {
            let (p, q) = at(n - 1);
            sum += (p * q).to_f64();
        }
        return T::from_f64(sum);
    }
    // Two sums over pairs of products.
    let (mut even, mut odd) = (T::Real::ZERO, T::Real::ZERO);
    let whole = n & !3;
    for i in (0..whole).step_by(4) {
        let ((x0, y0), (x1, y1), (x2, y2), (x3, y3)) = (at(i), at(i + 1), at(i + 2), at(i + 3));
        even += add_product::<_, FUSED>(x0, y0, x2 * y2);
        odd += add_product::<_, FUSED>(x1, y1, x3 * y3);
    }
    for i in whole..n {
        let (p, q) = at(i);
        even = add_product::<_, FUSED>(p, q, even);
    }
    T::from_real(even + odd)
}

/// `y = y - a * x` for contiguous columns. `ROWS` and `BLOCKS` tell where products are
/// fused, see the top of the file. `gathered` tells that OpenBLAS would find `x` in a
/// row, which changes how it treats the columns after the last group of 4.
#[inline(always)]
unsafe fn subtract_product<T: BlasScalar, const ROWS: bool, const BLOCKS: bool>(
    y: Vector<T>,
    a: Mat<T>,
    x: Vector<T>,
    gathered: bool,
) {
    let (m, n) = (a.rows(), a.cols());
    let single = is_single::<T>();
    if ROWS && single {
        return subtract_chain(y, a, x);
    }
    let whole = m & !3;
    let target = std::slice::from_raw_parts_mut(y.ptr(), whole);
    let pairs = T::IS_COMPLEX || !(single || gathered);
    let mut j = 0;
    while j < n {
        let width = match n - j {
            4.. => 4,
            2 | 3 if pairs => 2,
            _ => 1,
        };
        // Unused columns repeat the first one.
        let used = |k: usize| if k < width { j + k } else { j };
        let [c0, c1, c2, c3] =
            [0, 1, 2, 3].map(|k| std::slice::from_raw_parts(a.col(used(k)).ptr(), whole));
        let [x0, x1, x2, x3] = [0, 1, 2, 3].map(|k| x.at(used(k)));
        if T::IS_COMPLEX {
            for i in 0..whole {
                let mut parts = Parts([T::Real::ZERO; 4]).add::<T, BLOCKS>(c0[i], x0);
                if width > 1 {
                    parts = parts.add::<T, BLOCKS>(c1[i], x1);
                }
                if width > 2 {
                    parts = parts.add::<T, BLOCKS>(c2[i], x2).add::<T, BLOCKS>(c3[i], x3);
                }
                target[i] -= parts.sum();
            }
        } else {
            let add = |a: T, x: T, sum: T| {
                T::from_real(add_product::<_, BLOCKS>(a.real(), x.real(), sum.real()))
            };
            match width {
                1 => (0..whole).for_each(|i| target[i] -= c0[i] * x0),
                2 => (0..whole).for_each(|i| target[i] -= add(c0[i], x0, c1[i] * x1)),
                _ if single => (0..whole).for_each(|i| {
                    target[i] -= add(c2[i], x2, c0[i] * x0) + add(c3[i], x3, c1[i] * x1);
                }),
                _ => (0..whole).for_each(|i| {
                    target[i] -= add(c3[i], x3, add(c2[i], x2, add(c0[i], x0, c1[i] * x1)));
                }),
            }
        }
        j += width;
    }
    for i in whole..m {
        let mut sum = T::ZERO;
        for j in 0..n {
            let (a, x) = (a.at(i, j), x.at(j));
            sum = if T::IS_COMPLEX {
                let re = add_product::<_, ROWS>(a.real(), x.real(), -(a.imag() * x.imag()));
                let im = add_product::<_, ROWS>(a.real(), x.imag(), a.imag() * x.real());
                sum + T::from_parts(re, im)
            } else {
                T::from_real(add_product::<_, ROWS>(a.real(), x.real(), sum.real()))
            };
        }
        y.set(i, y.at(i) - sum);
    }
}

/// [`subtract_product`] for real numbers with one sum per row, from the first column to
/// the last, and fused operations.
#[inline(always)]
unsafe fn subtract_chain<T: BlasScalar>(y: Vector<T>, a: Mat<T>, x: Vector<T>) {
    const CHUNK: usize = 64;
    for start in (0..a.rows()).step_by(CHUNK) {
        let len = CHUNK.min(a.rows() - start);
        let mut sums = [T::ZERO; CHUNK];
        for j in 0..a.cols() {
            let col = std::slice::from_raw_parts(a.at_ptr(start, j), len);
            let x = x.at(j).real();
            for (sum, v) in sums.iter_mut().zip(col) {
                *sum = T::from_real(v.real().mul_add(x, sum.real()));
            }
        }
        let y = std::slice::from_raw_parts_mut(y.at_ptr(start), len);
        for (y, &sum) in y.iter_mut().zip(&sums) {
            *y -= sum;
        }
    }
}

/// Solve `L * x = b` in place, where `L` is the unit lower triangle at the start of `a`:
/// row by row for real numbers, column by column for complex ones.
#[inline(always)]
unsafe fn solve_unit_lower<T: BlasScalar, const FUSED: bool>(a: Mat<T>, x: Vector<T>) {
    let n = x.len();
    if !T::IS_COMPLEX {
        for i in 1..n {
            let sum = dot::<T, FUSED>(a.row(i).sub(0, i), x.sub(0, i));
            x.set(i, x.at(i) - sum);
        }
        return;
    }
    for j in 0..n {
        let v = x.at(j);
        for i in j + 1..n {
            let a = a.at(i, j);
            let re = add_product::<_, FUSED>(a.real(), v.real(), -(a.imag() * v.imag()));
            let im = add_product::<_, FUSED>(a.imag(), v.real(), a.real() * v.imag());
            x.set(i, x.at(i) - T::from_parts(re, im));
        }
    }
}

/// `1 / v`
#[inline(always)]
fn reciprocal<T: BlasScalar>(v: T) -> T {
    let one = T::Real::ONE;
    if !T::IS_COMPLEX {
        return T::from_real(one / v.real());
    }
    let (re, im) = (v.real(), v.imag());
    if re.abs() >= im.abs() {
        let ratio = im / re;
        let d = one / (re * (one + ratio * ratio));
        T::from_parts(d, -ratio * d)
    } else {
        let ratio = re / im;
        let d = one / (im * (one + ratio * ratio));
        T::from_parts(ratio * d, -d)
    }
}

/// Index of the first element with the largest `|re| + |im|`.
#[inline(always)]
unsafe fn pivot<T: BlasScalar>(x: Vector<T>) -> usize {
    /// From this length on `iamax` is worth the call.
    const LONG: usize = 24;
    if x.len() > LONG {
        return x.iamax();
    }
    let (mut best, mut largest) = (0, x.at(0).abs1());
    for i in 1..x.len() {
        let v = x.at(i).abs1();
        if v > largest {
            (best, largest) = (i, v);
        }
    }
    best
}

/// See [`super::getf2`]. The columns must be contiguous.
#[inline(always)]
unsafe fn lu_body<T: BlasScalar, const ROWS: bool, const BLOCKS: bool>(
    a: Mat<T>,
    ipiv: &mut [usize],
) -> usize {
    let (m, n) = (a.rows(), a.cols());
    let mut info = 0;
    for j in 0..n {
        let col = a.col(j);
        let done = j.min(m);
        for i in 0..done {
            std::ptr::swap(col.at_ptr(i), col.at_ptr(ipiv[i]));
        }
        solve_unit_lower::<T, ROWS>(a, col.sub(0, done));
        if j >= m {
            continue;
        }
        let rest = col.from(j);
        subtract_product::<T, ROWS, BLOCKS>(rest, a.sub(j, 0, m - j, j), col.sub(0, j), false);
        let p = pivot(rest);
        ipiv[j] = j + p;
        let d = rest.at(p);
        if d == T::ZERO {
            if info == 0 {
                info = j + 1;
            }
        } else if d.real().abs() >= safmin() || d.imag().abs() >= safmin() {
            if p != 0 {
                for l in 0..=j {
                    std::ptr::swap(a.at_ptr(j, l), a.at_ptr(j + p, l));
                }
            }
            let below = rest.from(1);
            let factor = reciprocal(d);
            for i in 0..below.len() {
                below.set(i, below.at(i) * factor);
            }
        }
    }
    info
}

/// See [`super::potf2`]; the lower triangle. The columns must be contiguous.
#[inline(always)]
unsafe fn cholesky_body<T: BlasScalar, const ROWS: bool, const BLOCKS: bool>(
    a: Mat<T>,
    row: &mut [T],
) -> usize {
    let n = a.order();
    for j in 0..n {
        // Conjugated, for the products of this step.
        for (l, v) in row[..j].iter_mut().enumerate() {
            *v = a.at(j, l).conj();
        }
        let conjugate = Vector::from_slice(&mut row[..j]);
        let d = a.at(j, j).real() - dot::<T, ROWS>(a.row(j).sub(0, j), conjugate).real();
        if d <= T::Real::ZERO {
            a.set(j, j, T::from_real(d));
            return j + 1;
        }
        let d = d.sqrt();
        a.set(j, j, T::from_real(d));
        let below = a.col(j).from(j + 1);
        let left = a.sub(j + 1, 0, n - j - 1, j);
        subtract_product::<T, ROWS, BLOCKS>(below, left, conjugate, true);
        let factor = T::Real::ONE / d;
        for i in 0..below.len() {
            below.set(i, below.at(i).scale(factor));
        }
    }
    0
}

/// Instantiate the algorithms for one instruction set.
macro_rules! instruction_set {
    ($name:ident, $features:literal, $rows:literal, $blocks:literal) => {
        mod $name {
            use rustynumpy_math::blas::{BlasScalar, Mat};

            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            pub unsafe fn lu<T: BlasScalar>(a: Mat<T>, ipiv: &mut [usize]) -> usize {
                super::lu_body::<T, $rows, $blocks>(a, ipiv)
            }
            #[cfg_attr(target_arch = "x86_64", target_feature(enable = $features))]
            pub unsafe fn cholesky<T: BlasScalar>(a: Mat<T>, row: &mut [T]) -> usize {
                super::cholesky_body::<T, $rows, $blocks>(a, row)
            }
        }
    };
}
instruction_set!(base, "sse2", false, false);
#[cfg(target_arch = "x86_64")]
instruction_set!(v3, "avx2,fma", false, true);
#[cfg(target_arch = "x86_64")]
instruction_set!(v4, "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,fma", true, true);

/// See [`super::getf2`]. The columns must be contiguous.
pub unsafe fn lu<T: BlasScalar>(a: Mat<T>, ipiv: &mut [usize]) -> usize {
    match cpu::current() {
        #[cfg(target_arch = "x86_64")]
        cpu::Level::V4 => v4::lu(a, ipiv),
        #[cfg(target_arch = "x86_64")]
        cpu::Level::V3 => v3::lu(a, ipiv),
        _ => base::lu(a, ipiv),
    }
}

/// See [`super::potf2`]: the lower triangle. The columns must be contiguous, and `row`
/// must be as long as a row.
pub unsafe fn cholesky<T: BlasScalar>(a: Mat<T>, row: &mut [T]) -> usize {
    match cpu::current() {
        #[cfg(target_arch = "x86_64")]
        cpu::Level::V4 => v4::cholesky(a, row),
        #[cfg(target_arch = "x86_64")]
        cpu::Level::V3 => v3::cholesky(a, row),
        _ => base::cholesky(a, row),
    }
}
