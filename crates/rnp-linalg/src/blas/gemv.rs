//! Matrix-vector products, `xGEMV`.
//!
//! The order of the additions is that of OpenBLAS's kernels for processors with AVX2
//! (`[sdcz]gemv_[nt]_4.c` and the files `*_microk_haswell-4.c` they include), as are the
//! places of fused operations, so that the results are NumPy's to the last bit. This is the
//! reason for all differences between single and double precision, between contiguous and
//! other vectors, and between the last `m % 4` rows and those before.

use super::gemm::scale;
use super::level1::is_single;
use super::level2::{Op, with_contiguous};
use super::scratch::with_zeros;
use super::simd::{Kernel, Simd, SimdReal};
use crate::scalar::{Real, Scalar};
use crate::view::{Mat, Vct};
use rnp_math::Float;
use std::ops::Range;

/// How many bytes of a column are handled before the next column (`NBMAX`).
const BLOCK: usize = 16 << 10;

/// The operands of `y += alpha * op(A) * x` for an `m` x `n` matrix `A` with contiguous
/// columns.
#[derive(Clone, Copy)]
struct Operands<T> {
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    lda: isize,
    x: *const T,
    incx: isize,
    y: *mut T,
    incy: isize,
}

/// `y = alpha * op(A) * x + beta * y` for an `m` x `n` matrix `A` with contiguous columns that
/// are `lda` elements apart.
///
/// `y` is not read if `beta` is zero, and `A` and `x` are not read if `alpha` is.
///
/// # Safety
/// `a + i + j * lda` for `i < m` and `j < n` must be valid for reads, and so must
/// `x + k * incx` for all columns `k` of `op(A)`. `y + k * incy` must be valid for reads and
/// writes for all of its rows `k`. `y` must not overlap `A` or `x`, and its elements must be
/// distinct.
pub unsafe fn gemv<T: Scalar>(
    op: Op,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    lda: isize,
    x: *const T,
    incx: isize,
    beta: T,
    y: *mut T,
    incy: isize,
) {
    let operands = Operands {
        m,
        n,
        alpha,
        a,
        lda,
        x,
        incx,
        y,
        incy,
    };
    // SAFETY: forwarded.
    unsafe {
        scale(if op == Op::N { m } else { n }, 1, beta, y, incy, 1);
        if m == 0 || n == 0 || alpha == T::zero() {
            return;
        }
        if op == Op::N {
            add_columns(operands);
        } else {
            with_contiguous(m, x, incx, |x| {
                T::Real::dispatch_256(Dots {
                    operands: Operands { x, ..operands },
                    conj: op == Op::C,
                })
            });
        }
    }
}

/// `y += alpha * A * x` (`xgemv_n_4.c`).
///
/// # Safety
/// See [`gemv`].
unsafe fn add_columns<T: Scalar>(operands: Operands<T>) {
    let Operands {
        m,
        n,
        alpha,
        a,
        lda,
        x,
        incx,
        y,
        incy,
    } = operands;
    let whole = m - m % 4;
    // SAFETY: guaranteed by the caller.
    unsafe {
        for start in (0..whole).step_by(BLOCK / size_of::<T>()) {
            let block = Operands {
                m: (whole - start).min(BLOCK / size_of::<T>()),
                a: a.add(start),
                y: y.wrapping_offset(start as isize * incy),
                ..operands
            };
            if !T::COMPLEX && incy == 1 {
                T::Real::dispatch_256(Columns(block));
                continue;
            }
            // Complex kernels multiply the sums by `alpha`, the others the elements of `x`.
            with_zeros(block.m, |sums| {
                T::Real::dispatch_256(Columns(Operands {
                    y: sums.as_mut_ptr(),
                    ..block
                }));
                for (i, &sum) in sums.iter().enumerate() {
                    *block.y.offset(i as isize * incy) +=
                        if T::COMPLEX { alpha * sum } else { sum };
                }
            });
        }
        // There is another loop for small contiguous matrices.
        let in_pairs = !T::COMPLEX && whole == 0 && lda == m as isize && incx == 1;
        for i in whole..m {
            let product = |j: usize| {
                let j = j as isize;
                *a.add(i).offset(j * lda) * *x.offset(j * incx)
            };
            let mut sum = T::zero();
            let fours = if in_pairs { n - n % 4 } else { 0 };
            for j in (0..fours).step_by(4) {
                if m == 1 {
                    sum += product(j) + product(j + 1) + product(j + 2) + product(j + 3);
                } else {
                    sum += product(j) + product(j + 1);
                    sum += product(j + 2) + product(j + 3);
                }
            }
            for j in fours..n {
                sum += product(j);
            }
            *y.offset(i as isize * incy) += alpha * sum;
        }
    }
}

/// Adds the products of columns with elements of `x` to a contiguous `y`, for a multiple of 4
/// rows and at most [`BLOCK`] bytes of each column. `alpha` only counts for real numbers.
struct Columns<T>(Operands<T>);

impl<T: Scalar> Kernel<T::Real> for Columns<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let Operands { n, incx, .. } = self.0;
        let mut j = 0;
        // SAFETY: forwarded; the columns from `j` on exist.
        unsafe {
            if !T::COMPLEX && is_single::<T::Real>() && incx == 1 {
                while n - j >= 8 {
                    self.add::<S, 8>(j);
                    j += 8;
                }
            }
            while n - j >= 4 {
                self.add::<S, 4>(j);
                j += 4;
            }
            if n - j >= 2 && incx == 1 {
                self.add::<S, 2>(j);
                j += 2;
            }
            while j < n {
                self.add::<S, 1>(j);
                j += 1;
            }
        }
    }
}

impl<T: Scalar> Columns<T> {
    /// Adds the products of `C` columns from column `j` on.
    ///
    /// # Safety
    /// As for [`Kernel::run`]; the columns must exist.
    #[inline(always)]
    unsafe fn add<S: Simd<E = T::Real>, const C: usize>(&self, j: usize) {
        let (len, alpha) = (self.0.m * T::PARTS, self.0.alpha.re());
        let y = self.0.y as *mut S::E;
        let mut columns = [core::ptr::null(); C];
        let (mut re, mut im) = ([S::E::ZERO; C], [S::E::ZERO; C]);
        // SAFETY: the caller vouches for the operands.
        unsafe {
            for c in 0..C {
                let j = (j + c) as isize;
                columns[c] = self.0.a.offset(j * self.0.lda).cast();
                let x = *self.0.x.offset(j * self.0.incx);
                (re[c], im[c]) = (x.re(), x.im());
            }
            if T::COMPLEX {
                let (re, im) = (Group(columns, re), Group(columns, im));
                for i in (0..len).step_by(S::N) {
                    let (p, q) = (re.sum::<S>(i, 0, 1), im.sum::<S>(i, 0, 1));
                    // The product of `q` with the imaginary unit is added to `p`.
                    let signs = S::alternate(-S::E::ONE, S::E::ONE);
                    let sum = S::mul_add(S::swap_pairs(q), signs, p);
                    S::store(y.add(i), S::add(S::load(y.add(i)), sum));
                }
            } else if C == 1 || C == 2 && is_single::<T::Real>() {
                let group = Group(columns, re.map(|x| x * alpha));
                let first = len % S::N;
                for i in (0..first).step_by(S::Half::N) {
                    group.add_one_by_one::<S::Half>(i, y);
                }
                for i in (first..len).step_by(S::N) {
                    group.add_one_by_one::<S>(i, y);
                }
            } else if is_single::<T::Real>() {
                let group = Group(columns, re);
                // Rows in front of a multiple of 8 or 16 have their own kernels.
                for i in (0..len % 8).step_by(S::Half::N) {
                    group.add_even_and_odd::<S::Half>(i, alpha, y);
                }
                for i in (len % 8..len % 16).step_by(S::N) {
                    group.add_even_and_odd::<S>(i, alpha, y);
                }
                for i in (len % 16..len).step_by(S::N) {
                    let (sum, old) = (group.sum::<S>(i, 0, 1), S::load(y.add(i)));
                    S::store(y.add(i), S::mul_add(sum, S::splat(alpha), old));
                }
            } else {
                let group = Group(columns, re);
                for i in (0..len).step_by(S::N) {
                    group.add_even_and_odd::<S>(i, alpha, y);
                }
            }
        }
    }
}

/// `C` columns of reals and a factor for each of them. The methods handle one vector of rows,
/// from row `i` on; the CPU must support `S`, and the rows must exist.
struct Group<E, const C: usize>([*const E; C], [E; C]);

impl<E: Real, const C: usize> Group<E, C> {
    /// The sum of the products of every `step`-th column from `first` on.
    #[inline(always)]
    unsafe fn sum<S: Simd<E = E>>(&self, i: usize, first: usize, step: usize) -> S::V {
        // The kernels for single precision add the first product to zero, so that a product
        // of -0 becomes 0. A sum that starts with -0 is as good as one without a start.
        let start = if is_single::<E>() { E::ZERO } else { -E::ZERO };
        // SAFETY: guaranteed by the caller.
        unsafe {
            let mut sum = S::splat(start);
            for c in (first..C).step_by(step) {
                sum = S::mul_add(S::load(self.0[c].add(i)), S::splat(self.1[c]), sum);
            }
            sum
        }
    }

    /// Adds one product after the other to `y`, without fused operations.
    #[inline(always)]
    unsafe fn add_one_by_one<S: Simd<E = E>>(&self, i: usize, y: *mut E) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let mut sum = S::load(y.add(i));
            for c in 0..C {
                let product = S::mul(S::load(self.0[c].add(i)), S::splat(self.1[c]));
                sum = S::add(sum, product);
            }
            S::store(y.add(i), sum);
        }
    }

    /// Adds the products of the even and those of the odd columns separately, and `alpha`
    /// times the sum of both to `y`, with a fused operation for double precision.
    #[inline(always)]
    unsafe fn add_even_and_odd<S: Simd<E = E>>(&self, i: usize, alpha: E, y: *mut E) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let sum = S::add(self.sum::<S>(i, 0, 2), self.sum::<S>(i, 1, 2));
            let (alpha, old) = (S::splat(alpha), S::load(y.add(i)));
            let new = if is_single::<E>() {
                S::add(old, S::mul(sum, alpha))
            } else {
                S::mul_add(sum, alpha, old)
            };
            S::store(y.add(i), new);
        }
    }
}

/// `y += alpha * op(A) * x` for the transposed matrix, conjugated if `conj` is set, and a
/// contiguous `x` (`xgemv_t_4.c`).
struct Dots<T> {
    operands: Operands<T>,
    conj: bool,
}

impl<T: Scalar> Kernel<T::Real> for Dots<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let Operands { m, n, .. } = self.operands;
        let whole = m - m % 4;
        let block = BLOCK / size_of::<T>();
        // SAFETY: forwarded; the rows and columns exist.
        unsafe {
            for start in (0..whole).step_by(block) {
                let rows = start..whole.min(start + block);
                let mut j = 0;
                // OpenBLAS takes four columns at a time, but they do not influence each other.
                while !T::COMPLEX && n - j >= 8 {
                    self.add::<S, 8>(rows.clone(), j, true);
                    j += 8;
                }
                while n - j >= 4 {
                    self.add::<S, 4>(rows.clone(), j, true);
                    j += 4;
                }
                if n - j >= 2 {
                    if T::COMPLEX {
                        self.add::<S, 2>(rows.clone(), j, true);
                    } else {
                        self.add::<S::Half, 2>(rows.clone(), j, false);
                    }
                    j += 2;
                }
                if n - j >= 1 {
                    self.add::<S, 1>(rows, j, T::COMPLEX);
                }
            }
            if whole < m {
                self.add_last_rows::<S>(whole);
            }
        }
    }
}

impl<T: Scalar> Dots<T> {
    /// Adds the products of some rows of `C` columns from column `j` on with `x` to `y`.
    ///
    /// # Safety
    /// As for [`Kernel::run`]; the number of rows must be a multiple of 4, and the rows and
    /// columns must exist.
    #[inline(always)]
    unsafe fn add<S: Simd<E = T::Real>, const C: usize>(
        &self,
        rows: Range<usize>,
        j: usize,
        fused: bool,
    ) {
        let Operands {
            alpha,
            a,
            lda,
            x,
            y,
            incy,
            ..
        } = self.operands;
        let len = rows.len() * T::PARTS;
        // SAFETY: the caller vouches for the operands.
        unsafe {
            let x = x.add(rows.start) as *const S::E;
            let mut columns = [x; C];
            for (c, column) in columns.iter_mut().enumerate() {
                *column = a.add(rows.start).offset((j + c) as isize * lda).cast();
            }
            let add = |sum: S::V, a: S::V, b: S::V| {
                if fused {
                    S::mul_add(a, b, sum)
                } else {
                    S::add(sum, S::mul(a, b))
                }
            };
            // `par` sums a * x, `cross` sums a * swap(x).
            let (mut par, mut cross) = ([S::zero(); C], [S::zero(); C]);
            // Four numbers with single precision only fill the lower half of a vector.
            let first = len % S::N;
            if first > 0 {
                let x = S::load_partial(x, first);
                for c in 0..C {
                    par[c] = add(par[c], S::load_partial(columns[c], first), x);
                }
            }
            for i in (first..len).step_by(S::N) {
                let x = S::load(x.add(i));
                for c in 0..C {
                    let column = S::load(columns[c].add(i));
                    par[c] = add(par[c], column, x);
                    if T::COMPLEX {
                        cross[c] = add(cross[c], column, S::swap_pairs(x));
                    }
                }
            }
            for c in 0..C {
                let y = y.offset((j + c) as isize * incy);
                if T::COMPLEX {
                    // The parts are joined before the numbers of a vector are added.
                    let join = |v: S::V, sign: S::E| {
                        S::sum_pairs(S::mul_add(S::swap_pairs(v), S::splat(sign), v)).0
                    };
                    let one = S::E::ONE;
                    *y += alpha
                        * if self.conj {
                            T::new(join(par[c], one), join(cross[c], -one))
                        } else {
                            T::new(join(par[c], -one), join(cross[c], one))
                        };
                } else {
                    let (sum, alpha, old) = (S::sum(par[c]), alpha.re(), (*y).re());
                    // Except for four sums that are added to a contiguous `y`, this is C code,
                    // which is compiled with fused operations for double precision only.
                    let fused = !is_single::<S::E>() && (C < 4 || incy != 1);
                    *y = T::from_real(if fused {
                        S::mul_add_scalar(sum, alpha, old)
                    } else {
                        old + sum * alpha
                    });
                }
            }
        }
    }

    /// Adds the products of the last one to three rows, from row `start` on.
    ///
    /// # Safety
    /// As for [`Kernel::run`]; the rows must exist.
    #[inline(always)]
    unsafe fn add_last_rows<S: Simd<E = T::Real>>(&self, start: usize) {
        let Operands {
            m,
            n,
            alpha,
            a,
            lda,
            x,
            y,
            incy,
            ..
        } = self.operands;
        // SAFETY: guaranteed by the caller.
        unsafe {
            let add = |sum: T, a: T, b: T| {
                if is_single::<S::E>() || T::COMPLEX {
                    sum + a * b
                } else {
                    T::from_real(S::mul_add_scalar(a.re(), b.re(), sum.re()))
                }
            };
            for j in 0..n as isize {
                let a = |i: usize| (*a.add(start + i).offset(j * lda)).conj_if(self.conj);
                let x = |i: usize| *x.add(start + i);
                let y = y.offset(j * incy);
                let rows = m - start;
                if T::COMPLEX {
                    *y += alpha * (1..rows).fold(a(0) * x(0), |sum, i| add(sum, a(i), x(i)));
                } else if rows == 1 {
                    *y = add(*y, a(0), x(0) * alpha);
                } else {
                    let mut sum = add(a(1) * (x(1) * alpha), a(0), x(0) * alpha);
                    if rows == 3 {
                        sum = add(sum, a(2), x(2) * alpha);
                    }
                    *y += sum;
                }
            }
        }
    }
}

/// `y = alpha * op(A) * x + beta * y`.
#[track_caller]
pub(crate) fn gemv_v<T: Scalar>(
    op: Op,
    alpha: T,
    a: Mat<'_, T>,
    x: Vct<'_, T>,
    beta: T,
    y: Vct<'_, T>,
) {
    let (m, n) = (a.rows(), a.cols());
    let (from, to) = if op == Op::N { (n, m) } else { (m, n) };
    assert!(x.len() == from && y.len() == to, "shape mismatch");
    // SAFETY: the views vouch for all elements. Accesses go through raw pointers,
    // so overlap would change results but not soundness.
    unsafe {
        gemv(
            op,
            m,
            n,
            alpha,
            a.as_ptr(),
            a.ld() as isize,
            x.as_ptr(),
            x.inc() as isize,
            beta,
            y.as_ptr(),
            y.inc() as isize,
        )
    }
}
