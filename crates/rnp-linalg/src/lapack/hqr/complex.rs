//! The parts of the QR algorithm that are particular to complex matrices, whose Schur
//! form is triangular: `xLAHQR`, `xTREXC`, the shifts of `xLAQR0` and the deflation of
//! `xLAQR3`.
//!
//! These functions are generic over [`Scalar`], but only make sense for complex types.

use super::negligible;
use super::reflect::{Reflection, add_product};
use crate::blas::level1::{factors, rot_complex, scal_v};
use crate::blas::simd::{Kernel, Simd, SimdReal};
use crate::lapack::householder::ladiv;
use crate::lapack::rotations::lartg_complex;
use crate::scalar::{Real, Scalar, fmax, lit};
use crate::view::Mat;
use core::ops::Range;
use rnp_math::{Complex, Float};

/// Converts to the type of eigenvalues, which is the same.
fn complex<T: Scalar>(x: T) -> Complex<T::Real> {
    Complex {
        re: x.re(),
        im: x.im(),
    }
}

/// Principal square root.
pub(super) fn sqrt<T: Scalar>(x: T) -> T {
    let (zero, half) = (T::Real::ZERO, T::Real::HALF);
    let (re, im) = (x.re(), x.im());
    if re == zero && im == zero {
        return T::new(zero, im);
    }
    // Scaling by a power of 4 keeps the magnitude away from overflow and underflow.
    let size = Float::max(Float::abs(re), Float::abs(im));
    let quarter = half * half;
    let (scale, back) = if size > T::Real::MAX * quarter {
        (quarter * quarter, lit(4.0))
    } else if size < T::Real::SAFE_MIN / T::Real::PREC {
        let up = T::Real::TWO.powi(2 * T::Real::MANTISSA_DIGITS as i32);
        (up, T::Real::TWO.powi(-(T::Real::MANTISSA_DIGITS as i32)))
    } else {
        (T::Real::ONE, T::Real::ONE)
    };
    let (re, im) = (re * scale, im * scale);
    let d = Float::hypot(re, im);
    let (p, q) = if re > zero {
        let r = (half * (d + re)).sqrt();
        (r, half * (im / r))
    } else {
        let s = (half * (d - re)).sqrt();
        let r = if re == zero {
            s
        } else {
            Float::abs(half * (im / s))
        };
        (r, Float::copysign(s, im))
    };
    T::new(p * back, q * back)
}

/// A reflection of order 2 that was made from a vector with a real second element, so
/// that `t2 = tau * v2` is real.
struct Step<T: Scalar> {
    tau: T,
    v2: T,
    t2: T::Real,
}

struct Lanes<S: Simd> {
    tau: (S::V, S::V),
    t2: S::V,
    /// `-conj(v2)`.
    v2: (S::V, S::V),
}

impl<S: Simd> Lanes<S> {
    /// For application from the right, or from the left if `left`.
    #[inline(always)]
    unsafe fn new<T: Scalar<Real = S::E>>(r: &Step<T>, left: bool) -> Lanes<S> {
        // SAFETY: the caller runs on a CPU that supports `S`.
        unsafe {
            Lanes {
                tau: factors::<S, T>(r.tau.conj_if(left), false),
                t2: S::splat(r.t2),
                v2: factors::<S, T>(-r.v2.conj_if(!left), false),
            }
        }
    }

    #[inline(always)]
    unsafe fn apply<T: Scalar<Real = S::E>, const FUSED: bool>(
        &self,
        p1: *mut S::E,
        p2: *mut S::E,
    ) {
        // SAFETY: the caller vouches for a vector at each pointer.
        unsafe {
            let (x1, x2) = (S::load(p1), S::load(p2));
            let sum = if FUSED {
                add_product::<S, T, true>(self.tau, x1, S::mul(self.t2, x2))
            } else {
                add_product::<S, T, false>(self.tau, x1, S::mul(self.t2, x2))
            };
            S::store(p1, S::sub(x1, sum));
            S::store(p2, add_product::<S, T, FUSED>(self.v2, sum, x2));
        }
    }
}

#[inline(always)]
unsafe fn right<S: Simd, T: Scalar<Real = S::E>, const FUSED: bool>(
    r: &Step<T>,
    len: usize,
    p1: *mut S::E,
    p2: *mut S::E,
) {
    // SAFETY: the caller vouches for `len` reals at each pointer.
    unsafe {
        let mut i = 0;
        if len >= S::N {
            let lanes = Lanes::<S>::new(r, false);
            while len - i >= S::N {
                lanes.apply::<T, FUSED>(p1.add(i), p2.add(i));
                i += S::N;
            }
        }
        if S::N > T::PARTS && i < len {
            right::<S::Half, T, FUSED>(r, len - i, p1.add(i), p2.add(i))
        }
    }
}

#[inline(always)]
unsafe fn left<S: Simd, T: Scalar<Real = S::E>, const FUSED: bool>(
    r: &Step<T>,
    cols: usize,
    a: *mut S::E,
    ld: usize,
) {
    // SAFETY: the caller vouches for 2 elements in each of `cols` columns.
    unsafe {
        if S::N > T::PARTS {
            return left::<S::Half, T, FUSED>(r, cols, a, ld);
        }
        let lanes = Lanes::<S>::new(r, true);
        for j in 0..cols {
            let p = a.add(j * ld);
            lanes.apply::<T, FUSED>(p, p.add(T::PARTS));
        }
    }
}

/// Part of a single-shift QR sweep of [`lahqr`]. Without `FUSED`, all operations are
/// rounded like in the reference.
struct Sweep<'a, T, const FUSED: bool> {
    h: Mat<'a, T>,
    z: Mat<'a, T>,
    /// The reflections to do; the first one is defined by `start` instead of `H`.
    steps: Range<usize>,
    start: Option<[T; 2]>,
    /// Last row of the active block.
    i: usize,
    /// Rows and columns outside of the active block that take part.
    first: usize,
    end_col: usize,
}

impl<T: Scalar, const FUSED: bool> Kernel<T::Real> for Sweep<'_, T, FUSED> {
    /// The factor of the last reflection.
    type Out = T;

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) -> T {
        let Sweep {
            h,
            z,
            steps,
            start,
            i,
            first,
            end_col,
        } = self;
        let mut start = start;
        let mut last = T::zero();
        for k in steps {
            let given = start.take();
            let [x1, x2] = given.unwrap_or_else(|| [h.at(k, k - 1), h.at(k + 1, k - 1)]);
            let (beta, r) = Reflection::generate([x1, x2, T::zero()]);
            if given.is_none() {
                h.set(k, k - 1, T::from_real(beta));
                h.set(k + 1, k - 1, T::zero());
            }
            last = r.tau;
            let step = Step {
                tau: r.tau,
                v2: r.v2,
                t2: (r.tau * r.v2).re(),
            };
            let rows = h.sub(k, k, 2, end_col - k);
            let columns = h.sub(first, k, (k + 3).min(i + 1) - first, 2);
            let vectors = z.sub(0, k, z.rows(), 2);
            // SAFETY: the views have two rows or two columns.
            unsafe {
                let ld = rows.ld() * T::PARTS;
                left::<S, T, FUSED>(&step, rows.cols(), rows.as_ptr() as *mut S::E, ld);
                for a in [columns, vectors] {
                    let p = a.as_ptr() as *mut S::E;
                    let q = p.wrapping_add(a.ld() * T::PARTS);
                    right::<S, T, FUSED>(&step, a.rows() * T::PARTS, p, q);
                }
            }
        }
        last
    }
}

/// Computes the eigenvalues of the Hessenberg matrix `H` and, if `want_t` is set, its
/// Schur form by the single-shift QR algorithm (`xLAHQR` for complex types).
///
/// See [`lahqr`](super::lahqr) for the parameters.
pub(super) fn lahqr<T: Scalar>(
    want_t: bool,
    h: Mat<'_, T>,
    lo: usize,
    hi: usize,
    w: &mut [Complex<T::Real>],
    z: Mat<'_, T>,
) -> usize {
    let n = h.cols();
    let (zero, one) = (T::zero(), T::one());
    let abs = |x: T::Real| Float::abs(x);
    if hi == lo {
        return 0;
    }
    if hi - lo == 1 {
        w[lo] = complex(h.at(lo, lo));
        return 0;
    }
    // Clear out the trash.
    for j in lo..hi {
        for i in j + 2..(j + 4).min(hi) {
            h.set(i, j, zero);
        }
    }
    // Rows and columns to which transformations are applied.
    let (mut first, mut end_col) = if want_t { (0, n) } else { (lo, hi) };
    // Ensure that subdiagonal elements are real.
    for i in lo + 1..hi {
        let x = h.at(i, i - 1);
        if x.im() != T::Real::ZERO {
            // The redundant normalisation avoids problems with underflow in abs(x).
            let sc = x.div_real(x.abs1());
            let sc = sc.conj().div_real(sc.modulus());
            h.set(i, i - 1, T::from_real(x.modulus()));
            scal_v(sc, h.row_at(i, i, end_col - i));
            scal_v(sc.conj(), h.col_at(first, i, end_col.min(i + 2) - first));
            scal_v(sc.conj(), z.col(i));
        }
    }

    let order = hi - lo;
    let ulp = T::Real::PREC;
    let small = T::Real::SAFE_MIN * (T::Real::from_usize(order) / ulp);
    let limit = 30 * order.max(10);
    let dat1 = lit::<T::Real>(0.75);
    let mut stalled = 0;
    // The active block ends before row `end`.
    let mut end = hi;
    while end > lo {
        let i = end - 1;
        let mut l = lo;
        let mut converged = false;
        for _ in 0..=limit {
            // Look for a single small subdiagonal element.
            let mut k = i;
            while k > l {
                let sub = h.at(k, k - 1);
                if sub.abs1() <= small {
                    break;
                }
                let mut tst = h.at(k - 1, k - 1).abs1() + h.at(k, k).abs1();
                if tst == T::Real::ZERO {
                    if k >= lo + 2 {
                        tst += abs(h.at(k - 1, k - 2).re());
                    }
                    if k + 1 < hi {
                        tst += abs(h.at(k + 1, k).re());
                    }
                }
                if abs(sub.re()) <= ulp * tst && negligible(h, k, small) {
                    break;
                }
                k -= 1;
            }
            l = k;
            if l > lo {
                h.set(l, l - 1, zero);
            }
            if l >= i {
                converged = true;
                break;
            }
            stalled += 1;
            if !want_t {
                first = l;
                end_col = end;
            }
            let shift = if stalled % 20 == 0 {
                // Exceptional shift.
                h.at(i, i) + T::from_real(dat1 * abs(h.at(i, i - 1).re()))
            } else if stalled % 10 == 0 {
                h.at(l, l) + T::from_real(dat1 * abs(h.at(l + 1, l).re()))
            } else {
                wilkinson(h, i)
            };

            // Look for two consecutive small subdiagonal elements.
            let mut m = i - 1;
            let mut v;
            loop {
                let (h11, h22) = (h.at(m, m), h.at(m + 1, m + 1));
                let mut h11s = h11 - shift;
                let mut h21 = h.at(m + 1, m).re();
                let s = h11s.abs1() + abs(h21);
                h11s = h11s.div_real(s);
                h21 /= s;
                v = [h11s, T::from_real(h21)];
                if m == l {
                    break;
                }
                let h10 = h.at(m, m - 1).re();
                if abs(h10) * abs(h21) <= ulp * (h11s.abs1() * (h11.abs1() + h22.abs1())) {
                    break;
                }
                m -= 1;
            }

            // Single-shift QR step.
            let sweep = |steps: Range<usize>, start| {
                // SAFETY: the kernel checks its operands.
                unsafe {
                    if order > FUSED_ORDER {
                        let k = Sweep::<_, true> {
                            h,
                            z,
                            steps,
                            start,
                            i,
                            first,
                            end_col,
                        };
                        T::Real::dispatch(k)
                    } else {
                        let k = Sweep::<_, false> {
                            h,
                            z,
                            steps,
                            start,
                            i,
                            first,
                            end_col,
                        };
                        T::Real::dispatch(k)
                    }
                }
            };
            if m > l {
                // The sweep starts where two consecutive subdiagonal elements are
                // small. Extra scaling keeps the one above it real.
                let tau = sweep(m..m + 1, Some(v));
                let temp = one - tau;
                let temp = temp.div_real(temp.modulus());
                h.set(m + 1, m, h.at(m + 1, m) * temp.conj());
                if m + 2 <= i {
                    h.set(m + 2, m + 1, h.at(m + 2, m + 1) * temp);
                }
                for j in m..=i {
                    if j != m + 1 {
                        scal_v(temp, h.row_at(j, j + 1, end_col - j - 1));
                        scal_v(temp.conj(), h.col_at(first, j, j - first));
                        scal_v(temp.conj(), z.col(j));
                    }
                }
                sweep(m + 1..i, None);
            } else {
                sweep(m..i, Some(v));
            }

            // Ensure that the last subdiagonal element is real.
            let temp = h.at(i, i - 1);
            if temp.im() != T::Real::ZERO {
                let size = temp.modulus();
                h.set(i, i - 1, T::from_real(size));
                let temp = temp.div_real(size);
                scal_v(temp.conj(), h.row_at(i, i + 1, end_col - i - 1));
                scal_v(temp, h.col_at(first, i, i - first));
                scal_v(temp, z.col(i));
            }
        }
        if !converged {
            return end;
        }
        w[i] = complex(h.at(i, i));
        stalled = 0;
        end = l;
    }
    0
}

/// Up to this order, sweeps are rounded like in the reference. The number of sweeps
/// and so the phase of Schur vectors can depend on the last bit.
const FUSED_ORDER: usize = 16;

/// Wilkinson's shift: the eigenvalue of the 2 x 2 block that ends at row `i` which is
/// closer to its last element.
fn wilkinson<T: Scalar>(h: Mat<'_, T>, i: usize) -> T {
    let zero = T::Real::ZERO;
    let t = h.at(i, i);
    let u = sqrt(h.at(i - 1, i)) * sqrt(h.at(i, i - 1));
    let s = u.abs1();
    if s == zero {
        return t;
    }
    let x = (h.at(i - 1, i - 1) - t).mul_real(T::Real::HALF);
    let sx = x.abs1();
    let s = fmax(s, sx);
    let square = |a: T| a * a;
    let mut y = sqrt(square(x.div_real(s)) + square(u.div_real(s))).mul_real(s);
    if sx > zero {
        let p = x.div_real(sx);
        if p.re() * y.re() + p.im() * y.im() < zero {
            y = -y;
        }
    }
    t - u * ladiv(u, x + y)
}

/// The exceptional shifts of `xLAQR0`, which are stored in `w[ks..end]`.
pub(super) fn exceptional_shifts<T: Scalar>(
    h: Mat<'_, T>,
    ks: usize,
    end: usize,
    w: &mut [Complex<T::Real>],
) {
    let mut i = end - 1;
    while i > ks {
        let size = lit::<T::Real>(0.75) * h.at(i, i - 1).abs1();
        let x = complex(h.at(i, i) + T::from_real(size));
        (w[i - 1], w[i]) = (x, x);
        if i < 2 {
            break;
        }
        i -= 2;
    }
}

/// The eigenvalues of the 2 x 2 diagonal block that ends at row `i`.
pub(super) fn last_two<T: Scalar>(h: Mat<'_, T>, i: usize) -> [Complex<T::Real>; 2] {
    let (a, b) = (h.at(i - 1, i - 1), h.at(i - 1, i));
    let (c, d) = (h.at(i, i - 1), h.at(i, i));
    let s = a.abs1() + c.abs1() + b.abs1() + d.abs1();
    let [a, b, c, d] = [a, b, c, d].map(|x| x.div_real(s));
    let tr2 = (a + d).div_real(T::Real::TWO);
    let det = (a - tr2) * (d - tr2) - b * c;
    let root = sqrt(-det);
    [
        complex((tr2 + root).mul_real(s)),
        complex((tr2 - root).mul_real(s)),
    ]
}

/// Moves the diagonal element of the triangular matrix `T` in row `first` to row `last`
/// by unitary similarity transformations, which are also applied to the columns of `Q`
/// (`xTREXC` for complex types).
pub(crate) fn trexc<T: Scalar>(t: Mat<'_, T>, q: Mat<'_, T>, first: usize, last: usize) {
    let n = t.cols();
    let swap = |k: usize| {
        let (t11, t22) = (t.at(k, k), t.at(k + 1, k + 1));
        let (cs, sn, _) = lartg_complex(t.at(k, k + 1), t22 - t11);
        let rest = n - k - 2;
        rot_complex(
            t.row_at(k, k + 2, rest),
            t.row_at(k + 1, k + 2, rest),
            cs,
            sn,
        );
        rot_complex(t.col_at(0, k, k), t.col_at(0, k + 1, k), cs, sn.conj());
        t.set(k, k, t22);
        t.set(k + 1, k + 1, t11);
        rot_complex(q.col(k), q.col(k + 1), cs, sn.conj());
    };
    if first < last {
        (first..last).for_each(swap);
    } else {
        (last..first).rev().for_each(swap);
    }
}

/// Finds the deflatable eigenvalues of the window `T`, a triangular matrix but for its
/// first `failed` rows, below which hangs the spike `s * conj(v[0, :])`, and moves them
/// to the end. Returns the number of the others, after sorting them, and stores all
/// eigenvalues in `w`.
pub(super) fn deflate<T: Scalar>(
    t: Mat<'_, T>,
    v: Mat<'_, T>,
    s: T,
    failed: usize,
    small: T::Real,
    w: &mut [Complex<T::Real>],
) -> usize {
    let jw = t.cols();
    let mut ns = jw;
    let mut front = failed;
    for _ in failed..jw {
        let mut size = t.at(ns - 1, ns - 1).abs1();
        if size == T::Real::ZERO {
            size = s.abs1();
        }
        if s.abs1() * v.at(0, ns - 1).abs1() <= fmax(small, T::Real::PREC * size) {
            ns -= 1;
        } else {
            // Not deflatable: move it out of the way.
            trexc(t, v, ns - 1, front);
            front += 1;
        }
    }
    if ns < jw {
        // Sorting the diagonal improves accuracy for graded matrices.
        for i in failed..ns {
            let mut largest = i;
            for j in i + 1..ns {
                if t.at(j, j).abs1() > t.at(largest, largest).abs1() {
                    largest = j;
                }
            }
            if largest != i {
                trexc(t, v, largest, i);
            }
        }
    }
    for i in failed..jw {
        w[i] = complex(t.at(i, i));
    }
    ns
}
