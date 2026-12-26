//! Vector-vector operations: `xDOT`, `xAXPY`, `xSCAL`, `xNRM2`, `IxAMAX`,
//! `xROT`, `xSWAP`, `xCOPY`.
//!
//! Semantics follow `f2c_blas.c`. The kernels treat a complex vector as twice as
//! many reals: a product `a * x` is `x * [ar, ar, ..] + swap(x) * [-ai, ai, ..]`,
//! which needs no shuffles beyond exchanging neighbours.

use super::simd::{Kernel, Simd, SimdReal};
use crate::scalar::{Real, Scalar};
use crate::view::Vct;
use rnp_math::Float;

/// Whether `E` is `f32`. OpenBLAS's kernels for single and for double precision have been
/// written independently and add in different orders.
pub(super) const fn is_single<E: Real>() -> bool {
    size_of::<E>() == 4
}

/// Factors `(k0, k1)` such that `x * k0 + swap_pairs(x) * k1` is `a * x`, or
/// `a * conj(x)` if `conj` is set. `k1` is meaningless for real types.
#[inline(always)]
pub(crate) unsafe fn factors<S: Simd, T: Scalar<Real = S::E>>(a: T, conj: bool) -> (S::V, S::V) {
    // SAFETY: the caller runs on a CPU that supports `S`.
    unsafe {
        if !T::COMPLEX {
            (S::splat(a.re()), S::zero())
        } else if conj {
            (S::alternate(a.re(), -a.re()), S::splat(a.im()))
        } else {
            (S::splat(a.re()), S::alternate(-a.im(), a.im()))
        }
    }
}

/// `a * x` for the factors of `a`, without fused operations.
#[inline(always)]
pub(crate) unsafe fn mul<S: Simd, T: Scalar<Real = S::E>>(k: (S::V, S::V), x: S::V) -> S::V {
    // SAFETY: the caller runs on a CPU that supports `S`.
    unsafe {
        let product = S::mul(k.0, x);
        if T::COMPLEX {
            S::add(product, S::mul(k.1, S::swap_pairs(x)))
        } else {
            product
        }
    }
}

/// `acc + a * x` for the factors of `a`.
#[inline(always)]
pub(crate) unsafe fn mul_add<S: Simd, T: Scalar<Real = S::E>>(
    k: (S::V, S::V),
    x: S::V,
    acc: S::V,
) -> S::V {
    // SAFETY: the caller runs on a CPU that supports `S`.
    unsafe {
        let acc = S::mul_add(k.0, x, acc);
        if T::COMPLEX {
            S::mul_add(k.1, S::swap_pairs(x), acc)
        } else {
            acc
        }
    }
}

/// The dot product of `n` elements, conjugating `x` if `conj` is set.
///
/// The order of the additions is that of OpenBLAS's kernels for processors with AVX2
/// (`[sdcz]dot.c` and the files `*_microk_haswell-2.c` they include), as are the places of
/// fused operations, so that the result is NumPy's to the last bit.
struct Dot<T> {
    n: usize,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
    conj: bool,
}

impl<T: Scalar> Kernel<T::Real> for Dot<T> {
    type Out = T;

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) -> T {
        let Dot { n, x, y, .. } = self;
        let is_contiguous = self.incx == 1 && self.incy == 1;
        // Four vectors are added at a time.
        let block = 4 * S::N / T::PARTS;
        let whole = if is_contiguous { n - n % block } else { 0 };
        let (from_x, from_y) = (x as *const S::E, y as *const S::E);
        // SAFETY: the caller vouches for `n` elements of both vectors.
        unsafe {
            // `par` sums x * y, `cross` sums x * swap(y).
            let (mut par, mut cross) = ([S::zero(); 4], [S::zero(); 4]);
            for start in (0..whole * T::PARTS).step_by(4 * S::N) {
                for l in 0..4 {
                    let i = start + l * S::N;
                    let (a, b) = (S::load(from_x.add(i)), S::load(from_y.add(i)));
                    par[l] = S::mul_add(a, b, par[l]);
                    if T::COMPLEX {
                        cross[l] = S::mul_add(a, S::swap_pairs(b), cross[l]);
                    }
                }
            }
            if T::COMPLEX {
                let join = |v: [S::V; 4]| S::add(S::add(v[0], v[1]), S::add(v[2], v[3]));
                let (mut rr, mut ii) = S::sum_pairs(join(par));
                let (mut ri, mut ir) = S::sum_pairs(join(cross));
                for i in whole as isize..n as isize {
                    let (a, b) = (*x.offset(i * self.incx), *y.offset(i * self.incy));
                    rr += a.re() * b.re();
                    ii += a.im() * b.im();
                    ri += a.re() * b.im();
                    ir += a.im() * b.re();
                }
                return if self.conj {
                    T::new(rr + ii, ri - ir)
                } else {
                    T::new(rr - ii, ri + ir)
                };
            }
            let halves = par.map(|v| S::fold(v));
            let sum = S::Half::sum(S::Half::add(
                S::Half::add(halves[0], halves[1]),
                S::Half::add(halves[2], halves[3]),
            ));
            let product = |i: usize| {
                let i = i as isize;
                *from_x.offset(i * self.incx) * *from_y.offset(i * self.incy)
            };
            T::from_real(match (is_single::<S::E>(), is_contiguous) {
                // The rest is added with double precision.
                (true, true) => {
                    let rest = (whole..n).fold(0.0, |rest, i| rest + product(i).to_f64());
                    S::E::from_f64(rest + sum.to_f64())
                }
                (true, false) => {
                    let mut sum = 0.0;
                    for i in (1..n).step_by(2) {
                        sum += (product(i - 1) + product(i)).to_f64();
                    }
                    if n % 2 == 1 {
                        sum += product(n - 1).to_f64();
                    }
                    S::E::from_f64(sum)
                }
                (false, true) => (whole..n).fold(sum, |sum, i| sum + product(i)),
                (false, false) => {
                    let (mut even, mut odd) = (S::E::ZERO, S::E::ZERO);
                    let fours = n - n % 4;
                    for i in (0..fours).step_by(4) {
                        even += product(i) + product(i + 2);
                        odd += product(i + 1) + product(i + 3);
                    }
                    (fours..n).fold(even, |sum, i| sum + product(i)) + odd
                }
            })
        }
    }
}

/// `sum(x[i] * y[i])`, conjugating `x` if `conj` is set (`xDOTU`, `xDOTC`).
///
/// If the imaginary part of the sum is infinite or NaN, the real part is NaN: OpenBLAS
/// returns `re + im * _Complex_I`, whose real part is `re + im * 0`.
///
/// # Safety
/// `x + i * incx` and `y + i * incy` must be valid for reads for all `i < n`.
#[inline]
pub unsafe fn dot<T: Scalar>(
    n: usize,
    x: *const T,
    incx: isize,
    y: *const T,
    incy: isize,
    conj: bool,
) -> T {
    let kernel = Dot {
        n,
        x,
        incx,
        y,
        incy,
        conj,
    };
    // SAFETY: forwarded.
    let sum = unsafe { T::Real::dispatch_256(kernel) };
    if T::COMPLEX {
        T::new(sum.re() + sum.im() * T::Real::ZERO, sum.im())
    } else {
        sum
    }
}

/// `y += a * x` for whole vectors, whatever their width.
struct Axpy<T> {
    n: usize,
    a: T,
    x: *const T,
    y: *mut T,
    conj: bool,
}

impl<T: Scalar> Kernel<T::Real> for Axpy<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let (x, y) = (self.x as *const S::E, self.y as *mut S::E);
        // SAFETY: the caller vouches for `n` elements of both vectors.
        unsafe {
            let k = factors::<S, T>(self.a, self.conj);
            for i in (0..self.n * T::PARTS).step_by(S::N) {
                let sum = mul_add::<S, T>(k, S::load(x.add(i)), S::load(y.add(i)));
                S::store(y.add(i), sum);
            }
        }
    }
}

/// `y += a * x`, or `y += a * conj(x)` if `conj` is set.
///
/// Like the reference `xAXPY` it does nothing if `a` is zero.
///
/// # Safety
/// `x + i * incx` must be valid for reads and `y + i * incy` for reads and
/// writes for all `i < n`. The vectors must not partially overlap.
#[inline]
pub unsafe fn axpy<T: Scalar>(
    n: usize,
    a: T,
    x: *const T,
    incx: isize,
    y: *mut T,
    incy: isize,
    conj: bool,
) {
    if a != T::zero() {
        // SAFETY: forwarded.
        unsafe { axpy_any(n, a, x, incx, y, incy, conj) }
    }
}

/// [`axpy`] without an exception for a factor of zero, whose products may be -0 or NaN.
///
/// # Safety
/// See [`axpy`].
#[inline]
pub(super) unsafe fn axpy_any<T: Scalar>(
    n: usize,
    a: T,
    x: *const T,
    incx: isize,
    y: *mut T,
    incy: isize,
    conj: bool,
) {
    // OpenBLAS's kernels for processors with AVX2 use fused operations for whole blocks only.
    let block = 128 / size_of::<T::Real>();
    let whole = if incx == 1 && incy == 1 {
        n - n % block
    } else {
        0
    };
    // SAFETY: forwarded; a block consists of whole vectors.
    unsafe {
        if whole > 0 {
            T::Real::dispatch(Axpy {
                n: whole,
                a,
                x,
                y,
                conj,
            });
        }
        for i in whole as isize..n as isize {
            *y.offset(i * incy) += a * (*x.offset(i * incx)).conj_if(conj);
        }
    }
}

/// `a * x` for a single element of a vector, as OpenBLAS's `zscal.c` calculates it: a part
/// of a complex factor that is zero takes no part. This decides about the signs of zeros,
/// and keeps infinities from becoming NaN.
#[inline(always)]
fn scaled<T: Scalar>(a: T, x: T) -> T {
    let zero = T::Real::ZERO;
    let is_finite = Float::is_finite(x.re()) && Float::is_finite(x.im());
    if !T::COMPLEX {
        a * x
    } else if a == T::zero() && !x.has_nan() {
        T::zero()
    } else if a.re() != zero && a.im() == zero {
        x.mul_real(a.re())
    } else if a.re() == zero && is_finite {
        T::new(-a.im() * x.im(), a.im() * x.re())
    } else {
        a * x
    }
}

/// `x *= a` for `n` contiguous elements.
#[inline(always)]
pub(crate) unsafe fn scal_contiguous<S: Simd, T: Scalar<Real = S::E>>(n: usize, a: T, x: *mut T) {
    // OpenBLAS uses the whole formula for complex numbers, without fused operations, for
    // groups of 128 bytes.
    let group = 128 / size_of::<T>();
    let in_groups = if T::COMPLEX { n - n % group } else { n };
    // SAFETY: the caller vouches for `n` elements at `x`.
    unsafe {
        let k = factors::<S, T>(a, false);
        let (len, p) = (in_groups * T::PARTS, x as *mut S::E);
        let mut i = 0;
        while len - i >= S::N {
            S::store(p.add(i), mul::<S, T>(k, S::load(p.add(i))));
            i += S::N;
        }
        for i in i / T::PARTS..n {
            *x.add(i) = scaled(a, *x.add(i));
        }
    }
}

struct Scal<T> {
    n: usize,
    a: T,
    x: *mut T,
}

impl<T: Scalar> Kernel<T::Real> for Scal<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        // SAFETY: forwarded.
        unsafe { scal_contiguous::<S, T>(self.n, self.a, self.x) }
    }
}

/// `x *= a`.
///
/// # Safety
/// `x + i * incx` must be valid for reads and writes for all `i < n`.
#[inline]
pub unsafe fn scal<T: Scalar>(n: usize, a: T, x: *mut T, incx: isize) {
    if a == T::one() {
        return;
    }
    // SAFETY: forwarded.
    unsafe {
        if n >= 8 && incx == 1 {
            return T::Real::dispatch(Scal { n, a, x });
        }
        for i in 0..n as isize {
            let p = x.offset(i * incx);
            *p = scaled(a, *p);
        }
    }
}

struct Rot<T: Scalar> {
    n: usize,
    x: *mut T,
    incx: isize,
    y: *mut T,
    incy: isize,
    c: T::Real,
    s: T::Real,
}

impl<T: Scalar> Kernel<T::Real> for Rot<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let Rot {
            n,
            x,
            incx,
            y,
            incy,
            c,
            s,
        } = self;
        let whole = if incx == 1 && incy == 1 {
            n - n % (S::N / T::PARTS)
        } else {
            0
        };
        // SAFETY: the caller vouches for `n` elements of both vectors.
        unsafe {
            let (from_x, from_y) = (x as *mut S::E, y as *mut S::E);
            let (vc, vs, minus_vs) = (S::splat(c), S::splat(s), S::splat(-s));
            // OpenBLAS uses fused operations for real vectors only.
            let add = |v: S::V, product: S::V| {
                if T::COMPLEX {
                    S::add(S::mul(vc, v), product)
                } else {
                    S::mul_add(vc, v, product)
                }
            };
            for i in (0..whole * T::PARTS).step_by(S::N) {
                let (a, b) = (S::load(from_x.add(i)), S::load(from_y.add(i)));
                S::store(from_x.add(i), add(a, S::mul(vs, b)));
                S::store(from_y.add(i), add(b, S::mul(minus_vs, a)));
            }
            let add = |v: T, product: T| {
                if T::COMPLEX {
                    v.mul_real(c) + product
                } else {
                    T::from_real(S::mul_add_scalar(c, v.re(), product.re()))
                }
            };
            for i in whole as isize..n as isize {
                let (p, q) = (x.offset(i * incx), y.offset(i * incy));
                let (a, b) = (*p, *q);
                *p = add(a, b.mul_real(s));
                *q = add(b, a.mul_real(-s));
            }
        }
    }
}

/// Applies a real plane rotation: `(x, y) = (c * x + s * y, c * y - s * x)`.
///
/// # Safety
/// `x + i * incx` and `y + i * incy` must be valid for reads and writes for all
/// `i < n`. The vectors must not overlap.
#[inline]
pub unsafe fn rot<T: Scalar>(
    n: usize,
    x: *mut T,
    incx: isize,
    y: *mut T,
    incy: isize,
    c: T::Real,
    s: T::Real,
) {
    let kernel = Rot {
        n,
        x,
        incx,
        y,
        incy,
        c,
        s,
    };
    // SAFETY: forwarded.
    unsafe { T::Real::dispatch(kernel) }
}

struct RotComplex<T: Scalar> {
    n: usize,
    x: *mut T,
    y: *mut T,
    c: T::Real,
    s: T,
}

impl<T: Scalar> Kernel<T::Real> for RotComplex<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        #[inline(always)]
        unsafe fn go<S: Simd, T: Scalar<Real = S::E>>(
            len: usize,
            x: *mut S::E,
            y: *mut S::E,
            c: S::E,
            s: T,
        ) {
            // SAFETY: the caller vouches for `len` reals at `x` and `y`.
            unsafe {
                let vc = S::splat(c);
                let (s1, s2) = (factors::<S, T>(s, false), factors::<S, T>(-s.conj(), false));
                let mut i = 0;
                while len - i >= S::N {
                    let (a, b) = (S::load(x.add(i)), S::load(y.add(i)));
                    S::store(x.add(i), S::add(S::mul(vc, a), mul::<S, T>(s1, b)));
                    S::store(y.add(i), S::add(S::mul(vc, b), mul::<S, T>(s2, a)));
                    i += S::N;
                }
                if S::N > T::PARTS && i < len {
                    go::<S::Half, T>(len - i, x.add(i), y.add(i), c, s)
                }
            }
        }
        // SAFETY: forwarded.
        unsafe {
            let (x, y) = (self.x as *mut S::E, self.y as *mut S::E);
            go::<S, T>(self.n * T::PARTS, x, y, self.c, self.s)
        }
    }
}

/// Applies a plane rotation with a complex sine to two views of equal length:
/// `(x, y) = (c * x + s * y, c * y - conj(s) * x)` (`xROT` for complex types, which belongs to
/// LAPACK and is compiled without fused operations).
#[track_caller]
pub(crate) fn rot_complex<T: Scalar>(x: Vct<'_, T>, y: Vct<'_, T>, c: T::Real, s: T) {
    assert_eq!(x.len(), y.len());
    if x.inc() == 1 && y.inc() == 1 {
        let k = RotComplex {
            n: x.len(),
            x: x.as_ptr(),
            y: y.as_ptr(),
            c,
            s,
        };
        // SAFETY: views are valid for reads and writes.
        return unsafe { T::Real::dispatch(k) };
    }
    for i in 0..x.len() {
        let (a, b) = (x.at(i), y.at(i));
        x.set(i, a.mul_real(c) + s * b);
        y.set(i, b.mul_real(c) - s.conj() * a);
    }
}

struct MaxAbs<T> {
    n: usize,
    x: *const T,
}

impl<T: Scalar> Kernel<T::Real> for MaxAbs<T> {
    type Out = T::Real;

    /// The largest `|re| + |im|`, ignoring NaN.
    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) -> T::Real {
        let (n, x) = (self.n * T::PARTS, self.x as *const S::E);
        // SAFETY: forwarded.
        unsafe {
            let mut m = [S::zero(); 2];
            let mut i = 0;
            let size = |i: usize| {
                let v = S::abs(S::load(x.add(i)));
                if T::COMPLEX {
                    S::add(v, S::swap_pairs(v))
                } else {
                    v
                }
            };
            while n - i >= 2 * S::N {
                m[0] = S::max_of(m[0], size(i));
                m[1] = S::max_of(m[1], size(i + S::N));
                i += 2 * S::N;
            }
            let mut best = S::max_lane(S::max_of(m[0], m[1]));
            while i < n {
                let v = (*(x.add(i) as *const T)).abs1();
                if v > best {
                    best = v;
                }
                i += T::PARTS;
            }
            best
        }
    }
}

/// Index of the first element with the largest `|re| + |im|` (`IxAMAX`, counted
/// from 0). NaN elements are skipped unless the first one is NaN, as in the
/// reference BLAS.
///
/// # Safety
/// `x + i * incx` must be valid for reads for all `i < n`, and `n` positive.
#[inline]
pub unsafe fn iamax<T: Scalar>(n: usize, x: *const T, incx: isize) -> usize {
    // SAFETY: forwarded.
    unsafe {
        let at = |i: usize| (*x.offset(i as isize * incx)).abs1();
        let first = at(0);
        if n >= 16 && incx == 1 && !first.is_nan() {
            let best = T::Real::dispatch(MaxAbs { n, x });
            // The maximum is one of the elements, so this finds it.
            return (0..n).find(|&i| at(i) == best).unwrap_or(0);
        }
        let (mut best, mut index) = (first, 0);
        for i in 1..n {
            let v = at(i);
            if v > best {
                (best, index) = (v, i);
            }
        }
        index
    }
}

/// Euclidean norm of some numbers with an error of hardly more than half a unit in the last
/// place, or `None` if their squares are too large or too small for that.
///
/// OpenBLAS adds the squares in 80-bit arithmetic, or with double precision if the numbers
/// have single precision, so its norms are practically always the same. Reflections depend on
/// the last bit, and with them sometimes even the signs of eigenvectors of small matrices.
#[inline(always)]
fn accurate_norm<R: Real>(x: impl Iterator<Item = R>) -> Option<R> {
    if is_single::<R>() {
        // Squares of any `f32` are exact and in range as `f64`.
        let sum = x.fold(0.0, |sum, v| sum + v.to_f64() * v.to_f64());
        return Some(R::from_f64(sum.sqrt()));
    }
    // The square of a number as an unevaluated sum, by Veltkamp and Dekker.
    let splitter = R::TWO.powi(27) + R::ONE;
    let square = |v: R| {
        let c = splitter * v;
        let hi = c - (c - v);
        let lo = v - hi;
        let p = v * v;
        (p, ((hi * hi - p) + R::TWO * hi * lo) + lo * lo)
    };
    let (hi, lo) = x.fold((R::ZERO, R::ZERO), |(hi, lo), v| {
        let (p, e) = square(v);
        let sum = hi + p;
        let z = sum - hi;
        (sum, lo + ((hi - (sum - z)) + (p - z) + e))
    });
    // Outside of this range errors of products may not be representable.
    if !(hi > R::TWO.powi(-900) && hi < R::TWO.powi(900)) {
        return None;
    }
    let r = hi.sqrt();
    let (p, e) = square(r);
    Some(r + ((hi - p) - e + lo) / (r + r))
}

/// [`nrm2`] for a few numbers that need not be in memory.
#[inline(always)]
pub(crate) fn nrm2_few<R: Real, const N: usize>(x: &[R; N]) -> R {
    // SAFETY: `x` has `N` elements.
    accurate_norm(x.iter().copied()).unwrap_or_else(|| unsafe { nrm2_scaled(N, x.as_ptr(), 1) })
}

/// Euclidean norm (`xNRM2`), computed without undue overflow or underflow.
///
/// # Safety
/// `x + i * incx` must be valid for reads for all `i < n`.
pub unsafe fn nrm2<T: Scalar>(n: usize, x: *const T, incx: isize) -> T::Real {
    let parts = (0..n as isize).flat_map(|i| {
        // SAFETY: forwarded.
        let v = unsafe { *x.offset(i * incx) };
        [v.re(), v.im()].into_iter().take(T::PARTS)
    });
    // SAFETY: forwarded.
    accurate_norm(parts).unwrap_or_else(|| unsafe { nrm2_scaled(n, x, incx) })
}

/// Blue's algorithm as in LAPACK 3.10's `dnrm2.f90` and `dlassq.f90`: tiny, huge
/// and ordinary elements are summed separately with their own scale.
unsafe fn nrm2_scaled<T: Scalar>(n: usize, x: *const T, incx: isize) -> T::Real {
    let b = Blue::<T::Real>::new();
    let (mut small, mut medium, mut big) = (T::Real::ZERO, T::Real::ZERO, T::Real::ZERO);
    for i in 0..n as isize {
        // SAFETY: forwarded.
        let v = unsafe { *x.offset(i * incx) };
        let parts = [v.re(), v.im()];
        for p in &parts[..T::PARTS] {
            let a = Float::abs(*p);
            if a > b.big {
                big += (a * b.big_scale) * (a * b.big_scale);
            } else if a < b.small {
                small += (a * b.small_scale) * (a * b.small_scale);
            } else {
                medium += a * a;
            }
        }
    }
    let one = T::Real::ONE;
    if big > T::Real::ZERO {
        if medium > T::Real::ZERO || medium.is_nan() {
            big += (medium * b.big_scale) * b.big_scale;
        }
        big.sqrt() / b.big_scale
    } else if small > T::Real::ZERO {
        if medium > T::Real::ZERO || medium.is_nan() {
            let medium = medium.sqrt();
            let small = small.sqrt() / b.small_scale;
            let (lo, hi) = if small > medium {
                (medium, small)
            } else {
                (small, medium)
            };
            hi * (one + (lo / hi) * (lo / hi)).sqrt()
        } else {
            small.sqrt() / b.small_scale
        }
    } else {
        medium.sqrt()
    }
}

/// Thresholds and scale factors of Blue's algorithm (`la_constants.f90`).
pub(crate) struct Blue<R> {
    pub small: R,
    pub big: R,
    pub small_scale: R,
    pub big_scale: R,
}

impl<R: Real> Blue<R> {
    pub fn new() -> Blue<R> {
        // For f64: minexponent -1021, maxexponent 1024, digits 53.
        let digits = R::MANTISSA_DIGITS as i32;
        let (min, max) = if digits == 24 {
            (-125, 128)
        } else {
            (-1021, 1024)
        };
        let pow = |e: i32| R::TWO.powi(e);
        Blue {
            // Exponents are divided rounding up, down, down and up.
            small: pow(-((1 - min) / 2)),
            big: pow((max - digits + 1).div_euclid(2)),
            small_scale: pow(-((min - digits).div_euclid(2))),
            big_scale: pow(-((max + digits).div_euclid(2))),
        }
    }
}

/// `sum(x[i] * y[i])` over two views of equal length.
#[track_caller]
pub(crate) fn dotu<T: Scalar>(x: Vct<'_, T>, y: Vct<'_, T>) -> T {
    assert_eq!(x.len(), y.len());
    // SAFETY: views are valid for reads.
    unsafe {
        dot(
            x.len(),
            x.as_ptr(),
            x.inc() as isize,
            y.as_ptr(),
            y.inc() as isize,
            false,
        )
    }
}

/// `sum(conj(x[i]) * y[i])` over two views of equal length.
#[track_caller]
pub(crate) fn dotc<T: Scalar>(x: Vct<'_, T>, y: Vct<'_, T>) -> T {
    assert_eq!(x.len(), y.len());
    // SAFETY: views are valid for reads.
    unsafe {
        dot(
            x.len(),
            x.as_ptr(),
            x.inc() as isize,
            y.as_ptr(),
            y.inc() as isize,
            true,
        )
    }
}

/// `y += a * x` for two views of equal length.
#[track_caller]
pub(crate) fn axpy_v<T: Scalar>(a: T, x: Vct<'_, T>, y: Vct<'_, T>) {
    assert_eq!(x.len(), y.len());
    // SAFETY: views are valid for reads and writes; accesses go through raw
    // pointers, so overlap would change results but not soundness.
    unsafe {
        axpy(
            x.len(),
            a,
            x.as_ptr(),
            x.inc() as isize,
            y.as_ptr(),
            y.inc() as isize,
            false,
        )
    }
}

/// `x *= a`.
pub(crate) fn scal_v<T: Scalar>(a: T, x: Vct<'_, T>) {
    // SAFETY: views are valid for reads and writes.
    unsafe { scal(x.len(), a, x.as_ptr(), x.inc() as isize) }
}

/// `x *= a` for a real factor (`xDSCAL`).
pub(crate) fn scal_real<T: Scalar>(a: T::Real, x: Vct<'_, T>) {
    scal_v(T::from_real(a), x)
}

/// Applies a plane rotation to two views of equal length.
#[track_caller]
pub(crate) fn rot_v<T: Scalar>(x: Vct<'_, T>, y: Vct<'_, T>, c: T::Real, s: T::Real) {
    assert_eq!(x.len(), y.len());
    // SAFETY: views are valid for reads and writes.
    unsafe {
        rot(
            x.len(),
            x.as_ptr(),
            x.inc() as isize,
            y.as_ptr(),
            y.inc() as isize,
            c,
            s,
        )
    }
}

/// Exchanges the contents of two views of equal length (`xSWAP`).
#[track_caller]
pub(crate) fn swap_v<T: Scalar>(x: Vct<'_, T>, y: Vct<'_, T>) {
    assert_eq!(x.len(), y.len());
    let (p, q) = (x.as_ptr(), y.as_ptr());
    let (ip, iq) = (x.inc(), y.inc());
    // SAFETY: `i` is in range for both views.
    unsafe {
        if ip == 1 && iq == 1 {
            for i in 0..x.len() {
                core::ptr::swap(p.add(i), q.add(i));
            }
        } else {
            for i in 0..x.len() {
                core::ptr::swap(p.add(i * ip), q.add(i * iq));
            }
        }
    }
}

/// Index of the first element with the largest `|re| + |im|`.
///
/// # Panics
/// If the view is empty.
#[track_caller]
pub(crate) fn iamax_v<T: Scalar>(x: Vct<'_, T>) -> usize {
    assert!(!x.is_empty());
    // SAFETY: the view is valid for reads and not empty.
    unsafe { iamax(x.len(), x.as_ptr(), x.inc() as isize) }
}

/// Euclidean norm of a view.
pub(crate) fn nrm2_v<T: Scalar>(x: Vct<'_, T>) -> T::Real {
    // SAFETY: the view is valid for reads.
    unsafe { nrm2(x.len(), x.as_ptr(), x.inc() as isize) }
}
