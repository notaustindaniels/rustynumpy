//! Machine constants, block sizes, scalar functions, copying, scaling, sorting
//! (`f2c_{s,d,c,z}_lapack.c`: `?lapy2`, `?lapy3`, `?ladiv`, `?lascl`, `?laset`,
//! `?lacpy`, `?lacgv`, `?laswp`, `?lasrt`, `?lamrg`, `?labad`; `f2c_lapack.c`:
//! `ila?lc`, `ila?lr`, `ilaenv`; `f2c_config.c`: `?lamch`), with the norms in
//! [`norm`] and the plane rotations in [`rotation`].

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Uplo, Vector};

pub mod norm;
pub mod rotation;

pub use norm::{Norm, lange, lanhe, lanst, lansy, lassq};
pub use rotation::{Pivot, Sv2, lae2, laev2, lartg, las2, lasr, lasv2, rot};

/// Largest relative rounding error, `2^-53` for `f64`: `dlamch('E')`. This is half
/// of [`RealScalar::EPSILON`], which is [`prec`].
#[inline]
pub fn eps<R: RealScalar>() -> R {
    R::EPSILON * real(0.5)
}

/// Distance from 1 to the next number, `2^-52` for `f64`: `dlamch('P')`.
#[inline]
pub fn prec<R: RealScalar>() -> R {
    R::EPSILON
}

/// Smallest number whose reciprocal does not overflow, the smallest normal
/// number: `dlamch('S')`. Its reciprocal is LAPACK's `bignum`.
#[inline]
pub fn safmin<R: RealScalar>() -> R {
    R::MIN_POSITIVE
}

/// Base of the number system: `dlamch('B')`.
#[inline]
pub fn base<R: RealScalar>() -> R {
    real(2.0)
}

/// A constant of the type `R`.
#[inline(always)]
pub(crate) fn real<R: RealScalar>(v: f64) -> R {
    R::from_f64_real(v)
}

/// Block sizes and crossover points: what `ilaenv` returns for the routines in
/// use. They are the same for all types.
pub mod block {
    /// Columns per block of `geqrf` and `gelqf`.
    pub const QRF: usize = 32;
    /// `geqrf` and `gelqf` leave the last columns to the unblocked code, up to
    /// this many.
    pub const QRF_CROSSOVER: usize = 128;
    /// Reflectors per block in `orgqr`, `orglq` and `orgql`.
    pub const ORG: usize = 32;
    /// `orgqr`, `orglq` and `orgql` treat the last reflectors one by one, up to
    /// this many.
    pub const ORG_CROSSOVER: usize = 128;
    /// Reflectors per block in `ormqr`, `ormlq` and `ormql`.
    pub const ORM: usize = 32;
    /// Columns per block of `gehrd`.
    pub const HRD: usize = 32;
    /// `gehrd` leaves the last columns to the unblocked code, up to this many.
    pub const HRD_CROSSOVER: usize = 128;
    /// Columns per block of `gebrd`.
    pub const BRD: usize = 32;
    /// `gebrd` leaves the last columns to the unblocked code, up to this many.
    pub const BRD_CROSSOVER: usize = 128;
    /// Columns per block of `sytrd` and `hetrd`.
    pub const TRD: usize = 32;
    /// `sytrd` and `hetrd` leave the last columns to the unblocked code, up to
    /// this many.
    pub const TRD_CROSSOVER: usize = 32;
    /// Fewest columns per block that are worth it (`nbmin`).
    pub const MIN: usize = 2;
    /// Largest problem at the bottom of the divide and conquer algorithms
    /// (`smlsiz`).
    pub const SMALL_PROBLEM: usize = 25;

    /// Number of rows from which the SVD of a matrix with `min(m, n)` columns
    /// starts with a QR factorisation (`mnthr`).
    pub fn svd_crossover(min_mn: usize) -> usize {
        (min_mn as f32 * 1.6) as usize
    }
}

/// `sqrt(x^2 + y^2)` without intermediate overflow.
///
/// NaN if one of them is NaN, as in newer versions of LAPACK; `lapack_lite`
/// may lose it.
pub fn lapy2<R: RealScalar>(x: R, y: R) -> R {
    if x.is_nan() {
        return x;
    }
    if y.is_nan() {
        return y;
    }
    let (xabs, yabs) = (x.abs(), y.abs());
    let (w, z) = (RealScalar::max(xabs, yabs), RealScalar::min(xabs, yabs));
    if z == R::ZERO || w > R::MAX {
        return w;
    }
    let q = z / w;
    w * (R::ONE + q * q).sqrt()
}

/// `sqrt(x^2 + y^2 + z^2)` without intermediate overflow; NaN if one of them is
/// NaN.
pub fn lapy3<R: RealScalar>(x: R, y: R, z: R) -> R {
    let (x, y, z) = (x.abs(), y.abs(), z.abs());
    let w = RealScalar::max(x, RealScalar::max(y, z));
    if w == R::ZERO || w > R::MAX {
        return x + y + z;
    }
    let (a, b, c) = (x / w, y / w, z / w);
    w * (a * a + b * b + c * c).sqrt()
}

/// The complex quotient `x / y`; plain division for real types.
///
/// This is the robust algorithm of Baudin and Smith from newer versions of
/// LAPACK, not the simpler one of `lapack_lite`, which loses accuracy when parts
/// of the operands are very large or very small.
pub fn ladiv<T: BlasScalar>(x: T, y: T) -> T {
    if !T::IS_COMPLEX {
        return x / y;
    }
    let (p, q) = ladiv_parts(x.real(), x.imag(), y.real(), y.imag());
    T::from_parts(p, q)
}

/// `(p, q)` with `p + qi = (a + bi) / (c + di)`: `dladiv`.
pub fn ladiv_parts<R: RealScalar>(a: R, b: R, c: R, d: R) -> (R, R) {
    let (half, two) = (real::<R>(0.5), real::<R>(2.0));
    let (mut aa, mut bb, mut cc, mut dd) = (a, b, c, d);
    let ab = RealScalar::max(a.abs(), b.abs());
    let cd = RealScalar::max(c.abs(), d.abs());
    let mut s = R::ONE;
    let eps = eps::<R>();
    let be = two / (eps * eps);
    let large = half * R::MAX;
    let small = safmin::<R>() * two / eps;
    if ab >= large {
        (aa, bb, s) = (half * aa, half * bb, two * s);
    }
    if cd >= large {
        (cc, dd, s) = (half * cc, half * dd, half * s);
    }
    if ab <= small {
        (aa, bb, s) = (aa * be, bb * be, s / be);
    }
    if cd <= small {
        (cc, dd, s) = (cc * be, dd * be, s * be);
    }
    let (p, q) = if d.abs() <= c.abs() {
        ladiv_ordered(aa, bb, cc, dd)
    } else {
        let (p, q) = ladiv_ordered(bb, aa, dd, cc);
        (p, -q)
    };
    (p * s, q * s)
}

/// The quotient for `|d| <= |c|`.
fn ladiv_ordered<R: RealScalar>(a: R, b: R, c: R, d: R) -> (R, R) {
    let r = d / c;
    let t = R::ONE / (c + d * r);
    let part = |a: R, b: R| {
        if r == R::ZERO {
            return (a + d * (b / c)) * t;
        }
        let br = b * r;
        if br == R::ZERO { a * t + (b * t) * r } else { (a + br) * t }
    };
    (part(a, b), part(b, -a))
}

/// Replace the thresholds of a machine with a huge exponent range by their square
/// roots. `f32` and `f64` have no such range, so they stay what they are.
pub fn labad<R: RealScalar>(small: &mut R, large: &mut R) {
    if large.to_f64().log10() > 2000.0 {
        *small = small.sqrt();
        *large = large.sqrt();
    }
}

/// Replace every element by its conjugate.
pub unsafe fn lacgv<T: BlasScalar>(x: Vector<T>) {
    x.conjugate()
}

/// Conjugate all elements of a matrix.
pub unsafe fn conjugate<T: BlasScalar>(a: Mat<T>) {
    if T::IS_COMPLEX {
        let a = along_columns(a);
        for j in 0..a.cols() {
            a.col(j).conjugate();
        }
    }
}

/// The matrix or its transpose, whichever has the shorter distance between
/// neighbours in a column.
#[inline]
fn along_columns<T: Copy>(a: Mat<T>) -> Mat<T> {
    if a.cs().unsigned_abs() < a.rs().unsigned_abs() { a.t() } else { a }
}

/// Set the elements above (`Upper`) or below (`Lower`) the main diagonal, or all
/// elements off the diagonal (`None`), to `off`, and the main diagonal to `diag`.
pub unsafe fn laset<T: BlasScalar>(uplo: Option<Uplo>, off: T, diag: T, a: Mat<T>) {
    if uplo.is_none() {
        return a.fill(off, diag);
    }
    for j in 0..a.cols() {
        for i in triangle_rows(uplo, a.rows(), j) {
            a.set(i, j, if i == j { diag } else { off });
        }
    }
}

/// Copy the upper triangle, the lower triangle or everything (`None`) of `a` to
/// `b`. The triangles include the main diagonal and may be trapezoids.
pub unsafe fn lacpy<T: BlasScalar>(uplo: Option<Uplo>, a: Mat<T>, b: Mat<T>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()), "lacpy: sizes differ");
    if uplo.is_none() {
        return b.copy_from(a);
    }
    for j in 0..a.cols() {
        for i in triangle_rows(uplo, a.rows(), j) {
            b.set(i, j, a.at(i, j));
        }
    }
}

/// Rows that column `j` of a triangle has.
fn triangle_rows(uplo: Option<Uplo>, rows: usize, j: usize) -> std::ops::Range<usize> {
    match uplo {
        None => 0..rows,
        Some(Uplo::Upper) => 0..rows.min(j + 1),
        Some(Uplo::Lower) => j.min(rows)..rows,
    }
}

/// Which elements [`lascl`] multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// All of them (`'G'`).
    General,
    /// The lower triangle (`'L'`).
    Lower,
    /// The upper triangle (`'U'`).
    Upper,
    /// The upper triangle and the first subdiagonal (`'H'`).
    Hessenberg,
}

/// `a *= cto / cfrom` without overflow or underflow of the quotient, as long as
/// the results are representable.
///
/// The band matrices of `?lascl` (`'B'`, `'Q'`, `'Z'`) have no users. A `cfrom` of
/// zero or a NaN in the factors is an error in LAPACK; here the elements become
/// inf or NaN.
pub unsafe fn lascl<T: BlasScalar>(kind: Kind, cfrom: T::Real, cto: T::Real, a: Mat<T>) {
    if a.is_empty() {
        return;
    }
    let smlnum = safmin::<T::Real>();
    let bignum = T::Real::ONE / smlnum;
    let (mut cfromc, mut ctoc) = (cfrom, cto);
    let mut done = false;
    while !done {
        done = true;
        let mul;
        let cfrom1 = cfromc * smlnum;
        if cfrom1 == cfromc {
            // An infinite factor: the result is a zero or a NaN.
            mul = ctoc / cfromc;
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                // Zero or infinite: scaling once is enough.
                mul = ctoc;
            } else if cfrom1.abs() > ctoc.abs() && ctoc != T::Real::ZERO {
                (mul, done) = (smlnum, false);
                cfromc = cfrom1;
            } else if cto1.abs() > cfromc.abs() {
                (mul, done) = (bignum, false);
                ctoc = cto1;
            } else {
                mul = ctoc / cfromc;
                if mul == T::Real::ONE {
                    return;
                }
            }
        }
        // A complex product, which gives a NaN beside an infinite part, as in LAPACK.
        let mul = T::from_real(mul);
        for j in 0..a.cols() {
            let rows = match kind {
                Kind::General => 0..a.rows(),
                Kind::Lower => triangle_rows(Some(Uplo::Lower), a.rows(), j),
                Kind::Upper => triangle_rows(Some(Uplo::Upper), a.rows(), j),
                Kind::Hessenberg => 0..a.rows().min(j + 2),
            };
            let x = a.col(j);
            for i in rows {
                x.set(i, x.at(i) * mul);
            }
        }
    }
}

/// The order in which exchanges, rotations or reflectors are applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direct {
    /// From the first to the last. For reflectors: `H = H(1) H(2) .. H(k)`.
    Forward,
    /// From the last to the first. For reflectors: `H = H(k) .. H(2) H(1)`.
    Backward,
}

/// For every `i` exchange the rows `first + i` and `ipiv[i]` of `a`. `Backward`
/// undoes `Forward`.
pub unsafe fn laswp<T: BlasScalar>(a: Mat<T>, first: usize, ipiv: &[usize], direct: Direct) {
    assert!(
        ipiv.is_empty() || first + ipiv.len() <= a.rows() && ipiv.iter().all(|&p| p < a.rows()),
        "laswp: row out of range"
    );
    if a.cs().unsigned_abs() < a.rs().unsigned_abs() {
        // Rows are contiguous: exchange one after the other.
        let exchange = |i: usize| {
            let (from, to) = (a.row(first + i), a.row(ipiv[i]));
            for j in 0..a.cols() {
                // Both may be the same element.
                std::ptr::swap(from.at_ptr(j), to.at_ptr(j));
            }
        };
        return in_direction(ipiv.len(), direct, exchange);
    }
    for j in 0..a.cols() {
        let col = a.col(j);
        if col.inc() == 1 {
            let p = col.ptr();
            in_direction(ipiv.len(), direct, |i| {
                std::ptr::swap(p.add(first + i), p.add(*ipiv.get_unchecked(i)));
            });
        } else {
            in_direction(ipiv.len(), direct, |i| {
                std::ptr::swap(col.at_ptr(first + i), col.at_ptr(ipiv[i]));
            });
        }
    }
}

/// Call `f` for all numbers below `n`, up or down.
#[inline(always)]
fn in_direction(n: usize, direct: Direct, f: impl FnMut(usize)) {
    match direct {
        Direct::Forward => (0..n).for_each(f),
        Direct::Backward => (0..n).rev().for_each(f),
    }
}

/// Number of columns up to the last one that is not zero: `iladlc`.
pub unsafe fn ilalc<T: BlasScalar>(a: Mat<T>) -> usize {
    ilalr(a.t())
}

/// Number of rows up to the last one that is not zero: `iladlr`.
pub unsafe fn ilalr<T: BlasScalar>(a: Mat<T>) -> usize {
    let (m, n) = (a.rows(), a.cols());
    if m == 0 || n == 0 {
        return 0;
    }
    if a.at(m - 1, 0) != T::ZERO || a.at(m - 1, n - 1) != T::ZERO {
        return m;
    }
    if a.cs().unsigned_abs() < a.rs().unsigned_abs() {
        // Rows are contiguous.
        let nonzero = |i: &usize| {
            let row = a.row(*i);
            (0..n).any(|j| row.at(j) != T::ZERO)
        };
        return (0..m).rev().find(nonzero).map_or(0, |i| i + 1);
    }
    let mut last = 0;
    for j in 0..n {
        let col = a.col(j);
        // Only rows below those known already matter.
        if let Some(i) = (last..m).rev().find(|&i| col.at(i) != T::ZERO) {
            last = i + 1;
        }
    }
    last
}

/// Parts of at most this many elements more than one are sorted by insertion.
const INSERTION_SORT: usize = 20;

/// Sort numbers in increasing order, or in decreasing order.
///
/// Only the algorithm of LAPACK leaves NaN, the numbers around them and zeros of both signs in the
/// order that NumPy returns: with NaN the result is not sorted.
pub fn lasrt<R: RealScalar>(decreasing: bool, d: &mut [R]) {
    if decreasing { quicksort(d, |x, y| x > y) } else { quicksort(d, |x, y| x < y) }
}

/// The number between the two others. With NaN it is one of the three as well.
fn median<R: RealScalar>(first: R, last: R, middle: R) -> R {
    let (min, max) = if first < last { (first, last) } else { (last, first) };
    if middle < min {
        min
    } else if middle < max {
        middle
    } else {
        max
    }
}

/// Hoare's quicksort with the median of three elements; `before` is false for NaN.
fn quicksort<R: RealScalar>(mut d: &mut [R], before: impl Fn(R, R) -> bool + Copy) {
    // The order in which the parts are sorted does not matter. Recursion for the smaller part only
    // limits its depth.
    while d.len() > INSERTION_SORT + 1 {
        let pivot = median(d[0], d[d.len() - 1], d[(d.len() - 1) / 2]);
        // The pivot, or an element that was exchanged, stops both searches inside of `d`.
        let (mut i, mut j) = (0, d.len() - 1);
        loop {
            while before(pivot, d[j]) {
                j -= 1;
            }
            while before(d[i], pivot) {
                i += 1;
            }
            if i >= j {
                break;
            }
            d.swap(i, j);
            i += 1;
            j -= 1;
        }
        let (low, high) = d.split_at_mut(j + 1);
        let (smaller, larger) = if low.len() < high.len() { (low, high) } else { (high, low) };
        quicksort(smaller, before);
        d = larger;
    }
    for i in 1..d.len() {
        for j in (1..=i).rev() {
            if !before(d[j], d[j - 1]) {
                break;
            }
            d.swap(j, j - 1);
        }
    }
}

/// Fill `index` with the permutation that merges the sorted lists `a[..n1]` and
/// `a[n1..]` into one in increasing order: `a[index[0]] <= a[index[1]] <= ..`. For
/// each list the flag tells whether it is in increasing (`true`) or decreasing
/// order.
pub fn lamrg<R: RealScalar>(
    n1: usize,
    a: &[R],
    increasing1: bool,
    increasing2: bool,
    index: &mut [usize],
) {
    let n = a.len();
    assert!(n1 <= n && index.len() == n, "lamrg: lengths do not fit together");
    let n2 = n - n1;
    // The `i`th smallest element of each list.
    let first = |i: usize| if increasing1 { i } else { n1 - 1 - i };
    let second = |i: usize| if increasing2 { n1 + i } else { n - 1 - i };
    let (mut i, mut j) = (0, 0);
    for out in index {
        *out = if j == n2 || (i < n1 && a[first(i)] <= a[second(j)]) {
            i += 1;
            first(i - 1)
        } else {
            j += 1;
            second(j - 1)
        };
    }
}

/// Pointer to `len` elements of work space.
#[inline]
pub(crate) fn space<T: BlasScalar>(work: &mut Vec<T>, len: usize) -> *mut T {
    if work.len() < len {
        work.resize(len, T::ZERO);
    }
    work.as_mut_ptr()
}
