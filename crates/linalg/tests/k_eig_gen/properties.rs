//! What has to hold for every matrix, whatever the rounding errors.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rustynumpy_linalg::lapack::eig_general::*;
use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar};
use rustynumpy_math::{c64, c128};

use crate::support::*;
use crate::unoptimised;

type C<T> = <T as EigScalar>::Complex;

fn complex<T: EigScalar>(v: T) -> C<T> {
    C::<T>::from_parts(v.real(), v.imag())
}

fn elements<T: BlasScalar>(a: &Dense<T>) -> Vec<T> {
    (0..a.rows * a.cols).map(|p| a.at(p % a.rows, p / a.rows)).collect()
}

/// Check the definition of eigenvalues and of left and right eigenvectors, the lengths of the
/// vectors, and the real component of largest modulus.
#[track_caller]
fn check_eig<T: EigScalar>(a: &Dense<T>, what: &str) -> Geev<T> {
    let n = a.rows;
    let e = geev(n, &mut elements(a), true, true).unwrap_or_else(|e| panic!("{what}: {e:?}"));
    let ca = Dense::from_columns(n, n, &elements(a).into_iter().map(complex).collect::<Vec<_>>());
    let norm = a.max() * (n as f64).sqrt();
    let limit = units::<T>(10 * n + 20) * norm;
    // Left eigenvectors are right ones of the adjoint matrix for the conjugate values.
    let conj: Vec<_> = e.w.iter().map(|w| w.conj()).collect();
    let sides = [(ca.clone(), &e.w, e.right_vectors()), (ca.h(), &conj, e.left_vectors())];
    for (side, (a, w, v)) in sides.into_iter().enumerate() {
        let v = Dense::from_columns(n, n, &v);
        let scaled = v.map(|_, j, x| x * w[j]);
        assert_near(&a.times(&v), &scaled, limit, || format!("{what}, side {side}"));
        for j in 0..n {
            let sizes: Vec<f64> = (0..n).map(|i| v.at(i, j).abs().to_f64()).collect();
            let length = sizes.iter().map(|s| s * s).sum::<f64>().sqrt();
            assert!((length - 1.0).abs() <= units::<T>(n + 8), "{what}: length {length}");
            let max = sizes.iter().fold(0.0f64, |m, &s| m.max(s));
            let real = (0..n).any(|i| {
                sizes[i] >= max * (1.0 - units::<T>(8)) && v.at(i, j).imag() == T::Real::ZERO
            });
            assert!(real, "{what}: the largest component of vector {j} is not real");
        }
    }
    if !T::IS_COMPLEX {
        let mut i = 0;
        while i < n {
            if e.w[i].imag() != T::Real::ZERO {
                assert!(e.w[i].imag() > T::Real::ZERO && e.w[i + 1] == e.w[i].conj(), "{what}");
                i += 1;
            }
            i += 1;
        }
    }
    e
}

#[test]
fn definition_for_random_matrices() {
    fn run<T: EigScalar>() {
        let mut rng = Rng(1);
        let sizes: &[usize] = if cfg!(miri) {
            &[1, 2, 3, 5]
        } else if unoptimised() {
            &[1, 2, 3, 4, 5, 7, 10, 16, 25, 33, 49, 60, 75, 76, 80, 130, 150]
        } else {
            &[1, 2, 3, 4, 5, 7, 10, 16, 25, 33, 49, 60, 75, 76, 80, 130, 150, 200, 300, 600]
        };
        for &n in sizes {
            let a = Dense::<T>::random(n, n, &mut rng);
            check_eig(&a, &format!("random of order {n}"));
        }
    }
    for_each_type!(run);
}

#[test]
fn definition_for_special_matrices() {
    fn run<T: EigScalar>() {
        let r = |v: f64| T::from_f64(v);
        let mut rng = Rng(2);
        let sizes: &[usize] = if cfg!(miri) { &[3] } else { &[2, 3, 6, 13, 40, 90] };
        for &n in sizes {
            let check = |name: &str, f: &mut dyn FnMut(usize, usize) -> T| {
                check_eig(&Dense::new(n, n, f), &format!("{name} of order {n}"))
            };
            check("zero", &mut |_, _| T::ZERO);
            check("ones", &mut |_, _| T::ONE);
            check("jordan", &mut |i, j| r(f64::from(i == j) * 2.0 + f64::from(i + 1 == j)));
            check("lower jordan", &mut |i, j| r(f64::from(i == j) - f64::from(i == j + 1)));
            check("cyclic", &mut |i, j| r(f64::from(i == (j + 1) % n)));
            check("skew", &mut |i, j| r((i as f64 - j as f64).signum()));
            check("few values", &mut |_, _| r((rng.next() % 3) as f64 - 1.0));
            check("sparse", &mut |_, _| if rng.next() % 5 == 0 { rng.scalar() } else { T::ZERO });
            check("rank one", &mut |i, j| r((i + 1) as f64 / (j + 1) as f64));
            check("toeplitz", &mut |i, j| {
                r(match i as isize - j as isize {
                    0 => 2.0,
                    1 => -1.0,
                    -1 => 3.0,
                    _ => 0.0,
                })
            });
            check("clustered", &mut |i, j| {
                let v: T = rng.scalar();
                v * r(1e-4) + r(if i == j { (i / 4) as f64 } else { 0.0 })
            });
            check("almost triangular", &mut |i, j| {
                let v: T = rng.scalar();
                if i > j { v * r(1e-6) } else { v }
            });
        }
    }
    for_each_type!(run);
}

/// Balancing has to find small eigenvalues of badly scaled matrices: a similarity
/// transformation with powers of two does not change them.
#[test]
fn balancing_keeps_small_eigenvalues() {
    fn run<T: EigScalar>() {
        let mut rng = Rng(3);
        let sizes: &[usize] = if cfg!(miri) { &[4] } else { &[2, 4, 9, 30, 80] };
        for &n in sizes {
            let a = Dense::<T>::random(n, n, &mut rng);
            let f: Vec<i32> = (0..n).map(|_| (rng.next() % 40) as i32 - 20).collect();
            let b = a.map(|i, j, v| v * T::from_f64(2f64.powi(f[i] - f[j])));
            let values = |a: &Dense<T>| geev(n, &mut elements(a), false, false).unwrap().w;
            // The condition numbers of these matrices are moderate.
            let limits = vec![units::<T>(400 * n) * a.max(); n];
            crate::golden_geev::assert_same_set(&values(&b), &values(&a), &limits, "scaled");
        }
    }
    for_each_type!(run);
}

/// The largest and smallest elements that are possible.
#[test]
fn limits_of_the_number_range() {
    fn run<T: EigScalar>() {
        let mut rng = Rng(4);
        let (tiny, max) = (T::Real::MIN_POSITIVE, T::Real::MAX);
        let sizes: &[usize] = if cfg!(miri) { &[3] } else { &[1, 2, 5, 12, 78] };
        for &n in sizes {
            let a = Dense::<T>::random(n, n, &mut rng);
            let eigenvalues = |a: &Dense<T>| geev(n, &mut elements(a), false, false).unwrap().w;
            let want = eigenvalues(&a);
            for exponent in [-1, 1] {
                // The factor is a power of two, and the elements keep all their digits.
                let one = T::Real::ONE;
                let two = one + one;
                let factor = if exponent < 0 {
                    tiny * T::Real::from_usize(1 << 24)
                } else {
                    let largest = (max / T::Real::from_usize(1 << 10)).to_f64();
                    two.powi(largest.log2().floor() as i32)
                };
                let e = check_scaled(&a, factor);
                let got: Vec<_> = e.w.iter().map(|w| w.unscale(factor)).collect();
                let limits = vec![units::<T>(400 * n) * a.max(); n];
                crate::golden_geev::assert_same_set(&got, &want, &limits, "extreme");
            }
        }
        // Subnormal numbers.
        let a = Dense::<T>::random(4, 4, &mut rng).map(|_, _, v| v.scale(tiny));
        let e = geev(4, &mut elements(&a), true, true).unwrap();
        assert!(e.w.iter().all(|w| w.is_finite()));
        assert!(e.vr.iter().chain(&e.vl).all(|v| v.is_finite()));
    }
    fn check_scaled<T: EigScalar>(a: &Dense<T>, factor: T::Real) -> Geev<T> {
        let n = a.rows;
        let a = a.map(|_, _, v| v.scale(factor));
        let e = geev(n, &mut elements(&a), true, true).unwrap();
        // Eigenvectors do not depend on the factor.
        let v = Dense::from_columns(n, n, &e.right_vectors());
        let limit = units::<T>(40 * n + 40) * a.unscaled(factor).max();
        let unit: Vec<_> = elements(&a).into_iter().map(|v| complex(v.unscale(factor))).collect();
        let av = Dense::from_columns(n, n, &unit).times(&v);
        let vw = v.map(|_, j, x| x * e.w[j].unscale(factor));
        assert_near(&av, &vw, limit, || format!("order {n} times {factor:?}"));
        e
    }
    trait Unscaled {
        type Real;
        fn unscaled(&self, by: Self::Real) -> Self;
    }
    impl<T: EigScalar> Unscaled for Dense<T> {
        type Real = T::Real;
        fn unscaled(&self, by: T::Real) -> Self {
            self.map(|_, _, v| v.unscale(by))
        }
    }
    for_each_type!(run);

    // The modulus of an element may overflow although the element does not.
    fn overflow<T: EigScalar>() {
        let big = T::Real::MAX.unscale_by(1.5);
        let v = T::from_parts(big, big);
        let e = geev(2, &mut [v, T::ZERO, T::ONE, v.unscale(T::Real::from_usize(4))], true, true);
        let e = e.unwrap();
        for (got, want) in e.w.iter().zip([v, v.unscale(T::Real::from_usize(4))]) {
            let d = (got.unscale(big) - complex(want.unscale(big))).abs().to_f64();
            assert!(d <= units::<T>(8), "{got:?} instead of {want:?}");
        }
    }
    trait UnscaleBy {
        fn unscale_by(self, by: f64) -> Self;
    }
    impl<R: RealScalar> UnscaleBy for R {
        fn unscale_by(self, by: f64) -> Self {
            self / R::from_f64_real(by)
        }
    }
    overflow::<c64>();
    overflow::<c128>();
}

#[test]
fn sizes_zero_and_one() {
    fn run<T: EigScalar>() {
        for (left, right) in [(false, false), (true, false), (false, true), (true, true)] {
            let e = geev::<T>(0, &mut [], left, right).unwrap();
            assert!(e.w.is_empty() && e.vl.is_empty() && e.vr.is_empty());
            let v = Rng(5).scalar::<T>();
            let e = geev(1, &mut [v], left, right).unwrap();
            assert_eq!(e.w, [complex(v)]);
            assert_eq!(e.vl, vec![T::ONE; usize::from(left)]);
            assert_eq!(e.vr, vec![T::ONE; usize::from(right)]);
            assert_eq!(e.right_vectors(), vec![C::<T>::ONE; usize::from(right)]);
        }
    }
    for_each_type!(run);
}

/// Which vectors are wanted changes neither them nor the eigenvalues.
#[test]
fn wanted_results() {
    fn run<T: EigScalar>() {
        for n in if cfg!(miri) { vec![4] } else { vec![2, 5, 20, 77] } {
            let a = elements(&Dense::<T>::random(n, n, &mut Rng(6)));
            let call = |left, right| geev(n, &mut a.clone(), left, right).unwrap();
            let all = call(true, true);
            let (left, right) = (call(true, false), call(false, true));
            assert!(left.vr.is_empty() && right.vl.is_empty());
            if cfg!(miri) {
                // Miri adds random errors to `hypot`: no two results are the same.
                continue;
            }
            assert_eq!((&left.w, &left.vl), (&all.w, &all.vl));
            assert_eq!((&right.w, &right.vr), (&all.w, &all.vr));
        }
    }
    for_each_type!(run);
}

#[test]
fn packed_eigenvectors() {
    let c = c128::new;
    let w = [c(1.0, 0.0), c(2.0, 3.0), c(2.0, -3.0)];
    let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 9.0];
    let out: Vec<c128> = unpack_eigenvectors(&w, &v);
    let want = [
        [c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0)],
        [c(4.0, 7.0), c(5.0, 0.0), c(6.0, 9.0)],
        [c(4.0, -7.0), c(5.0, -0.0), c(6.0, -9.0)],
    ];
    assert_eq!(out, want.concat());
    // The zero in the conjugate vector is negative, as in NumPy.
    assert!(out[4].im.is_sign_positive() && out[7].im.is_sign_negative());
    assert_eq!(unpack_eigenvectors::<f64>(&w, &[]), []);
    // Complex vectors are complete.
    let v = [c(1.0, 2.0), c(3.0, 4.0), c(5.0, 6.0), c(7.0, 8.0)];
    assert_eq!(unpack_eigenvectors::<c128>(&w[1..], &v), v);
    assert!(catch_unwind(|| unpack_eigenvectors(&w, &[1.0; 8])).is_err());
}

/// NumPy raises an error before it gets here, but nothing may hang or crash.
#[test]
fn not_finite() {
    fn run<T: EigScalar>() {
        let bad = [T::Real::NAN, T::Real::INFINITY, -T::Real::INFINITY].map(T::from_real);
        for n in if cfg!(miri) { vec![1, 3] } else { vec![1, 2, 3, 10, 48, 49, 77, 150] } {
            for (k, v) in bad.into_iter().enumerate() {
                let mut a = Dense::<T>::random(n, n, &mut Rng(7));
                a.set(n / 2, (n + k) / 3 % n, v);
                let e = geev(n, &mut elements(&a), true, true).unwrap_err();
                assert_eq!(e.info, GeevError::<C<T>>::NOT_FINITE);
                assert!(e.w.len() == n && e.w.iter().all(|w| w.is_nan()));
            }
        }
        // The steps themselves give up after a number of iterations.
        for n in if cfg!(miri) { vec![3] } else { vec![2, 3, 5, 12, 49] } {
            for (k, v) in bad.into_iter().enumerate().take(if cfg!(miri) { 1 } else { 3 }) {
                let mut h = Dense::<T>::random(n, n, &mut Rng(8));
                h.set((n + k) / 3, n / 2, v);
                h.set(n - 1, n - 2, v);
                h = h.map(|i, j, v| if i > j + 1 { T::ZERO } else { v });
                let original = h.clone();
                let mut w = vec![C::<T>::ZERO; n];
                let mut z = Dense::eye(n, n);
                // SAFETY: the views belong to different live matrices.
                unsafe {
                    let info = lahqr(true, h.mat(), 0, n, &mut w, Some(z.mat()));
                    assert!(info <= n);
                    // It takes very many iterations before all attempts have failed.
                    if n == 3 && !cfg!(miri) || n == 49 && !unoptimised() {
                        let info = hseqr(true, original.clone().mat(), 0, n, &mut w, Some(z.mat()));
                        assert!(info <= n);
                    }
                    trevc(Select::All, h.mat(), Some(z.mat()), None);
                    trexc(h.mat(), Some(z.mat()), 0, n - 1);
                    trexc(h.mat(), Some(z.mat()), n - 1, 0);
                    gebal(true, true, original.clone().mat());
                }
            }
        }
    }
    for_each_type!(run);
}

/// Blocks of one and two rows that consist of such numbers, in each place.
#[test]
fn not_finite_blocks() {
    fn run<T: EigScalar>() {
        // These are iterated until the limit, which takes long for large matrices.
        let n = if cfg!(miri) || unoptimised() { 20 } else { 80 };
        let nan = T::from_real(T::Real::NAN);
        for at in if cfg!(miri) { vec![0] } else { vec![0, 1, 2, n / 2, n - 2, n - 1] } {
            for pair in if cfg!(miri) { vec![false] } else { vec![false, true] } {
                let h = Dense::<T>::random(n, n, &mut Rng(13)).map(|i, j, v| match () {
                    _ if i == at && j == at => nan,
                    _ if i > j && !(pair && i == j + 1 && (i == at || j == at)) => T::ZERO,
                    _ => v,
                });
                for recursive in [true, false] {
                    let (mut h, mut z) = (h.clone(), Dense::eye(n, n));
                    let mut w = vec![C::<T>::ZERO; n];
                    // SAFETY: the views belong to different live matrices.
                    let info =
                        unsafe { laqr0(true, h.mat(), 0, n, &mut w, Some(z.mat()), recursive) };
                    assert!(info <= n);
                    if !pair {
                        assert!(info == 0 && w[at].is_nan(), "{at}: {info}");
                        assert_eq!(w.iter().filter(|w| w.is_nan()).count(), 1);
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

/// NumPy is not the only one who can call this with too few elements.
#[test]
fn wrong_dimensions() {
    fn panics<R>(f: impl FnOnce() -> R) -> bool {
        catch_unwind(AssertUnwindSafe(f)).is_err()
    }
    assert!(panics(|| geev(3, &mut [1.0; 8], false, false)));
    assert!(panics(|| geev(usize::MAX, &mut [1.0; 1], false, false)));
    assert!(panics(|| geev(0, &mut [1.0; 1], false, false)));
    let zeros = [[0.0; 2]; 2];
    for order in [0, 3] {
        assert!(panics(|| laln2(false, order, false, 0.0, [1.0; 4], zeros, 0.0, 0.0)));
        assert!(panics(|| lasy2(order, 1, zeros, zeros, zeros)));
        assert!(panics(|| lasy2(2, order, zeros, zeros, zeros)));
    }
    let mut h = Dense::<f64>::eye(4, 4);
    let mut z = Dense::<f64>::eye(4, 3);
    let mut w = [c128::new(0.0, 0.0); 4];
    let (h, z) = (h.mat(), z.mat());
    // SAFETY: the sizes are checked before anything is read or written.
    unsafe {
        assert!(panics(|| hseqr(true, h, 0, 5, &mut w, None)));
        assert!(panics(|| hseqr(true, h, 2, 2, &mut w, None)));
        assert!(panics(|| hseqr(true, h, 0, 4, &mut w[..3], None)));
        assert!(panics(|| lahqr(true, h, 0, 4, &mut w, Some(z))));
        assert!(panics(|| laqr0(true, h, 0, 4, &mut w, Some(z), true)));
        assert!(panics(|| laqr3(true, h, 0, 5, 2, None, &mut w, true)));
        assert!(panics(|| laqr5(true, h, 0, 5, &mut w[..2], None)));
        assert!(panics(|| gehrd(h, 0, 4, &mut [0.0; 4])));
        assert!(panics(|| orghr(h, 1, 1, &[0.0; 3])));
        assert!(panics(|| trevc(Select::All, h, Some(z), None)));
        assert!(panics(|| trevc(Select::Some(&[true]), h, None, None)));
        assert!(panics(|| trexc(h, None, 0, 4)));
        assert!(panics(|| trexc(h, Some(z), 0, 1)));
        assert!(panics(|| laqr1(h, w[0], w[1], &mut [0.0; 4])));
    }
}

fn hessenberg<T: BlasScalar>(n: usize, rng: &mut Rng) -> Dense<T> {
    Dense::random(n, n, rng).map(|i, j, v| if i > j + 1 { T::ZERO } else { v })
}

/// Whether `t` is a Schur form with these eigenvalues.
#[track_caller]
fn check_schur<T: EigScalar>(t: &Dense<T>, w: &[C<T>], what: &str) {
    let mut j = 0;
    while j < t.rows {
        let pair = j + 1 < t.rows && t.at(j + 1, j) != T::ZERO;
        for i in j + 1 + usize::from(pair)..t.rows {
            assert!(t.at(i, j) == T::ZERO, "{what}: element ({i}, {j}) below the diagonal");
        }
        if pair {
            assert!(!T::IS_COMPLEX, "{what}: element below the diagonal");
            let (b, c) = (t.at(j, j + 1).real(), t.at(j + 1, j).real());
            assert!(t.at(j, j) == t.at(j + 1, j + 1) && b * c < T::Real::ZERO, "{what}: block");
            let im = b.abs().sqrt() * c.abs().sqrt();
            assert_eq!(w[j], C::<T>::from_parts(t.at(j, j).real(), im), "{what}");
            assert_eq!(w[j + 1], w[j].conj(), "{what}");
        } else {
            assert_eq!(w[j], complex(t.at(j, j)), "{what}");
        }
        j += 1 + usize::from(pair);
    }
}

/// The algorithm for large matrices also has to work for smaller ones, for a part of a
/// matrix, and with any contents below the subdiagonal.
#[test]
fn multishift_algorithm() {
    fn run<T: EigScalar>() {
        let mut rng = Rng(9);
        let cases: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(16, 0, 16)]
        } else {
            &[(16, 0, 16), (17, 3, 15), (30, 0, 30), (60, 5, 58), (80, 0, 80), (120, 0, 120)]
        };
        for &(n, ilo, ihi) in cases {
            let a = hessenberg::<T>(n, &mut rng)
                .map(|i, j, v| if i > j && (j < ilo || i >= ihi) { T::ZERO } else { v });
            for recursive in if cfg!(miri) { vec![true] } else { vec![true, false] } {
                let what = format!("order {n}, {ilo}..{ihi}, recursive: {recursive}");
                let mut h = a.clone();
                let mut z = Dense::eye(n, n);
                let mut w: Vec<_> = (0..n).map(|i| complex(a.at(i, i))).collect();
                // SAFETY: the views belong to different live matrices.
                let info =
                    unsafe { laqr0(true, h.mat(), ilo, ihi, &mut w, Some(z.mat()), recursive) };
                assert_eq!(info, 0, "{what}");
                check_schur(&h, &w, &what);
                let limit = units::<T>(20 * n);
                assert_near(&z.times(&h).times(&z.h()), &a, limit * a.max(), || what.clone());
                assert_near(&z.h().times(&z), &Dense::eye(n, n), limit, || what.clone());
            }
            if cfg!(miri) {
                // Slow, and Miri adds random errors to `hypot`: no two results are the same.
                continue;
            }
            // Only eigenvalues, with reflectors left below the subdiagonal.
            let trash = a.map(|i, j, v| {
                if i > j + 1 && (ilo..ihi).contains(&j) && i < ihi { rng.scalar() } else { v }
            });
            let mut both = Vec::new();
            for start in [&a, &trash] {
                let mut w = vec![C::<T>::ZERO; n];
                let mut h = start.clone();
                // SAFETY: as above.
                assert_eq!(0, unsafe { hseqr(false, h.mat(), ilo, ihi, &mut w, None) });
                h.check_padding();
                both.push(w);
            }
            assert_eq!(both[0], both[1]);
            for wantt in [false, true] {
                let mut results = Vec::new();
                for start in [&a, &trash] {
                    let (mut h, mut z) = (start.clone(), Dense::eye(n, n));
                    let mut w = vec![C::<T>::ZERO; n];
                    // SAFETY: as above.
                    unsafe {
                        assert_eq!(0, hseqr(wantt, h.mat(), ilo, ihi, &mut w, Some(z.mat())));
                    }
                    results.push((w, elements(&z), if wantt { elements(&h) } else { vec![] }));
                }
                assert!(results[0] == results[1]);
            }
        }
    }
    if cfg!(miri) {
        run::<f64>();
        run::<c64>();
    } else {
        for_each_type!(run);
    }
}

/// Sweeps and deflation keep the matrix similar and in Hessenberg form, and do not touch
/// what they should not.
#[test]
fn one_sweep() {
    fn run<T: EigScalar>() {
        let mut rng = Rng(10);
        let cases = [
            (5, 0, 5, 2usize),
            (9, 2, 8, 2),
            (12, 0, 12, 4),
            (12, 3, 9, 6),
            (20, 0, 20, 6),
            (20, 5, 7, 4),
            (26, 1, 25, 12),
            (26, 1, 25, 11),
            (6, 2, 5, 10),
        ];
        for (n, ktop, kbot, ns) in cases.into_iter().take(if cfg!(miri) { 3 } else { 100 }) {
            let a = hessenberg::<T>(n, &mut rng)
                .map(|i, j, v| if i == j + 1 && (i == ktop || i == kbot) { T::ZERO } else { v });
            for wantt in [true, false] {
                let what = format!("order {n}, {ktop}..{kbot}, {ns} shifts");
                let mut shifts: Vec<C<T>> = (0..ns.div_ceil(2))
                    .flat_map(|_| {
                        let s: C<T> = rng.scalar();
                        [s, s.conj()]
                    })
                    .take(ns)
                    .collect();
                let (mut h, mut z) = (a.clone(), Dense::eye(n, n));
                // SAFETY: the views belong to different live matrices.
                unsafe { laqr5(wantt, h.mat(), ktop, kbot, &mut shifts, Some(z.mat())) };
                h.check_padding();
                let limit = units::<T>(10 * n + 100);
                let similar = z.h().times(&a).times(&z);
                let inside = |i: usize, j: usize| {
                    wantt || ((ktop..kbot).contains(&i) && (ktop..kbot).contains(&j))
                };
                let (got, want) = (
                    h.map(|i, j, v| if inside(i, j) { v } else { T::ZERO }),
                    similar.map(|i, j, v| if inside(i, j) { v } else { T::ZERO }),
                );
                assert_near(&got, &want, limit, || what.clone());
                assert_near(&z.h().times(&z), &Dense::eye(n, n), limit, || what.clone());
                for j in 0..n {
                    for i in 0..n {
                        assert!(i <= j + 1 || h.at(i, j) == T::ZERO, "{what}: ({i}, {j})");
                        assert!(inside(i, j) || h.at(i, j) == a.at(i, j), "{what}: ({i}, {j})");
                    }
                }
                // One shift or a block of one row: nothing to do.
                // SAFETY: as above.
                unsafe {
                    let before = h.clone();
                    laqr5(wantt, h.mat(), ktop, kbot, &mut shifts[..1], Some(z.mat()));
                    laqr5(wantt, h.mat(), ktop, ktop + 1, &mut shifts, Some(z.mat()));
                    assert_eq!(h.distance(&before), 0.0);
                }
            }
        }
    }
    for_each_type!(run);
}

#[test]
fn early_deflation() {
    fn run<T: EigScalar>() {
        let mut rng = Rng(11);
        let cases = [
            (8, 0, 8, 3),
            (12, 2, 11, 5),
            (12, 0, 12, 12),
            (9, 3, 7, 1),
            (9, 3, 7, 0),
            (9, 4, 4, 2),
        ];
        for (n, ktop, kbot, nw) in cases.into_iter().take(if cfg!(miri) { 2 } else { 100 }) {
            for small in [1.0, 1e-3, 0.0] {
                // The vector which tells what can be deflated is a multiple of the element
                // left of the window.
                let window = nw.min(kbot - ktop);
                let a = hessenberg::<T>(n, &mut rng).map(|i, j, v| match () {
                    _ if i != j + 1 => v,
                    _ if i == ktop || i == kbot => T::ZERO,
                    _ if i == kbot - window => v * T::from_f64(small),
                    _ => v,
                });
                let (mut h, mut z) = (a.clone(), Dense::eye(n, n));
                let mut w = vec![C::<T>::ZERO; n];
                // SAFETY: the views belong to different live matrices.
                let (ns, nd) =
                    unsafe { laqr3(true, h.mat(), ktop, kbot, nw, Some(z.mat()), &mut w, true) };
                let what = format!("order {n}, {ktop}..{kbot}, window {nw}, {small}");
                assert_eq!(ns + nd, window, "{what}");
                let limit = units::<T>(20 * n);
                assert_near(&z.h().times(&a).times(&z), &h, limit, || what.clone());
                if small == 0.0 {
                    assert_eq!(nd, window, "{what}");
                }
                if nd > 0 && kbot - nd > ktop {
                    let first = kbot - nd;
                    assert!(h.at(first, first - 1) == T::ZERO, "{what}: not decoupled");
                }
            }
        }
    }
    for_each_type!(run);
}

/// Matrices whose rows are not contiguous, and a transposed view, are fine as well.
#[test]
fn row_major_views() {
    let a = Dense::<f64>::random(6, 6, &mut Rng(12));
    let mut rows = elements(&a.t());
    let (mut tau, mut other) = (vec![0.0; 5], vec![0.0; 5]);
    let mut b = a.clone();
    // SAFETY: the views belong to different live matrices.
    unsafe {
        gehrd(Mat::from_slice(&mut rows, 6, 6, 6).t(), 0, 6, &mut tau);
        gehrd(b.mat(), 0, 6, &mut other);
    }
    let got = Dense::from_columns(6, 6, &rows).t();
    assert_near(&got, &b, units::<f64>(40), || "rows".into());
}
