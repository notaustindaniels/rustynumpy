//! The definitions of the factorisations, for many sizes and extreme scales.

use rustynumpy_linalg::lapack::factor::*;
use rustynumpy_linalg::lapack::householder::*;
use rustynumpy_linalg::lapack::util::*;
use rustynumpy_math::blas::{BlasScalar, Diag, Mat, RealScalar, Side, Trans, Uplo, Vector};

use crate::support::*;

/// All small sizes, and some around the block sizes. Unoptimised builds skip some.
fn all_sizes() -> Vec<usize> {
    let step = if cfg!(debug_assertions) { 5 } else { 1 };
    let small = (0..=17).chain((18..=70).step_by(step)).chain([31, 32, 33, 63, 64, 65]);
    small.chain([127, 128, 129, 160, 161, 193]).collect()
}

/// Shapes with `n` in one dimension.
fn shapes() -> Vec<(usize, usize)> {
    let mut shapes = Vec::new();
    for n in all_sizes() {
        shapes.extend([(n, n), (n + 5, n), (n, n + 7), (2 * n + 1, n), (n, 3 * n / 2)]);
    }
    shapes.extend([(1, 200), (200, 1), (300, 140), (140, 300)]);
    shapes
}

/// `A` scaled so that its largest element is of the order of `scale`.
fn scaled<T: BlasScalar>(m: usize, n: usize, rng: &mut Rng, scale: f64) -> Dense<T> {
    let scale = T::Real::from_f64_real(scale);
    Dense::random(m, n, rng).map(|_, _, v: T| v.scale(scale))
}

/// Scales that make squares overflow and underflow: 1e±300 for double precision.
fn scales<T: BlasScalar>() -> [f64; 3] {
    if T::Real::DIGITS > 30 { [1.0, 1e300, 1e-300] } else { [1.0, 1e36, 1e-36] }
}

/// `Q * R = A` and `Q^H * Q = I`, where `Q` comes from `org..` and from applying it to
/// the unit matrix.
fn qr<T: BlasScalar>() {
    let mut rng = Rng(1);
    for (m, n) in shapes() {
        // The extreme scales do the same operations, so a few shapes are enough.
        for scale in if m % 16 == 1 { scales::<T>().to_vec() } else { vec![1.0] } {
            let k = m.min(n);
            let a = scaled::<T>(m, n, &mut rng, scale);
            let limit = units::<T>(4 * (m + n));
            let what = |name: &str| format!("{name} {m} by {n} times {scale:e}");

            let mut f = a.clone();
            let mut tau = vec![T::ZERO; k];
            // SAFETY, here and below: the views belong to different matrices.
            unsafe { geqrf(f.mat(), &mut tau) };
            f.check_padding();
            let r = f.sub(0, 0, k, n).upper();
            assert!(tau.iter().all(|t| *t == T::ZERO || (1.0..=2.0).contains(&t.real().to_f64())));
            assert!((0..k).all(|i| r.at(i, i).imag() == T::Real::ZERO || i + 1 == m && k == 0));
            let mut q = f.sub(0, 0, m, k);
            unsafe { orgqr(q.mat(), &tau) };
            q.check_padding();
            assert_near(&q.times(&r), &a, limit * a.max(), || what("QR"));
            assert_near(&q.h().times(&q), &Dense::eye(k, k), limit, || what("Q of QR"));
            // The full Q, from its first k reflectors.
            let mut full = Dense::eye(m, m);
            unsafe { ormqr(Side::Left, Trans::No, f.view(), &tau, full.mat()) };
            assert_near(&full.h().times(&full), &Dense::eye(m, m), limit, || what("full Q"));
            assert_near(&full.sub(0, 0, m, k), &q, limit, || what("first columns of Q"));

            let mut f = a.clone();
            unsafe { gelqf(f.mat(), &mut tau) };
            f.check_padding();
            let l = f.sub(0, 0, m, k).lower();
            let mut q = f.sub(0, 0, k, n);
            unsafe { orglq(q.mat(), &tau) };
            q.check_padding();
            assert_near(&l.times(&q), &a, limit * a.max(), || what("LQ"));
            assert_near(&q.times(&q.h()), &Dense::eye(k, k), limit, || what("Q of LQ"));
            let mut full = Dense::eye(n, n);
            unsafe { ormlq(Side::Left, Trans::No, f.view(), &tau, full.mat()) };
            assert_near(&full.sub(0, 0, k, n), &q, limit, || what("first rows of Q"));
        }
    }
}

#[test]
fn qr_and_lq() {
    for_each_type!(qr);
}

/// All ways of applying `Q` agree with multiplying by it.
fn apply_q<T: BlasScalar>() {
    let mut rng = Rng(2);
    // Sizes with one and with several blocks, exact and with a rest.
    for (q, k) in [(1, 1), (9, 4), (33, 33), (40, 32), (70, 64), (100, 77), (170, 135)] {
        let limit = units::<T>(8 * q);
        let mut factor = Dense::<T>::random(q, k, &mut rng);
        let mut tau = vec![T::ZERO; k];
        // SAFETY, here and below: the views belong to different matrices.
        unsafe { geqrf(factor.mat(), &mut tau) };
        // The same reflectors in rows, and in the opposite order.
        let rows = factor.h();
        let backward = Dense::new(q, k, |i, j| factor.at(q - 1 - i, k - 1 - j));
        let backward_tau: Vec<T> = tau.iter().rev().copied().collect();
        let mut full = Dense::eye(q, q);
        unsafe { orm2r(Side::Left, Trans::No, factor.view(), &tau, full.mat()) };
        let reversed = Dense::new(q, q, |i, j| full.at(q - 1 - i, q - 1 - j));
        for side in [Side::Left, Side::Right] {
            let c = if side == Side::Left {
                Dense::<T>::random(q, 11, &mut rng)
            } else {
                Dense::random(13, q, &mut rng)
            };
            let product = |m: &Dense<T>| if side == Side::Left { m.times(&c) } else { c.times(m) };
            for trans in [Trans::No, Trans::ConjTrans] {
                let adjoint = if trans == Trans::No { Trans::ConjTrans } else { Trans::No };
                let cases = [
                    (ormqr::<T> as unsafe fn(_, _, _, _, _), &factor, &tau, full.op(trans)),
                    (orm2r::<T>, &factor, &tau, full.op(trans)),
                    // The Q of an LQ factorisation is the adjoint of the product.
                    (ormlq::<T>, &rows, &tau, full.op(adjoint)),
                    (orml2::<T>, &rows, &tau, full.op(adjoint)),
                    (ormql::<T>, &backward, &backward_tau, reversed.op(trans)),
                    (orm2l::<T>, &backward, &backward_tau, reversed.op(trans)),
                ];
                for (i, (f, a, tau, matrix)) in cases.into_iter().enumerate() {
                    let mut x = c.clone();
                    unsafe { f(side, trans, a.view(), tau, x.mat()) };
                    let what = || format!("case {i}: {side:?} {trans:?} {q} {k}");
                    assert_near(&x, &product(&matrix), limit * 4.0, what);
                }
            }
        }
        // The last columns of the product of all reflectors, for up to q columns.
        for n in [k, (k + q) / 2, q] {
            let mut a = Dense::random(q, n, &mut rng);
            unsafe { a.mat().sub(0, n - k, q, k).copy_from(backward.view()) };
            unsafe { orgql(a.mat(), &backward_tau) };
            let want = reversed.sub(0, q - n, q, n);
            assert_near(&a, &want, limit * 4.0, || format!("orgql {q} {n} {k}"));
            let mut a = Dense::random(q, n, &mut rng);
            unsafe { a.mat().sub(0, 0, q, k).copy_from(factor.view()) };
            unsafe { orgqr(a.mat(), &tau) };
            let want = full.sub(0, 0, q, n);
            assert_near(&a, &want, limit * 4.0, || format!("orgqr {q} {n} {k}"));
        }
    }
}

#[test]
fn applying_orthogonal_factors() {
    for_each_type!(apply_q);
}

/// The definition of a reflector, at all scales.
fn reflector<T: BlasScalar>() {
    let mut rng = Rng(3);
    let (tiny, huge) = (T::Real::MIN_POSITIVE.to_f64(), T::Real::MAX.to_f64());
    for n in [1, 2, 3, 10, 100] {
        for scale in [1.0, tiny, tiny * units::<T>(16), tiny.sqrt(), huge.sqrt(), huge / 64.0] {
            let x = scaled::<T>(n, 1, &mut rng, scale);
            let mut v = x.clone();
            let column = v.mat().col(0);
            // SAFETY: the views belong to different matrices.
            let (beta, tau) = unsafe { larfg(column.at(0), column.from(1)) };
            v.set(0, 0, T::ONE);
            assert_eq!(beta.imag(), T::Real::ZERO);
            let mut y = x.clone();
            let mut work = Vec::new();
            unsafe { larf(Side::Left, column, tau.conj(), y.mat(), &mut work) };
            let want = Dense::new(n, 1, |i, _| if i == 0 { beta } else { T::ZERO });
            // Subnormal numbers have an absolute error in every term.
            let limit = units::<T>(4 * n) * x.max() + tiny * units::<T>(4 + n);
            assert_near(&y, &want, limit, || format!("{n} elements times {scale:e}"));
        }
        // Nothing to do. LAPACK documents `beta = alpha` for it.
        let mut zeros = vec![T::ZERO; n - 1];
        for alpha in [-3.0, 0.0, 2.0] {
            let alpha = T::from_f64(alpha);
            let got = unsafe { larfg(alpha, Vector::from_slice(&mut zeros)) };
            assert_eq!(got, (alpha, T::ZERO));
        }
    }
    // NaN and inf end up in the result instead of an endless loop.
    for bad in [T::Real::NAN, T::Real::INFINITY] {
        let mut x = [T::ONE, T::from_real(bad)];
        let (beta, tau) = unsafe { larfg(T::ONE, Vector::from_slice(&mut x)) };
        assert!(!beta.is_finite() && !(tau.is_finite() && x[0].is_finite() && x[1].is_finite()));
        let (beta, _) = unsafe { larfg(T::from_real(bad), Vector::from_slice(&mut [T::ONE])) };
        assert!(!beta.is_finite());
    }
}

#[test]
fn reflectors() {
    for_each_type!(reflector);
}

/// `P * L * U` from the result of `getrf`.
fn reassemble<T: BlasScalar>(lu: &Dense<T>, ipiv: &[usize]) -> Dense<T> {
    let k = lu.rows.min(lu.cols);
    let mut a = lu.sub(0, 0, lu.rows, k).unit_lower().times(&lu.sub(0, 0, k, lu.cols).upper());
    // SAFETY: the view belongs to `a`.
    unsafe { laswp(a.mat(), 0, ipiv, Direct::Backward) };
    a
}

fn lu<T: BlasScalar>() {
    let mut rng = Rng(4);
    for (m, n) in shapes() {
        for scale in if m % 16 == 1 { scales::<T>().to_vec() } else { vec![1.0] } {
            let a = scaled::<T>(m, n, &mut rng, scale);
            let what = |name: &str| format!("{name} {m} by {n} times {scale:e}");
            let mut f = a.clone();
            let mut ipiv = vec![usize::MAX; m.min(n)];
            // SAFETY, here and below: the views belong to different matrices.
            assert_eq!(unsafe { getrf(f.mat(), &mut ipiv) }, 0);
            f.check_padding();
            assert!(ipiv.iter().enumerate().all(|(i, &p)| i <= p && p < m), "{ipiv:?}");
            let largest = f.unit_lower().map(|_, _, v| T::from_real(v.abs1())).max();
            // For complex numbers |re| + |im| of the quotient may reach sqrt(2).
            assert!(largest <= if T::IS_COMPLEX { 2.0 } else { 1.0 }, "{largest}");
            let limit = units::<T>(4 * (m + n)) * a.max();
            assert_near(&reassemble(&f, &ipiv), &a, limit, || what("LU"));
            // The same pivots column by column.
            let (mut g, mut other) = (a.clone(), vec![0; ipiv.len()]);
            assert_eq!(unsafe { getf2(g.mat(), &mut other) }, 0);
            assert_eq!(ipiv, other, "{}", what("getf2"));
            assert_near(&reassemble(&g, &ipiv), &a, limit, || what("getf2"));

            // Solving, where the residual is small whatever the condition number is.
            if m == n && n > 0 {
                for nrhs in [0, 1, 5] {
                    let x = Dense::<T>::random(n, nrhs, &mut rng);
                    for trans in [Trans::No, Trans::Trans, Trans::ConjTrans] {
                        let b = a.op(trans).times(&x);
                        let mut y = b.clone();
                        unsafe { getrs(trans, f.view(), &ipiv, y.mat()) };
                        y.check_padding();
                        let limit = units::<T>(16 * n * n) * a.max() * y.max().max(1.0);
                        let what = || what(&format!("getrs {trans:?} {nrhs}"));
                        assert_near(&a.op(trans).times(&y), &b, limit, what);
                    }
                }
            }
        }
    }
}

#[test]
fn lu_factorisation_and_solution() {
    for_each_type!(lu);
}

/// Singular matrices are factorised, too; `info` is the first zero pivot.
fn singular<T: BlasScalar>() {
    for n in [1, 2, 9, 20, 40, 100] {
        for zero in [0, n / 2, n - 1] {
            // Columns of a permuted unit matrix: every pivot is exact.
            let a = Dense::<T>::new(n, n, |i, j| {
                if j != zero && (i + 3) % n == j { T::from_f64(2.0) } else { T::ZERO }
            });
            let mut f = a.clone();
            let mut ipiv = vec![0; n];
            // SAFETY: the views belong to different matrices.
            assert_eq!(unsafe { getrf(f.mat(), &mut ipiv) }, zero + 1);
            assert_near(&reassemble(&f, &ipiv), &a, 0.0, || format!("singular {n} {zero}"));
            let mut b = Dense::eye(n, 2);
            assert_eq!(unsafe { gesv(a.clone().mat(), &mut ipiv, b.mat()) }, zero + 1);
            assert_near(&b, &Dense::eye(n, 2), 0.0, || "right hand side".to_string());
        }
    }
    let mut ipiv = [0; 5];
    let mut zero = Dense::<T>::zeros(9, 5);
    assert_eq!(unsafe { getrf(zero.mat(), &mut ipiv) }, 1);
    assert_eq!(ipiv, [0, 1, 2, 3, 4]);
}

#[test]
fn lu_of_singular_matrices() {
    for_each_type!(singular);
}

fn tiny_pivots<T: BlasScalar>() {
    // The reciprocal of the pivot overflows. OpenBLAS then leaves the column as it is and
    // reports the exchange without doing it; `rounding` has records of that.
    let tiny = T::from_real(T::Real::MIN_POSITIVE.unscale(T::Real::from_f64_real(64.0)));
    let mut a = Dense::new(12, 2, |i, j| {
        if j == 1 || i == 3 { tiny } else { tiny.unscale(T::Real::from_f64_real(2.0)) }
    });
    let first = a.sub(0, 0, 12, 1);
    let mut ipiv = [0; 2];
    // SAFETY: a single view.
    unsafe { getrf(a.mat(), &mut ipiv) };
    assert_eq!(ipiv[0], 3);
    assert_near(&a.sub(0, 0, 12, 1), &first, 0.0, || "first column".to_string());
}

#[test]
fn lu_with_subnormal_pivots() {
    for_each_type!(tiny_pivots);
}

/// Everything ends, with NaN in the results.
fn not_finite<T: BlasScalar>() {
    let mut rng = Rng(5);
    for n in [1, 2, 7, 30, 70] {
        for bad in [T::Real::NAN, T::Real::INFINITY] {
            for (i, j) in [(0, 0), (n - 1, 0), (n / 2, n / 2), (n - 1, n - 1)] {
                let mut a = Dense::<T>::random(n, n, &mut rng);
                a.set(i, j, T::from_real(bad));
                a.set(j, i, T::from_real(bad));
                let nan = |a: &Dense<T>| !a.max().is_finite();
                let (mut ipiv, mut tau) = (vec![0; n], vec![T::ZERO; n]);
                // SAFETY, here and below: the views belong to different matrices.
                let mut f = a.clone();
                assert_eq!(unsafe { getrf(f.mat(), &mut ipiv) }, 0);
                assert!(nan(&f) && ipiv.iter().all(|&p| p < n));
                let mut f = a.clone();
                unsafe { geqrf(f.mat(), &mut tau) };
                assert!(nan(&f));
                unsafe { orgqr(f.mat(), &tau) };
                let mut f = a.clone();
                unsafe { gelqf(f.mat(), &mut tau) };
                assert!(nan(&f));
            }
            // `numpy.linalg.cholesky` returns NaN instead of an error for these.
            for i in [0, n / 2, n - 1] {
                for part in [Uplo::Lower, Uplo::Upper] {
                    let mut a = Dense::<T>::eye(n, n);
                    a.set(i, i, T::from_real(T::Real::NAN));
                    assert_eq!(unsafe { potrf(part, a.mat()) }, 0);
                    let known = if part == Uplo::Lower { a.lower() } else { a.upper() };
                    let nans = (0..n * n).filter(|p| known.at(p % n, p / n).is_nan()).count();
                    // Everything in the triangle below and to the right.
                    let rest = n - i;
                    assert_eq!(nans, rest * (rest + 1) / 2);
                }
            }
        }
    }
}

#[test]
fn nan_and_inf() {
    for_each_type!(not_finite);
}

fn cholesky<T: BlasScalar>() {
    let mut rng = Rng(6);
    for n in all_sizes() {
        for scale in if n % 16 == 1 { scales::<T>().to_vec() } else { vec![1.0] } {
            // Well conditioned, and positive definite even after rounding.
            let g = Dense::<T>::random(n, n, &mut rng);
            let shift = T::from_f64(n as f64);
            let scale = T::Real::from_f64_real(scale / (n * n + 1) as f64);
            let a = g.times(&g.h()).map(|i, j, v| if i == j { v + shift } else { v }.scale(scale));
            // Exactly Hermitian, but with something in the imaginary parts of the diagonal
            // that must be ignored.
            let a = a.map(|i, j, v| {
                if i == j {
                    T::from_real(v.real())
                } else if i < j {
                    a.at(j, i).conj()
                } else {
                    v
                }
            });
            for part in [Uplo::Lower, Uplo::Upper] {
                let what = |name: &str| format!("{name} {part:?} {n}");
                let unread = T::from_f64(1e10);
                let keep = |i: usize, j: usize| if part == Uplo::Lower { i >= j } else { i <= j };
                let half = |a: &Dense<T>| a.map(|i, j, v| if keep(i, j) { v } else { T::ZERO });
                let mut f = a.map(|i, j, v| {
                    if i == j {
                        v + T::from_parts(T::Real::ZERO, v.real())
                    } else if keep(i, j) {
                        v
                    } else {
                        unread
                    }
                });
                // SAFETY, here and below: the views belong to different matrices.
                assert_eq!(unsafe { potrf(part, f.mat()) }, 0, "{}", what("potrf"));
                f.check_padding();
                assert!((0..n * n).all(|p| keep(p % n, p / n) || f.at(p % n, p / n) == unread));
                assert!((0..n).all(|i| f.at(i, i).imag() == T::Real::ZERO));
                let factor = half(&f);
                let product = if part == Uplo::Lower {
                    factor.times(&factor.h())
                } else {
                    factor.h().times(&factor)
                };
                assert_near(&product, &a, units::<T>(4 * n) * a.max(), || what("potrf"));

                // The other product of the factor.
                let mut other = f.clone();
                unsafe { lauum(part, other.mat()) };
                other.check_padding();
                assert!((0..n * n).all(|p| keep(p % n, p / n) || other.at(p % n, p / n) == unread));
                let want = if part == Uplo::Lower {
                    factor.h().times(&factor)
                } else {
                    factor.times(&factor.h())
                };
                assert_near(&half(&other), &half(&want), units::<T>(4 * n) * a.max(), || {
                    what("lauum")
                });

                if scale.to_f64() < 1e-30 || scale.to_f64() > 1e30 {
                    continue;
                }
                // Inverses. The condition number is of order n at most.
                for diag in [Diag::NonUnit, Diag::Unit] {
                    // A unit triangle with small elements is well conditioned, too.
                    let t = f.map(|i, j, v| {
                        if diag == Diag::NonUnit || !keep(i, j) {
                            v
                        } else if i == j {
                            unread
                        } else {
                            v.unscale(factor.at(j, j).real())
                        }
                    });
                    let mut inverse = t.clone();
                    assert_eq!(unsafe { trtri(part, diag, inverse.mat()) }, 0);
                    inverse.check_padding();
                    assert!((0..n * n).all(|p| {
                        let (i, j) = (p % n, p / n);
                        keep(i, j) && !(diag == Diag::Unit && i == j) || inverse.at(i, j) == unread
                    }));
                    let ones = |a: &Dense<T>| {
                        half(a).map(|i, j, v| if i == j && diag == Diag::Unit { T::ONE } else { v })
                    };
                    let (t, inverse) = (ones(&t), ones(&inverse));
                    let limit = units::<T>(16 * n) * t.max() * inverse.max() * n as f64;
                    assert_near(&t.times(&inverse), &Dense::eye(n, n), limit, || what("trtri"));
                }
                let mut inverse = f.clone();
                assert_eq!(unsafe { potri(part, inverse.mat()) }, 0);
                let inverse = half(&inverse);
                let inverse = Dense::new(n, n, |i, j| {
                    if keep(i, j) { inverse.at(i, j) } else { inverse.at(j, i).conj() }
                });
                let limit = units::<T>(64 * n) * a.max() * inverse.max() * n as f64;
                assert_near(&a.times(&inverse), &Dense::eye(n, n), limit, || what("potri"));
                let x = Dense::<T>::random(n, 3, &mut rng);
                let mut b = a.times(&x);
                unsafe { potrs(part, f.view(), b.mat()) };
                assert_near(&b, &x, limit, || what("potrs"));
            }
        }
    }
}

#[test]
fn cholesky_factorisation_and_inverses() {
    for_each_type!(cholesky);
}

/// The views may have any strides: rows instead of columns, and backwards.
fn any_layout<T: BlasScalar>() {
    let mut rng = Rng(7);
    let n = 45;
    let a = Dense::<T>::random(n, n, &mut rng);
    let spd = a.times(&a.h()).map(|i, j, v| if i == j { v + T::ONE } else { v });
    // Row-major, as a transposed view of the transposed matrix.
    let rows = |a: &Dense<T>| a.t();
    let close = |x: &Dense<T>, y: &Dense<T>, what: &str| {
        // The operations are the same, but may be fused in different places.
        assert_near(x, y, units::<T>(10_000) * y.max().max(1.0), || what.to_string());
    };
    let (mut tau, mut tau2) = (vec![T::ZERO; n], vec![T::ZERO; n]);
    let (mut p, mut p2) = (vec![0; n], vec![0; n]);
    let mut c = a.clone();
    let mut r = rows(&a);
    // SAFETY, here and below: the views belong to different matrices.
    unsafe {
        geqrf(c.mat(), &mut tau);
        geqrf(r.mat().t(), &mut tau2);
        close(&r.t(), &c, "geqrf");
        orgqr(c.mat(), &tau);
        orgqr(r.mat().t(), &tau2);
        close(&r.t(), &c, "orgqr");
        let (mut c, mut r) = (a.clone(), rows(&a));
        assert_eq!(getrf(c.mat(), &mut p), getrf(r.mat().t(), &mut p2));
        assert_eq!(p, p2);
        close(&r.t(), &c, "getrf");
        for part in [Uplo::Lower, Uplo::Upper] {
            let (mut c, mut r) = (spd.clone(), rows(&spd));
            assert_eq!((potrf(part, c.mat()), potrf(part, r.mat().t())), (0, 0));
            close(&r.t(), &c, "potrf");
            // Counting backwards in memory.
            let mut r = Dense::new(n, n, |i, j| spd.at(n - 1 - i, n - 1 - j));
            let m = r.mat();
            let m = Mat::new(m.at_ptr(n - 1, n - 1), n, n, -m.rs(), -m.cs());
            assert_eq!(potrf(part, m), 0);
            close(&Dense::new(n, n, |i, j| r.at(n - 1 - i, n - 1 - j)), &c, "potrf backwards");
        }
    }
}

#[test]
fn other_layouts() {
    for_each_type!(any_layout);
}

/// Long sequences of rotations are applied in chunks.
fn rotations<T: BlasScalar>() {
    let mut rng = Rng(8);
    let shapes: &[_] = if cfg!(miri) { &[(4, 9)] } else { &[(20, 600), (37, 5), (3, 257)] };
    for &(m, n) in shapes {
        let a = Dense::<T>::random(m, n, &mut rng);
        let angles: Vec<f64> = (1..m).map(|_| 3.0 * rng.uniform()).collect();
        let c: Vec<T::Real> = angles.iter().map(|v| T::Real::from_f64_real(v.cos())).collect();
        let s: Vec<T::Real> = angles.iter().map(|v| T::Real::from_f64_real(v.sin())).collect();
        for pivot in [Pivot::Variable, Pivot::Top, Pivot::Bottom] {
            for direct in [Direct::Forward, Direct::Backward] {
                // By the definition.
                let mut want = a.clone();
                let mut order: Vec<usize> = (0..m - 1).collect();
                if direct == Direct::Backward {
                    order.reverse();
                }
                for i in order {
                    let (x, y) = match pivot {
                        Pivot::Variable => (i, i + 1),
                        Pivot::Top => (0, i + 1),
                        Pivot::Bottom => (i, m - 1),
                    };
                    for j in 0..n {
                        let (p, q) = (want.at(x, j), want.at(y, j));
                        want.set(x, j, p.scale(c[i]) + q.scale(s[i]));
                        want.set(y, j, q.scale(c[i]) - p.scale(s[i]));
                    }
                }
                let (mut left, mut right) = (a.clone(), a.t());
                // SAFETY: the views belong to different matrices.
                unsafe {
                    lasr(Side::Left, pivot, direct, &c, &s, left.mat());
                    lasr(Side::Right, pivot, direct, &c, &s, right.mat());
                }
                right.check_padding();
                assert_near(&left, &want, units::<T>(4 * m), || format!("{pivot:?} {direct:?}"));
                assert_near(&right.t(), &want, units::<T>(4 * m), || {
                    format!("{pivot:?} {direct:?}")
                });
            }
        }
    }
}

#[test]
fn sequences_of_rotations() {
    for_each_type!(rotations);
}

/// What the two by two decompositions promise, beyond the golden records.
#[test]
fn two_by_two() {
    let mut rng = Rng(9);
    for _ in 0..2000 {
        let v: [f64; 3] = std::array::from_fn(|_| rng.uniform() * 10f64.powf(6.0 * rng.uniform()));
        let [f, g, h] = v;
        let norm = f.hypot(g).hypot(h);
        let near = |a: f64, b: f64| assert!((a - b).abs() <= 1e-15 * 8.0 * norm, "{a} {b} {v:?}");
        let r = lasv2(f, g, h);
        near(r.csl * f * r.csr + (r.csl * g + r.snl * h) * r.snr, r.ssmax);
        near(-r.csl * f * r.snr + (r.csl * g + r.snl * h) * r.csr, 0.0);
        near(-r.snl * f * r.csr + (-r.snl * g + r.csl * h) * r.snr, 0.0);
        near(r.snl * f * r.snr + (-r.snl * g + r.csl * h) * r.csr, r.ssmin);
        let (ssmin, ssmax) = las2(f, g, h);
        near(ssmin, r.ssmin.abs());
        near(ssmax, r.ssmax.abs());
        let (rt1, rt2, cs, sn) = laev2(f, g, h);
        near(cs * f + sn * g, rt1 * cs);
        near(cs * g + sn * h, rt1 * sn);
        near(-sn * f + cs * g, -rt2 * sn);
        near(-sn * g + cs * h, rt2 * cs);
        assert_eq!(lae2(f, g, h), (rt1, rt2));
        assert!(rt1.abs() >= rt2.abs() * (1.0 - 1e-15));
    }
}

#[test]
fn sorting_with_nan() {
    let nan = f64::NAN;
    let mut x = [2.0, nan, -1.0, f64::INFINITY, nan, 0.5];
    lasrt(false, &mut x);
    assert_eq!(x[..4], [-1.0, 0.5, 2.0, f64::INFINITY]);
    assert!(x[4].is_nan() && x[5].is_nan());
    lasrt(true, &mut x);
    assert_eq!(x[..4], [f64::INFINITY, 2.0, 0.5, -1.0]);
    assert!(x[4].is_nan() && x[5].is_nan());
}

#[test]
#[should_panic(expected = "Trans::ConjTrans")]
fn plain_transposition_is_no_inverse() {
    use rustynumpy_math::c128;
    let mut a = Dense::<c128>::eye(3, 3);
    let mut c = a.clone();
    // SAFETY: the views belong to different matrices.
    unsafe { ormqr(Side::Left, Trans::Trans, a.mat(), &[c128::ONE], c.mat()) };
}

/// A block reflector is the product of its reflectors, for all ways to store them and
/// sizes for which matrix products replace the triangular ones.
fn block_reflector<T: BlasScalar>() {
    let mut rng = Rng(10);
    let sizes: &[_] =
        if cfg!(miri) { &[(9, 8, 8)] } else { &[(7, 5, 3), (40, 20, 17), (32, 32, 9)] };
    for &(q, k, other) in sizes {
        // Orthogonal reflectors, so that the products stay small.
        let mut columns = Dense::<T>::random(q, k, &mut rng);
        let mut tau = vec![T::ZERO; k];
        let mut work = Vec::new();
        // SAFETY, here and below: the views belong to different matrices.
        unsafe { geqr2(columns.mat(), &mut tau, &mut work) };
        for direct in [Direct::Forward, Direct::Backward] {
            // Backward, the vectors end with the one instead of starting with it.
            let backward = direct == Direct::Backward;
            let v =
                columns.map(|i, j, v| if backward { columns.at(q - 1 - i, k - 1 - j) } else { v });
            let tau: Vec<T> =
                if backward { tau.iter().rev().copied().collect() } else { tau.clone() };
            for storev in [StoreV::Columnwise, StoreV::Rowwise] {
                let stored = if storev == StoreV::Columnwise { v.clone() } else { v.h() };
                let unread = T::from_f64(1e10);
                let mut t = Dense::new(k, k, |_, _| unread);
                unsafe { larft(direct, storev, stored.view(), &tau, t.mat()) };
                t.check_padding();
                for j in 0..k {
                    for i in 0..k {
                        let kept = if backward { i < j } else { i > j };
                        assert_eq!(t.at(i, j) == unread, kept);
                    }
                }
                for side in [Side::Left, Side::Right] {
                    let c = if side == Side::Left {
                        Dense::<T>::random(q, other, &mut rng)
                    } else {
                        Dense::random(other, q, &mut rng)
                    };
                    for adjoint in [false, true] {
                        // H(1) * .. * H(k), or H(k) * .. * H(1) for `Backward`.
                        let mut want = c.clone();
                        let ascending = (side == Side::Right) != adjoint;
                        for step in 0..k {
                            let i = if ascending != backward { step } else { k - 1 - step };
                            let one = if backward { q - k + i } else { i };
                            let mut h = v.sub(0, i, q, 1).map(|p, _, v| {
                                if p == one {
                                    T::ONE
                                } else if (p > one) == backward {
                                    T::ZERO
                                } else {
                                    v
                                }
                            });
                            let tau = if adjoint { tau[i].conj() } else { tau[i] };
                            unsafe { larf(side, h.mat().col(0), tau, want.mat(), &mut work) };
                        }
                        let trans = if adjoint { Trans::ConjTrans } else { Trans::No };
                        let mut x = c.clone();
                        let (v, t) = (stored.view(), t.view());
                        unsafe { larfb(side, trans, direct, storev, v, t, x.mat(), &mut work) };
                        assert_near(&x, &want, units::<T>(16 * q), || {
                            format!("{side:?} {trans:?} {direct:?} {storev:?} {q} {k}")
                        });
                    }
                }
            }
        }
    }
}

#[test]
fn block_reflectors() {
    for_each_type!(block_reflector);
}

/// Copying, scaling and exchanging for rows that are contiguous, and for neither.
fn strided_helpers<T: BlasScalar>() {
    let mut rng = Rng(11);
    let (m, n) = (7, 5);
    let a = Dense::<T>::random(m, n, &mut rng);
    // Every second element of a buffer with other numbers between.
    let buffer = Dense::<T>::random(2 * m, 2 * n, &mut rng);
    let spread = |a: &Dense<T>| {
        buffer.map(|i, j, v| if i % 2 == 0 && j % 2 == 0 { a.at(i / 2, j / 2) } else { v })
    };
    let views = |f: &dyn Fn(Mat<T>), what: &str| {
        let (mut columns, mut rows, mut loose) = (a.clone(), a.t(), spread(&a));
        f(columns.mat());
        f(rows.mat().t());
        let v = loose.mat();
        f(Mat::new(v.ptr(), m, n, 2 * v.rs(), 2 * v.cs()));
        rows.check_padding();
        assert_near(&rows.t(), &columns, 0.0, || format!("{what} by rows"));
        assert_near(&loose, &spread(&columns), 0.0, || format!("{what} with gaps"));
        columns
    };
    // SAFETY, here and below: the views belong to live matrices, which are different.
    let ipiv = [3, 1, 6, 4];
    for direct in [Direct::Forward, Direct::Backward] {
        let got = views(&|a| unsafe { laswp(a, 1, &ipiv, direct) }, "laswp");
        let mut order: Vec<usize> = (0..m).collect();
        for step in 0..ipiv.len() {
            let i = if direct == Direct::Forward { step } else { ipiv.len() - 1 - step };
            order.swap(1 + i, ipiv[i]);
        }
        let want = a.map(|i, j, _| a.at(order[i], j));
        assert_near(&got, &want, 0.0, || format!("laswp {direct:?}"));
    }
    let got = views(&|a| unsafe { conjugate(a) }, "conjugate");
    assert_near(&got, &a.map(|_, _, v| v.conj()), 0.0, || "conjugate".to_string());
    let (two, four) = (T::Real::from_f64_real(2.0), T::Real::from_f64_real(4.0));
    let got = views(&|a| unsafe { lascl(Kind::Lower, two, four, a) }, "lascl");
    let want = a.map(|i, j, v| if i >= j { v + v } else { v });
    assert_near(&got, &want, 0.0, || "lascl".to_string());
    let got = views(&|a| unsafe { laset(Some(Uplo::Upper), T::ZERO, T::ONE, a) }, "laset");
    let want = a.map(|i, j, v| {
        if i == j {
            T::ONE
        } else if i < j {
            T::ZERO
        } else {
            v
        }
    });
    assert_near(&got, &want, 0.0, || "laset".to_string());
    let got =
        views(&|b| unsafe { lacpy(Some(Uplo::Lower), buffer.sub(0, 0, m, n).view(), b) }, "lacpy");
    let want = a.map(|i, j, v| if i >= j { buffer.at(i, j) } else { v });
    assert_near(&got, &want, 0.0, || "lacpy".to_string());

    // A rotation of two rows.
    let (c, s) = (T::Real::from_f64_real(0.8), T::from_f64(0.6));
    let got = views(&|a| unsafe { rot(a.row(1), a.row(4), c, s) }, "rot");
    let want = a.map(|i, j, v| match i {
        1 => v.scale(c) + s * a.at(4, j),
        4 => v.scale(c) - s * a.at(1, j),
        _ => v,
    });
    assert_near(&got, &want, units::<T>(2), || "rot".to_string());

    // Division, where the obvious formula overflows.
    let max = T::from_real(T::Real::MAX);
    assert!((ladiv(max, max) - T::ONE).abs().to_f64() <= units::<T>(1));
    let (x, y) = (rng.scalar::<T>(), rng.scalar::<T>());
    assert!((ladiv(x, y) * y - x).abs().to_f64() <= units::<T>(4));
}

#[test]
fn helpers_with_strides() {
    for_each_type!(strided_helpers);
}

/// Nothing happens to matrices without elements.
fn empty<T: BlasScalar>() {
    let mut work = Vec::new();
    for (m, n) in [(0, 0), (0, 3), (3, 0)] {
        let mut a = Dense::<T>::zeros(m, n);
        let mut c = Dense::<T>::zeros(m, n);
        let a = a.mat();
        // SAFETY: there are no elements.
        unsafe {
            geqrf(a, &mut []);
            gelqf(a, &mut []);
            geqr2(a, &mut [], &mut work);
            gelq2(a, &mut [], &mut work);
            assert_eq!(getrf(a, &mut []), 0);
            assert_eq!(getf2(a, &mut []), 0);
            laswp(a, 0, &[], Direct::Forward);
            assert_eq!((ilalc(a), ilalr(a)), (0, 0));
            for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Fro] {
                assert_eq!(lange(norm, a), T::Real::ZERO);
            }
            // No reflectors: the matrix does not change.
            for (side, q) in [(Side::Left, m), (Side::Right, n)] {
                let v = Dense::<T>::zeros(q, 0);
                ormqr(side, Trans::No, v.view(), &[], c.mat());
                ormlq(side, Trans::No, v.view().t(), &[], c.mat());
                ormql(side, Trans::No, v.view(), &[], c.mat());
            }
        }
        let square = Dense::<T>::zeros(0, 0);
        let b = Dense::<T>::zeros(0, 3);
        let (square, b) = (square.view(), b.view());
        // SAFETY: as before.
        unsafe {
            orgqr(square, &[]);
            orglq(square, &[]);
            orgql(square, &[]);
            assert_eq!(gesv(square, &mut [], b), 0);
            for part in [Uplo::Lower, Uplo::Upper] {
                assert_eq!((potrf(part, square), potri(part, square)), (0, 0));
                assert_eq!(trtri(part, Diag::NonUnit, square), 0);
                assert_eq!(trtrs(part, Trans::No, Diag::NonUnit, square, b), 0);
                lauum(part, square);
                potrs(part, square, b);
                assert_eq!(lansy(Norm::Fro, part, square), T::Real::ZERO);
            }
        }
    }
    let none: [T::Real; 0] = [];
    assert_eq!(lanst(Norm::One, &none, &none), T::Real::ZERO);
}

#[test]
fn empty_matrices() {
    for_each_type!(empty);
}

/// The order of the first minor that is not positive definite, through all levels
/// of the recursion.
fn indefinite<T: BlasScalar>() {
    let mut rng = Rng(12);
    let n = 150;
    let g = Dense::<T>::random(n, n, &mut rng);
    let spd = g.times(&g.h());
    for row in [0, 15, 16, 17, 40, 80, 100, 149] {
        let mut a = spd.map(|i, j, v| if i == j { v + T::from_f64(n as f64) } else { v });
        a.set(row, row, T::from_f64(-1.0));
        for part in [Uplo::Lower, Uplo::Upper] {
            // SAFETY: a single view.
            assert_eq!(unsafe { potrf(part, a.clone().mat()) }, row + 1);
            assert_eq!(unsafe { potf2(part, a.clone().mat()) }, row + 1);
        }
    }
}

#[test]
fn cholesky_of_indefinite_matrices() {
    for_each_type!(indefinite);
}

/// Every factorisation once, just large enough for its recursion: small enough to run
/// under Miri. The versions with and without blocks agree.
#[test]
fn one_of_each() {
    type T = rustynumpy_math::c128;
    let mut rng = Rng(13);
    let n = 17;
    let limit = units::<T>(100 * n);
    let a = Dense::<T>::random(n + 1, n, &mut rng)
        .map(|i, j, v| if i == j { v + T::from_f64(9.0) } else { v });
    let (mut p, mut q) = (vec![0; n], vec![0; n]);
    let mut tau = vec![T::ZERO; n];
    let (mut x, mut y) = (a.clone(), a.clone());
    let mut b = Dense::random(n, 2, &mut rng);
    // SAFETY: the views belong to different matrices.
    unsafe {
        assert_eq!((getrf(x.mat(), &mut p), getf2(y.mat(), &mut q)), (0, 0));
        assert_eq!(p, q);
        assert_near(&x, &y, limit * y.max(), || "getrf".to_string());
        let square = x.mat().sub(0, 0, n, n);
        getrs(Trans::No, square, &p, b.mat());
        getrs(Trans::ConjTrans, square, &p, b.mat());
        // This Hermitian matrix is positive definite, because the diagonal dominates.
        let spd = Dense::new(n, n, |i, j| {
            if i == j {
                T::from_f64(30.0)
            } else if i > j {
                a.at(i, j)
            } else {
                a.at(j, i).conj()
            }
        });
        for part in [Uplo::Lower, Uplo::Upper] {
            let (mut x, mut y) = (spd.clone(), spd.clone());
            assert_eq!((potrf(part, x.mat()), potf2(part, y.mat())), (0, 0));
            assert_near(&x, &y, limit * y.max(), || "potrf".to_string());
            potrs(part, x.view(), b.mat());
            assert_eq!(potri(part, x.mat()), 0);
        }
        let (mut x, mut y) = (a.clone(), a.t());
        geqrf(x.mat(), &mut tau);
        ormqr(Side::Left, Trans::ConjTrans, x.view(), &tau, a.clone().mat());
        orgqr(x.mat(), &tau);
        gelqf(y.mat(), &mut tau);
        ormlq(Side::Right, Trans::No, y.view(), &tau, a.t().mat());
        orglq(y.mat(), &tau);
        orgql(a.clone().mat(), &tau);
    }
    b.check_padding();
}
