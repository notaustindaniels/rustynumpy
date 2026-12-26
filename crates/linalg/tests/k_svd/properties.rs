//! Definitions, special matrices and limits.

use rustynumpy_linalg::lapack::svd::bdsqr::{bdsqr, lasdq, unused};
use rustynumpy_linalg::lapack::svd::compact::Compact;
use rustynumpy_linalg::lapack::svd::divide::bdsdc;
use rustynumpy_linalg::lapack::svd::dqds::lasq1;
use rustynumpy_linalg::lapack::svd::secular::{laed6, lasd4, lasd5};
use rustynumpy_linalg::lapack::svd::solve::lalsd;
use rustynumpy_linalg::lapack::svd::{Job, NOT_FINITE, OUT_OF_MEMORY, Svd, gelsd, gesdd};
use rustynumpy_math::blas::{BlasScalar, RealScalar, Uplo};
use rustynumpy_math::{c64, c128};

use crate::matrices::{elements, matrix};
use crate::support::*;

const JOBS: [Job; 3] = [Job::Values, Job::Reduced, Job::Full];

fn norm<T: BlasScalar>(a: &Dense<T>) -> f64 {
    let mut sum = 0.0;
    for x in elements(a) {
        sum += x.abs().to_f64().powi(2);
    }
    sum.sqrt()
}

/// `a * diag(d)` for the first columns of `a`.
fn scaled<T: BlasScalar>(a: &Dense<T>, d: &[T::Real]) -> Dense<T> {
    a.sub(0, 0, a.rows, d.len()).map(|_, j, x| x.scale(d[j]))
}

/// The vectors of a result as matrices.
fn vectors<T: BlasScalar>(m: usize, n: usize, svd: &Svd<T>) -> (Dense<T>, Dense<T>) {
    let (cols, rows) = (svd.u.len() / m.max(1), svd.vt.len() / n.max(1));
    (Dense::from_columns(m, cols, &svd.u), Dense::from_columns(rows, n, &svd.vt))
}

#[track_caller]
fn assert_unitary<T: BlasScalar>(columns: &Dense<T>, limit: f64, what: impl Fn() -> String) {
    let product = columns.h().times(columns);
    assert_near(&product, &Dense::eye(columns.cols, columns.cols), limit, what);
}

/// `U * S * V^H = A`, orthogonal vectors, and values that decrease and are the same for
/// all jobs.
fn check_svd<T: BlasScalar>(a: &Dense<T>, what: &str) -> Vec<T::Real> {
    let (m, n) = (a.rows, a.cols);
    let k = m.min(n);
    let limit = units::<T>(10 + m + n);
    let mut values: Option<Vec<T::Real>> = None;
    for job in JOBS {
        let what = || format!("{what} {m}x{n} {job:?} {}", std::any::type_name::<T>());
        let svd = gesdd(m, n, &mut elements(a), job).unwrap_or_else(|i| panic!("{}: {i}", what()));
        assert_eq!(svd.s.len(), k);
        assert!(svd.s.windows(2).all(|s| s[0] >= s[1]), "{}: {:?}", what(), svd.s);
        assert!(svd.s.iter().all(|&s| s >= T::Real::ZERO), "{}: {:?}", what(), svd.s);
        let first = values.get_or_insert_with(|| svd.s.clone());
        let largest = first.first().map_or(0.0, |s| s.to_f64());
        // The QR algorithm for vectors stops at 50 units, unlike that for values only.
        let limit = limit + units::<T>(50);
        for (x, y) in first.iter().zip(&svd.s) {
            assert!((x.to_f64() - y.to_f64()).abs() <= limit * largest, "{}: {x} {y}", what());
        }
        if job == Job::Values {
            assert!(svd.u.is_empty() && svd.vt.is_empty());
            continue;
        }
        let (u, vt) = vectors(m, n, &svd);
        let count = |full| if job == Job::Full { full } else { k };
        assert_eq!((u.rows, u.cols), (m, if m == 0 { 0 } else { count(m) }));
        assert_eq!((vt.rows, vt.cols), (if n == 0 { 0 } else { count(n) }, n));
        assert_unitary(&u, limit, || format!("u {}", what()));
        assert_unitary(&vt.h(), limit, || format!("vt {}", what()));
        // Without the scale, which could overflow in the sums.
        let by = T::Real::from_f64_real(if largest > 0.0 { largest } else { 1.0 });
        let s: Vec<T::Real> = svd.s.iter().map(|&s| s / by).collect();
        if k > 0 {
            let product = scaled(&u, &s).times(&vt.sub(0, 0, k, n));
            assert_near(&product, &a.map(|_, _, x| x.unscale(by)), limit, what);
        }
    }
    values.unwrap()
}

fn small_sizes<T: BlasScalar>(step: usize, offset: usize) {
    let max = if cfg!(miri) { 3 } else { 70 };
    for m in 0..=max {
        for n in 0..=max {
            if (m + 3 * n) % step == offset || m.max(n) < 5 {
                check_svd(&matrix::<T>("random", (m * 71 + n) as u64, m, n), "random");
            }
        }
    }
}

/// Debug builds check fewer of the sizes.
const STEP: usize = if cfg!(debug_assertions) { 24 } else { 4 };

#[test]
fn svd_of_all_small_sizes() {
    small_sizes::<f64>(if cfg!(debug_assertions) { 5 } else { 1 }, 0);
    small_sizes::<c128>(STEP, 1);
    small_sizes::<f32>(STEP, 2);
    small_sizes::<c64>(STEP, 3);
}

fn thresholds<T: BlasScalar>() {
    // Where the matrix is factored first, and where the factors are computed.
    for k in [24, 25, 26, 27, 52, 53, 60] {
        for num in [k * 5 / 3, k * 11 / 6, k * 17 / 9] {
            for longer in num - 1..=num + 1 {
                check_svd(&matrix::<T>("random", 1, longer, k), "threshold");
                check_svd(&matrix::<T>("random", 1, k, longer), "threshold");
            }
        }
    }
}

#[test]
fn svd_around_the_thresholds() {
    for_each_type!(thresholds);
}

fn large<T: BlasScalar>() {
    for (m, n) in [(150, 100), (100, 150), (300, 300), (500, 20), (20, 500)] {
        check_svd(&matrix::<T>("random", 3, m, n), "large");
    }
}

#[test]
fn svd_of_large_matrices() {
    for_each_type!(large);
}

fn clusters<T: BlasScalar>() {
    // Many values that differ by a few units only.
    let digits = if T::Real::EPSILON.to_f64() > 1e-10 { 23 } else { 52 };
    for seed in 0..if cfg!(debug_assertions) { 3 } else { 40 } {
        for closer in [1, 3, 6, 9] {
            let kind = format!("clustered:{}", digits - closer);
            check_svd(&matrix::<T>(&kind, seed, 110 + seed as usize, 110), &kind);
        }
    }
    // These did not converge in single precision when fewer values were removed.
    for seed in [22, 354, 486, 960, 1038] {
        check_svd(&matrix::<T>("clustered:19", seed, 130, 130), "clustered:19");
    }
}

#[test]
fn svd_of_clustered_values() {
    for_each_type!(clusters);
}

/// The values of matrices for which they are known.
fn known_values(kind: &str, m: usize, n: usize) -> Option<Vec<f64>> {
    let k = m.min(n);
    let mut s = match kind {
        "zeros" => vec![0.0; k],
        "eye" => vec![1.0; k],
        "ones" => (0..k).map(|i| if i == 0 { ((m * n) as f64).sqrt() } else { 0.0 }).collect(),
        "steps" => (0..k).map(|i| [2.0, 1.0, 2f64.powi(-30)][i % 3]).collect(),
        "hadamard" if m == n && n % 2 == 0 => vec![2f64.sqrt(); k],
        _ => return None,
    };
    s.sort_by(|x, y| y.total_cmp(x));
    Some(s)
}

fn special<T: BlasScalar>() {
    let kinds = [
        "zeros",
        "eye",
        "ones",
        "steps",
        "hadamard",
        "rank:1",
        "rank:2",
        "rank:20",
        "clustered:0",
        "clustered:8",
        "clustered:20",
        "clustered:45",
        "graded:1",
        "graded:3",
    ];
    let shapes = [
        (1, 1),
        (1, 5),
        (5, 1),
        (2, 2),
        (3, 3),
        (25, 25),
        (26, 26),
        (40, 30),
        (30, 40),
        (64, 64),
        (100, 50),
        (50, 100),
        (130, 130),
    ];
    for kind in kinds {
        for (m, n) in shapes {
            let s = check_svd(&matrix::<T>(kind, 5, m, n), kind);
            let Some(known) = known_values(kind, m, n) else { continue };
            for (got, want) in s.iter().zip(&known) {
                let error = (got.to_f64() - want).abs();
                assert!(error <= units::<T>(m + n) * known[0], "{kind} {m}x{n}: {got} {want}");
            }
        }
    }
}

#[test]
fn svd_of_special_matrices() {
    for_each_type!(special);
}

fn scales<T: BlasScalar>() {
    // Up to the limits of the type, and down to numbers that have only a few bits.
    let info = (T::Real::MAX.to_f64(), T::Real::MIN_POSITIVE.to_f64());
    let limits = if T::Real::EPSILON.to_f64() > 1e-10 { (126, 126) } else { (1022, 1022) };
    for (m, n) in [(1, 1), (3, 3), (6, 4), (30, 30), (60, 20)] {
        let plain = check_svd(&matrix::<T>("random", 8, m, n), "scale");
        for power in [-limits.0, -limits.0 / 2, limits.1 / 2, limits.1 - 9] {
            let s = check_svd(&matrix::<T>(&format!("scaled:{power}"), 8, m, n), "scale");
            for (x, y) in s.iter().zip(&plain) {
                let (x, y) = (x.to_f64(), y.to_f64() * 2f64.powi(power));
                assert!(x < info.0 && y > info.1 * 1e-3);
                let limit = units::<T>(2 * (m + n) + 10) * plain[0].to_f64() * 2f64.powi(power);
                assert!((x - y).abs() <= limit + info.1 * T::Real::EPSILON.to_f64() * 4.0);
            }
        }
    }
}

#[test]
fn svd_of_tiny_and_huge_numbers() {
    for_each_type!(scales);
}

fn not_finite<T: BlasScalar>() {
    for (m, n) in [(1, 1), (3, 2), (2, 3), (40, 40), (60, 20), (20, 60)] {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut a = matrix::<T>("random", 1, m, n);
            a.set(m / 2, n / 2, T::from_f64(value));
            for job in JOBS {
                let got = gesdd(m, n, &mut elements(&a), job);
                if value.is_nan() {
                    // NumPy: "SVD did not converge".
                    assert_eq!(got.unwrap_err(), NOT_FINITE);
                } else {
                    let got = got.unwrap();
                    assert!(got.s.iter().all(|s| s.is_nan()));
                    assert!(got.u.iter().chain(&got.vt).all(|x| x.real().is_nan()));
                }
            }
            let mut b = vec![T::ONE; m.max(n)];
            let rcond = T::Real::EPSILON;
            assert_eq!(gelsd(m, n, 1, &mut elements(&a), &mut b, rcond), Err(NOT_FINITE));
        }
        // In the right-hand side a NaN only spoils that solution, but an infinity all of
        // them, and the other residuals become zero, as all are scaled together.
        for value in [f64::NAN, f64::INFINITY] {
            let mut a = elements(&matrix::<T>("random", 1, m, n));
            let rows = m.max(n);
            let mut b = vec![T::ONE; 2 * rows];
            b[0] = T::from_f64(value);
            let (s, rank) = gelsd(m, n, 2, &mut a, &mut b, T::Real::EPSILON).unwrap();
            assert_eq!((s.len(), rank), (m.min(n), m.min(n)));
            assert!(b[..n].iter().all(|x| x.real().is_nan()));
            let other = &b[rows..];
            assert!(other[..n].iter().all(|x| x.real().is_nan() == value.is_infinite()));
            if value.is_infinite() {
                assert!(other[n..].iter().all(|&x| x == T::ZERO));
            }
        }
    }
}

#[test]
fn numbers_that_are_not_finite() {
    for_each_type!(not_finite);
}

fn empty<T: BlasScalar>() {
    for (m, n) in [(0, 0), (0, 3), (3, 0)] {
        let svd = gesdd::<T>(m, n, &mut [], Job::Full).unwrap();
        let (u, vt) = vectors(m, n, &svd);
        assert!(svd.s.is_empty());
        assert_near(&u, &Dense::eye(m, m), 0.0, || format!("u {m}x{n}"));
        assert_near(&vt, &Dense::eye(n, n), 0.0, || format!("vt {m}x{n}"));
        let svd = gesdd::<T>(m, n, &mut [], Job::Reduced).unwrap();
        assert!(svd.s.is_empty() && svd.u.is_empty() && svd.vt.is_empty());

        let mut b = vec![T::from_f64(5.0); m.max(n) * 2];
        let got = gelsd::<T>(m, n, 2, &mut [], &mut b, T::Real::EPSILON).unwrap();
        assert_eq!(got, (vec![], 0));
        // The solution is zero, or all of it is residual.
        let want = if n > 0 { T::ZERO } else { T::from_f64(5.0) };
        assert!(b.iter().all(|&x| x == want));
    }
    // No right-hand side.
    let shapes = [(4, 3), (3, 4), (40, 30), (30, 90), (90, 30)];
    for &(m, n) in &shapes[..if cfg!(miri) { 2 } else { 5 }] {
        let a = matrix::<T>("random", 1, m, n);
        let (s, rank) = gelsd(m, n, 0, &mut elements(&a), &mut [], T::Real::EPSILON).unwrap();
        assert_eq!(rank, m.min(n));
        let want = check_svd(&a, "nrhs 0");
        for (x, y) in s.iter().zip(&want) {
            assert!((x.to_f64() - y.to_f64()).abs() <= units::<T>(m + n) * want[0].to_f64());
        }
    }
}

#[test]
fn empty_matrices() {
    for_each_type!(empty);
}

#[test]
fn wrong_lengths_panic() {
    let fails = |f: fn()| std::panic::catch_unwind(f).is_err();
    assert!(fails(|| drop(gesdd(2, 2, &mut [1.0; 3], Job::Full))));
    assert!(fails(|| drop(gesdd(2, 2, &mut [1.0; 5], Job::Full))));
    assert!(fails(|| drop(gesdd::<f64>(usize::MAX, 2, &mut [], Job::Values))));
    assert!(fails(|| drop(gelsd(2, 2, 1, &mut [1.0; 3], &mut [1.0; 2], 0.1))));
    assert!(fails(|| drop(gelsd(2, 3, 1, &mut [1.0; 6], &mut [1.0; 2], 0.1))));
    assert!(fails(|| drop(gelsd(3, 2, 2, &mut [1.0; 6], &mut [1.0; 3], 0.1))));
    assert!(fails(|| drop(gelsd::<f64>(0, usize::MAX, 2, &mut [], &mut [], 0.1))));
}

/// NumPy raises `MemoryError` for these.
#[test]
fn vectors_that_do_not_fit_in_memory() {
    let sizes = [usize::MAX, 1 << 40, 1 << 25];
    // Miri stops when the machine has not enough memory.
    for &m in &sizes[..if cfg!(miri) { 2 } else { 3 }] {
        assert_eq!(gesdd::<f64>(m, 0, &mut [], Job::Full), Err(OUT_OF_MEMORY));
        assert_eq!(gesdd::<c64>(0, m, &mut [], Job::Full), Err(OUT_OF_MEMORY));
    }
}

/// Safe functions neither hang nor read other memory if the numbers make no sense.
#[test]
fn routines_for_bidiagonal_matrices_accept_any_numbers() {
    let numbers = [0.0, -0.0, 1.0, -1.0, 5e-324, 1e-160, 1e300, f64::NAN, f64::INFINITY];
    let mut rng = Rng(12);
    for case in 0..if cfg!(miri) {
        4
    } else if cfg!(debug_assertions) {
        60
    } else {
        600
    } {
        // At first the same number everywhere.
        let mut number = || match case {
            0..9 => numbers[case],
            _ => numbers[((rng.uniform() + 1.0) * 4.5) as usize],
        };
        let sizes = [1, 2, 3, 7, 30];
        for &n in &sizes[..if cfg!(miri) { 3 } else { 5 }] {
            let mut list = || (0..n).map(|_| number()).collect::<Vec<f64>>();
            let (d, e, z) = (list(), list(), list());
            lasq1(&mut d.clone(), &e);
            if n > 25 {
                let _ = Compact::new(&mut d.clone(), &mut e.clone());
            }
            let (mut minus, mut plus) = (vec![0.0; n], vec![0.0; n]);
            for i in 0..n {
                let _ = lasd4(i, &d, &z, &mut minus, e[0], &mut plus);
            }
            if n == 2 {
                lasd5(1, &d, &z, &mut minus, e[0], &mut plus);
            }
            if n == 3 {
                let three = |v: &[f64]| [v[0], v[1], v[2]];
                let _ = laed6(case % 2 == 0, case % 3 == 0, e[0], three(&d), three(&z), e[1]);
            }
        }
    }
}

/// The solution is the one of smallest norm among those with the smallest residual.
fn check_solution<T: BlasScalar>(kind: &str, m: usize, n: usize, nrhs: usize) {
    let a = matrix::<T>(kind, 2, m, n);
    let right = matrix::<T>("random", 3, m, nrhs);
    let rows = m.max(n);
    let mut b: Vec<T> = (0..rows * nrhs)
        .map(|p| if p % rows < m { right.at(p % rows, p / rows) } else { T::ZERO })
        .collect();
    let rcond = T::Real::EPSILON * T::Real::from_usize(rows);
    let (s, rank) = gelsd(m, n, nrhs, &mut elements(&a), &mut b, rcond).unwrap();
    let all = Dense::from_columns(rows, nrhs, &b);
    let x = all.sub(0, 0, n, nrhs);
    let svd = gesdd(m, n, &mut elements(&a), Job::Reduced).unwrap();
    let what = || format!("{kind} {m}x{n} {nrhs} {}", std::any::type_name::<T>());
    let largest = s[0].to_f64();
    let limit = units::<T>(4 * (m + n) + 20);
    for (x, y) in s.iter().zip(&svd.s) {
        assert!((x.to_f64() - y.to_f64()).abs() <= limit * largest, "{}: {x} {y}", what());
    }
    if rank == 0 {
        assert_eq!(x.max(), 0.0, "{}", what());
        return;
    }
    let (_, vt) = vectors(m, n, &svd);
    let smallest = s[rank - 1].to_f64();
    let residual = a.times(&x).map(|i, j, y| right.at(i, j) - y);
    // The residual is orthogonal to the range.
    let size = largest * (norm(&x) * largest + norm(&right));
    let normal = a.h().times(&residual);
    assert!(normal.max() <= limit * size, "{}: {:e}", what(), normal.max() / size);
    // The solution has no part in the null space.
    let v = vt.sub(0, 0, rank, n).h();
    let inside = v.times(&v.h().times(&x));
    assert_near(&inside, &x, limit * norm(&x) * largest / smallest, what);
    if m > n && rank == n {
        let rest = norm(&all.sub(n, 0, m - n, nrhs));
        assert!((rest - norm(&residual)).abs() <= limit * size / largest, "{}", what());
    }
}

fn solutions<T: BlasScalar>() {
    let shapes = [
        (1, 1),
        (1, 4),
        (4, 1),
        (5, 5),
        (7, 5),
        (5, 7),
        (25, 25),
        (26, 26),
        (47, 30),
        (48, 30),
        (30, 47),
        (30, 48),
        (80, 60),
        (60, 80),
        (120, 120),
        (300, 40),
        (40, 300),
    ];
    let count = if cfg!(miri) { 3 } else { shapes.len() };
    for &(m, n) in &shapes[..count] {
        for nrhs in [1, 2, 9] {
            check_solution::<T>("random", m, n, nrhs);
        }
        for kind in ["zeros", "eye", "ones", "rank:1", "rank:3", "hadamard", "steps", "clustered:9"]
        {
            check_solution::<T>(kind, m, n, 2);
        }
    }
}

#[test]
fn least_squares() {
    for_each_type!(solutions);
}

/// `TestLstsq.test_rcond` and `TestRegression.test_lstsq_complex_larger_rhs` of NumPy.
#[test]
fn least_squares_of_numpy_tests() {
    #[rustfmt::skip]
    let a = [
        0.0, 1.0, 0.0, 1.0, 2.0, 0.0,
        0.0, 2.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 0.0, 1.0, 0.0, 0.0, 4.0,
        0.0, 0.0, 0.0, 2.0, 3.0, 0.0,
    ];
    for (rcond, rank) in [(-1.0, 4), (6.0 * f64::EPSILON, 3)] {
        let mut b = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(gelsd(6, 4, 1, &mut a.clone(), &mut b, rcond).unwrap().1, rank);
    }
    if cfg!(miri) {
        return;
    }
    check_solution::<c128>("random", 20, 20, 70);
    check_solution::<c128>("clustered:5", 20, 20, 70);
}

/// The bidiagonal matrix with `cols` columns.
fn bidiagonal<R: RealScalar>(d: &[R], e: &[R], cols: usize, uplo: Uplo) -> Dense<R> {
    Dense::new(d.len(), cols, |i, j| {
        let (near, far) = if uplo == Uplo::Upper { (i, j) } else { (j, i) };
        if i == j {
            d[i]
        } else if near + 1 == far {
            e[near]
        } else {
            R::ZERO
        }
    })
}

/// Fail unless `u * s * vt = a` with orthogonal `u` and `vt`.
fn check_factors<R: RealScalar>(
    a: &Dense<R>,
    (u, s, vt): (&Dense<R>, &[R], &Dense<R>),
    what: &str,
) {
    let limit = units::<R>(10 + 2 * a.rows);
    let what = || format!("{what} {}x{}", a.rows, a.cols);
    assert_unitary(u, limit, what);
    assert_unitary(&vt.t(), limit, what);
    let product = scaled(u, s).times(&vt.sub(0, 0, s.len(), a.cols));
    assert_near(&product, a, limit * a.max().max(1e-30) * 2.0, what);
}

fn bidiagonal_problems<R: RealScalar<Real = R>>() {
    let sizes: &[usize] = if cfg!(miri) { &[27] } else { &[1, 2, 3, 6, 25, 26, 53, 80, 210] };
    for &n in sizes {
        for case in if cfg!(miri) { 0..1 } else { 0..7 } {
            let mut rng = Rng((n * 10 + case) as u64);
            let mut d: Vec<R> = (0..n).map(|_| rng.scalar()).collect();
            let mut e: Vec<R> = (0..n).map(|_| rng.scalar()).collect();
            match case {
                // Zeros on the diagonal and next to it, which split the matrix.
                1 => d.iter_mut().step_by(5).for_each(|d| *d = R::ZERO),
                2 => e.iter_mut().skip(2).step_by(30).for_each(|e| *e = R::ZERO),
                // Everything deflates, or nearly so.
                3 => e.iter_mut().for_each(|e| *e *= R::EPSILON * R::from_f64_real(4.0)),
                4 => {
                    d.fill(R::ONE);
                    e.fill(R::ONE);
                }
                5 => d.iter_mut().rev().take(1).for_each(|d| *d = R::ZERO),
                6 => {
                    e.iter_mut().for_each(|e| *e = R::ZERO);
                    d[n / 2] = -d[n / 2];
                }
                _ => {}
            }
            let what = format!("case {case}");
            for uplo in if cfg!(miri) { &[Uplo::Lower][..] } else { &[Uplo::Upper, Uplo::Lower] } {
                let uplo = *uplo;
                let a = bidiagonal(&d, &e, n, uplo);
                for quick in [false, true] {
                    let (mut s, mut e) = (d.clone(), e.clone());
                    let (mut u, mut vt) = (Dense::eye(n, n), Dense::eye(n, n));
                    // SAFETY: the views belong to different matrices.
                    let info = unsafe {
                        if quick {
                            bdsdc(uplo, &mut s, &mut e, Some((u.mat(), vt.mat())))
                        } else {
                            bdsqr(uplo, &mut s, &mut e, vt.mat(), u.mat(), unused::<R>())
                        }
                    };
                    assert_eq!(info, 0, "{what}");
                    u.check_padding();
                    vt.check_padding();
                    assert!(s.windows(2).all(|s| s[0] >= s[1]) && s[n - 1] >= R::ZERO);
                    check_factors(&a, (&u, &s, &vt), &what);
                }
                // The least squares problem with this matrix.
                if case == 0 && n < 100 {
                    let x = Dense::<R>::random(n, 2, &mut rng);
                    let mut b = a.times(&x);
                    let (mut s, mut e) = (d.clone(), e.clone());
                    // SAFETY: the view belongs to `b`.
                    let rank = unsafe { lalsd(uplo, &mut s, &mut e, b.mat(), R::ZERO) };
                    if rank == Ok(n) {
                        let limit = units::<R>(20 * n) * (s[0] / s[n - 1]).to_f64();
                        assert_near(&b, &x, limit, || format!("lalsd {n}"));
                    }
                }
            }
            // With one column more.
            let a = bidiagonal(&d, &e, n + 1, Uplo::Upper);
            let (mut s, mut u, mut vt) = (d.clone(), Dense::eye(n, n), Dense::eye(n + 1, n + 1));
            let mut c = Dense::eye(n, n);
            // SAFETY: the views belong to different matrices.
            let info = unsafe { lasdq(true, &mut s, &mut e.clone(), vt.mat(), u.mat(), c.mat()) };
            assert_eq!(info, 0);
            assert!(s.windows(2).all(|s| s[0] <= s[1]));
            check_factors(&a, (&u, &s, &vt), &what);
            assert_near(&c, &u.t(), units::<R>(n), || what.clone());

            // Vectors in compact form.
            if n > 25 && case == 0 {
                let a = bidiagonal(&d, &e, n, Uplo::Upper);
                let mut s = d.clone();
                let compact = Compact::new(&mut s, &mut e[..n - 1]).unwrap();
                let (mut ut, mut v) = (Dense::eye(n, n), Dense::eye(n, n));
                // SAFETY: the views belong to different matrices.
                unsafe {
                    compact.left(ut.mat());
                    compact.right(v.mat());
                }
                check_factors(&a, (&ut.t(), &s, &v.t()), "compact");
            }
        }
    }
}

#[test]
fn bidiagonal_matrices() {
    if !cfg!(miri) {
        bidiagonal_problems::<f32>();
    }
    bidiagonal_problems::<f64>();
}

fn secular<R: RealScalar<Real = R>>() {
    // Roots lie between the poles, and the distances belong to them.
    let mut rng = Rng(77);
    for n in 1..if cfg!(miri) { 6 } else { 40 } {
        for spread in [0, 1, 3] {
            // As after deflation: poles and weights are not closer to each other or zero than
            // some units of the largest number.
            let least = 100.0 * R::EPSILON.to_f64();
            let mut d = vec![0.0];
            for i in 1..n {
                let step = (rng.uniform().abs() + 0.01) * 2f64.powi(-spread * (n - i) as i32);
                d.push(d[i - 1] + step.max(least));
            }
            let last = d[n - 1].max(1.0);
            let d: Vec<R> = d.iter().map(|d| R::from_f64_real(d / last)).collect();
            let mut z: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
            z.iter_mut().for_each(|z| *z = z.abs().max(least).copysign(*z));
            let length = z.iter().map(|z| z * z).sum::<f64>().sqrt();
            let z: Vec<R> = z.iter().map(|z| R::from_f64_real(z / length)).collect();
            let rho = R::from_f64_real(rng.uniform().abs() + 0.1);
            let (mut minus, mut plus) = (vec![R::ZERO; n], vec![R::ZERO; n]);
            for i in 0..n {
                let sigma = lasd4(i, &d, &z, &mut minus, rho, &mut plus)
                    .unwrap_or_else(|| panic!("{i} {d:?} {z:?} {rho}"));
                assert!(sigma >= d[i]);
                assert!(i + 1 == n || sigma <= d[i + 1]);
                if n > 1 {
                    for j in 0..n {
                        let limit = 4.0 * R::EPSILON.to_f64() * (sigma + d[j]).to_f64();
                        assert!((minus[j] - (d[j] - sigma)).to_f64().abs() <= limit);
                        assert!((plus[j] - (d[j] + sigma)).to_f64().abs() <= limit);
                    }
                }
            }
        }
    }
}

#[test]
fn secular_equations() {
    secular::<f32>();
    secular::<f64>();
}
