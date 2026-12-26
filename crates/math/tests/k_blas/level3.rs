//! Matrix-matrix operations besides the general product.

use rustynumpy_math::blas::cpu;
use rustynumpy_math::blas::{
    BlasScalar, Diag, RealScalar, Side, Trans, Uplo, hemm, her2k, herk, symm, syr2k, syrk, trmm,
    trsm,
};

use rustynumpy_math::c128;

use crate::level2::{TRANS, UPLO, only_triangle, stored_in, symmetric, triangular};
use crate::support::*;

const SIDES: [Side; 2] = [Side::Left, Side::Right];
const DIAGS: [Diag; 2] = [Diag::NonUnit, Diag::Unit];

/// Real integer factor.
fn real_factor<T: BlasScalar>(rng: &mut Rng) -> T::Real {
    T::Real::from_f64_real(rng.pick(&[0.0, 1.0, -1.0, 1.0, 3.0]))
}

/// One rank-k or rank-2k update in all forms, compared with full products.
fn check_rank_k<T: BlasScalar>(n: usize, k: usize, uplo: Uplo, turn: bool, rng: &mut Rng) {
    let (rows, cols) = if turn { (k, n) } else { (n, k) };
    let (a, b) = (Grid::<T>::ints(rows, cols, rng), Grid::<T>::ints(rows, cols, rng));
    let layouts = [rng.pick(&LAYOUTS), rng.pick(&LAYOUTS), rng.pick(&LAYOUTS)];
    let (sa, sb) = (Stored::new(&a, layouts[0]), Stored::new(&b, layouts[1]));
    let level = rng.pick(&levels());
    let (real_alpha, real_beta) = (real_factor::<T>(rng), real_factor::<T>(rng));
    let (alpha, beta): (T, T) = (rng.int(), rng.pick(&[T::ZERO, T::ONE, T::from_f64(-2.0)]));

    for hermitian in [false, true] {
        let trans = match (turn, hermitian) {
            (false, _) => Trans::No,
            (true, false) => Trans::Trans,
            (true, true) => Trans::ConjTrans,
        };
        let adjoint = if hermitian { Trans::ConjTrans } else { Trans::Trans };
        // op(X) * op(Y)^T or op(X) * op(Y)^H
        let product = |x: &Grid<T>, y: &Grid<T>| x.op(trans).times(&y.op(trans).op(adjoint));
        for two in [false, true] {
            let beta = if hermitian { T::from_real(real_beta) } else { beta };
            let old = if beta == T::ZERO {
                Grid::nan(n, n)
            } else {
                symmetric::<T>(n, uplo, hermitian, rng).1
            };
            // The imaginary parts of the diagonal of a Hermitian C are ignored.
            let clean =
                old.map(|i, j, v| if i == j && hermitian { T::from_real(v.real()) } else { v });
            let factor = if hermitian && !two { T::from_real(real_alpha) } else { alpha };
            let sum = if two {
                let first = product(&a, &b).combine(alpha, beta, &clean);
                let other = alpha.conj_if(hermitian);
                product(&b, &a).combine(other, T::ONE, &first)
            } else {
                product(&a, &a).combine(factor, beta, &clean)
            };
            // The reference returns early if nothing is added and `beta` is one:
            // then even the diagonal stays as it is.
            let untouched = factor == T::ZERO && beta == T::ONE;
            let want = if untouched { old.clone() } else { only_triangle(uplo, &sum, &old) };
            let mut sc = Stored::new(&old, layouts[2]);
            let (rsc, csc) = (sc.rs, sc.cs);
            cpu::with_level(level, || unsafe {
                let (c, a, rsa, csa) = (sc.ptr_mut(), sa.ptr(), sa.rs, sa.cs);
                let (b, rsb, csb) = (sb.ptr(), sb.rs, sb.cs);
                match (hermitian, two) {
                    (false, false) => {
                        syrk(uplo, trans, n, k, alpha, a, rsa, csa, beta, c, rsc, csc)
                    }
                    (true, false) => {
                        herk(uplo, trans, n, k, real_alpha, a, rsa, csa, real_beta, c, rsc, csc)
                    }
                    (false, true) => {
                        syr2k(uplo, trans, n, k, alpha, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc)
                    }
                    (true, true) => her2k(
                        uplo, trans, n, k, alpha, a, rsa, csa, b, rsb, csb, real_beta, c, rsc, csc,
                    ),
                }
            });
            assert_same(&sc.load(), &want, || {
                format!(
                    "{level:?} n {n} k {k} {uplo:?} {trans:?} hermitian {hermitian} two {two} \
                     {layouts:?} {alpha:?} {beta:?} {real_alpha} {real_beta}"
                )
            });
        }
    }
}

#[test]
fn rank_k_updates() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(31);
        // Tiles across the diagonal are computed in full: up to 48 by 8.
        for n in [1, 2, 3, 7, 17, 47, 48, 49, 97, 110] {
            for k in [1, 4, 19] {
                for uplo in UPLO {
                    for turn in [false, true] {
                        check_rank_k::<T>(n, k, uplo, turn, &mut rng);
                    }
                }
            }
        }
        for _ in 0..200 {
            let (n, k) = (1 + rng.below(60), 1 + rng.below(12));
            check_rank_k::<T>(n, k, rng.pick(&UPLO), rng.below(2) == 0, &mut rng);
        }
    }
    for_each_type!(run);
}

/// More rows and inner products than are packed at once (128 and 256).
#[test]
fn rank_k_updates_of_several_blocks() {
    let mut rng = Rng(35);
    for uplo in UPLO {
        check_rank_k::<c128>(140, 257, uplo, uplo == Uplo::Upper, &mut rng);
    }
}

/// Options that have no meaning for complex numbers are refused.
#[test]
fn rank_k_updates_refuse_wrong_conjugation() {
    let refused = |f: unsafe fn(Trans, *mut c128), trans: Trans| {
        let mut c = [c128::new(1.0, 0.0); 1];
        let p = std::panic::AssertUnwindSafe(c.as_mut_ptr());
        std::panic::catch_unwind(move || unsafe { f(trans, { p }.0) }).is_err()
    };
    const ONE: c128 = c128::new(1.0, 0.0);
    unsafe fn run_syrk(trans: Trans, c: *mut c128) {
        syrk(Uplo::Lower, trans, 1, 1, ONE, &ONE, 1, 1, ONE, c, 1, 1)
    }
    unsafe fn run_syr2k(trans: Trans, c: *mut c128) {
        syr2k(Uplo::Lower, trans, 1, 1, ONE, &ONE, 1, 1, &ONE, 1, 1, ONE, c, 1, 1)
    }
    unsafe fn run_herk(trans: Trans, c: *mut c128) {
        herk(Uplo::Lower, trans, 1, 1, 1.0, &ONE, 1, 1, 1.0, c, 1, 1)
    }
    unsafe fn run_her2k(trans: Trans, c: *mut c128) {
        her2k(Uplo::Lower, trans, 1, 1, ONE, &ONE, 1, 1, &ONE, 1, 1, 1.0, c, 1, 1)
    }
    for f in [run_syrk as unsafe fn(_, _), run_syr2k] {
        for (trans, bad) in TRANS.into_iter().zip([false, false, true, true]) {
            assert_eq!(refused(f, trans), bad, "{trans:?}");
        }
    }
    for f in [run_herk as unsafe fn(_, _), run_her2k] {
        for (trans, bad) in TRANS.into_iter().zip([false, true, false, true]) {
            assert_eq!(refused(f, trans), bad, "{trans:?}");
        }
    }
}

#[test]
fn rank_k_updates_without_products() {
    fn run<T: BlasScalar>() {
        let none = std::ptr::dangling::<T>();
        let half = T::Real::from_f64_real(0.5);
        for uplo in UPLO {
            for (k, alpha) in [(0, T::Real::ONE), (3, T::Real::ZERO)] {
                let start = Grid::<T>::new(3, 3, |_, _| {
                    T::from_parts(T::Real::from_f64_real(2.0), T::Real::ONE)
                });
                let mut sc = Stored::new(&start, Layout::Columns(1));
                let (rs, cs) = (sc.rs, sc.cs);
                let c = sc.ptr_mut();
                unsafe { herk(uplo, Trans::No, 3, k, alpha, none, 1, 3, half, c, rs, cs) };
                let scaled = start.map(|i, j, v| {
                    let v = v.scale(half);
                    if i == j { T::from_real(v.real()) } else { v }
                });
                assert_same(&sc.load(), &only_triangle(uplo, &scaled, &start), || "herk".into());
            }
        }
        unsafe {
            let c = none.cast_mut();
            syrk(Uplo::Lower, Trans::No, 0, 3, T::ONE, none, 1, 3, T::ZERO, c, 1, 1);
        }
    }
    for_each_type!(run);
}

/// Like the reference, Hermitian updates that add nothing and scale by one do
/// not even clear the imaginary parts of the diagonal.
#[test]
fn hermitian_updates_with_nothing_to_do() {
    fn run<T: BlasScalar>() {
        let none = std::ptr::dangling::<T>();
        let one = T::Real::ONE;
        for uplo in UPLO {
            for (k, alpha) in [(0, T::Real::ONE), (3, T::Real::ZERO)] {
                let start = Grid::<T>::new(3, 3, |i, j| {
                    T::from_parts(T::Real::from_usize(i), T::Real::from_usize(j + 1))
                });
                let mut sc = Stored::new(&start, Layout::Rows(1));
                let (rs, cs) = (sc.rs, sc.cs);
                let c = sc.ptr_mut();
                let (no, factor) = (Trans::No, T::from_real(alpha));
                unsafe {
                    herk(uplo, no, 3, k, alpha, none, 1, 3, one, c, rs, cs);
                    her2k(uplo, no, 3, k, factor, none, 1, 3, none, 1, 3, one, c, rs, cs);
                }
                assert_same(&sc.load(), &start, || format!("{uplo:?} k {k}"));
            }
        }
    }
    for_each_type!(run);
}

#[test]
fn products_with_symmetric_matrices() {
    fn check<T: BlasScalar>(m: usize, n: usize, side: Side, uplo: Uplo, rng: &mut Rng) {
        for hermitian in [false, true] {
            let order = if side == Side::Left { m } else { n };
            let (full, given) = symmetric::<T>(order, uplo, hermitian, rng);
            let b = Grid::<T>::ints(m, n, rng);
            let (alpha, beta) = (rng.int(), rng.pick(&[T::ZERO, T::ONE, rng_int(&mut Rng(7))]));
            let c = if beta == T::ZERO { Grid::nan(m, n) } else { Grid::ints(m, n, rng) };
            let product = if side == Side::Left { full.times(&b) } else { b.times(&full) };
            let want = product.combine(alpha, beta, &c);
            let layouts = [rng.pick(&LAYOUTS), rng.pick(&LAYOUTS), rng.pick(&LAYOUTS)];
            let (sa, sb) = (Stored::new(&given, layouts[0]), Stored::new(&b, layouts[1]));
            let mut sc = Stored::new(&c, layouts[2]);
            let (rsc, csc) = (sc.rs, sc.cs);
            let level = rng.pick(&levels());
            let f = if hermitian { hemm } else { symm };
            cpu::with_level(level, || unsafe {
                let (a, b, c) = (sa.ptr(), sb.ptr(), sc.ptr_mut());
                f(side, uplo, m, n, alpha, a, sa.rs, sa.cs, b, sb.rs, sb.cs, beta, c, rsc, csc)
            });
            assert_same(&sc.load(), &want, || {
                format!("{level:?} {m}x{n} {side:?} {uplo:?} hermitian {hermitian} {layouts:?}")
            });
        }
    }
    fn run<T: BlasScalar>() {
        let mut rng = Rng(32);
        for side in SIDES {
            for uplo in UPLO {
                for (m, n) in [(1, 1), (1, 7), (7, 1), (2, 3), (9, 8), (25, 13), (12, 40)] {
                    for _ in 0..4 {
                        check::<T>(m, n, side, uplo, &mut rng);
                    }
                }
                // The matrix is written out 256 columns at a time.
                let (m, n) = if side == Side::Left { (259, 3) } else { (3, 259) };
                check::<T>(m, n, side, uplo, &mut rng);
            }
        }
    }
    for_each_type!(run);
}

fn rng_int<T: BlasScalar>(rng: &mut Rng) -> T {
    rng.int()
}

/// `trmm` against the full product, and `trsm` as its inverse.
fn check_triangular<T: BlasScalar>(
    m: usize,
    n: usize,
    (side, uplo, trans, diag): (Side, Uplo, Trans, Diag),
    rng: &mut Rng,
) {
    let order = if side == Side::Left { m } else { n };
    let (full, given) = triangular::<T>(order, uplo, diag, rng);
    let x = Grid::<T>::ints(m, n, rng);
    let op = full.op(trans);
    let alpha: T = rng.pick(&[T::ONE, -T::ONE, T::from_f64(2.0)]);
    let product = if side == Side::Left { op.times(&x) } else { x.times(&op) };
    let want = product.map(|_, _, v| v * alpha);
    let (la, lb) = (rng.pick(&LAYOUTS), rng.pick(&LAYOUTS));
    let sa = Stored::new(&given, la);
    let level = rng.pick(&levels());
    let what = || format!("{level:?} {m}x{n} {side:?} {uplo:?} {trans:?} {diag:?} {la:?} {lb:?}");
    cpu::with_level(level, || unsafe {
        let (a, rsa, csa) = (sa.ptr(), sa.rs, sa.cs);
        let mut sb = Stored::new(&x, lb);
        let (rsb, csb) = (sb.rs, sb.cs);
        let b = sb.ptr_mut();
        trmm(side, uplo, trans, diag, m, n, alpha, a, rsa, csa, b, rsb, csb);
        assert_same(&sb.load(), &want, || format!("trmm {}", what()));

        let mut sb = Stored::new(&product, lb);
        let b = sb.ptr_mut();
        trsm(side, uplo, trans, diag, m, n, alpha, a, rsa, csa, b, rsb, csb);
        let want = x.map(|_, _, v| v * alpha);
        assert_same(&sb.load(), &want, || format!("trsm {}", what()));
    });
}

#[test]
fn triangular_products_and_solutions() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(33);
        for side in SIDES {
            for uplo in UPLO {
                for trans in TRANS {
                    for diag in DIAGS {
                        let options = (side, uplo, trans, diag);
                        for (m, n) in [(1, 1), (1, 6), (6, 1), (5, 4), (23, 25), (33, 9), (9, 33)] {
                            check_triangular::<T>(m, n, options, &mut rng);
                        }
                        // Triangles of up to 32 (24) are handled by kernels.
                        let order = rng.pick(&[24, 32, 48, 49, 64, 65, 97]);
                        let other = 1 + rng.below(20);
                        let (m, n) =
                            if side == Side::Left { (order, other) } else { (other, order) };
                        check_triangular::<T>(m, n, options, &mut rng);
                    }
                }
            }
        }
        // Panels of 1, 2, 4 and 8 vectors.
        for n in 2..70 {
            let options = (Side::Left, rng.pick(&UPLO), rng.pick(&TRANS), rng.pick(&DIAGS));
            check_triangular::<T>(5, n, options, &mut rng);
        }
        for n in [127, 128, 129, 200, 257] {
            check_triangular::<T>(
                6,
                n,
                (Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit),
                &mut rng,
            );
        }
    }
    for_each_type!(run);
}

#[test]
fn triangular_matrix_with_zero_alpha() {
    fn run<T: BlasScalar>() {
        let none = std::ptr::dangling::<T>();
        for f in [trmm::<T>, trsm::<T>] {
            let mut sb = Stored::new(&Grid::<T>::nan(3, 4), Layout::Rows(1));
            let (rs, cs) = (sb.rs, sb.cs);
            let (b, zero) = (sb.ptr_mut(), T::ZERO);
            let (side, lower, no) = (Side::Left, Uplo::Lower, Trans::No);
            unsafe {
                f(side, lower, no, Diag::NonUnit, 3, 4, zero, none, 1, 3, b, rs, cs);
                f(side, lower, no, Diag::Unit, 0, 4, zero, none, 1, 3, none.cast_mut(), 1, 1);
                f(side, lower, no, Diag::Unit, 4, 0, zero, none, 1, 4, none.cast_mut(), 1, 4);
            }
            assert_same(&sb.load(), &Grid::new(3, 4, |_, _| T::ZERO), || "zero alpha".into());
        }
    }
    for_each_type!(run);
}

/// The kernels read a copy of the triangle in which the other half is junk, so
/// special values must neither appear from there nor get lost.
#[test]
fn special_values_in_triangular_operations() {
    fn run<T: BlasScalar>() {
        let inf = T::from_real(T::Real::INFINITY);
        let n = 6;
        for cols in [2, 9, 40] {
            for level in levels() {
                // Row 3 of B is inf in the last column only.
                let b = Grid::<T>::new(
                    n,
                    cols,
                    |i, j| {
                        if (i, j) == (3, cols - 1) { inf } else { T::ONE }
                    },
                );
                let identity = Grid::<T>::new(n, n, |i, j| if i == j { T::ONE } else { T::ZERO });
                let sa = Stored::new(&identity, Layout::Columns(0));
                for solve in [false, true] {
                    let mut sb = Stored::new(&b, Layout::Columns(0));
                    let (p, ld) = (sb.ptr_mut(), sb.cs);
                    let f = if solve { trsm } else { trmm };
                    let (side, lower, no) = (Side::Left, Uplo::Lower, Trans::No);
                    cpu::with_level(level, || unsafe {
                        let (a, lda) = (sa.ptr(), sa.cs);
                        f(side, lower, no, Diag::Unit, n, cols, T::ONE, a, 1, lda, p, 1, ld)
                    });
                    let got = sb.load();
                    for j in 0..cols {
                        for i in 0..n {
                            // Below the inf, 0 * inf gives NaN.
                            let special = j == cols - 1 && i > 3;
                            assert_eq!(got.at(i, j).is_nan(), special, "{level:?} ({i}, {j})");
                        }
                    }
                    assert!(!got.at(3, cols - 1).is_finite());
                }
                // A zero on the diagonal gives infinities, as in LAPACK.
                let zero = Grid::<T>::new(n, n, |_, _| T::ZERO);
                let sa = Stored::new(&zero, Layout::Columns(0));
                let mut sb = Stored::new(&Grid::<T>::new(n, cols, |_, _| T::ONE), Layout::Rows(0));
                let (p, rs) = (sb.ptr_mut(), sb.rs);
                let (side, lower, no) = (Side::Left, Uplo::Lower, Trans::No);
                cpu::with_level(level, || unsafe {
                    let (a, lda) = (sa.ptr(), sa.cs);
                    trsm(side, lower, no, Diag::NonUnit, n, cols, T::ONE, a, 1, lda, p, rs, 1)
                });
                let got = sb.load();
                assert!((0..cols).all(|j| !got.at(0, j).is_finite()), "{level:?}");
            }
        }
    }
    for_each_type!(run);
}

/// Solving is backward stable: the residual is small compared with `|A| |X|`.
#[test]
fn accuracy_of_solutions() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(34);
        for side in SIDES {
            for uplo in UPLO {
                for level in levels() {
                    let (m, n) = (70, 60);
                    let order = if side == Side::Left { m } else { n };
                    let a = Grid::<T>::new(order, order, |i, j| {
                        if i == j {
                            T::from_f64(4.0) + rng.uniform()
                        } else if stored_in(uplo, i, j) {
                            rng.uniform::<T>().scale(T::Real::from_f64_real(0.1))
                        } else {
                            T::ZERO
                        }
                    });
                    let b = Grid::<T>::uniform(m, n, &mut rng);
                    let sa = Stored::new(&a, Layout::Columns(2));
                    let mut sb = Stored::new(&b, Layout::Rows(1));
                    let (p, rsb, csb) = (sb.ptr_mut(), sb.rs, sb.cs);
                    cpu::with_level(level, || unsafe {
                        let (a, rsa, csa) = (sa.ptr(), sa.rs, sa.cs);
                        let (no, diag) = (Trans::No, Diag::NonUnit);
                        trsm(side, uplo, no, diag, m, n, T::ONE, a, rsa, csa, p, rsb, csb)
                    });
                    let x = sb.load();
                    let back = if side == Side::Left { a.times(&x) } else { x.times(&a) };
                    assert_close(&back, &b, 30.0, || format!("{level:?} {side:?} {uplo:?}"));
                }
            }
        }
    }
    for_each_type!(run);
}
