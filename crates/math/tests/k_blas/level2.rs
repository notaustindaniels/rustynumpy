//! Matrix-vector operations.

use rustynumpy_math::blas::cpu;
use rustynumpy_math::blas::{
    BlasScalar, Diag, RealScalar, Trans, Uplo, gemv, gemv_conj, gerc, geru, hemv, her2, symv, syr2,
    trmv, trsv,
};

use crate::support::*;

const STRIDES: [isize; 4] = [1, 2, -1, -3];
pub const TRANS: [Trans; 4] = [Trans::No, Trans::Trans, Trans::ConjTrans, Trans::Conj];
pub const UPLO: [Uplo; 2] = [Uplo::Lower, Uplo::Upper];

fn factors<T: BlasScalar>(rng: &mut Rng) -> (T, T) {
    let all = [T::ZERO, T::ONE, -T::ONE, rng.int(), T::ONE];
    (rng.pick(&all[1..]), rng.pick(&all))
}

#[test]
fn matrix_times_vector() {
    fn check<T: BlasScalar>(m: usize, n: usize, layout: Layout, trans: Trans, rng: &mut Rng) {
        let a = Grid::<T>::ints(m, n, rng);
        let (rows, cols) = if trans.is_transposed() { (n, m) } else { (m, n) };
        let x = Grid::<T>::ints(cols, 1, rng);
        let (alpha, beta) = factors(rng);
        let y = if beta == T::ZERO { Grid::nan(rows, 1) } else { Grid::ints(rows, 1, rng) };
        let (incx, incy) = (rng.pick(&STRIDES), rng.pick(&STRIDES));
        let want = a.op(trans).times(&x).combine(alpha, beta, &y);
        let (sa, sx) = (Stored::new(&a, layout), stored_vector(&x, incx));
        for level in levels() {
            let mut sy = stored_vector(&y, incy);
            cpu::with_level(level, || unsafe {
                let (p, q) = (sx.ptr(), sy.ptr_mut());
                gemv(trans, m, n, alpha, sa.ptr(), sa.rs, sa.cs, p, incx, beta, q, incy)
            });
            assert_same(&sy.load(), &want, || {
                format!("{level:?} {m}x{n} {layout:?} {trans:?} {incx} {incy} {alpha:?} {beta:?}")
            });
        }
    }
    fn run<T: BlasScalar>() {
        let mut rng = Rng(21);
        for m in [1, 2, 3, 4, 5, 8, 9, 16, 17, 33, 40] {
            for n in [1, 2, 3, 4, 5, 7, 8, 20, 35] {
                for trans in TRANS {
                    check::<T>(m, n, rng.pick(&LAYOUTS), trans, &mut rng);
                }
            }
        }
        for layout in LAYOUTS {
            for trans in TRANS {
                check::<T>(19, 11, layout, trans, &mut rng);
                check::<T>(6, 70, layout, trans, &mut rng);
                check::<T>(1, 9, layout, trans, &mut rng);
                check::<T>(9, 1, layout, trans, &mut rng);
            }
        }
        // Rows are handled 4096 at a time.
        check::<T>(4097, 5, Layout::Columns(1), Trans::No, &mut rng);
        check::<T>(5, 4100, Layout::Rows(1), Trans::ConjTrans, &mut rng);
    }
    for_each_type!(run);
}

/// The variant `gemm` uses conjugates the vector as well.
#[test]
fn conjugated_vector() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(22);
        for layout in LAYOUTS {
            for (m, n) in [(9, 7), (1, 6), (6, 1)] {
                let (a, x) = (Grid::<T>::ints(m, n, &mut rng), Grid::<T>::ints(n, 1, &mut rng));
                let (sa, sx) = (Stored::new(&a, layout), stored_vector(&x, 2));
                for conj_a in [false, true] {
                    let op = if conj_a { a.op(Trans::Conj) } else { a.clone() };
                    let want = op.times(&x.op(Trans::Conj));
                    for level in levels() {
                        let mut sy = stored_vector(&Grid::<T>::nan(m, 1), 1);
                        cpu::with_level(level, || unsafe {
                            let (a, x, y) = (sa.ptr(), sx.ptr(), sy.ptr_mut());
                            let one = T::ONE;
                            gemv_conj(conj_a, m, n, one, a, sa.rs, sa.cs, true, x, 2, T::ZERO, y, 1)
                        });
                        assert_same(&sy.load(), &want, || format!("{level:?} {layout:?}"));
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

#[test]
fn matrix_times_vector_without_elements() {
    fn run<T: BlasScalar>() {
        let none = std::ptr::dangling::<T>();
        let mut y = [nan::<T>(); 3];
        unsafe {
            // No columns: beta still applies.
            gemv(Trans::No, 3, 0, T::ONE, none, 1, 3, none, 1, T::ZERO, y.as_mut_ptr(), 1);
            assert_eq!(y, [T::ZERO; 3]);
            gemv(Trans::No, 0, 3, T::ONE, none, 1, 1, none, 1, T::ZERO, none.cast_mut(), 1);
            // A zero alpha leaves A and x unread.
            let mut y = [T::ONE; 3];
            let two = T::from_f64(2.0);
            gemv(Trans::No, 3, 4, T::ZERO, none, 1, 3, none, 1, two, y.as_mut_ptr(), 1);
            assert_eq!(y, [two; 3]);
            hemv(Uplo::Lower, 0, T::ONE, none, 1, 1, none, 1, T::ZERO, none.cast_mut(), 1);
            trsv(Uplo::Lower, Trans::No, Diag::Unit, 0, none, 1, 1, none.cast_mut(), 1);
            geru(0, 3, T::ONE, none, 1, none, 1, none.cast_mut(), 1, 1);
            her2(Uplo::Lower, 0, T::ONE, none, 1, none, 1, none.cast_mut(), 1, 1);
        }
    }
    for_each_type!(run);
}

#[test]
fn nan_and_inf_in_matrix_times_vector() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(23);
        for special in [T::Real::NAN, T::Real::INFINITY] {
            for layout in LAYOUTS {
                let (m, n) = (13, 6);
                let mut a = Grid::<T>::new(m, n, |_, _| T::ONE);
                let x = Grid::<T>::new(n, 1, |_, _| T::ZERO);
                let at = (rng.below(m), rng.below(n));
                a.set(at.0, at.1, T::from_real(special));
                let (sa, sx) = (Stored::new(&a, layout), stored_vector(&x, 1));
                for level in levels() {
                    let mut sy = stored_vector(&Grid::<T>::new(m, 1, |_, _| T::ZERO), 1);
                    cpu::with_level(level, || unsafe {
                        let (p, q) = (sx.ptr(), sy.ptr_mut());
                        gemv(Trans::No, m, n, T::ONE, sa.ptr(), sa.rs, sa.cs, p, 1, T::ONE, q, 1)
                    });
                    let y = sy.load();
                    for i in 0..m {
                        // NaN * 0 and inf * 0 are NaN.
                        assert_eq!(y.at(i, 0).is_nan(), i == at.0, "{level:?} {layout:?} row {i}");
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

#[test]
fn rank_one_updates() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(24);
        for (m, n) in [(1, 1), (1, 8), (8, 1), (3, 4), (17, 9), (9, 34), (70, 3)] {
            for layout in LAYOUTS {
                let a = Grid::<T>::ints(m, n, &mut rng);
                let (x, y) = (Grid::<T>::ints(m, 1, &mut rng), Grid::<T>::ints(n, 1, &mut rng));
                let alpha = rng.pick(&[T::ZERO, T::ONE, rng_int(&mut Rng(m as u64))]);
                let (incx, incy) = (rng.pick(&STRIDES), rng.pick(&STRIDES));
                let (sx, sy) = (stored_vector(&x, incx), stored_vector(&y, incy));
                for conj in [false, true] {
                    let right = y.op(if conj { Trans::ConjTrans } else { Trans::Trans });
                    let want = x.times(&right).combine(alpha, T::ONE, &a);
                    for level in levels() {
                        let mut sa = Stored::new(&a, layout);
                        let (rs, cs) = (sa.rs, sa.cs);
                        let f = if conj { gerc } else { geru };
                        cpu::with_level(level, || unsafe {
                            f(m, n, alpha, sx.ptr(), incx, sy.ptr(), incy, sa.ptr_mut(), rs, cs)
                        });
                        assert_same(&sa.load(), &want, || {
                            format!("{level:?} {m}x{n} {layout:?} conj {conj} {incx} {incy}")
                        });
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

fn rng_int<T: BlasScalar>(rng: &mut Rng) -> T {
    rng.int()
}

/// Is `(i, j)` in the triangle, diagonal included?
pub fn stored_in(uplo: Uplo, i: usize, j: usize) -> bool {
    if uplo == Uplo::Lower { i >= j } else { i <= j }
}

/// A symmetric or Hermitian matrix, and what a caller may pass for it: NaN in
/// the other triangle and (Hermitian) in the imaginary parts of the diagonal.
pub fn symmetric<T: BlasScalar>(
    n: usize,
    uplo: Uplo,
    hermitian: bool,
    rng: &mut Rng,
) -> (Grid<T>, Grid<T>) {
    let half = Grid::<T>::ints(n, n, rng);
    let full = Grid::new(n, n, |i, j| {
        if i == j {
            if hermitian { T::from_real(half.at(i, i).real()) } else { half.at(i, i) }
        } else if i > j {
            half.at(i, j)
        } else {
            half.at(j, i).conj_if(hermitian)
        }
    });
    let given = full.map(|i, j, v| {
        if !stored_in(uplo, i, j) {
            nan()
        } else if i == j && hermitian {
            T::from_parts(v.real(), T::Real::NAN)
        } else {
            v
        }
    });
    (full, given)
}

/// Replace the triangle a routine must not write by the original.
pub fn only_triangle<T: BlasScalar>(uplo: Uplo, new: &Grid<T>, old: &Grid<T>) -> Grid<T> {
    new.map(|i, j, v| if stored_in(uplo, i, j) { v } else { old.at(i, j) })
}

#[test]
fn symmetric_matrix_times_vector() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(25);
        for n in [1, 2, 3, 4, 5, 8, 13, 31, 32, 33, 50, 75] {
            for uplo in UPLO {
                for hermitian in [false, true] {
                    let (full, given) = symmetric::<T>(n, uplo, hermitian, &mut rng);
                    let x = Grid::<T>::ints(n, 1, &mut rng);
                    let (alpha, beta) = factors(&mut rng);
                    let y =
                        if beta == T::ZERO { Grid::nan(n, 1) } else { Grid::ints(n, 1, &mut rng) };
                    let want = full.times(&x).combine(alpha, beta, &y);
                    let (incx, incy) = (rng.pick(&STRIDES), rng.pick(&STRIDES));
                    let sx = stored_vector(&x, incx);
                    for layout in [rng.pick(&LAYOUTS), Layout::Columns(1), Layout::Rows(0)] {
                        let sa = Stored::new(&given, layout);
                        for level in levels() {
                            let mut sy = stored_vector(&y, incy);
                            let f = if hermitian { hemv } else { symv };
                            cpu::with_level(level, || unsafe {
                                let (a, p, q) = (sa.ptr(), sx.ptr(), sy.ptr_mut());
                                f(uplo, n, alpha, a, sa.rs, sa.cs, p, incx, beta, q, incy)
                            });
                            assert_same(&sy.load(), &want, || {
                                format!("{level:?} n {n} {uplo:?} {layout:?} hermitian {hermitian}")
                            });
                        }
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

/// From 725 (real) or 512 (complex) on, the triangle is cut into parts.
#[test]
fn large_symmetric_matrix_times_vector() {
    fn run<T: BlasScalar>(n: usize) {
        let mut rng = Rng(26);
        for uplo in UPLO {
            let (full, given) = symmetric::<T>(n, uplo, true, &mut rng);
            let x = Grid::<T>::ints(n, 1, &mut rng);
            let want = full.times(&x);
            for layout in [Layout::Columns(0), Layout::Rows(1)] {
                let sa = Stored::new(&given, layout);
                let sx = stored_vector(&x, 1);
                let mut sy = stored_vector(&Grid::<T>::nan(n, 1), 1);
                let (p, q) = (sx.ptr(), sy.ptr_mut());
                unsafe { hemv(uplo, n, T::ONE, sa.ptr(), sa.rs, sa.cs, p, 1, T::ZERO, q, 1) };
                assert_same(&sy.load(), &want, || format!("n {n} {uplo:?} {layout:?}"));
            }
        }
    }
    run::<f64>(730);
    run::<f32>(801);
    run::<rustynumpy_math::c128>(515);
}

#[test]
fn rank_two_updates() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(27);
        for n in [1, 2, 5, 8, 17, 33] {
            for uplo in UPLO {
                for hermitian in [false, true] {
                    let (full, _) = symmetric::<T>(n, uplo, hermitian, &mut rng);
                    let (x, y) = (Grid::<T>::ints(n, 1, &mut rng), Grid::<T>::ints(n, 1, &mut rng));
                    let alpha: T = rng.pick(&[T::ONE, T::from_f64(-2.0), rng_int(&mut Rng(3))]);
                    let (turn, other) = if hermitian {
                        (Trans::ConjTrans, alpha.conj())
                    } else {
                        (Trans::Trans, alpha)
                    };
                    let sum = x.times(&y.op(turn)).combine(alpha, T::ONE, &full);
                    let sum = y.times(&x.op(turn)).combine(other, T::ONE, &sum);
                    let old = full.map(|i, j, v| if stored_in(uplo, i, j) { v } else { nan() });
                    let want = only_triangle(uplo, &sum, &old);
                    let (incx, incy) = (rng.pick(&STRIDES), rng.pick(&STRIDES));
                    let (sx, sy) = (stored_vector(&x, incx), stored_vector(&y, incy));
                    for layout in LAYOUTS {
                        let level = rng.pick(&levels());
                        let mut sa = Stored::new(&old, layout);
                        let (rs, cs) = (sa.rs, sa.cs);
                        let f = if hermitian { her2 } else { syr2 };
                        cpu::with_level(level, || unsafe {
                            let (x, y) = (sx.ptr(), sy.ptr());
                            f(uplo, n, alpha, x, incx, y, incy, sa.ptr_mut(), rs, cs)
                        });
                        assert_same(&sa.load(), &want, || {
                            format!("{level:?} n {n} {uplo:?} {layout:?} hermitian {hermitian}")
                        });
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

/// A triangular matrix with units on the diagonal, so that solving with integer
/// solutions is exact, and what a
/// caller may pass for it: NaN in the other triangle and, if `unit`, on the
/// diagonal.
pub fn triangular<T: BlasScalar>(
    n: usize,
    uplo: Uplo,
    diag: Diag,
    rng: &mut Rng,
) -> (Grid<T>, Grid<T>) {
    let r = T::Real::from_f64_real;
    let units = [T::ONE, -T::ONE, T::from_parts(r(1.0), r(0.0))];
    let imaginary = T::from_parts(r(0.0), r(1.0));
    let full = Grid::<T>::new(n, n, |i, j| {
        if i == j {
            match diag {
                Diag::Unit => T::ONE,
                Diag::NonUnit if T::IS_COMPLEX && rng.below(2) == 0 => imaginary,
                Diag::NonUnit => rng.pick(&units),
            }
        } else if stored_in(uplo, i, j) && rng.below(4) == 0 {
            rng.int()
        } else {
            T::ZERO
        }
    });
    let given = full.map(|i, j, v| {
        if stored_in(uplo, i, j) && (i != j || diag == Diag::NonUnit) { v } else { nan() }
    });
    (full, given)
}

#[test]
fn triangular_matrix_and_vector() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(28);
        // Blocks of 48 are handled without gemv.
        for n in [1, 2, 3, 7, 16, 47, 48, 49, 70, 100] {
            for uplo in UPLO {
                for trans in TRANS {
                    for diag in [Diag::NonUnit, Diag::Unit] {
                        let (full, given) = triangular::<T>(n, uplo, diag, &mut rng);
                        let x = Grid::<T>::ints(n, 1, &mut rng);
                        let product = full.op(trans).times(&x);
                        let incx = rng.pick(&STRIDES);
                        for layout in [rng.pick(&LAYOUTS), Layout::Columns(0), Layout::Rows(1)] {
                            let level = rng.pick(&levels());
                            let sa = Stored::new(&given, layout);
                            let what = || {
                                format!("{level:?} n {n} {uplo:?} {trans:?} {diag:?} {layout:?}")
                            };
                            cpu::with_level(level, || unsafe {
                                let (a, rs, cs) = (sa.ptr(), sa.rs, sa.cs);
                                let mut sx = stored_vector(&x, incx);
                                trmv(uplo, trans, diag, n, a, rs, cs, sx.ptr_mut(), incx);
                                assert_same(&sx.load(), &product, || format!("trmv {}", what()));
                                trsv(uplo, trans, diag, n, a, rs, cs, sx.ptr_mut(), incx);
                                assert_same(&sx.load(), &x, || format!("trsv {}", what()));
                            });
                        }
                    }
                }
            }
        }
    }
    for_each_type!(run);
}
