//! Results do not depend on the number of threads, bit for bit.

use rustynumpy_math::blas::cpu;
use rustynumpy_math::blas::{
    BlasScalar, Diag, Side, Trans, Uplo, gemm, gemv, geru, hemm, hemv, her2k, herk, trmm, trsm,
};
use rustynumpy_math::parallel::{max_threads, set_max_threads};

use crate::support::*;

/// Run `f` with different numbers of threads and compare what it returns.
fn same_for_all_thread_counts<T: BlasScalar>(what: &str, f: impl Fn() -> Grid<T>) {
    let _guard = thread_settings();
    set_max_threads(1);
    let want = f().bits();
    for threads in [4, 3] {
        set_max_threads(threads);
        assert_eq!(max_threads(), threads);
        assert!(f().bits() == want, "{what} differs with {threads} threads");
    }
    set_max_threads(0);
}

fn operation<T: BlasScalar>(
    what: &str,
    out: &Grid<T>,
    layout: Layout,
    f: impl Fn(*mut T, isize, isize),
) {
    // The portable kernels are slow without optimisation.
    for level in levels().into_iter().rev().take(if cfg!(debug_assertions) { 1 } else { 3 }) {
        same_for_all_thread_counts(&format!("{what} {level:?}"), || {
            let mut s = Stored::new(out, layout);
            let (p, rs, cs) = (s.ptr_mut(), s.rs, s.cs);
            cpu::with_level(level, || f(p, rs, cs));
            s.load()
        });
    }
}

#[test]
fn general_products() {
    fn run<T: BlasScalar>(n: usize) {
        let mut rng = Rng(41);
        // Square, tall and wide: split by rows, and by columns. The last one has
        // several blocks of inner products.
        for (m, n, k) in [(n, n + 3, n - 1), (6 * n, 40, n / 2), (9, 20 * n, n), (65, 60, 800)] {
            let (a, b) = (Grid::<T>::uniform(m, k, &mut rng), Grid::<T>::uniform(k, n, &mut rng));
            let c = Grid::<T>::uniform(m, n, &mut rng);
            let (alpha, beta) = (rng.uniform(), rng.uniform());
            let (sa, sb) = (Stored::new(&a, Layout::Rows(0)), Stored::new(&b, Layout::Columns(0)));
            for layout in [Layout::Rows(1), Layout::Columns(0)] {
                operation(&format!("gemm {m}x{n}x{k}"), &c, layout, |c, rsc, csc| unsafe {
                    let (a, b) = (sa.ptr(), sb.ptr());
                    gemm(
                        m, n, k, alpha, a, sa.rs, sa.cs, false, b, sb.rs, sb.cs, true, beta, c,
                        rsc, csc,
                    )
                });
            }
        }
    }
    run::<f64>(140);
    run::<f32>(140);
    run::<rustynumpy_math::c128>(90);
    run::<rustynumpy_math::c64>(90);
}

#[test]
fn matrix_vector_operations() {
    fn run<T: BlasScalar>(n: usize) {
        let mut rng = Rng(42);
        let a = Grid::<T>::uniform(n, n, &mut rng);
        let x = Grid::<T>::uniform(n, 1, &mut rng);
        let y = Grid::<T>::uniform(n, 1, &mut rng);
        let alpha: T = rng.uniform();
        let sx = stored_vector(&x, 1);
        let p = sx.ptr();
        for layout in [Layout::Rows(0), Layout::Columns(0)] {
            let sa = Stored::new(&a, layout);
            let (q, rs, cs) = (sa.ptr(), sa.rs, sa.cs);
            operation("gemv", &y, Layout::Columns(0), |y, _, _| unsafe {
                gemv(Trans::ConjTrans, n, n, alpha, q, rs, cs, p, 1, T::ONE, y, 1)
            });
            operation("hemv", &y, Layout::Columns(0), |y, _, _| unsafe {
                hemv(Uplo::Lower, n, alpha, q, rs, cs, p, 1, T::ONE, y, 1)
            });
            operation("ger", &a, layout, |a, rs, cs| unsafe {
                geru(n, n, alpha, p, 1, p, 1, a, rs, cs)
            });
        }
    }
    run::<f64>(750);
    run::<f32>(750);
    run::<rustynumpy_math::c128>(530);
    run::<rustynumpy_math::c64>(530);
}

#[test]
fn other_matrix_operations() {
    fn run<T: BlasScalar>(n: usize) {
        let mut rng = Rng(43);
        let a = Grid::<T>::new(n, n, |i, j| {
            // Diagonally dominant, for the solver.
            if i == j { T::from_f64(n as f64) } else { rng.uniform() }
        });
        let b = Grid::<T>::uniform(n, n, &mut rng);
        let alpha: T = rng.uniform();
        let (sa, sb) = (Stored::new(&a, Layout::Columns(0)), Stored::new(&b, Layout::Columns(0)));
        let (pa, rsa, csa) = (sa.ptr(), sa.rs, sa.cs);
        let (pb, rsb, csb) = (sb.ptr(), sb.rs, sb.cs);
        let layout = Layout::Columns(1);
        for side in [Side::Left, Side::Right] {
            for (name, f) in [
                ("trsm", trsm::<T> as unsafe fn(_, _, _, _, _, _, _, _, _, _, _, _, _)),
                ("trmm", trmm::<T>),
            ] {
                operation(name, &b, layout, |b, rs, cs| unsafe {
                    let (upper, trans, diag) = (Uplo::Upper, Trans::Trans, Diag::NonUnit);
                    f(side, upper, trans, diag, n, n, alpha, pa, rsa, csa, b, rs, cs)
                });
            }
            operation("hemm", &b, layout, |c, rs, cs| unsafe {
                let (lower, zero) = (Uplo::Lower, T::ZERO);
                hemm(side, lower, n, n, alpha, pa, rsa, csa, pb, rsb, csb, zero, c, rs, cs)
            });
        }
        operation("herk", &b, layout, |c, rs, cs| unsafe {
            let (r, trans) = (alpha.real(), Trans::ConjTrans);
            herk(Uplo::Upper, trans, n, n, r, pa, rsa, csa, r, c, rs, cs)
        });
        operation("her2k", &b, layout, |c, rs, cs| unsafe {
            let (r, no) = (alpha.real(), Trans::No);
            her2k(Uplo::Lower, no, n, n, alpha, pa, rsa, csa, pb, rsb, csb, r, c, rs, cs)
        });
    }
    // One column more than a multiple of every panel width: 513 = 8 * 64 + 1.
    run::<f64>(300);
    run::<f64>(513);
    run::<f32>(300);
    run::<rustynumpy_math::c128>(200);
    run::<rustynumpy_math::c64>(200);
}
