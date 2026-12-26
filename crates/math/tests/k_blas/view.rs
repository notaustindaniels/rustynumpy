//! `Mat` and `Vector`.

use rustynumpy_math::blas::{BlasScalar, Diag, Mat, RealScalar, Side, Trans, Uplo, Vector};
use rustynumpy_math::c128;

use crate::support::*;

/// The numbers `10 * i + j` in a column-major matrix.
fn numbered(rows: usize, cols: usize, ld: usize) -> Vec<f64> {
    let mut data = vec![-1.0; ld * cols];
    for j in 0..cols {
        for i in 0..rows {
            data[i + j * ld] = (10 * i + j) as f64;
        }
    }
    data
}

#[test]
fn slicing() {
    let mut data = numbered(5, 4, 7);
    let a = Mat::from_slice(&mut data, 5, 4, 7);
    unsafe {
        assert_eq!((a.rows(), a.cols(), a.rs(), a.cs()), (5, 4, 1, 7));
        assert_eq!(a.at(3, 2), 32.0);
        assert_eq!(a.t().at(2, 3), 32.0);
        let s = a.sub(1, 2, 3, 2);
        assert_eq!((s.rows(), s.cols(), s.at(0, 0), s.at(2, 1)), (3, 2, 12.0, 33.0));
        assert_eq!(a.from(4, 1).row(0).to_vec(), [41.0, 42.0, 43.0]);
        assert_eq!(a.col(3).to_vec(), [3.0, 13.0, 23.0, 33.0, 43.0]);
        assert_eq!(a.col(3).from(2).to_vec(), [23.0, 33.0, 43.0]);
        assert_eq!(a.col(0).reversed().to_vec(), [40.0, 30.0, 20.0, 10.0, 0.0]);
        assert_eq!(a.diag().to_vec(), [0.0, 11.0, 22.0, 33.0]);
        assert_eq!(a.t().diag().to_vec(), [0.0, 11.0, 22.0, 33.0]);
        let (top, bottom) = a.split_rows(2);
        assert_eq!((top.rows(), bottom.rows(), bottom.at(0, 0)), (2, 3, 20.0));
        let (left, right) = a.split_cols(1);
        assert_eq!((left.cols(), right.cols(), right.at(0, 0)), (1, 3, 1.0));
        // Empty blocks may lie just outside.
        assert!(a.sub(5, 4, 0, 0).is_empty());
        assert!(a.from(5, 0).is_empty());
        assert!(a.col(0).from(5).is_empty());
        assert_eq!(a.row(1).as_column().at(2, 0), 12.0);
        assert_eq!(a.row(1).as_row().at(0, 2), 12.0);
        a.set(0, 0, 5.0);
        *a.at_ptr(1, 0) += 1.0;
        a.row(4).sub(1, 2).fill(9.0);
    }
    assert_eq!((data[0], data[1]), (5.0, 11.0));
    assert_eq!((data[4 + 7], data[4 + 14], data[4 + 21]), (9.0, 9.0, 43.0));
}

#[test]
fn filling_and_copying() {
    let mut data = numbered(3, 4, 3);
    let mut other = vec![0.0; 12];
    let a = Mat::from_slice(&mut data, 3, 4, 3);
    // A row-major destination.
    let b = Mat::new(other.as_mut_ptr(), 3, 4, 4, 1);
    unsafe {
        b.copy_from(a);
        for i in 0..3 {
            for j in 0..4 {
                assert_eq!(b.at(i, j), a.at(i, j));
            }
        }
        a.fill(2.0, 1.0);
        assert_eq!(a.row(1).to_vec(), [2.0, 1.0, 2.0, 2.0]);
        a.scale(0.5);
        assert_eq!(a.row(1).to_vec(), [1.0, 0.5, 1.0, 1.0]);
    }
    assert_eq!(other[4..8], [10.0, 11.0, 12.0, 13.0]);
    let mut z = [c128::new(1.0, 2.0), c128::new(3.0, -4.0)];
    unsafe { Vector::from_slice(&mut z).conjugate() };
    assert_eq!(z, [c128::new(1.0, -2.0), c128::new(3.0, 4.0)]);
}

#[test]
#[should_panic(expected = "slice too short")]
fn short_slices_are_refused() {
    Mat::from_slice(&mut [0.0f64; 10], 3, 4, 3);
}

#[cfg(debug_assertions)]
#[test]
fn bounds_are_checked_in_debug_builds() {
    let refused = |f: fn(Mat<f64>)| {
        std::panic::catch_unwind(move || {
            let mut data = vec![0.0; 12];
            f(Mat::from_slice(&mut data, 3, 4, 3))
        })
        .is_err()
    };
    assert!(refused(|a| unsafe { a.set(3, 0, 1.0) }));
    assert!(refused(|a| unsafe {
        a.at(0, 4);
    }));
    assert!(refused(|a| {
        a.sub(1, 0, 3, 1);
    }));
    assert!(refused(|a| {
        a.from(0, 5);
    }));
    assert!(refused(|a| {
        a.col(4);
    }));
    assert!(refused(|a| {
        a.row(3);
    }));
    assert!(refused(|a| {
        a.col(0).sub(2, 2);
    }));
    assert!(refused(|a| {
        a.order();
    }));
    assert!(refused(|a| unsafe { a.gemm(1.0, a, a, 0.0) }));
    assert!(refused(|a| unsafe { a.col(0).axpy(1.0, a.row(0)) }));
    assert!(!refused(|a| {
        a.sub(1, 1, 2, 3);
    }));
}

/// The methods pass their arguments on in the right places.
#[test]
fn operations() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(51);
        let (m, n) = (6, 5);
        let a = Grid::<T>::ints(m, n, &mut rng);
        let b = Grid::<T>::ints(m, n, &mut rng);
        let x = Grid::<T>::ints(n, 1, &mut rng);
        let y = Grid::<T>::ints(m, 1, &mut rng);
        let two = T::from_f64(2.0);
        let alpha: T = rng.int();
        let mat = |s: &mut Stored<T>| Mat::new(s.ptr_mut(), s.rows, s.cols, s.rs, s.cs);
        let vector = |s: &mut Stored<T>| Vector::new(s.ptr_mut(), s.rows, s.rs);
        let (mut sa, mut sb) =
            (Stored::new(&a, Layout::Columns(2)), Stored::new(&b, Layout::Rows(1)));
        let (mut sx, mut sy) = (stored_vector(&x, 2), stored_vector(&y, 1));
        let (va, vb, vx, vy) = (mat(&mut sa), mat(&mut sb), vector(&mut sx), vector(&mut sy));
        let fresh = |g: &Grid<T>| Stored::new(g, Layout::Columns(1));
        unsafe {
            let c = Grid::<T>::ints(n, n, &mut rng);
            let mut sc = fresh(&c);
            mat(&mut sc).gemm(alpha, va.h(), vb, two);
            let want = a.op(Trans::ConjTrans).times(&b).combine(alpha, two, &c);
            assert_same(&sc.load(), &want, || "gemm".into());
            let mut sc = fresh(&Grid::ints(m, m, &mut rng));
            mat(&mut sc).gemm(T::ONE, va.conj(), vb.op(Trans::Trans), T::ZERO);
            let want = a.op(Trans::Conj).times(&b.op(Trans::Trans));
            assert_same(&sc.load(), &want, || "gemm".into());

            let mut sv = fresh(&y);
            vector(&mut sv).gemv(alpha, va, vx, two);
            assert_same(&sv.load(), &a.times(&x).combine(alpha, two, &y), || "gemv".into());
            let mut sv = fresh(&x);
            vector(&mut sv).gemv(alpha, va.h(), vy, two);
            let want = a.op(Trans::ConjTrans).times(&y).combine(alpha, two, &x);
            assert_same(&sv.load(), &want, || "gemv".into());

            for conj in [false, true] {
                let mut sc = fresh(&a);
                let c = mat(&mut sc);
                if conj {
                    c.gerc(alpha, vy, vx)
                } else {
                    c.geru(alpha, vy, vx)
                }
                let right = x.op(if conj { Trans::ConjTrans } else { Trans::Trans });
                let want = y.times(&right).combine(alpha, T::ONE, &a);
                assert_same(&sc.load(), &want, || "ger".into());
            }

            // Triangular and Hermitian operations.
            let (full, given) =
                crate::level2::triangular::<T>(m, Uplo::Upper, Diag::NonUnit, &mut rng);
            let mut st = fresh(&given);
            let t = mat(&mut st);
            let (upper, adjoint, diag) = (Uplo::Upper, Trans::ConjTrans, Diag::NonUnit);
            let mut sc = fresh(&b);
            let c = mat(&mut sc);
            c.trmm(Side::Left, upper, adjoint, diag, T::ONE, t);
            assert_same(&sc.load(), &full.op(adjoint).times(&b), || "trmm".into());
            c.trsm(Side::Left, upper, adjoint, diag, two, t);
            assert_same(&sc.load(), &b.map(|_, _, v| v * two), || "trsm".into());
            let mut sv = fresh(&y);
            let v = vector(&mut sv);
            v.trmv(upper, adjoint, diag, t);
            assert_same(&sv.load(), &full.op(adjoint).times(&y), || "trmv".into());
            v.trsv(upper, adjoint, diag, t);
            assert_same(&sv.load(), &y, || "trsv".into());

            let (full, given) = crate::level2::symmetric::<T>(m, Uplo::Lower, true, &mut rng);
            let mut sh = fresh(&given);
            let h = mat(&mut sh);
            let mut sv = fresh(&y);
            let other = Grid::<T>::ints(m, 1, &mut rng);
            let mut so = fresh(&other);
            vector(&mut sv).hemv(Uplo::Lower, alpha, h, vector(&mut so), two);
            let want = full.times(&other).combine(alpha, two, &y);
            assert_same(&sv.load(), &want, || "hemv".into());

            let lower = |new: &Grid<T>| crate::level2::only_triangle(Uplo::Lower, new, &given);
            let real = T::Real::from_f64_real(3.0);
            let up = |v: T::Real| T::from_real(v);
            h.her2(Uplo::Lower, alpha, vy, vector(&mut so));
            let sum = y.times(&other.op(adjoint)).combine(alpha, T::ONE, &full);
            let sum = other.times(&y.op(adjoint)).combine(alpha.conj(), T::ONE, &sum);
            assert_same(&sh.load(), &lower(&sum), || "her2".into());
            mat(&mut sh).herk(Uplo::Lower, Trans::No, real, va, real);
            let sum = a.times(&a.op(adjoint)).combine(up(real), up(real), &sum);
            assert_same(&sh.load(), &lower(&sum), || "herk".into());
            mat(&mut sh).her2k(Uplo::Lower, Trans::No, alpha, va, vb, real);
            let sum = a.times(&b.op(adjoint)).combine(alpha, up(real), &sum);
            let sum = b.times(&a.op(adjoint)).combine(alpha.conj(), T::ONE, &sum);
            assert_same(&sh.load(), &lower(&sum), || "her2k".into());
        }
    }
    for_each_type!(run);
}

#[test]
fn vector_operations() {
    let mut data = [1.0, -4.0, 2.0, 3.0, 0.0, -4.0];
    let mut other = [1.0, 1.0, 2.0];
    let p = data.as_mut_ptr();
    let odd = Vector::new(p, 3, 2); // 1, 2, 0
    let even = Vector::new(p.wrapping_add(1), 3, 2); // -4, 3, -4
    let w = Vector::from_slice(&mut other);
    unsafe {
        assert_eq!((odd.dotu(w), odd.dotc(even)), (3.0, 2.0));
        assert_eq!((even.asum(), even.iamax(), even.nrm2()), (11.0, 0, 41f64.sqrt()));
        w.axpy(2.0, odd);
        assert_eq!(w.to_vec(), [3.0, 5.0, 2.0]);
        w.scal(2.0);
        w.scal_real(0.5);
        w.swap(odd);
        assert_eq!((w.to_vec(), odd.to_vec()), (vec![1.0, 2.0, 0.0], vec![3.0, 5.0, 2.0]));
        w.rot(even, 0.0, 1.0);
        assert_eq!((w.to_vec(), even.to_vec()), (vec![-4.0, 3.0, -4.0], vec![-1.0, -2.0, 0.0]));
        w.copy_from(even);
        assert_eq!(w.to_vec(), [-1.0, -2.0, 0.0]);
    }
}
