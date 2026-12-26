//! Vector operations.

use rustynumpy_math::blas::{
    BlasScalar, RealScalar, asum, axpy, copy, cpu, dot, dotc, dotu, iamax, nrm2, rot, scal,
    scal_real, scale_matrix, swap,
};
use rustynumpy_math::{c64, c128};

use crate::support::*;

/// Around every vector length and unrolling, and around the 512 elements that
/// are gathered at a time.
const LENGTHS: [usize; 27] = [
    0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64, 65, 100, 129, 511, 512, 513,
    1024, 1100,
];
const STRIDES: [isize; 5] = [1, 2, -1, -3, 5];

#[test]
fn dot_products() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(11);
        for level in levels() {
            for n in LENGTHS {
                let (x, y) = (Grid::<T>::ints(n, 1, &mut rng), Grid::<T>::ints(n, 1, &mut rng));
                let mut plain = T::ZERO;
                let mut conjugated = T::ZERO;
                for i in 0..n {
                    plain += x.at(i, 0) * y.at(i, 0);
                    conjugated += x.at(i, 0).conj() * y.at(i, 0);
                }
                for incx in STRIDES {
                    for incy in STRIDES {
                        let (sx, sy) = (stored_vector(&x, incx), stored_vector(&y, incy));
                        cpu::with_level(level, || unsafe {
                            let what = format!("{level:?} n {n} strides {incx} {incy}");
                            let (p, q) = (sx.ptr(), sy.ptr());
                            assert_eq!(dotu(n, p, incx, q, incy), plain, "{what}");
                            assert_eq!(dotc(n, p, incx, q, incy), conjugated, "{what}");
                            assert_eq!(dot(n, p, incx, true, q, incy), conjugated, "{what}");
                        });
                    }
                }
                if n > 0 {
                    // A zero stride repeats the first element.
                    let (sx, sy) = (stored_vector(&x, 1), stored_vector(&y, 1));
                    let mut sum = T::ZERO;
                    (0..n).for_each(|i| sum += y.at(i, 0));
                    let got =
                        cpu::with_level(level, || unsafe { dotu(n, sx.ptr(), 0, sy.ptr(), 1) });
                    assert_eq!(got, x.at(0, 0) * sum);
                }
            }
        }
    }
    for_each_type!(run);
}

#[test]
fn updates() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(12);
        for level in levels() {
            for n in LENGTHS {
                let (x, y) = (Grid::<T>::ints(n, 1, &mut rng), Grid::<T>::ints(n, 1, &mut rng));
                for alpha in [T::ZERO, T::ONE, -T::ONE, rng.int(), rng.int()] {
                    let (incx, incy) = (rng.pick(&STRIDES), rng.pick(&STRIDES));
                    let what = || format!("{level:?} n {n} strides {incx} {incy} alpha {alpha:?}");
                    let sx = stored_vector(&x, incx);
                    let mut sy = stored_vector(&y, incy);
                    let real = alpha.real();
                    cpu::with_level(level, || unsafe {
                        axpy(n, alpha, sx.ptr(), incx, sy.ptr_mut(), incy);
                        assert_same(&sy.load(), &x.combine(alpha, T::ONE, &y), what);

                        let mut sy = stored_vector(&y, incy);
                        scal(n, alpha, sy.ptr_mut(), incy);
                        assert_same(&sy.load(), &y.map(|_, _, v| alpha * v), what);

                        let mut sy = stored_vector(&y, incy);
                        scal_real(n, real, sy.ptr_mut(), incy);
                        assert_same(&sy.load(), &y.map(|_, _, v| v.scale(real)), what);

                        let mut sy = stored_vector(&Grid::<T>::nan(n, 1), incy);
                        copy(n, sx.ptr(), incx, sy.ptr_mut(), incy);
                        assert_same(&sy.load(), &x, what);

                        let mut sx = stored_vector(&x, incx);
                        let mut sy = stored_vector(&y, incy);
                        swap(n, sx.ptr_mut(), incx, sy.ptr_mut(), incy);
                        assert_same(&sx.load(), &y, what);
                        assert_same(&sy.load(), &x, what);

                        let mut sx = stored_vector(&x, incx);
                        let mut sy = stored_vector(&y, incy);
                        let (c, s) = (T::Real::from_f64_real(3.0), T::Real::from_f64_real(-2.0));
                        rot(n, sx.ptr_mut(), incx, sy.ptr_mut(), incy, c, s);
                        let want_x = x.map(|i, _, v| v.scale(c) + y.at(i, 0).scale(s));
                        let want_y = y.map(|i, _, v| v.scale(c) - x.at(i, 0).scale(s));
                        assert_same(&sx.load(), &want_x, what);
                        assert_same(&sy.load(), &want_y, what);
                    });
                }
            }
        }
    }
    for_each_type!(run);
}

/// `scal` and `rot` round like the reference BLAS at every level.
#[test]
fn scaling_and_rotating_round_every_operation() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(13);
        let n = 77;
        let (x, y) = (Grid::<T>::uniform(n, 1, &mut rng), Grid::<T>::uniform(n, 1, &mut rng));
        let alpha: T = rng.uniform();
        let (c, s) = (rng.uniform::<T>().real(), rng.uniform::<T>().real());
        for level in levels() {
            cpu::with_level(level, || unsafe {
                let mut sx = stored_vector(&x, 1);
                scal(n, alpha, sx.ptr_mut(), 1);
                assert_eq!(sx.load().bits(), x.map(|_, _, v| v * alpha).bits(), "{level:?}");
                let (mut sx, mut sy) = (stored_vector(&x, 1), stored_vector(&y, 1));
                rot(n, sx.ptr_mut(), 1, sy.ptr_mut(), 1, c, s);
                let want_x = x.map(|i, _, v| v.scale(c) + y.at(i, 0).scale(s));
                let want_y = y.map(|i, _, v| v.scale(c) - x.at(i, 0).scale(s));
                assert_eq!(sx.load().bits(), want_x.bits(), "{level:?}");
                assert_eq!(sy.load().bits(), want_y.bits(), "{level:?}");
            });
        }
    }
    for_each_type!(run);
}

#[test]
fn scaling_reaches_nan_and_inf() {
    fn run<T: BlasScalar>() {
        let special = [T::Real::NAN, T::Real::INFINITY, T::Real::ONE];
        let x = Grid::<T>::new(3, 1, |i, _| T::from_real(special[i]));
        for level in levels() {
            for inc in [1, 2] {
                let mut sx = stored_vector(&x, inc);
                cpu::with_level(level, || unsafe { scal(3, T::ZERO, sx.ptr_mut(), inc) });
                let got = sx.load();
                assert!(got.at(0, 0).is_nan() && got.at(1, 0).is_nan(), "{level:?} {got:?}");
                assert_eq!(got.at(2, 0), T::ZERO);
            }
        }
        // A zero factor of axpy leaves y alone, as in the reference.
        let (sx, mut sy) =
            (stored_vector(&x, 1), stored_vector(&Grid::<T>::ints(3, 1, &mut Rng(1)), 1));
        let before = sy.load();
        unsafe { axpy(3, T::ZERO, sx.ptr(), 1, sy.ptr_mut(), 1) };
        assert_same(&sy.load(), &before, || "axpy".into());
    }
    for_each_type!(run);
}

#[test]
fn sums_of_magnitudes_and_largest_magnitude() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(14);
        for level in levels() {
            for n in LENGTHS {
                // Few different values, so that the maximum is often repeated.
                let x = Grid::<T>::ints(n, 1, &mut rng);
                let sum = (0..n).fold(T::Real::ZERO, |s, i| s + x.at(i, 0).abs1());
                let mut best = 0;
                for i in 1..n {
                    if x.at(i, 0).abs1() > x.at(best, 0).abs1() {
                        best = i;
                    }
                }
                for inc in STRIDES {
                    let sx = stored_vector(&x, inc);
                    cpu::with_level(level, || unsafe {
                        assert_eq!(asum(n, sx.ptr(), inc), sum, "{level:?} n {n} stride {inc}");
                        assert_eq!(iamax(n, sx.ptr(), inc), best, "{level:?} n {n} stride {inc}");
                    });
                }
            }
            // One large element at every position.
            for n in [1, 40, 530] {
                for at in 0..n {
                    let x =
                        Grid::<T>::new(n, 1, |i, _| T::from_f64(if i == at { -9.0 } else { 1.0 }));
                    let sx = stored_vector(&x, 1);
                    let got = cpu::with_level(level, || unsafe { iamax(n, sx.ptr(), 1) });
                    assert_eq!(got, at, "{level:?} n {n}");
                }
            }
        }
    }
    for_each_type!(run);
}

/// Comparisons with NaN are false in `idamax`: a NaN is found only in front.
#[test]
fn largest_magnitude_with_nan() {
    fn run<T: BlasScalar>() {
        for level in levels() {
            for inc in [1, 2] {
                for n in [2, 9, 40, 600] {
                    // The numbers grow, so the last one that is no NaN wins.
                    for at in [0, n / 2, n - 1] {
                        let x = Grid::<T>::new(n, 1, |i, _| {
                            if i == at { nan() } else { T::from_f64(1.0 + i as f64) }
                        });
                        let last = if at == n - 1 { n - 2 } else { n - 1 };
                        let want = if at == 0 { 0 } else { last };
                        let sx = stored_vector(&x, inc);
                        let got = cpu::with_level(level, || unsafe { iamax(n, sx.ptr(), inc) });
                        assert_eq!(got, want, "{level:?} n {n} NaN at {at} stride {inc}");
                    }
                    // Infinity is the largest number.
                    let x = Grid::<T>::new(n, 1, |i, _| {
                        T::from_real(if i == n / 2 { -T::Real::INFINITY } else { T::Real::MAX })
                    });
                    let sx = stored_vector(&x, inc);
                    let got = cpu::with_level(level, || unsafe { iamax(n, sx.ptr(), inc) });
                    assert_eq!(got, n / 2);
                }
            }
        }
    }
    for_each_type!(run);
}

#[test]
fn norms_of_special_values() {
    fn run<T: BlasScalar>() {
        let (inf, nan_real) = (T::Real::INFINITY, T::Real::NAN);
        let norm = |values: &[T::Real]| {
            let x: Vec<T> = values.iter().map(|&v| T::from_parts(v, T::Real::ZERO)).collect();
            unsafe { nrm2(x.len(), x.as_ptr(), 1) }
        };
        let r = T::Real::from_f64_real;
        assert_eq!(norm(&[]), r(0.0));
        assert_eq!(norm(&[r(-0.0)]).to_f64().to_bits(), 0);
        assert_eq!(norm(&[r(0.0), r(0.0)]), r(0.0));
        assert_eq!(norm(&[r(-3.0)]), r(3.0));
        assert_eq!(norm(&[r(3.0), r(-4.0)]), r(5.0));
        assert_eq!(norm(&[r(1.0), -inf]), inf);
        assert_eq!(norm(&[inf, inf]), inf);
        assert!(norm(&[inf, nan_real]).is_nan());
        assert!(norm(&[nan_real, inf]).is_nan());
        assert!(norm(&[nan_real]).is_nan());
        assert!(norm(&[r(1.0), nan_real, r(2.0)]).is_nan());
        // Sums of squares outside of the range of the type.
        let big = T::Real::MAX * r(0.25);
        assert_eq!(norm(&[big, -big, big, big]), T::Real::MAX * r(0.5));
        let tiny = T::Real::MIN_POSITIVE;
        assert_eq!(norm(&[tiny * r(3.0), tiny * r(4.0)]), tiny * r(5.0));
        // The smallest subnormal number.
        let least = tiny * T::Real::EPSILON;
        assert_eq!(norm(&[least * r(3.0), least * r(4.0)]), least * r(5.0));
    }
    for_each_type!(run);
    let x = [c128::new(0.0, 3e200), c128::new(-4e200, 0.0)];
    let got = unsafe { nrm2(2, x.as_ptr(), 1) };
    assert!((got - 5e200).abs() <= 1e185, "{got}");
    let x = [c64::new(0.0, f32::NAN), c64::new(1.0, 0.0)];
    assert!(unsafe { nrm2(2, x.as_ptr(), 1) }.is_nan());
    let x = [c64::new(f32::INFINITY, 0.0)];
    assert_eq!(unsafe { nrm2(1, x.as_ptr(), 1) }, f32::INFINITY);
}

#[test]
fn scaling_a_matrix() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(15);
        for (m, n) in [(1, 1), (1, 9), (9, 1), (6, 5), (0, 3), (3, 0)] {
            for layout in LAYOUTS {
                let c = Grid::<T>::ints(m, n, &mut rng);
                for beta in [T::ONE, T::from_f64(-2.0)] {
                    let mut sc = Stored::new(&c, layout);
                    let (rs, cs) = (sc.rs, sc.cs);
                    unsafe { scale_matrix(m, n, beta, sc.ptr_mut(), rs, cs) };
                    assert_same(&sc.load(), &c.map(|_, _, v| v * beta), || format!("{layout:?}"));
                }
                let mut sc = Stored::new(&Grid::<T>::nan(m, n), layout);
                let (rs, cs) = (sc.rs, sc.cs);
                unsafe { scale_matrix(m, n, T::ZERO, sc.ptr_mut(), rs, cs) };
                assert_same(&sc.load(), &c.map(|_, _, _| T::ZERO), || format!("{layout:?}"));
            }
        }
    }
    for_each_type!(run);
}

#[test]
fn scalar_helpers() {
    fn run<T: BlasScalar>() {
        let r = T::Real::from_f64_real;
        let z = T::from_parts(r(3.0), r(-4.0));
        let im = if T::IS_COMPLEX { 4.0 } else { 0.0 };
        assert_eq!(z.abs(), r(if T::IS_COMPLEX { 5.0 } else { 3.0 }));
        assert_eq!(z.abs1(), r(3.0 + im));
        assert_eq!(z.abs_sqr(), r(9.0 + im * im));
        assert_eq!(z.conj().imag(), r(im));
        assert_eq!((z.conj_if(false), z.conj_if(true)), (z, z.conj()));
        assert_eq!(z.safe_div(z), T::ONE);
        assert_eq!(z.recip() * z, T::ONE.safe_div(z) * z);
        assert_eq!(z.scale(r(2.0)).unscale(r(2.0)), z);
        assert_eq!(T::from_f64(1.5), T::from_real(r(1.5)));
        assert_eq!((T::zero(), T::one()), (T::ZERO, T::ONE));
        assert!(z.is_finite() && !z.is_nan());
        assert!(nan::<T>().is_nan() && !nan::<T>().is_finite());
        assert!(!T::from_real(T::Real::INFINITY).is_finite());
        // Halfway between 1 and the next number rounds to even, that is to 1.
        let eps = T::epsilon();
        assert!(r(1.0) + eps > r(1.0) && r(1.0) + eps * r(0.5) == r(1.0));
        // f2c's macros return their second argument if a comparison with NaN fails.
        assert_eq!(RealScalar::max(T::Real::NAN, r(1.0)), r(1.0));
        assert!(RealScalar::max(r(1.0), T::Real::NAN).is_nan());
        assert_eq!(RealScalar::min(r(2.0), r(1.0)), r(1.0));
        assert_eq!(T::Real::MIN_POSITIVE, r(2.0).powi(T::Real::MIN_EXP - 1));
        assert_eq!(T::Real::EPSILON, r(2.0).powi(1 - T::Real::DIGITS));
        assert_eq!(T::Real::MAX, r(2.0).powi(T::Real::MAX_EXP - 1) * (r(2.0) - T::Real::EPSILON));
    }
    for_each_type!(run);
    // Smith's algorithm survives where the textbook formula overflows.
    let big = c128::new(1e300, 1e300);
    assert_eq!(big.safe_div(big), c128::new(1.0, 0.0));
    assert_eq!(c128::new(0.0, 2.0).recip(), c128::new(0.0, -0.5));
    assert_eq!(c64::new(3.0, 0.0).recip(), c64::new(1.0 / 3.0, 0.0));
}
