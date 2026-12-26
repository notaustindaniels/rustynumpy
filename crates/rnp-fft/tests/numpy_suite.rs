//! NumPy's own tests of `numpy.fft`, as far as they apply without Python.
//!
//! Ported from `numpy/fft/tests/test_pocketfft.py` and
//! `numpy/fft/tests/test_helper.py`, under the names they have there. Tests of
//! the `out` argument, warnings and memory order concern the Python layer.

mod common;

use common::{Real, bits, complexes, reals};
use rnp_fft::*;
use rnp_math::Complex;

type C64 = Complex<f64>;

const NORMS: [Norm; 3] = [Norm::Backward, Norm::Ortho, Norm::Forward];

/// Real and complex numbers alike.
trait Number: Copy + std::fmt::Debug {
    fn wide(self) -> C64;
}
impl Number for f32 {
    fn wide(self) -> C64 {
        Complex::new(self as f64, 0.0)
    }
}
impl Number for f64 {
    fn wide(self) -> C64 {
        Complex::new(self, 0.0)
    }
}
impl<T: Real> Number for Complex<T> {
    fn wide(self) -> C64 {
        Complex::new(self.re.to_f64(), self.im.to_f64())
    }
}

/// `numpy.testing.assert_allclose`
#[track_caller]
fn assert_allclose(actual: &[impl Number], desired: &[impl Number], rtol: f64, atol: f64) {
    assert_eq!(actual.len(), desired.len(), "shapes differ");
    for (i, (a, d)) in actual.iter().zip(desired).enumerate() {
        let (a, d) = (a.wide(), d.wide());
        let error = f64::hypot(a.re - d.re, a.im - d.im);
        assert!(
            error <= atol + rtol * f64::hypot(d.re, d.im),
            "number {i}: {a:?} {d:?}"
        );
    }
}

/// With the default for `rtol` and the tolerance used by most tests.
#[track_caller]
fn assert_close(actual: &[impl Number], desired: &[impl Number]) {
    assert_allclose(actual, desired, 1e-7, 1e-6);
}

/// Every number divided by `k`.
fn divided(x: &[C64], k: f64) -> Vec<C64> {
    x.iter().map(|z| Complex::new(z.re / k, z.im / k)).collect()
}

fn from_reals(x: &[f64]) -> Vec<C64> {
    x.iter().map(|&x| Complex::new(x, 0.0)).collect()
}

/// `fft1` in the original: the definition of the transform.
fn fft1(x: &[C64]) -> Vec<C64> {
    let n = x.len() as f64;
    let term = |j: usize, k: usize, x: C64| {
        let (sin, cos) = (-2.0 * std::f64::consts::PI * j as f64 * k as f64 / n).sin_cos();
        x * Complex::new(cos, sin)
    };
    (0..x.len())
        .map(|k| {
            x.iter()
                .enumerate()
                .fold(Complex::ZERO, |sum, (j, &x)| sum + term(j, k, x))
        })
        .collect()
}

/// `norm` can also be given by name.
fn norm(name: &str) -> Norm {
    name.parse().unwrap()
}

#[test]
fn test_fft_n() {
    let error = fft(&from_reals(&[1.0, 2.0, 3.0]), Some(0), Norm::Backward).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Invalid number of FFT data points (0) specified."
    );
    assert_eq!(error.class(), ErrorClass::Value);
}

#[test]
fn test_identity() {
    let (x, xr) = (complexes::<f64>(1, 512), reals::<f64>(2, 512));
    for i in 1..512 {
        let spectrum = fft(&x[..i], None, Norm::Backward).unwrap();
        assert_allclose(
            &ifft(&spectrum, None, Norm::Backward).unwrap(),
            &x[..i],
            1e-7,
            1e-12,
        );
        let spectrum = rfft(&xr[..i], None, Norm::Backward).unwrap();
        assert_allclose(
            &irfft(&spectrum, Some(i), Norm::Backward).unwrap(),
            &xr[..i],
            1e-7,
            1e-12,
        );
    }
}

#[test]
fn test_identity_long_short() {
    fn check<T: Real + Number>(spacing: f64) {
        let atol = 5.0 * spacing;
        let (x, xr) = (complexes::<T>(3, 16), reals::<T>(4, 16));
        let (mut xx, mut xxr) = (x.clone(), xr.clone());
        xx.resize(32, Complex::default());
        xxr.resize(32, T::ZERO);
        for i in 1..32 {
            let spectrum = fft(&x, Some(i), Norm::Backward).unwrap();
            let check_c = ifft(&spectrum, Some(i), Norm::Backward).unwrap();
            assert_allclose(&check_c, &xx[..i], 0.0, atol);
            let spectrum = rfft(&xr, Some(i), Norm::Backward).unwrap();
            let check_r = irfft(&spectrum, Some(i), Norm::Backward).unwrap();
            assert_allclose(&check_r, &xxr[..i], 0.0, atol);
        }
    }
    check::<f32>(f32::EPSILON as f64);
    check::<f64>(f64::EPSILON);
}

#[test]
fn test_identity_long_short_reversed() {
    fn check<T: Real + Number>(spacing: f64) {
        let atol = 6.0 * spacing;
        let x = complexes::<T>(5, 16);
        let mut xx = x.clone();
        xx.resize(32, Complex::default());
        for i in 1..32 {
            let y = ifft(&x, Some(i), Norm::Backward).unwrap();
            assert_allclose(
                &fft(&y, Some(i), Norm::Backward).unwrap(),
                &xx[..i],
                0.0,
                atol,
            );
            // For irfft, we can neither recover the imaginary part of the first
            // element, nor the imaginary part of the last element if npts is even.
            let n = i / 2 + 1;
            let mut yy = xx.clone();
            yy[0].im = T::ZERO;
            if i % 2 == 0 {
                yy[n - 1].im = T::ZERO;
            }
            let y = irfft(&x, Some(i), Norm::Backward).unwrap();
            assert_allclose(
                &rfft(&y, Some(i), Norm::Backward).unwrap(),
                &yy[..n],
                0.0,
                atol,
            );
        }
    }
    check::<f32>(f32::EPSILON as f64);
    check::<f64>(f64::EPSILON);
}

#[test]
fn test_fft() {
    let x = complexes::<f64>(6, 30);
    let expected = fft1(&x);
    assert_close(&fft(&x, None, Norm::default()).unwrap(), &expected);
    assert_close(&fft(&x, None, norm("backward")).unwrap(), &expected);
    assert_close(
        &fft(&x, None, norm("ortho")).unwrap(),
        &divided(&expected, 30f64.sqrt()),
    );
    assert_close(
        &fft(&x, None, norm("forward")).unwrap(),
        &divided(&expected, 30.0),
    );
}

#[test]
fn test_ifft() {
    let x = complexes::<f64>(7, 30);
    for norm in NORMS {
        assert_close(
            &ifft(&fft(&x, None, norm).unwrap(), None, norm).unwrap(),
            &x,
        );
        let error = ifft::<f64>(&[], None, norm).unwrap_err();
        assert_eq!(error, FftError::InvalidPoints(0));
    }
}

/// Transforms of a C-contiguous array along one axis.
fn along(
    a: &[C64],
    shape: &[usize],
    axis: isize,
    f: fn(
        &[C64],
        &[usize],
        Option<&[isize]>,
        Option<&[isize]>,
        Norm,
    ) -> Result<(Vec<C64>, Vec<usize>), FftError>,
) -> Vec<C64> {
    f(a, shape, None, Some(&[axis]), Norm::Backward).unwrap().0
}

/// `test_fft2` and `test_fftn`
#[test]
fn test_fftn() {
    for shape in [&[30, 20][..], &[30, 20, 10]] {
        let size: usize = shape.iter().product();
        let x = complexes::<f64>(8, size);
        let mut expected = x.clone();
        for axis in (0..shape.len()).rev() {
            expected = along(&expected, shape, axis as isize, fftn);
        }
        let check = |norm, k: f64| {
            let (out, shape_out) = fftn(&x, shape, None, None, norm).unwrap();
            assert_eq!(shape_out, shape);
            assert_close(&out, &divided(&expected, k));
        };
        check(Norm::Backward, 1.0);
        check(Norm::Ortho, (size as f64).sqrt());
        check(Norm::Forward, size as f64);
    }
}

/// `test_ifft2` and `test_ifftn`
#[test]
fn test_ifftn() {
    for shape in [&[30, 20][..], &[30, 20, 10]] {
        let size: usize = shape.iter().product();
        let x = complexes::<f64>(9, size);
        let mut expected = x.clone();
        for axis in (0..shape.len()).rev() {
            expected = along(&expected, shape, axis as isize, ifftn);
        }
        let check = |norm, k: f64| {
            let (out, shape_out) = ifftn(&x, shape, None, None, norm).unwrap();
            assert_eq!(shape_out, shape);
            assert_close(&divided(&out, k), &expected);
        };
        check(Norm::Backward, 1.0);
        check(Norm::Ortho, (size as f64).sqrt());
        check(Norm::Forward, size as f64);
    }
}

#[test]
fn test_rfft() {
    let x = reals::<f64>(10, 30);
    let z = from_reals(&x);
    for n in [30, 60] {
        let backward = rfft(&x, Some(n), Norm::Backward).unwrap();
        for norm in NORMS {
            let full = fft(&z, Some(n), norm).unwrap();
            assert_close(&full[..n / 2 + 1], &rfft(&x, Some(n), norm).unwrap());
        }
        let k = n as f64;
        assert_close(
            &divided(&backward, k.sqrt()),
            &rfft(&x, Some(n), Norm::Ortho).unwrap(),
        );
        assert_close(
            &divided(&backward, k),
            &rfft(&x, Some(n), Norm::Forward).unwrap(),
        );
    }
}

#[test]
fn test_rfft_even() {
    let x: Vec<f64> = (0..8).map(f64::from).collect();
    let full = fft(&from_reals(&x[..4]), None, Norm::Backward).unwrap();
    assert_allclose(
        &rfft(&x, Some(4), Norm::Backward).unwrap(),
        &full[..3],
        1e-14,
        0.0,
    );
}

#[test]
fn test_rfft_odd() {
    let x = [1.0, 0.0, 2.0, 3.0, -3.0];
    let full = fft(&from_reals(&x), None, Norm::Backward).unwrap();
    assert_allclose(
        &rfft(&x, None, Norm::Backward).unwrap(),
        &full[..3],
        1e-14,
        0.0,
    );
}

#[test]
fn test_irfft() {
    let x = reals::<f64>(11, 30);
    for norm in NORMS {
        assert_close(
            &x,
            &irfft(&rfft(&x, None, norm).unwrap(), None, norm).unwrap(),
        );
    }
}

/// `test_rfft2` and `test_rfftn`
#[test]
fn test_rfftn() {
    for shape in [&[30, 20][..], &[30, 20, 10]] {
        let size: usize = shape.iter().product();
        let x = reals::<f64>(12, size);
        let (full, _) = fftn(&from_reals(&x), shape, None, None, Norm::Backward).unwrap();
        let last = shape[shape.len() - 1];
        let expected: Vec<C64> = full
            .chunks(last)
            .flat_map(|row| &row[..last / 2 + 1])
            .copied()
            .collect();
        for (norm, k) in NORMS
            .into_iter()
            .zip([1.0, (size as f64).sqrt(), size as f64])
        {
            let (out, shape_out) = rfftn(&x, shape, None, None, norm).unwrap();
            assert_eq!(shape_out[..shape.len() - 1], shape[..shape.len() - 1]);
            assert_eq!(shape_out[shape.len() - 1], last / 2 + 1);
            assert_close(&out, &divided(&expected, k));
        }
    }

    // Regression test for gh-27159
    let x = [1.0; 6];
    let (result, shape) = rfftn(
        &x,
        &[2, 3],
        Some(&[10, 20, 40]),
        Some(&[0, 0, 1]),
        Norm::Backward,
    )
    .unwrap();
    assert_eq!(shape, [10, 21]);
    let (step, shape) = rfftn(&x, &[2, 3], Some(&[40]), Some(&[1]), Norm::Backward).unwrap();
    let (step, shape) = fftn(&step, &shape, Some(&[20]), Some(&[0]), Norm::Backward).unwrap();
    let (step, shape) = fftn(&step, &shape, Some(&[10]), Some(&[0]), Norm::Backward).unwrap();
    assert_eq!(shape, [10, 21]);
    assert_close(&result, &step);
}

/// `test_irfft2` and `test_irfftn`
#[test]
fn test_irfftn() {
    for shape in [&[30, 20][..], &[30, 20, 10]] {
        let x = reals::<f64>(13, shape.iter().product());
        for norm in NORMS {
            let (spectrum, half) = rfftn(&x, shape, None, None, norm).unwrap();
            let (out, shape_out) = irfftn(&spectrum, &half, None, None, norm).unwrap();
            assert_eq!(shape_out, shape);
            assert_close(&x, &out);
        }
    }
}

/// The first half of a spectrum of real data, and all of it.
fn hermitian(seed: usize) -> (Vec<C64>, Vec<C64>) {
    let mut x_herm = complexes::<f64>(seed, 16);
    x_herm[0].im = 0.0;
    x_herm[15].im = 0.0;
    let mirrored = x_herm[1..15].iter().rev().map(|z| z.conj());
    let x = x_herm.iter().copied().chain(mirrored).collect();
    (x_herm, x)
}

#[test]
fn test_hfft() {
    let (x_herm, x) = hermitian(14);
    let full = fft(&x, None, Norm::Backward).unwrap();
    assert_close(&full, &hfft(&x_herm, None, Norm::Backward).unwrap());
    assert_close(
        &divided(&full, 30f64.sqrt()),
        &hfft(&x_herm, None, Norm::Ortho).unwrap(),
    );
    assert_close(
        &divided(&full, 30.0),
        &hfft(&x_herm, None, Norm::Forward).unwrap(),
    );
}

#[test]
fn test_ihfft() {
    let (x_herm, _) = hermitian(15);
    for norm in NORMS {
        assert_close(
            &x_herm,
            &ihfft(&hfft(&x_herm, None, norm).unwrap(), None, norm).unwrap(),
        );
    }
}

#[test]
fn test_axes() {
    let shape = [30, 20, 10];
    let x = reals::<f64>(16, 6000);
    let z = from_reals(&x);
    /// `numpy.transpose` of a C-contiguous array.
    fn transpose<A: Copy>(a: &[A], shape: &[usize], axes: [usize; 3]) -> (Vec<A>, Vec<usize>) {
        let strides = [shape[1] * shape[2], shape[2], 1];
        let new = axes.map(|a| shape[a]);
        let step = axes.map(|a| strides[a]);
        let index = |n: usize| {
            let (i, j, k) = (n / (new[1] * new[2]), n / new[2] % new[1], n % new[2]);
            i * step[0] + j * step[1] + k * step[2]
        };
        ((0..a.len()).map(|n| a[index(n)]).collect(), new.to_vec())
    }
    for a in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let axes = a.map(|a| a as isize);
        let axes = Some(&axes[..]);
        let (z_tr, shape_tr) = transpose(&z, &shape, a);
        for op in [fftn::<f64>, ifftn::<f64>] {
            let (op_tr, _) = op(&z_tr, &shape_tr, None, None, Norm::Backward).unwrap();
            let (out, shape_out) = op(&z, &shape, None, axes, Norm::Backward).unwrap();
            assert_close(&op_tr, &transpose(&out, &shape_out, a).0);
        }
        let (x_tr, shape_tr) = transpose(&x, &shape, a);
        let (op_tr, _) = rfftn(&x_tr, &shape_tr, None, None, Norm::Backward).unwrap();
        let (out, shape_out) = rfftn(&x, &shape, None, axes, Norm::Backward).unwrap();
        assert_close(&op_tr, &transpose(&out, &shape_out, a).0);
        let (op_tr, _) = irfftn(&z_tr, &shape_tr, None, None, Norm::Backward).unwrap();
        let (out, shape_out) = irfftn(&z, &shape, None, axes, Norm::Backward).unwrap();
        assert_close(&op_tr, &transpose(&out, &shape_out, a).0);
    }
}

#[test]
fn test_s_negative_1() {
    let x: Vec<f64> = (0..100).map(f64::from).collect();
    for op in [fftn::<f64>, ifftn::<f64>] {
        // should use the whole input array along the first axis
        let (_, shape) = op(
            &from_reals(&x),
            &[10, 10],
            Some(&[-1, 5]),
            Some(&[0, 1]),
            Norm::Backward,
        )
        .unwrap();
        assert_eq!(shape, [10, 5]);
    }
}

#[test]
fn test_all_1d_norm_preserving() {
    // verify that round-trip transforms are norm-preserving
    let x = reals::<f64>(17, 30);
    let length = |x: &[C64]| {
        x.iter()
            .map(|z| z.re * z.re + z.im * z.im)
            .sum::<f64>()
            .sqrt()
    };
    let x_norm = length(&from_reals(&x));
    for n in [30, 60] {
        for norm in NORMS {
            let tmp = fft(&from_reals(&x), Some(n), norm).unwrap();
            let round_trip = ifft(&tmp, Some(n), norm).unwrap();
            assert!((length(&round_trip) - x_norm).abs() < 1e-6);
            let tmp = rfft(&x, Some(n), norm).unwrap();
            let round_trip = irfft(&tmp, Some(n), norm).unwrap();
            assert!((length(&from_reals(&round_trip)) - x_norm).abs() < 1e-6);
            let tmp = ihfft(&x, Some(n), norm).unwrap();
            let round_trip = hfft(&tmp, Some(n), norm).unwrap();
            assert!((length(&from_reals(&round_trip)) - x_norm).abs() < 1e-6);
        }
    }
}

/// `TestFFTThreadSafe`, with lengths that compete for places in the plan cache.
#[test]
fn many_threads() {
    let shape = [40, 200];
    let z = complexes::<f64>(18, 8000);
    let x = reals::<f64>(19, 8000);
    let run = |n: usize| {
        let (s, axes) = ([n as isize], [-1]);
        let (s, axes) = (Some(&s[..]), Some(&axes[..]));
        (
            bits(&fftn(&z, &shape, s, axes, Norm::Backward).unwrap().0),
            bits(&ifftn(&z, &shape, s, axes, Norm::Backward).unwrap().0),
            bits(&rfftn(&x, &shape, s, axes, Norm::Backward).unwrap().0),
            bits(&irfftn(&z, &shape, s, axes, Norm::Backward).unwrap().0),
        )
    };
    let lengths: Vec<usize> = (190..215).collect();
    let expected: Vec<_> = lengths.iter().map(|&n| run(n)).collect();
    std::thread::scope(|scope| {
        for thread in 0..16 {
            let (run, lengths, expected) = (&run, &lengths, &expected);
            scope.spawn(move || {
                for i in 0..lengths.len() {
                    let i = (i * 7 + thread) % lengths.len();
                    assert!(
                        run(lengths[i]) == expected[i],
                        "wrong value for {}",
                        lengths[i]
                    );
                }
            });
        }
    });
}

#[test]
fn test_irfft_with_n_1_regression() {
    // Regression test for gh-25661
    let x = from_reals(&(0..10).map(f64::from).collect::<Vec<_>>());
    assert_eq!(irfft(&x, Some(1), Norm::Backward).unwrap(), [0.0]);
    assert_eq!(hfft(&x, Some(1), Norm::Backward).unwrap(), [0.0]);
    assert_eq!(
        irfft(&[Complex::new(0.0, 0.0)], Some(10), Norm::Backward).unwrap(),
        [0.0; 10]
    );
}

#[test]
fn test_irfft_with_n_large_regression() {
    // Regression test for gh-25679
    let x: Vec<C64> = (0..5).map(|i| Complex::new(i as f64, i as f64)).collect();
    let expected = [
        20.0,
        9.91628173,
        -11.8819096,
        7.1048486,
        -6.62459848,
        4.0,
        -3.37540152,
        -0.16057669,
        1.8819096,
        -20.86055364,
    ];
    assert_allclose(
        &hfft(&x, Some(10), Norm::Backward).unwrap(),
        &expected,
        1e-7,
        0.0,
    );
}

/// `TestFFTShift.test_definition`
#[test]
fn fftshift_definition() {
    for (x, y) in [
        (
            &[0, 1, 2, 3, 4, -4, -3, -2, -1][..],
            &[-4, -3, -2, -1, 0, 1, 2, 3, 4][..],
        ),
        (
            &[0, 1, 2, 3, 4, -5, -4, -3, -2, -1],
            &[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4],
        ),
    ] {
        assert_eq!(fftshift(x), y);
        assert_eq!(ifftshift(y), x);
    }
}

/// `TestFFTShift.test_inverse`
#[test]
fn fftshift_inverse() {
    for n in [0, 1, 4, 9, 100, 211] {
        let x = reals::<f64>(20, n);
        assert_eq!(ifftshift(&fftshift(&x)), x);
    }
}

/// `TestFFTShift.test_axes_keyword`
#[test]
fn fftshift_axes_keyword() {
    let freqs = [0, 1, 2, 3, 4, -4, -3, -2, -1];
    let shifted = [-1, -3, -2, 2, 0, 1, -4, 3, 4];
    for axes in [Some(&[0, 1][..]), Some(&[-1, 0]), None] {
        assert_eq!(fftshiftn(&freqs, &[3, 3], axes).unwrap(), shifted);
        assert_eq!(ifftshiftn(&shifted, &[3, 3], axes).unwrap(), freqs);
    }
}

/// `TestFFTShift.test_uneven_dims`
#[test]
fn fftshift_uneven_dims() {
    let freqs = [0, 1, 2, 3, 4, 5];
    let shape = [3, 2];
    let cases: [(Option<&[isize]>, [i32; 6]); 4] = [
        (Some(&[0]), [4, 5, 0, 1, 2, 3]),
        (Some(&[1]), [1, 0, 3, 2, 5, 4]),
        (Some(&[0, 1]), [5, 4, 1, 0, 3, 2]),
        (None, [5, 4, 1, 0, 3, 2]),
    ];
    for (axes, shifted) in cases {
        assert_eq!(fftshiftn(&freqs, &shape, axes).unwrap(), shifted);
        assert_eq!(ifftshiftn(&shifted, &shape, axes).unwrap(), freqs);
    }
}

/// `TestFFTShift.test_equal_to_original`
#[test]
fn fftshift_equal_to_original() {
    // How they were implemented in NumPy 1.14, given where the second half begins.
    let original = |x: &[usize], (rows, columns): (usize, usize), axes: &[isize], inverse: bool| {
        let order = |n: usize, axis: isize| -> Vec<usize> {
            let p2 = if !axes.contains(&axis) {
                0
            } else if inverse {
                n - n.div_ceil(2)
            } else {
                n.div_ceil(2)
            };
            (p2..n).chain(0..p2).collect()
        };
        let columns_of = order(columns, 1);
        order(rows, 0)
            .into_iter()
            .flat_map(|i| columns_of.iter().map(move |j| i * columns + j))
            .map(|i| x[i])
            .collect::<Vec<_>>()
    };
    for i in 0..16 {
        for j in 0..16 {
            let x: Vec<usize> = (0..i * j).collect();
            for axes in [&[0][..], &[1], &[0, 1]] {
                let shifted = fftshiftn(&x, &[i, j], Some(axes)).unwrap();
                assert_eq!(shifted, original(&x, (i, j), axes, false));
                let shifted = ifftshiftn(&x, &[i, j], Some(axes)).unwrap();
                assert_eq!(shifted, original(&x, (i, j), axes, true));
            }
        }
    }
}

/// `TestFFTFreq.test_definition` and `TestRFFTFreq.test_definition`
#[test]
fn fftfreq_definition() {
    use std::f64::consts::PI;
    let scaled = |k: f64, x: Vec<f64>| x.into_iter().map(|x| k * x).collect::<Vec<_>>();
    // `assert_array_almost_equal`
    let check = |actual: Vec<f64>, desired: &[f64]| assert_allclose(&actual, desired, 0.0, 1.5e-6);
    for (n, x, half) in [
        (
            9,
            &[0., 1., 2., 3., 4., -4., -3., -2., -1.][..],
            &[0., 1., 2., 3., 4.][..],
        ),
        (
            10,
            &[0., 1., 2., 3., 4., -5., -4., -3., -2., -1.],
            &[0., 1., 2., 3., 4., 5.],
        ),
    ] {
        let k = n as f64;
        check(scaled(k, fftfreq(n, 1.0).unwrap()), x);
        check(scaled(k * PI, fftfreq(n, PI).unwrap()), x);
        check(scaled(k, rfftfreq(n, 1.0).unwrap()), half);
        check(scaled(k * PI, rfftfreq(n, PI).unwrap()), half);
    }
}

/// `TestIRFFTN.test_not_last_axis_success`
#[test]
fn irfftn_not_last_axis_success() {
    let a = complexes::<f64>(21, 2 * 16 * 8 * 32);
    let (_, shape) = irfftn(&a, &[2, 16, 8, 32], None, Some(&[-2]), Norm::Backward).unwrap();
    assert_eq!(shape, [2, 16, 14, 32]);
}

/// Not in the original: the texts of the other errors, which NumPy's callers get to
/// see too.
#[test]
fn error_messages() {
    use ErrorClass::*;
    let z = complexes::<f64>(22, 6);
    let of_fftn = |s: Option<&[isize]>, axes: &[isize]| {
        fftn(&z, &[2, 3], s, Some(axes), Norm::Backward).unwrap_err()
    };
    let cases = [
        (
            "both".parse::<Norm>().unwrap_err(),
            Value,
            "Invalid norm value both; should be \"backward\", \"ortho\" or \"forward\".",
        ),
        (
            irfft(&z[..1], None, Norm::Backward).unwrap_err(),
            Value,
            "Invalid number of FFT data points (0) specified.",
        ),
        (
            of_fftn(Some(&[2, -5]), &[0, 1]),
            Value,
            "Invalid number of FFT data points (-5) specified.",
        ),
        (
            of_fftn(Some(&[2]), &[0, 1]),
            Value,
            "Shape and axes have different lengths.",
        ),
        // It depends on `s` how NumPy finds out about an axis that is not there.
        (
            of_fftn(Some(&[1]), &[2]),
            Axis,
            "axis 2 is out of bounds for array of dimension 2",
        ),
        (
            of_fftn(Some(&[-1]), &[2]),
            Index,
            "tuple index out of range",
        ),
        (
            of_fftn(None, &[0, -3, 2]),
            Index,
            "index -3 is out of bounds for axis 0 with size 2",
        ),
        (
            fftn(&z[..1], &[], None, Some(&[0]), Norm::Backward).unwrap_err(),
            Index,
            "cannot do a non-empty take from an empty axes.",
        ),
        (
            fftshiftn(&[1, 2], &[2], Some(&[-2])).unwrap_err(),
            Index,
            "tuple index out of range",
        ),
        (
            rfftn(&[1.0, 2.0], &[2], None, Some(&[]), Norm::Backward).unwrap_err(),
            Index,
            "list index out of range",
        ),
        (
            fftfreq(0, 1.0).unwrap_err(),
            ZeroDivision,
            "float division by zero",
        ),
    ];
    for (error, class, text) in cases {
        assert_eq!((error.class(), error.to_string().as_str()), (class, text));
    }
}
