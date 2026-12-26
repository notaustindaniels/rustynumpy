//! Results agree with the definition of the discrete Fourier transform.
//!
//! Unlike the comparison of bits, this works no matter how the platform computes
//! sines and cosines.

mod common;

use common::{Real, complexes, reals};
use rnp_fft::{c2c, c2r, r2c};
use rnp_math::Complex;

type C64 = Complex<f64>;

/// `sum(x[j] * exp(-+2 pi i j k / n))` for the first `count` numbers `k`.
fn dft(x: &[C64], forward: bool, count: usize) -> Vec<C64> {
    let n = x.len();
    let roots: Vec<C64> = (0..n)
        .map(|k| {
            // Small angles have small errors, so use those next to zero.
            let k = if 2 * k > n {
                k as f64 - n as f64
            } else {
                k as f64
            };
            let (sin, cos) = (2.0 * std::f64::consts::PI * k / n as f64).sin_cos();
            Complex::new(cos, if forward { -sin } else { sin })
        })
        .collect();
    (0..count)
        .map(|k| {
            let mut sum = Complex::new(0.0, 0.0);
            let mut j_k = 0;
            for &x in x {
                let w = roots[j_k];
                sum.re += x.re * w.re - x.im * w.im;
                sum.im += x.re * w.im + x.im * w.re;
                j_k += k;
                if j_k >= n {
                    j_k -= n;
                }
            }
            sum
        })
        .collect()
}

fn widen<T: Real>(z: Complex<T>) -> C64 {
    Complex::new(z.re.to_f64(), z.im.to_f64())
}

/// Checks the length of the difference between two vectors relative to that of
/// the vectors.
#[track_caller]
fn check<T: Real>(actual: &[Complex<T>], expected: &[C64], fct: f64, what: &str) {
    let norm = |z: C64| z.re * z.re + z.im * z.im;
    let (mut error, mut size) = (0.0, 0.0);
    for (&a, &e) in actual.iter().zip(expected) {
        let (a, e) = (widen(a), Complex::new(e.re * fct, e.im * fct));
        error += norm(Complex::new(a.re - e.re, a.im - e.im));
        size += norm(e);
    }
    // Part of the error for f64 is that of the simple sum above.
    let limit = if size_of::<T>() == 4 { 4e-7 } else { 6e-15 };
    let error = (error / size).sqrt();
    assert_eq!(actual.len(), expected.len());
    assert!(error < limit, "{what}: relative error {error:e}");
}

fn check_length<T: Real>(n: usize) {
    let fct = 0.75;
    let half = n / 2 + 1;
    for forward in [true, false] {
        let what = format!(
            "{n} points of {}, forward: {forward}",
            std::any::type_name::<T>()
        );

        let z = complexes::<T>(n, n);
        let mut out = vec![Complex::default(); n];
        c2c(&z, &mut out, forward, T::from_f64(fct)).unwrap();
        let wide: Vec<_> = z.iter().copied().map(widen).collect();
        check(
            &out,
            &dft(&wide, forward, n),
            fct,
            &format!("complex, {what}"),
        );

        let x = reals::<T>(n, n);
        let mut out = vec![Complex::default(); half];
        r2c(n, &x, &mut out, forward, T::from_f64(fct)).unwrap();
        let wide: Vec<_> = x.iter().map(|x| Complex::new(x.to_f64(), 0.0)).collect();
        check(
            &out,
            &dft(&wide, forward, half),
            fct,
            &format!("from real, {what}"),
        );

        let z = complexes::<T>(n + 1, half);
        let mut out = vec![T::ZERO; n];
        c2r(&z, &mut out, forward, T::from_f64(fct)).unwrap();
        let out: Vec<_> = out.into_iter().map(|x| Complex::new(x, T::ZERO)).collect();
        // The other half of the spectrum is the mirror image of this one.
        let full: Vec<_> = (0..n)
            .map(|k| {
                let w = widen(z[k.min(n - k)]);
                let im = if k == 0 || 2 * k == n { 0.0 } else { w.im };
                Complex::new(w.re, if 2 * k > n { -im } else { im })
            })
            .collect();
        check(
            &out,
            &dft(&full, forward, n),
            fct,
            &format!("to real, {what}"),
        );
    }
}

#[test]
fn all_short_lengths() {
    for n in 1..=300 {
        check_length::<f32>(n);
        check_length::<f64>(n);
    }
}

#[test]
fn longer_lengths() {
    // Primes, for which Bluestein's algorithm is used; large factors that are not
    // worth it; and products of small factors.
    for n in [
        509,
        1009,
        2003,
        13 * 73,
        31 * 37,
        2 * 3 * 311,
        1024,
        1155,
        1500,
        2048,
        2187,
    ] {
        check_length::<f32>(n);
        check_length::<f64>(n);
    }
}
