//! Results have the same bits as those of the reference NumPy.

mod common;
mod expected {
    include!("data/loops.rs");
    include!("data/numpy.rs");
}

use common::{Real, complexes, fnv, random_bits, reals};
use rnp_fft::{Norm, c2c, c2r, r2c};
use rnp_math::Complex;

const NORMS: [Norm; 3] = [Norm::Backward, Norm::Ortho, Norm::Forward];

/// Whether this platform computes the same sines and cosines as the one the
/// expected bits come from, which is a matter of its C library. If not, the last
/// bits of the results are bound to differ.
fn same_trigonometry() -> bool {
    let quarter = std::f64::consts::FRAC_PI_4 * f64::powi(2.0, -53);
    let trig: Vec<f64> = (0..100_000)
        .map(|i| (random_bits(1, i) >> 11) as f64 * quarter)
        .flat_map(|a| [f64::sin(a), f64::cos(a)])
        .collect();
    let same = fnv(&trig) == expected::TRIG;
    if !same {
        eprintln!("sine and cosine differ from glibc's, so bits are not compared");
    }
    same
}

fn transforms<T: Real>(n: usize) -> [u64; 4] {
    let fct = T::from_f64(0.37);
    let mut out = vec![Complex::default(); n];
    let mut hashes = [0; 4];
    for (hash, forward) in hashes.iter_mut().zip([true, false]) {
        c2c(&complexes::<T>(n, n), &mut out, forward, fct).unwrap();
        *hash = fnv(&out);
    }
    let mut half = vec![Complex::default(); n / 2 + 1];
    r2c(n, &reals::<T>(n, n), &mut half, true, fct).unwrap();
    hashes[2] = fnv(&half);
    let mut out = vec![T::ZERO; n];
    c2r(&complexes::<T>(n, n / 2 + 1), &mut out, false, fct).unwrap();
    hashes[3] = fnv(&out);
    hashes
}

#[test]
fn single_transforms() {
    if !same_trigonometry() {
        return;
    }
    for &(n, expected) in expected::LOOPS {
        assert_eq!(transforms::<f64>(n), expected[..4], "f64, n = {n}");
        assert_eq!(transforms::<f32>(n), expected[4..], "f32, n = {n}");
    }
}

fn numpy_1d<T: Real>(points: usize, n: usize) -> [[u64; 3]; 6] {
    let (z, x) = (
        &complexes::<T>(points, points)[..],
        &reals::<T>(points, points)[..],
    );
    let n = Some(n);
    [
        NORMS.map(|norm| fnv(&rnp_fft::fft(z, n, norm).unwrap())),
        NORMS.map(|norm| fnv(&rnp_fft::ifft(z, n, norm).unwrap())),
        NORMS.map(|norm| fnv(&rnp_fft::rfft(x, n, norm).unwrap())),
        NORMS.map(|norm| fnv(&rnp_fft::irfft(z, n, norm).unwrap())),
        NORMS.map(|norm| fnv(&rnp_fft::hfft(z, n, norm).unwrap())),
        NORMS.map(|norm| fnv(&rnp_fft::ihfft(x, n, norm).unwrap())),
    ]
}

/// This includes that NumPy computes in double precision if there is no factor.
#[test]
fn numpy_functions() {
    if !same_trigonometry() {
        return;
    }
    for &(points, n, expected) in expected::NUMPY_1D {
        assert_eq!(
            numpy_1d::<f64>(points, n),
            expected.map(|t| t[0]),
            "f64, {points} -> {n}"
        );
        assert_eq!(
            numpy_1d::<f32>(points, n),
            expected.map(|t| t[1]),
            "f32, {points} -> {n}"
        );
    }
}

fn numpy_nd<T: Real>(
    seed: usize,
    function: usize,
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> (Vec<usize>, u64) {
    let count = shape.iter().product();
    let z = complexes::<T>(seed, count);
    match function {
        0 | 1 => {
            let f = if function == 0 {
                rnp_fft::fftn::<T>
            } else {
                rnp_fft::ifftn::<T>
            };
            let (out, shape) = f(&z, shape, s, axes, norm).unwrap();
            (shape, fnv(&out))
        }
        2 => {
            let x = reals::<T>(seed, count);
            let (out, shape) = rnp_fft::rfftn(&x, shape, s, axes, norm).unwrap();
            (shape, fnv(&out))
        }
        _ => {
            let (out, shape) = rnp_fft::irfftn(&z, shape, s, axes, norm).unwrap();
            (shape, fnv(&out))
        }
    }
}

#[test]
fn numpy_functions_over_several_axes() {
    let compare = same_trigonometry();
    for (i, &(function, double, shape, s, axes, norm, shape_out, hash)) in
        expected::NUMPY_ND.iter().enumerate()
    {
        let f = if double {
            numpy_nd::<f64>
        } else {
            numpy_nd::<f32>
        };
        let actual = f(i, function, shape, s, axes, NORMS[norm]);
        assert_eq!(actual.0, shape_out, "case {i}");
        assert!(
            !compare || actual.1 == hash,
            "case {i}: {function} {shape:?} {s:?} {axes:?}"
        );
    }
}
