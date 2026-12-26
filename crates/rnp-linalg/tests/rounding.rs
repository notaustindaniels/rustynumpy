//! The last bits of norms, and of products with vectors.

mod common;

use common::{Rng, scalar};
use rnp_linalg::Scalar;
use rnp_linalg::blas::{Op, SimdLevel, dot, gemv, nrm2, set_simd_level};
use rnp_math::{c64, c128};

/// OpenBLAS adds the squares with 80 bits, which has hardly any influence on the result.
#[test]
fn norms_are_rounded_once() {
    let mut rng = Rng(1);
    for n in 1..100 {
        // Whole numbers, like the norms, whose squares have 128 bits at most.
        let x: Vec<f64> = (0..n)
            .map(|_| ((rng.bits() >> 11) | (1 << 52)) as f64)
            .collect();
        let sum: u128 = x.iter().map(|&v| (v as u128).pow(2)).sum();
        // SAFETY: the elements are contiguous.
        let norm = unsafe { nrm2(n, x.as_ptr(), 1) };
        let error = (norm as u128).pow(2).abs_diff(sum) as f64 / (2.0 * norm);
        let unit = f64::from_bits(norm.to_bits() + 1) - norm;
        assert!(error <= 0.501 * unit, "{n}: {error}");
    }
}

/// Compares products with the results of NumPy with OpenBLAS's kernels for processors with
/// AVX2, given as pairs of real and imaginary parts, for
///
/// ```python
/// v = (np.arange(1, 1001) * 0.6180339887 % 1 - 0.4).astype(part).view(dtype)
/// a = v[:253].reshape(11, 23).T
/// [np.dot(v[:39], v[39:78]), np.vdot(v[:46:2], v[1:47:2]), (a @ v[:11])[0], (a @ v[:11])[22],
///  (v[:23] @ a)[0], (v[:23] @ a)[10], (v[:46:2] @ a)[10]]
/// ```
fn check<T: Scalar>(expected: [(f64, f64); 7]) {
    let number = |i: usize| (i + 1) as f64 * 0.6180339887 % 1.0 - 0.4;
    let v: Vec<T> = (0..253)
        .map(|i| match T::PARTS {
            1 => scalar(number(i), 0.0),
            _ => scalar(number(2 * i), number(2 * i + 1)),
        })
        .collect();
    let at = |i: usize| v[i..].as_ptr();
    // SAFETY: all of the vectors, and the matrix with 23 rows and 11 columns, are in `v`.
    let got = unsafe {
        let product = |op, x, incx| {
            let mut y = [T::zero(); 23];
            let (one, zero) = (T::one(), T::zero());
            gemv(op, 23, 11, one, at(0), 23, x, incx, zero, y.as_mut_ptr(), 1);
            y
        };
        let ax = product(Op::N, at(0), 1);
        let ya = product(Op::T, at(0), 1);
        [
            dot(39, at(0), 1, at(39), 1, false),
            dot(23, at(0), 2, at(1), 2, true),
            ax[0],
            ax[22],
            ya[0],
            ya[10],
            product(Op::T, at(0), 2)[10],
        ]
    };
    assert_eq!(got, expected.map(|(re, im)| scalar::<T>(re, im)));
}

#[test]
fn products_are_those_of_openblas() {
    for level in [SimdLevel::Avx2, SimdLevel::Avx512] {
        if set_simd_level(level) == SimdLevel::Portable {
            // Without fused operations there are more roundings.
            return;
        }
        let real = |parts: [f64; 7]| parts.map(|re| (re, 0.0));
        check::<f32>(real([
            2.2151833,
            -0.53994566,
            -0.21402913,
            0.45816788,
            2.0789409,
            0.3647277,
            1.0707134,
        ]));
        check::<f64>(real([
            2.2151832239008464,
            -0.5399456571791481,
            -0.2140291281944169,
            0.4581678822484652,
            2.0789409196187916,
            0.36472772506488327,
            1.0707133389387418,
        ]));
        check::<c64>([
            (-0.6024701, -0.3414535),
            (0.8744504, 0.97871375),
            (0.4083364, 0.63562477),
            (-0.024785846, 0.5937088),
            (0.17313176, -1.0798913),
            (0.25937164, 1.1027195),
            (-0.21528338, -0.87514156),
        ]);
        check::<c128>([
            (-0.6024700862274555, -0.3414535014495156),
            (0.8744504364113328, 0.9787137678321356),
            (0.4083363670819835, 0.6356248076938853),
            (-0.024785839418973887, 0.593708804575904),
            (0.17313181638530528, -1.0798913143582962),
            (0.25937162727762786, 1.1027195065026545),
            (-0.21528341266885495, -0.8751416229928585),
        ]);
    }
}
