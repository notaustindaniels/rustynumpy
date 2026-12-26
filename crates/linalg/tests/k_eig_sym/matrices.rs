//! Test matrices, those of `gen_lapack_eig_symmetric.py` among them.

use rustynumpy_math::blas::{BlasScalar, RealScalar, Uplo};

use crate::support::{Dense, Rng};

/// A number from two of double precision, rounded once.
pub fn number<T: BlasScalar>(re: f64, im: f64) -> T {
    T::from_parts(T::Real::from_f64_real(re), T::Real::from_f64_real(im))
}

/// Random numbers times `scale`, rounded once: `seeded` of the generator.
pub fn seeded<T: BlasScalar>(seed: u64, rows: usize, cols: usize, scale: f64) -> Dense<T> {
    let mut rng = Rng(seed);
    Dense::new(rows, cols, |_, _| {
        let re = rng.uniform() * scale;
        let im = if T::IS_COMPLEX { rng.uniform() * scale } else { 0.0 };
        number(re, im)
    })
}

/// Fill the upper triangle of a Hermitian matrix from the lower one, of which `f` returns the
/// elements in double precision.
fn hermitian<T: BlasScalar>(
    n: usize,
    mut f: impl FnMut(usize, usize) -> (f64, f64),
    scale: f64,
) -> Dense<T> {
    let mut a = Dense::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            // Called for all elements, because random ones have an order.
            let (re, im) = f(i, j);
            if i == j {
                a.set(i, i, number(re * scale, 0.0));
            } else if i > j {
                let v: T = number(re * scale, im * scale);
                a.set(i, j, v);
                a.set(j, i, v.conj());
            }
        }
    }
    a
}

/// `matrix` of the generator, as a full Hermitian matrix.
pub fn matrix<T: BlasScalar>(kind: &str, n: usize, scale: f64) -> Dense<T> {
    let mut rng = Rng(1 + n as u64);
    let mut random = || {
        let re = rng.uniform();
        (re, if T::IS_COMPLEX { rng.uniform() } else { 0.0 })
    };
    let entry = |i: usize, j: usize, diagonal: f64, below: f64| {
        let v = if i == j {
            diagonal
        } else if i == j + 1 {
            below
        } else {
            0.0
        };
        (v, 0.0)
    };
    match kind {
        "random" => hermitian(n, |_, _| random(), scale),
        "diagonal" => {
            // Always from real numbers.
            let mut rng = Rng(1 + n as u64);
            hermitian(
                n,
                |i, j| {
                    let v = rng.uniform();
                    entry(i, j, v, 0.0)
                },
                scale,
            )
        }
        "zero" => Dense::zeros(n, n),
        "identity" => hermitian(n, |i, j| entry(i, j, 1.0, 0.0), scale),
        "rank one" => {
            let x = |i: usize| {
                ((i % 5) as f64 - 2.0, if T::IS_COMPLEX { (i % 3) as f64 - 1.0 } else { 0.0 })
            };
            hermitian(
                n,
                |i, j| {
                    let ((a, b), (c, d)) = (x(i), x(j));
                    (a * c + b * d, b * c - a * d)
                },
                scale,
            )
        }
        "wilkinson" => {
            let middle = (n - 1) as f64 / 2.0;
            hermitian(n, |i, j| entry(i, j, (i as f64 - middle).abs(), 1.0), scale)
        }
        "glued" => {
            let glue = 2f64.powi(if T::Real::DIGITS == 24 { -12 } else { -28 });
            hermitian(
                n,
                |i, j| {
                    let below = if i % 21 == 0 { glue } else { 1.0 };
                    entry(i, j, ((i % 21) as f64 - 10.0).abs(), below)
                },
                scale,
            )
        }
        "laplace" => hermitian(n, |i, j| entry(i, j, 2.0, -1.0), scale),
        "hilbert" => hermitian(n, |i, j| (1.0 / (i + j + 1) as f64, 0.0), scale),
        "clustered" => hermitian(
            n,
            |i, j| {
                let small = 2f64.powi(-15);
                let (re, im) = random();
                let d = if i == j { (i % 4) as f64 } else { 0.0 };
                (d + re * small, im * small)
            },
            scale,
        ),
        "graded" => hermitian(
            n,
            |i, j| {
                let factor = 0.5f64.powi(((i + j) / 2) as i32);
                let (re, im) = random();
                (re * factor, im * factor)
            },
            scale,
        ),
        _ => panic!("no such matrix: {kind}"),
    }
}

/// The triangle of a matrix, with NaN in the other one and in the imaginary parts of the
/// diagonal, by columns.
pub fn triangle<T: BlasScalar>(a: &Dense<T>, uplo: Uplo) -> Vec<T> {
    let nan = T::Real::NAN;
    let mut out = Vec::new();
    for j in 0..a.cols {
        for i in 0..a.rows {
            let used = if uplo == Uplo::Lower { i > j } else { i < j };
            out.push(if used {
                a.at(i, j)
            } else if i == j {
                T::from_parts(a.at(i, i).real(), nan)
            } else {
                T::from_parts(nan, nan)
            });
        }
    }
    out
}
