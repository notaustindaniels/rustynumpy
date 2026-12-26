//! Matrices that `gen_lapack_svd.py` makes, too.

use rustynumpy_math::blas::{BlasScalar, RealScalar};

use crate::support::{Dense, Rng};

fn uniform(complex: bool, seed: u64, m: usize, n: usize) -> impl Fn(usize, usize) -> (f64, f64) {
    let mut rng = Rng(seed);
    let v: Vec<(f64, f64)> =
        (0..m * n).map(|_| (rng.uniform(), if complex { rng.uniform() } else { 0.0 })).collect();
    move |i, j| v[i + j * m]
}

/// The matrix `matrix(dt, kind, seed, m, n)` of the generator.
pub fn matrix<T: BlasScalar>(kind: &str, seed: u64, m: usize, n: usize) -> Dense<T> {
    let (name, number) = kind.split_once(':').unwrap_or((kind, "0"));
    let number: i32 = number.parse().unwrap();
    let complex = T::IS_COMPLEX && !matches!(name, "rank");
    let v = uniform(complex, seed, m, n);
    let rank = if name == "rank" { number as usize } else { 0 };
    let (left, right) = (uniform(false, seed, m, rank), uniform(false, seed + 1, rank, n));
    let equal = |i, j| if i == j { 1.0 } else { 0.0 };
    let scaled = |(re, im): (f64, f64), by: f64| (re * by, im * by);
    Dense::new(m, n, |i, j| {
        let (re, im) = match name {
            "random" => v(i, j),
            "scaled" => scaled(v(i, j), 2f64.powi(number)),
            "rank" => {
                let four = |x: f64| (4.0 * x).floor();
                ((0..rank).map(|k| four(left(i, k).0) * four(right(k, j).0)).sum(), 0.0)
            }
            "eye" => (equal(i, j), 0.0),
            "zeros" => (0.0, 0.0),
            "ones" => (1.0, 0.0),
            "clustered" => {
                let (re, im) = scaled(v(i, j), 2f64.powi(-number));
                (equal(i, j) + re, im)
            }
            "hadamard" if i / 2 != j / 2 => (0.0, 0.0),
            "hadamard" => (if i % 2 * (j % 2) == 1 { -1.0 } else { 1.0 }, 0.0),
            "graded" => scaled(v(i, j), 2f64.powi(-(j as i32 * number))),
            "steps" if i == j => ([2.0, 1.0, 2f64.powi(-30)][i % 3], 0.0),
            "steps" => (0.0, 0.0),
            _ => panic!("no such matrix: {kind}"),
        };
        T::from_parts(T::Real::from_f64_real(re), T::Real::from_f64_real(im))
    })
}

/// The elements without padding, in the order of columns.
pub fn elements<T: BlasScalar>(a: &Dense<T>) -> Vec<T> {
    (0..a.rows * a.cols).map(|p| a.at(p % a.rows, p / a.rows)).collect()
}
