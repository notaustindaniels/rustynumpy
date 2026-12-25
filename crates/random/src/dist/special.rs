//! Numerical helpers (`logfactorial.c`, `random_loggam` in `distributions.c`, `kahan_sum` in `_common.pyx`).

use super::tables::LOGFACT;

/// C's `(int64_t)x` as x86-64 executes it: values out of range and NaN give `i64::MIN`.
#[inline]
pub(super) fn to_i64(x: f64) -> i64 {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if (-LIMIT..LIMIT).contains(&x) { x as i64 } else { i64::MIN }
}

/// C's `MIN` macro, which returns `y` if either operand is a NaN.
#[inline]
pub(super) fn min(x: f64, y: f64) -> f64 {
    if x < y { x } else { y }
}

/// `log(k!)`: from a table up to 125, by Stirling's series above.
///
/// # Panics
/// If `k` is negative.
#[inline]
pub fn log_factorial(k: i64) -> f64 {
    const HALF_LN_2PI: f64 = 0.9189385332046728;
    assert!(k >= 0, "log_factorial of a negative number");
    if let Some(&tabulated) = LOGFACT.get(k as usize) {
        return tabulated;
    }
    let x = k as f64;
    (x + 0.5) * x.ln() - x + (HALF_LN_2PI + (1.0 / x) * (1.0 / 12.0 - 1.0 / (360.0 * x * x)))
}

/// `log(gamma(x))` for positive `x`, with the accuracy the rejection methods were
/// designed for. Takes time proportional to `-x` for negative arguments.
pub fn loggam(x: f64) -> f64 {
    const A: [f64; 10] = [
        8.333333333333333e-02,
        -2.777777777777778e-03,
        7.936507936507937e-04,
        -5.952380952380952e-04,
        8.417508417508418e-04,
        -1.917526917526918e-03,
        6.410256410256410e-03,
        -2.955065359477124e-02,
        1.796443723688307e-01,
        -1.39243221690590e+00,
    ];
    const LG_2PI: f64 = 1.8378770664093453e+00;
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let n = if x < 7.0 { to_i64(7.0 - x) } else { 0 };
    let mut x0 = x + n as f64;
    let x2 = (1.0 / x0) * (1.0 / x0);
    let mut series = A[9];
    for &a in A[..9].iter().rev() {
        series *= x2;
        series += a;
    }
    let mut result = series / x0 + 0.5 * LG_2PI + (x0 - 0.5) * x0.ln() - x0;
    for _ in 0..n {
        result -= (x0 - 1.0).ln();
        x0 -= 1.0;
    }
    result
}

/// Compensated sum, which NumPy uses to check that probabilities sum to one.
pub fn kahan_sum(values: &[f64]) -> f64 {
    let Some((&first, rest)) = values.split_first() else { return 0.0 };
    let (mut sum, mut c) = (first, 0.0);
    for &v in rest {
        let y = v - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}
