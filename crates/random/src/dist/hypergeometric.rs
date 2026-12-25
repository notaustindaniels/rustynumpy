//! Hypergeometric variates (`random_hypergeometric.c`, `random_mvhg_count.c`,
//! `random_mvhg_marginals.c`, and the argument checks of `_generator.pyx`).

use rustynumpy_core::bail;
use rustynumpy_core::error::Result;

use super::bounded::interval;
use super::special::{log_factorial, min, to_i64};
use crate::BitSource;

/// `2 * sqrt(2 / e)`
pub(super) const D1: f64 = 1.7155277699214135;
/// `3 - 2 * sqrt(3 / e)`
pub(super) const D2: f64 = 0.8989161620588988;

/// Panics unless `sample` items can be drawn from `good + bad`.
pub(super) fn check_urn(good: i64, bad: i64, sample: i64) {
    let total = good.checked_add(bad);
    let valid = good >= 0 && bad >= 0 && sample >= 0 && total.is_some_and(|t| sample <= t);
    assert!(valid, "invalid hypergeometric parameters: {good}, {bad}, {sample}");
}

/// Number of good items among `sample` drawn without replacement.
///
/// # Panics
/// If an argument is negative, `good + bad` overflows or `sample > good + bad`.
pub fn hypergeometric<B: BitSource + ?Sized>(
    bits: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    check_urn(good, bad, sample);
    if sample >= 10 && sample <= good + bad - 10 {
        ratio_of_uniforms(bits, good, bad, sample)
    } else {
        draw_one_by_one(bits, good, bad, sample)
    }
}

fn draw_one_by_one<B: BitSource + ?Sized>(bits: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    let total = good + bad;
    // Draw the smaller of the sample and what is left behind.
    let complement = sample > total / 2;
    let mut to_draw = if complement { total - sample } else { sample };
    let mut remaining_total = total;
    let mut remaining_good = good;
    while to_draw > 0 && remaining_good > 0 && remaining_total > remaining_good {
        remaining_total -= 1;
        if (interval(bits, remaining_total as u64) as i64) < remaining_good {
            remaining_good -= 1;
        }
        to_draw -= 1;
    }
    if remaining_total == remaining_good {
        // Only good items are left.
        remaining_good -= to_draw;
    }
    if complement { remaining_good } else { good - remaining_good }
}

/// Algorithm HRUA of E. Stadlober's thesis (1989), page 82, with its variable names.
fn ratio_of_uniforms<B: BitSource + ?Sized>(bits: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    let popsize = good + bad;
    let computed_sample = sample.min(popsize - sample);
    let min_good_bad = good.min(bad);
    let max_good_bad = good.max(bad);
    let popsize_f = popsize as f64;

    let p = min_good_bad as f64 / popsize_f;
    let q = max_good_bad as f64 / popsize_f;
    let mu = computed_sample as f64 * p;
    let a = mu + 0.5;
    let var =
        (popsize - computed_sample) as f64 * computed_sample as f64 * p * q / (popsize - 1) as f64;
    let c = (var + 0.5).sqrt();
    let h = D1 * c + D2;
    let m = mode(computed_sample, min_good_bad, popsize);
    let log_weight = |k: i64| {
        log_factorial(k)
            + log_factorial(min_good_bad - k)
            + log_factorial(computed_sample - k)
            + log_factorial(max_good_bad - computed_sample + k)
    };
    let g = log_weight(m);
    // End of the support, or 16 standard deviations above the mean.
    let b = min((computed_sample.min(min_good_bad) + 1) as f64, (a + 16.0 * c).floor());

    let mut k = loop {
        let u = bits.next_double();
        let v = bits.next_double();
        let x = a + h * (v - 0.5) / u;
        // Also rejects the NaN of 0 / 0, with which C reads outside of its table.
        if !(0.0..b).contains(&x) {
            continue;
        }
        let k = to_i64(x.floor());
        let t = g - log_weight(k);
        if u * (4.0 - u) - 3.0 <= t {
            break k;
        }
        if u * (u - t) >= 1.0 {
            continue;
        }
        if 2.0 * u.ln() <= t {
            break k;
        }
    };
    if good > bad {
        k = computed_sample - k;
    }
    if computed_sample < sample {
        k = good - k;
    }
    k
}

/// The most likely value. The sum in the denominator is unsigned because it may exceed
/// `i64::MAX`.
pub(super) fn mode(sample: i64, min_good_bad: i64, popsize: i64) -> i64 {
    to_i64(((sample + 1) as f64 * (min_good_bad + 1) as f64 / (popsize as u64 + 2) as f64).floor())
}

/// Multivariate hypergeometric variates by shuffling an array with one entry per item.
///
/// Fills `out` with rows of `colors.len()` counts, each the outcome of drawing
/// `nsample` items from an urn with `colors[i]` items of color `i`.
///
/// Fails with NumPy's messages for invalid arguments and if there is not enough memory
/// for `sum(colors)` words.
///
/// # Panics
/// If `out` does not consist of whole rows.
pub fn multivariate_hypergeometric_count<B: BitSource + ?Sized>(
    bits: &mut B,
    colors: &[i64],
    nsample: i64,
    out: &mut [i64],
) -> Result<()> {
    let total = check_colors(colors, nsample, out, i64::MAX / size_of::<usize>() as i64, |max| {
        format!("When method is 'count', sum(colors) must not exceed {max}")
    })?;
    if total == 0 || nsample == 0 || out.is_empty() {
        return Ok(());
    }
    let mut choices: Vec<usize> = Vec::new();
    if choices.try_reserve_exact(total as usize).is_err() {
        bail!(
            Memory,
            "Insufficient memory for multivariate_hypergeometric with method='count' and \
             sum(colors)={total}"
        );
    }
    for (color, &count) in colors.iter().enumerate() {
        choices.extend(std::iter::repeat_n(color, count as usize));
    }
    let complement = nsample > total / 2;
    let to_draw = if complement { total - nsample } else { nsample } as usize;
    for row in out.chunks_exact_mut(colors.len()) {
        // The first `to_draw` steps of a Fisher-Yates shuffle.
        for j in 0..to_draw {
            let k = j + interval(bits, (total as usize - j - 1) as u64) as usize;
            choices.swap(j, k);
        }
        for &color in &choices[..to_draw] {
            row[color] += 1;
        }
        if complement {
            take_complement(row, colors);
        }
    }
    Ok(())
}

/// Multivariate hypergeometric variates from one univariate draw per color.
///
/// Same arguments and errors as [`multivariate_hypergeometric_count`], but
/// `sum(colors)` must be below 10**9.
pub fn multivariate_hypergeometric_marginals<B: BitSource + ?Sized>(
    bits: &mut B,
    colors: &[i64],
    nsample: i64,
    out: &mut [i64],
) -> Result<()> {
    let total = check_colors(colors, nsample, out, 999_999_999, |_| {
        "When method is \"marginals\", sum(colors) must be less than 1000000000.".into()
    })?;
    if total == 0 || nsample == 0 || out.is_empty() {
        return Ok(());
    }
    let complement = nsample > total / 2;
    let to_draw = if complement { total - nsample } else { nsample };
    for row in out.chunks_exact_mut(colors.len()) {
        let mut left = to_draw;
        let mut remaining = total;
        let (last, others) = row.split_last_mut().expect("colors is not empty");
        for (count, &color) in others.iter_mut().zip(colors) {
            if left == 0 {
                break;
            }
            remaining -= color;
            *count = hypergeometric(bits, color, remaining, left);
            left -= *count;
        }
        *last = left;
        if complement {
            take_complement(row, colors);
        }
    }
    Ok(())
}

fn take_complement(row: &mut [i64], colors: &[i64]) {
    row.iter_mut().zip(colors).for_each(|(count, &color)| *count = color - *count);
}

/// Validates the arguments, clears `out` and returns `sum(colors)`.
fn check_colors(
    colors: &[i64],
    nsample: i64,
    out: &mut [i64],
    max_total: i64,
    too_many: impl FnOnce(i64) -> String,
) -> Result<i64> {
    if nsample < 0 {
        bail!(Value, "nsample must be nonnegative.");
    }
    if colors.iter().any(|&c| c < 0) {
        bail!(
            Value,
            "colors must be a one-dimensional sequence of nonnegative integers not exceeding {}.",
            i64::MAX
        );
    }
    let Some(total) = colors.iter().try_fold(0i64, |sum, &c| sum.checked_add(c)) else {
        bail!(
            Value,
            "sum(colors) must not exceed the maximum value of a 64 bit signed integer ({})",
            i64::MAX
        );
    };
    if total > max_total {
        bail!(Value, "{}", too_many(max_total));
    }
    if nsample > total {
        bail!(Value, "nsample > sum(colors)");
    }
    assert!(
        if colors.is_empty() { out.is_empty() } else { out.len().is_multiple_of(colors.len()) },
        "the output must hold whole rows of {} counts",
        colors.len()
    );
    out.fill(0);
    Ok(total)
}
