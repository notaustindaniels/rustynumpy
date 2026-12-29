//! The univariate and multivariate hypergeometric distributions.
//!
//! Ported from `logfactorial.c`, `random_hypergeometric.c`,
//! `random_mvhg_count.c` and `random_mvhg_marginals.c` in
//! `numpy/random/src/distributions`.

use crate::bitgen::BitGen;
use crate::bounded::random_interval;
use crate::cmath::{floor_to_int64, mul_add};
use crate::error::{RandomError, Result};

/// `log(k!)` for k = 0, 1, 2, ..., 125.
#[rustfmt::skip]
#[allow(clippy::approx_constant)]
static LOGFACT: [f64; 126] = [
    0.0, 0.0, 0.69314718055994529, 1.791759469228055, 3.1780538303479458, 4.7874917427820458,
    6.5792512120101012, 8.5251613610654147, 10.604602902745251, 12.801827480081469,
    15.104412573075516, 17.502307845873887, 19.987214495661885, 22.552163853123425,
    25.19122118273868, 27.89927138384089, 30.671860106080672, 33.505073450136891,
    36.395445208033053, 39.339884187199495, 42.335616460753485, 45.380138898476908,
    48.471181351835227, 51.606675567764377, 54.784729398112319, 58.003605222980518,
    61.261701761002001, 64.557538627006338, 67.88974313718154, 71.257038967168015,
    74.658236348830158, 78.092223553315307, 81.557959456115043, 85.054467017581516,
    88.580827542197682, 92.136175603687093, 95.719694542143202, 99.330612454787428,
    102.96819861451381, 106.63176026064346, 110.32063971475739, 114.03421178146171,
    117.77188139974507, 121.53308151543864, 125.3172711493569, 129.12393363912722,
    132.95257503561632, 136.80272263732635, 140.67392364823425, 144.5657439463449,
    148.47776695177302, 152.40959258449735, 156.3608363030788, 160.3311282166309,
    164.32011226319517, 168.32744544842765, 172.35279713916279, 176.39584840699735,
    180.45629141754378, 184.53382886144948, 188.6281734236716, 192.7390472878449,
    196.86618167289001, 201.00931639928152, 205.1681994826412, 209.34258675253685,
    213.53224149456327, 217.73693411395422, 221.95644181913033, 226.1905483237276,
    230.43904356577696, 234.70172344281826, 238.97838956183432, 243.26884900298271,
    247.57291409618688, 251.89040220972319, 256.22113555000954, 260.56494097186322,
    264.92164979855278, 269.29109765101981, 273.67312428569369, 278.06757344036612,
    282.4742926876304, 286.89313329542699, 291.32395009427029, 295.76660135076065,
    300.22094864701415, 304.68685676566872, 309.1641935801469, 313.65282994987905,
    318.1526396202093, 322.66349912672615, 327.1852877037752, 331.71788719692847,
    336.26118197919845, 340.81505887079902, 345.37940706226686, 349.95411804077025,
    354.53908551944079, 359.1342053695754, 363.73937555556347, 368.35449607240474,
    372.97946888568902, 377.61419787391867, 382.25858877306001, 386.91254912321756,
    391.57598821732961, 396.24881705179155, 400.93094827891576, 405.6222961611449,
    410.32277652693733, 415.03230672824964, 419.75080559954472, 424.47819341825709,
    429.21439186665157, 433.95932399501481, 438.71291418612117, 443.47508812091894,
    448.24577274538461, 453.02489623849613, 457.81238798127816, 462.60817852687489,
    467.4121995716082, 472.22438392698058, 477.04466549258564, 481.87297922988796,
];

/// `log(k!)` for `k >= 0`, from a table or Stirling's series.
pub fn logfactorial(k: i64) -> f64 {
    const HALF_LN_2PI: f64 = 0.9189385332046728;

    if let Some(&value) = usize::try_from(k).ok().and_then(|k| LOGFACT.get(k)) {
        return value;
    }
    // The Stirling series, truncated at the 1/k**3 term. (In a Python
    // implementation of this approximation, the result was within 2 ULP of the
    // best 64 bit floating point value for k up to 10000000.)
    let k = k as f64;
    let correction = 1.0 / 12.0 - 1.0 / (360.0 * k * k);
    mul_add(k + 0.5, k.ln(), -k) + mul_add(1.0 / k, correction, HALF_LN_2PI)
}

/// Selects items one by one. Efficient if `sample` or its complement is small.
fn hypergeometric_sample<B: BitGen + ?Sized>(
    bitgen: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    let total = good + bad;
    // If more than half of the total is selected, select the complement.
    let complement = sample > total / 2;
    let mut computed_sample = if complement { total - sample } else { sample };
    // The items not selected yet.
    let mut remaining_total = total;
    let mut remaining_good = good;

    while computed_sample > 0 && remaining_good > 0 && remaining_total > remaining_good {
        // `random_interval` includes its upper bound.
        remaining_total -= 1;
        if (random_interval(bitgen, remaining_total as u64) as i64) < remaining_good {
            remaining_good -= 1;
        }
        computed_sample -= 1;
    }
    if remaining_total == remaining_good {
        // Only good choices are left.
        remaining_good -= computed_sample;
    }
    if complement {
        remaining_good
    } else {
        good - remaining_good
    }
}

/// `2 * sqrt(2 / e)`
pub(crate) const D1: f64 = 1.7155277699214135;
/// `3 - 2 * sqrt(3 / e)`
pub(crate) const D2: f64 = 0.8989161620588988;

/// The ratio-of-uniforms method, algorithm HRUA.
///
/// The names of the variables match those in Ernst Stadlober's thesis "Sampling
/// from Poisson, Binomial and Hypergeometric Distributions: Ratio of Uniforms
/// as a Simple and Fast Alternative" (1989), except for `mingoodbad` (M),
/// `popsize` (N) and `computed_sample` (n).
fn hypergeometric_hrua<B: BitGen + ?Sized>(
    bitgen: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    let popsize = good + bad;
    let computed_sample = sample.min(popsize - sample);
    let mingoodbad = good.min(bad);
    let maxgoodbad = good.max(bad);

    let p = mingoodbad as f64 / popsize as f64;
    let q = maxgoodbad as f64 / popsize as f64;

    let mu = computed_sample as f64 * p;
    let a = mu + 0.5;
    let var =
        (popsize - computed_sample) as f64 * computed_sample as f64 * p * q / (popsize - 1) as f64;
    let c = (var + 0.5).sqrt();

    // h is 2*s_hat (see equation 5.17 of the thesis), the scale of the "table
    // mountain" function that dominates the scaled probability mass function.
    let h = D1 * c + D2;

    let m = floor_to_int64(
        (computed_sample + 1) as f64 * (mingoodbad + 1) as f64 / popsize.saturating_add(2) as f64,
    );

    let log_weight = |k: i64| {
        logfactorial(k)
            + logfactorial(mingoodbad - k)
            + logfactorial(computed_sample - k)
            + logfactorial(maxgoodbad - computed_sample + k)
    };
    let g = log_weight(m);

    // The upper bound for random samples: the length of the support, or 16
    // standard deviations beyond the mean, where values have negligible
    // probabilities.
    let support = (computed_sample.min(mingoodbad) + 1) as f64;
    let far_out = floor_to_int64(a + 16.0 * c) as f64;
    let b = if support < far_out { support } else { far_out };

    let mut k = loop {
        let u = bitgen.next_f64();
        let v = bitgen.next_f64(); // "U star" in the thesis
        let x = a + h * (v - 0.5) / u;

        // Fast rejection.
        if x < 0.0 || x >= b {
            continue;
        }
        let k = floor_to_int64(x);
        let t = g - log_weight(k);

        // Fast acceptance.
        if u * (4.0 - u) - 3.0 <= t {
            break k;
        }
        // Fast rejection.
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

/// The hypergeometric distribution: the number of good items among `sample`
/// items drawn without replacement.
///
/// The arguments must be non-negative, `good + bad` must fit an `i64` and
/// `sample` must not exceed it. NumPy's `Generator` also limits `good` and
/// `bad` to less than `10**9`, beyond which rounding errors get noticeable.
pub fn random_hypergeometric<B: BitGen + ?Sized>(
    bitgen: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    if sample >= 10 && sample <= good + bad - 10 {
        hypergeometric_hrua(bitgen, good, bad, sample)
    } else {
        // The simpler implementation is faster for small samples.
        hypergeometric_sample(bitgen, good, bad, sample)
    }
}

/// The algorithms for the multivariate hypergeometric distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MvhgMethod {
    /// One univariate draw per color. Best for many items of few colors.
    #[default]
    Marginals,
    /// A partial shuffle of all items, which needs memory for each of them.
    Count,
}

/// Checks the arguments of the multivariate hypergeometric distribution as
/// `Generator.multivariate_hypergeometric` does and returns `sum(colors)`.
pub fn check_multivariate_hypergeometric(
    colors: &[i64],
    nsample: i64,
    method: MvhgMethod,
) -> Result<i64> {
    /// The sum of the items must be less than this for the marginals method.
    const MAX_MARGINALS: i64 = 1000000000;
    /// The largest number of `size_t` that fit an allocation.
    const MAX_INDEX: i64 = isize::MAX as i64 / size_of::<usize>() as i64;

    if nsample < 0 {
        return Err(RandomError::value("nsample must be nonnegative."));
    }
    if colors.iter().any(|&c| c < 0) {
        return Err(RandomError::value(format!(
            "colors must be a one-dimensional sequence of nonnegative integers not exceeding {}.",
            i64::MAX
        )));
    }
    let total = colors
        .iter()
        .try_fold(0i64, |sum, &c| sum.checked_add(c))
        .ok_or_else(|| {
            RandomError::value(format!(
                "sum(colors) must not exceed the maximum value of a 64 bit signed integer ({})",
                i64::MAX
            ))
        })?;
    if method == MvhgMethod::Marginals && total >= MAX_MARGINALS {
        return Err(RandomError::value(format!(
            "When method is \"marginals\", sum(colors) must be less than {MAX_MARGINALS}."
        )));
    }
    if method == MvhgMethod::Count && total > MAX_INDEX {
        return Err(RandomError::value(format!(
            "When method is 'count', sum(colors) must not exceed {MAX_INDEX}"
        )));
    }
    if nsample > total {
        return Err(RandomError::value("nsample > sum(colors)"));
    }
    Ok(total)
}

/// Fills the rows of `variates`, each of the length of `colors`, with draws from
/// the multivariate hypergeometric distribution, by the "marginals" method.
///
/// The arguments must have passed [`check_multivariate_hypergeometric`].
pub fn random_multivariate_hypergeometric_marginals<B: BitGen + ?Sized>(
    bitgen: &mut B,
    colors: &[i64],
    nsample: i64,
    variates: &mut [i64],
) {
    variates.fill(0);
    let total: i64 = colors.iter().sum();
    if total == 0 || nsample == 0 {
        return;
    }
    let complement = nsample > total / 2;
    let nsample = if complement { total - nsample } else { nsample };

    for row in variates.chunks_exact_mut(colors.len()) {
        let last = row.len() - 1;
        let mut num_to_sample = nsample;
        // Items of the colors not looked at yet.
        let mut remaining = total;
        for (count, &color) in row[..last].iter_mut().zip(colors) {
            if num_to_sample <= 0 {
                break;
            }
            remaining -= color;
            *count = random_hypergeometric(bitgen, color, remaining, num_to_sample);
            num_to_sample -= *count;
        }
        if num_to_sample > 0 {
            row[last] = num_to_sample;
        }
        if complement {
            for (count, &color) in row.iter_mut().zip(colors) {
                *count = color - *count;
            }
        }
    }
}

/// Fills the rows of `variates`, each of the length of `colors`, with draws from
/// the multivariate hypergeometric distribution, by the "count" method.
///
/// Roughly equivalent to
/// `np.bincount(choice(np.repeat(np.arange(len(colors)), colors), nsample, replace=False))`.
/// Fails if there is no memory for the `sum(colors)` items. The arguments must
/// have passed [`check_multivariate_hypergeometric`].
pub fn random_multivariate_hypergeometric_count<B: BitGen + ?Sized>(
    bitgen: &mut B,
    colors: &[i64],
    nsample: i64,
    variates: &mut [i64],
) -> Result<()> {
    variates.fill(0);
    let total: i64 = colors.iter().sum();
    if total == 0 || nsample == 0 || variates.is_empty() {
        return Ok(());
    }

    // If colors contains, for example, [3 2 5], then choices contains
    // [0 0 0 1 1 2 2 2 2 2].
    let mut choices: Vec<usize> = Vec::new();
    let items = usize::try_from(total).unwrap_or(usize::MAX);
    choices.try_reserve_exact(items).map_err(|_| {
        RandomError::memory(format!(
            "Insufficient memory for multivariate_hypergeometric with method='count' and \
             sum(colors)={total}"
        ))
    })?;
    for (i, &color) in colors.iter().enumerate() {
        choices.extend(std::iter::repeat_n(i, color as usize));
    }

    let complement = nsample > total / 2;
    let nsample = if complement { total - nsample } else { nsample } as usize;

    for row in variates.chunks_exact_mut(colors.len()) {
        // Fisher-Yates shuffle, but only for the first `nsample` entries, which
        // become a random sample of the full array.
        for j in 0..nsample {
            let k = j + random_interval(bitgen, (choices.len() - j - 1) as u64) as usize;
            choices.swap(j, k);
        }
        for &color in &choices[..nsample] {
            row[color] += 1;
        }
        if complement {
            for (count, &color) in row.iter_mut().zip(colors) {
                *count = color - *count;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compared with NumPy's C function. The end of the table is at 125.
    #[test]
    fn log_factorials() {
        for (k, expected) in [
            (0, 0.0),
            (5, 4.787491742782046),
            (125, 481.87297922988796),
            (126, 486.7092611368394),
            (127, 491.553448223298),
            (1000, 5912.128178488163),
            (10000000, 151180965.48756957),
            (1 << 62, 1.9357609798221378e+20),
        ] {
            let value = logfactorial(k);
            assert!((value - expected).abs() <= 1e-15 * expected, "{k}: {value}");
        }
    }
}
