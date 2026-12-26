//! Distributions whose results are vectors, for `Generator` and `RandomState`.

use rustynumpy_core::args::{Casting, Dims, checked_nbytes};
use rustynumpy_core::array::{NdArray, broadcast};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::{bail, err};

use super::argument::{Argument, SizeArg};
use super::arith::any;
use super::constraint::Constraint;
use super::draws::{Drawn, Stream, Target, wrong_size};
use super::walk::{Walk, cast, elements};
use crate::BitSource;
use crate::dist::{self, Binomial, kahan_sum};

/// `(size, d)` or `(*size, d)`
fn rows(size: Option<&dyn SizeArg>, d: usize) -> Result<Dims> {
    size.map_or_else(|| Ok(Dims::from_slice(&[d])), |size| size.with_last(d))
}

// ---------------------------------------------------------------------------------------------
// multinomial

/// The error for probabilities whose sum is above 1.
fn sum_error(rounded: bool, slice: &str) -> Error {
    if rounded {
        return err!(
            Value,
            "sum(pvals{slice}.astype(np.float64)) > 1.0. The pvals array is cast to 64-bit \
             floating point prior to checking the sum. Precision changes when casting may cause \
             problems even if the sum of the original pvals is valid."
        );
    }
    err!(Value, "sum(pvals{slice}) > 1.0")
}

/// Independent draws with the same parameters. `row` fills one row.
fn draw_rows<S: Stream>(
    stream: &S,
    n: i64,
    pvals: &[f64],
    size: Option<&dyn SizeArg>,
    mut row: impl FnMut(&mut S::Bits, &mut [i64]),
) -> Result<Drawn> {
    let target = Target::<i64>::zeros(&rows(size, pvals.len())?)?;
    Constraint::NonNegative.check(n as f64, "n")?;
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    stream.draw(|bits| {
        if !pvals.is_empty() {
            out.chunks_exact_mut(pvals.len()).for_each(|out| row(bits, out));
        }
    })?;
    Ok(target.into_drawn())
}

/// `RandomState.multinomial(n, pvals, size)` for a vector of `float64`. `rounded` says whether the
/// sum of the probabilities was right before they were converted.
pub fn legacy_multinomial<S: Stream>(
    stream: &S,
    n: i64,
    pvals: &NdArray,
    rounded: impl FnOnce() -> Result<bool>,
    size: Option<&dyn SizeArg>,
    cache: &mut Binomial,
) -> Result<Drawn> {
    if pvals.ndim() == 0 {
        bail!(Type, "pvals must be a 1-d sequence");
    }
    Constraint::Bounded01.check_all(|| elements(pvals), "pvals")?;
    let p: Vec<f64> = elements(pvals).collect();
    if p.split_last().is_some_and(|(_, others)| kahan_sum(others) > 1.0 + 1e-12) {
        return Err(sum_error(rounded()?, "[:-1]"));
    }
    draw_rows(stream, n, &p, size, |bits, out| {
        dist::legacy::multinomial(bits, n, out, &p, cache);
    })
}

/// `Generator.multinomial(n, pvals, size)`. See [`legacy_multinomial`] for `rounded`.
pub fn multinomial<S: Stream>(
    stream: &S,
    n: &dyn Argument,
    pvals: &dyn Argument,
    rounded: impl FnOnce() -> Result<bool>,
    size: Option<&dyn SizeArg>,
    cache: &mut Binomial,
) -> Result<Drawn> {
    let counts = n.to_array(&DType::I64, Casting::Safe)?;
    let array = pvals.to_array(&DType::F64, Casting::Safe)?;
    let Some((&d, outer)) = array.shape().split_last().filter(|(d, _)| **d > 0) else {
        bail!(
            Value,
            "pvals must have at least 1 dimension and the last dimension of pvals must be greater \
             than 0."
        );
    };
    Constraint::Bounded01.check_all(|| elements(&array), "pvals")?;
    let p: Vec<f64> = elements(&array).collect();
    if p.chunks_exact(d).any(|p| kahan_sum(&p[..d - 1]) > 1.0 + 1e-12) {
        return Err(sum_error(rounded()?, if outer.is_empty() { "[:-1]" } else { "[...,:-1]" }));
    }
    if counts.ndim() == 0 && outer.is_empty() {
        let n = n.to_i64()?;
        return draw_rows(stream, n, &p, size, |bits, out| {
            dist::multinomial(bits, n, out, &p, cache);
        });
    }

    Constraint::NonNegative.check_all(|| elements::<i64>(&counts).map(|n| n as f64), "n")?;
    // Where the probabilities of each row start.
    let starts = (0..p.len() as i64).step_by(d).collect();
    let starts = NdArray::from_shape_vec(outer, starts)?;
    let shape = match size {
        None => broadcast(&[counts.shape(), outer])?,
        Some(size) => {
            let wanted = size.dims()?;
            // `np.empty` fails before the arrays are broadcast.
            checked_nbytes(&wanted, 1)?;
            let shape = broadcast(&[counts.shape(), outer, &wanted])?;
            // An axis of length 1 in `size` must not have been increased.
            if !size.matches(&shape)? {
                return Err(wrong_size(&size.text()?, &shape));
            }
            shape
        }
    };
    let mut all: Dims = shape.clone();
    all.push(d);
    let target = Target::<i64>::zeros(&all)?;
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    let mut walk = Walk::new(&shape, [&counts, &starts]);
    stream.draw(|bits| {
        for out in out.chunks_exact_mut(d) {
            let Some([n, start]) = walk.next() else { break };
            // SAFETY: elements of aligned arrays of `int64`.
            let (n, start) = unsafe { (n.cast::<i64>().read(), start.cast::<i64>().read()) };
            dist::multinomial(bits, n, out, &p[start as usize..][..d], cache);
        }
    })?;
    Ok(target.into_drawn())
}

// ---------------------------------------------------------------------------------------------
// multivariate_hypergeometric

/// Check the size of the sample of `multivariate_hypergeometric`, which can be any integer.
pub fn sample_size(nsample: i128) -> Result<i64> {
    if nsample < 0 {
        bail!(Value, "nsample must be nonnegative.");
    }
    i64::try_from(nsample).map_err(|_| err!(Value, "nsample must not exceed {}", i64::MAX))
}

/// `Generator.multivariate_hypergeometric(colors, nsample, size)` with the method `count` or else
/// `marginals`. `colors` is `None` if no array can be made of it.
pub fn multivariate_hypergeometric<S: Stream>(
    stream: &S,
    colors: Option<&NdArray>,
    nsample: i64,
    size: Option<&dyn SizeArg>,
    count: bool,
) -> Result<Drawn> {
    let Some(colors) = colors.map(numbers_of_items).transpose()?.flatten() else {
        bail!(
            Value,
            "colors must be a one-dimensional sequence of nonnegative integers not exceeding {}.",
            i64::MAX
        );
    };
    let Some(total) = colors.iter().try_fold(0i64, |sum, &n| sum.checked_add(n)) else {
        bail!(
            Value,
            "sum(colors) must not exceed the maximum value of a 64 bit signed integer ({})",
            i64::MAX
        );
    };
    if !count && total >= 1_000_000_000 {
        bail!(Value, "When method is \"marginals\", sum(colors) must be less than 1000000000.");
    }
    let max = i64::MAX / size_of::<usize>() as i64;
    if count && total > max {
        bail!(Value, "When method is 'count', sum(colors) must not exceed {max}");
    }
    if nsample > total {
        bail!(Value, "nsample > sum(colors)");
    }
    let target = Target::<i64>::zeros(&rows(size, colors.len())?)?;
    if colors.is_empty() {
        return Ok(target.into_drawn());
    }
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    stream.locked(|bits| match count {
        true => dist::multivariate_hypergeometric_count(bits, &colors, nsample, out),
        false => dist::multivariate_hypergeometric_marginals(bits, &colors, nsample, out),
    })?;
    Ok(target.into_drawn())
}

/// The numbers of items of each color, or `None` if they are invalid.
fn numbers_of_items(array: &NdArray) -> Result<Option<Vec<i64>>> {
    let num = array.dtype().num();
    if array.ndim() != 1 || (array.size() > 0 && !num.is_integer()) {
        return Ok(None);
    }
    if array.size() == 0 {
        return Ok(Some(Vec::new()));
    }
    if any("less", array, &NdArray::from_elem(0i64))?
        || any("greater", array, &NdArray::from_elem(i64::MAX))?
    {
        return Ok(None);
    }
    Ok(Some(elements(&cast(array, &DType::I64, Casting::Unsafe)?).collect()))
}

// ---------------------------------------------------------------------------------------------
// dirichlet

/// Gamma variates for each parameter, divided by their sum.
fn normalized_gammas(out: &mut [f64], alpha: &[f64], mut gamma: impl FnMut(f64) -> f64) {
    for row in out.chunks_exact_mut(alpha.len()) {
        let mut sum = 0.0;
        for (value, &alpha) in row.iter_mut().zip(alpha) {
            *value = gamma(alpha);
            sum += *value;
        }
        let inverse = 1.0 / sum;
        row.iter_mut().for_each(|value| *value *= inverse);
    }
}

/// `RandomState.dirichlet(alpha, size)` for a vector of `float64`.
pub fn legacy_dirichlet<S: Stream>(
    stream: &S,
    alpha: &NdArray,
    size: Option<&dyn SizeArg>,
    mut standard_gamma: impl FnMut(&mut S::Bits, f64) -> f64,
) -> Result<Drawn> {
    let alpha: Vec<f64> = elements(alpha).collect();
    if alpha.iter().any(|&alpha| alpha <= 0.0) {
        bail!(Value, "alpha <= 0");
    }
    let target = Target::<f64>::zeros(&rows(size, alpha.len())?)?;
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    stream.draw(|bits| {
        if !alpha.is_empty() {
            normalized_gammas(out, &alpha, |alpha| standard_gamma(bits, alpha));
        }
    })?;
    Ok(target.into_drawn())
}

/// `Generator.dirichlet(alpha, size)` for a vector of `float64`.
pub fn dirichlet<S: Stream>(
    stream: &S,
    alpha: &NdArray,
    size: Option<&dyn SizeArg>,
) -> Result<Drawn> {
    let mut alpha: Vec<f64> = elements(alpha).collect();
    if alpha.iter().any(|&alpha| alpha < 0.0) {
        bail!(Value, "alpha < 0");
    }
    let k = alpha.len();
    // With -0.0 NumPy looks for a beta variate forever.
    alpha.iter_mut().for_each(|alpha| *alpha += 0.0);
    let target = Target::<f64>::zeros(&rows(size, k)?)?;
    if k == 0 {
        return Ok(target.into_drawn());
    }
    // SAFETY: a new array.
    let out = unsafe { target.slice() };
    // If all parameters are small, all gamma variates of a row can be 0, and their quotients NaN.
    // Breaking a stick with beta variates does not divide. For limits below 0.1 the probability of
    // such a row is less than 1.8e-31.
    if !alpha.iter().all(|&alpha| alpha < 0.1) {
        stream.draw(|bits| {
            normalized_gammas(out, &alpha, |alpha| dist::standard_gamma(bits, alpha));
        })?;
        return Ok(target.into_drawn());
    }
    let mut sum = 0.0;
    let mut sums = vec![0.0; k];
    for (total, alpha) in sums.iter_mut().zip(&alpha).rev() {
        sum += alpha;
        *total = sum;
    }
    if sum > 0.0 {
        stream.draw(|bits| {
            for row in out.chunks_exact_mut(k) {
                break_stick(bits, &alpha, &sums, row);
            }
        })?;
    }
    Ok(target.into_drawn())
}

/// One row of zeros becomes a variate. `sums[j]` is the sum of `alpha[j..]`.
fn break_stick<B: BitSource + ?Sized>(bits: &mut B, alpha: &[f64], sums: &[f64], row: &mut [f64]) {
    let last = row.len() - 1;
    let mut left = 1.0;
    for j in 0..last {
        let part = dist::beta(bits, alpha[j], sums[j + 1]);
        row[j] = left * part;
        left *= 1.0 - part;
        if sums[j + 1] == 0.0 {
            // The part was everything that was left.
            break;
        }
    }
    row[last] = left;
}
