//! Widths of bins that suit the data (`_hist_bin_*` in `lib/_histograms_impl.py`).

use std::f64::consts::PI;

use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::linear::products::dot;
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{NdArray, Operand, Result};

use super::edges::unsigned_subtract;
use super::{BinEstimator, BinRange, HistogramOpts, histogram_with};
use crate::statistics::percentile;
use crate::statistics::scalars::{add, divide, is_less, multiply, subtract, unboxed};

/// The width of the bins for the flat array `x`, which is not empty. Zero stands for a single
/// bin.
pub(super) fn width(method: BinEstimator, x: &NdArray, range: &BinRange) -> Result<Operand> {
    let n = x.size();
    match method {
        BinEstimator::Sqrt => sqrt(x),
        BinEstimator::Sturges => sturges(x),
        BinEstimator::Rice => divide(spread(x)?, 2.0 * (n as f64).powf(1.0 / 3.0)),
        BinEstimator::Scott => {
            let factor = (24.0 * PI.powf(0.5) / n as f64).powf(1.0 / 3.0);
            multiply(factor, unboxed(x.std(None)?)?)
        }
        BinEstimator::Doane => doane(x),
        BinEstimator::Fd => freedman_diaconis(x),
        BinEstimator::Stone => stone(x, range),
        BinEstimator::Auto => {
            let (fd, sturges, sqrt) = (freedman_diaconis(x)?, sturges(x)?, sqrt(x)?);
            // The distance between the quartiles can be zero or small for data with few
            // different values.
            let least = divide(sqrt, 2)?;
            let fd = if is_less(&fd, &least)? { least } else { fd };
            Ok(if is_less(&sturges, &fd)? { sturges } else { fd })
        }
    }
}

/// `_ptp`: the difference between the largest and the smallest element.
fn spread(x: &NdArray) -> Result<NdArray> {
    unsigned_subtract(&unboxed(x.max(None)?)?.into(), &unboxed(x.min(None)?)?.into())
}

fn sqrt(x: &NdArray) -> Result<Operand> {
    divide(spread(x)?, umath::sqrt(x.size())?)
}

fn sturges(x: &NdArray) -> Result<Operand> {
    divide(spread(x)?, add(umath::log2(x.size())?, 1.0)?)
}

fn freedman_diaconis(x: &NdArray) -> Result<Operand> {
    let quartiles = percentile(x, [75, 25], None)?;
    let distance = umath::subtract(unboxed(quartiles.i(0)?)?, unboxed(quartiles.i(1)?)?)?;
    multiply(multiply(2.0, unboxed(distance)?)?, (x.size() as f64).powf(-1.0 / 3.0))
}

fn doane(x: &NdArray) -> Result<Operand> {
    let n = x.size() as f64;
    if x.size() <= 2 {
        return Ok(0.0.into());
    }
    let error = umath::sqrt(6.0 * (n - 2.0) / ((n + 1.0) * (n + 3.0)))?;
    let sigma: Operand = unboxed(x.std(None)?)?.into();
    if !is_less(&0.0.into(), &sigma)? {
        return Ok(0.0.into());
    }
    let scaled = umath::subtract(x, unboxed(x.mean(None)?)?)?;
    ufuncs::DIVIDE.call_into([(&scaled).into(), sigma], &scaled)?;
    ufuncs::POWER.call_into([(&scaled).into(), 3.into()], &scaled)?;
    let skewness = umath::absolute(unboxed(scaled.mean(None)?)?)?;
    let correction = umath::log2(add(1.0, divide(skewness, error)?)?)?;
    divide(spread(x)?, add(add(1.0, umath::log2(x.size())?)?, correction)?)
}

fn stone(x: &NdArray, range: &BinRange) -> Result<Operand> {
    let n = x.size();
    let spread = spread(x)?;
    if n <= 1 || truth_value(&spread.eq(0)?)? {
        return Ok(0.into());
    }
    let error = |bins: usize| -> Result<Operand> {
        let width = divide(&spread, bins)?;
        let opts = HistogramOpts { range: Some(range.clone()), ..Default::default() };
        let shares = umath::divide(histogram_with(x, bins, &opts)?.0, n)?;
        let squares = dot(&shares, &shares)?;
        divide(subtract(2, multiply(n + 1, squares)?)?, width)
    };
    let most = 100.max((n as f64).sqrt() as usize);
    let mut best = (1, error(1)?);
    for bins in 2..=most {
        let error = error(bins)?;
        if is_less(&error, &best.1)? {
            best = (bins, error);
        }
    }
    if best.0 == most {
        warn(Category::Runtime, "The number of bins estimated may be suboptimal.")?;
    }
    divide(spread, best.0)
}
