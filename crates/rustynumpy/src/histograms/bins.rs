//! The edges of the bins.

use super::counting::uniform_counts;
use crate::args::{AxisValues, ForAxes, Number, Single};
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayList, ArrayView, Kind, Linspace, calls, float64};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

/// The option `range` of histograms: the lower and the upper limit, `(0.0, 1.0)`, or both for
/// each axis, `[[0.0, 1.0], [-5.0, 5.0]]`.
#[derive(Clone, Debug)]
pub struct BinRange(Vec<Single>);

impl<L: ArrayList> From<L> for BinRange {
    fn from(limits: L) -> BinRange {
        BinRange(limits.operands().into_iter().map(Single::new).collect())
    }
}

pub(super) type Limits = (Single, Single);

impl BinRange {
    /// The two limits.
    pub(super) fn limits(&self) -> engine::Result<Limits> {
        match &self.0[..] {
            [low, high] => Ok((low.clone(), high.clone())),
            limits => Err(crate::arrays::unpack_error(limits.len(), 2)),
        }
    }

    /// The limits for each axis.
    pub(super) fn for_axes(&self, count: usize) -> engine::Result<Vec<Limits>> {
        if self.0.len() != count {
            return Err(Error::value(
                "range argument must have one entry per dimension",
            ));
        }
        let limits = self.0.iter().map(|limits| {
            let [low, high] = limits.asarray().unpack::<Array, 2>()?;
            Ok((Single::Array(low), Single::Array(high)))
        });
        limits.collect()
    }
}

/// Bins of the same width between two limits.
pub(super) struct Uniform {
    pub(super) first: Single,
    pub(super) last: Single,
    pub(super) count: i64,
}

/// The edges of the bins, and how they were made, if they have the same width
/// (`_get_bin_edges`).
pub(super) fn edges(
    a: &ArrayView<'_>,
    bins: Option<AxisValues>,
    range: Option<BinRange>,
    has_weights: bool,
) -> engine::Result<(Array, Option<Uniform>)> {
    let bins = match bins.map(|AxisValues(bins)| bins) {
        None => Single::Number(Number::Int(10)),
        Some(ForAxes::All(bins)) => bins,
        Some(ForAxes::Each(_)) => return Err(Error::value("`bins` must be 1d, when an array")),
    };
    let bins = bins.asarray();
    match bins.ndim() {
        0 => {}
        1 if is_increasing(&bins)? => return Ok((bins.into_owned(), None)),
        1 => {
            return Err(Error::value(
                "`bins` must increase monotonically, when an array",
            ));
        }
        _ => return Err(Error::value("`bins` must be 1d, when an array")),
    }
    let range = range.map(|range| range.limits()).transpose()?;
    let uniform = if bins.dtype().kind() == Kind::Str {
        estimated(a, &bins.item::<String>()?, range, has_weights)?
    } else {
        let count = integer(&bins)
            .ok_or_else(|| Error::type_("`bins` must be an integer, a string, or an array"))?;
        if count < 1 {
            return Err(Error::value("`bins` must be positive, when an integer"));
        }
        let (first, last) = outer_edges(a, range)?;
        Uniform { first, last, count }
    };

    Ok((uniform_edges(a, &uniform)?, Some(uniform)))
}

/// Edges at the same distance, whose dtype depends on that of the array.
fn uniform_edges(a: &ArrayView<'_>, bins: &Uniform) -> engine::Result<Array> {
    let Uniform { first, last, count } = bins;
    let mut dtype = calls::result_type(&[first.operand(), last.operand(), a.operand()])?;
    if dtype.kind().is_integer() {
        dtype = float64;
    }
    let options = Linspace::new().num(count.saturating_add(1)).dtype(&dtype);
    let edges = crate::linspace(first, last, options)?;
    if crate::greater_equal(edges.get(..-1)?, edges.get(1..)?)?.any_true()? {
        return Err(Error::value(format!(
            "Too many bins for data range. Cannot create {count} finite-sized bins."
        )));
    }
    Ok(edges)
}

/// An integer, but no `bool`.
pub(super) fn integer(value: &ArrayView<'_>) -> Option<i64> {
    let is_integer = value.dtype().kind().is_integer();
    is_integer.then(|| value.item().ok()).flatten()
}

pub(super) fn is_increasing(edges: &ArrayView<'_>) -> Result<bool> {
    let descends = crate::greater(edges.get(..-1)?, edges.get(1..)?)?;
    Ok(!descends.any_true()?)
}

/// The first and the last edge of bins of the same width (`_get_outer_edges`).
pub(super) fn outer_edges(a: &ArrayView<'_>, range: Option<Limits>) -> engine::Result<Limits> {
    let is_finite = |(first, last): &Limits| -> Result<bool> {
        Ok(crate::isfinite(first)?.truth()? && crate::isfinite(last)?.truth()?)
    };
    let text = |(first, last): &Limits| format!("[{}, {}]", first.asarray(), last.asarray());
    let limits = match range {
        Some(limits) => {
            if crate::greater(&limits.0, &limits.1)?.truth()? {
                return Err(Error::value(
                    "max must be larger than min in range parameter.",
                ));
            }
            if !is_finite(&limits)? {
                let limits = text(&limits);
                return Err(Error::value(format!(
                    "supplied range of {limits} is not finite"
                )));
            }
            limits
        }
        None if a.size() == 0 => (
            Single::Number(Number::Int(0)),
            Single::Number(Number::Int(1)),
        ),
        None => {
            let limits = (Single::Array(a.min(())?), Single::Array(a.max(())?));
            if !is_finite(&limits)? {
                let limits = text(&limits);
                return Err(Error::value(format!(
                    "autodetected range of {limits} is not finite"
                )));
            }
            limits
        }
    };
    if !crate::equal(&limits.0, &limits.1)?.truth()? {
        return Ok(limits);
    }
    // Otherwise the bins would have no width.
    let moved = |edge: Single, distance: f64| match edge.as_float() {
        Some(edge) => Ok(Single::Number(Number::Float(edge + distance))),
        None => crate::add(edge, distance).map(Single::Array),
    };
    Ok((moved(limits.0, -0.5)?, moved(limits.1, 0.5)?))
}

/// The difference between a larger and a smaller number. Signed integers become unsigned ones,
/// which always have room for it (`_unsigned_subtract`).
pub(super) fn distance(a: impl ArrayLike, b: impl ArrayLike) -> engine::Result<Array> {
    let dtype = calls::result_type(&[a.operand(), b.operand()])?;
    if dtype.kind() != Kind::SignedInteger {
        return Ok(crate::subtract(a, b)?);
    }
    let unsigned = crate::dtype(dtype.typestr().replace('i', "u").as_str())?;
    let as_unsigned = |x: ArrayView<'_>| x.astype(&dtype)?.astype(&unsigned);
    Ok(crate::subtract(
        as_unsigned(a.asarray())?,
        as_unsigned(b.asarray())?,
    )?)
}

/// The number of bins that one of the estimators recommends.
fn estimated(
    a: &ArrayView<'_>,
    name: &str,
    range: Option<Limits>,
    has_weights: bool,
) -> engine::Result<Uniform> {
    let estimator: Estimator = match name {
        "auto" => auto,
        "doane" => doane,
        "fd" => freedman_diaconis,
        "rice" => rice,
        "scott" => scott,
        "sqrt" => square_root,
        "stone" => stone,
        "sturges" => sturges,
        _ => {
            return Err(Error::value(format!(
                "'{name}' is not a valid estimator for `bins`"
            )));
        }
    };
    if has_weights {
        return Err(Error::type_(
            "Automated estimation of the number of bins is not supported for weighted data",
        ));
    }
    let is_given = range.is_some();
    let (first, last) = outer_edges(a, range)?;
    let mut a = a.clone();
    if is_given {
        let inside = crate::greater_equal(&a, &first)? & crate::less_equal(&a, &last)?;
        a = a.get(inside)?;
    }
    let mut count = 1;
    if a.size() > 0 {
        let mut width = estimator(&a, &(first.clone(), last.clone()))?;
        // The width is 0 if most elements are the same, for example.
        if width.truth()? {
            if a.dtype().kind().is_integer() && crate::less(&width, 1)?.truth()? {
                // There is nothing between two integers.
                width = crate::array(1);
            }
            let bins = crate::ceil(crate::divide(distance(&last, &first)?, width)?)?;
            count = bins.item::<f64>()? as i64;
        }
    }
    Ok(Uniform { first, last, count })
}

/// Returns the width of the bins for data that is not empty.
type Estimator = fn(&ArrayView<'_>, &Limits) -> Result<Array>;

/// The distance between the largest and the smallest element.
fn extent(x: &ArrayView<'_>) -> Result<Array> {
    Ok(distance(x.max(())?, x.min(())?)?)
}

fn square_root(x: &ArrayView<'_>, _: &Limits) -> Result<Array> {
    crate::divide(extent(x)?, crate::array((x.size() as f64).sqrt()))
}

fn sturges(x: &ArrayView<'_>, _: &Limits) -> Result<Array> {
    crate::divide(extent(x)?, crate::log2(x.size())? + 1.0)
}

fn rice(x: &ArrayView<'_>, _: &Limits) -> Result<Array> {
    crate::divide(extent(x)?, 2.0 * (x.size() as f64).powf(1.0 / 3.0))
}

fn scott(x: &ArrayView<'_>, _: &Limits) -> Result<Array> {
    let factor = (24.0 * crate::pi.powf(0.5) / x.size() as f64).powf(1.0 / 3.0);
    crate::multiply(factor, x.std(())?)
}

/// Minimises an estimate of the squared error of the histogram.
fn stone(x: &ArrayView<'_>, range: &Limits) -> Result<Array> {
    let n = x.size();
    let extent = extent(x)?;
    if n <= 1 || !extent.truth()? {
        return Ok(crate::array(0));
    }
    let error = |count: i64| -> Result<f64> {
        let bins = Uniform {
            first: range.0.clone(),
            last: range.1.clone(),
            count,
        };
        let edges = uniform_edges(x, &bins)?;
        let shares = uniform_counts(x, None, &edges, &bins)? / n;
        let squares = crate::dot(&shares, &shares)?;
        let width = crate::divide(&extent, count)?;
        crate::divide(2 - (n as i64 + 1) * squares, width)?.item()
    };
    let limit = ((n as f64).sqrt() as i64).max(100);
    let (mut best, mut least) = (1, error(1)?);
    for count in 2..=limit {
        let error = error(count)?;
        if error < least {
            (best, least) = (count, error);
        }
    }
    if best == limit {
        warn(
            WarningKind::Runtime,
            "The number of bins estimated may be suboptimal.",
        );
    }
    crate::divide(extent, best)
}

/// Like [`sturges`], but it takes the skewness into account.
fn doane(x: &ArrayView<'_>, _: &Limits) -> Result<Array> {
    let n = x.size() as f64;
    let deviation = x.std(())?;
    if n <= 2.0 || !crate::greater(&deviation, 0.0)?.truth()? {
        return Ok(crate::array(0.0));
    }
    let scale = crate::array((6.0 * (n - 2.0) / ((n + 1.0) * (n + 3.0))).sqrt());
    let cubes = crate::power(
        crate::divide(crate::subtract(x, x.mean(())?)?, deviation)?,
        3,
    )?;
    let skewness = crate::absolute(cubes.mean(())?)?;
    let bins = 1.0 + crate::log2(x.size())? + crate::log2(1.0 + skewness / scale)?;
    crate::divide(extent(x)?, bins)
}

/// The rule of Freedman and Diaconis, which only depends on the quarter below and above the
/// median.
fn freedman_diaconis(x: &ArrayView<'_>, _: &Limits) -> Result<Array> {
    let [upper, lower]: [Array; 2] = crate::percentile(x, [75, 25], ())?.unpack()?;
    let middle = crate::subtract(upper, lower)?;
    Ok(2.0 * middle * (x.size() as f64).powf(-1.0 / 3.0))
}

/// The smaller width of two rules. The first one is not used alone, since it needs too many bins if
/// most elements are the same.
fn auto(x: &ArrayView<'_>, range: &Limits) -> Result<Array> {
    let width = freedman_diaconis(x, range)?;
    let least = square_root(x, range)? / 2;
    let width = match crate::greater(&least, &width)?.truth()? {
        true => least,
        false => width,
    };
    let sturges = sturges(x, range)?;
    match crate::less(&sturges, &width)?.truth()? {
        true => Ok(sturges),
        false => Ok(width),
    }
}
