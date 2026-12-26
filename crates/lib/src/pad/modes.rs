//! What the modes of `pad` put into the space at the ends of an axis
//! (`lib/_arraypad_impl.py`).

use rustynumpy_core::args::Axis;
use rustynumpy_core::create::{Nested, asarray};
use rustynumpy_core::dtype::info::{AbstractType, issubdtype};
use rustynumpy_core::index::Slice;
use rustynumpy_core::manip::{LinspaceOpts, linspace_with};
use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_core::reductions::{MaxOpts, MeanOpts, RoundOpts};
use rustynumpy_core::{NdArray, Result, bail, c128, umath};

use super::PadMode;
use super::area::{Area, Padded};
use crate::statistics::scalars::at_axis;
use crate::statistics::{MedianOpts, median_with};

/// Numbers that lead in equal steps from the given ones to the edges (`_get_linear_ramps`).
pub(super) fn linear_ramp(area: &Area, ends: (Nested, Nested)) -> Result<()> {
    let edges = area.edges()?;
    let ramp = |end: Nested, edge: NdArray, width: isize| -> Result<NdArray> {
        let opts = LinspaceOpts {
            endpoint: false,
            dtype: Some(area.array.dtype().clone()),
            axis: Axis::from(area.axis),
            ..Default::default()
        };
        Ok(linspace_with(operand(end)?, edge.squeeze(area.axis)?, width, &opts)?.samples)
    };
    let before = ramp(ends.0, edges.0, area.before)?;
    let after = ramp(ends.1, edges.1, area.after)?;
    area.set(before, after.index(&at_axis(area.axis, Slice::from(..).by(-1)))?)
}

/// Python's numbers stay what they are, so that they do not influence dtypes.
fn operand(value: Nested) -> Result<Operand> {
    Ok(match value {
        Nested::Int(v) => WeakScalar::Int(v).into(),
        Nested::Values(a) if a.dtype().num().is_integer() => a.item::<i64>()?.into(),
        Nested::Values(a) if a.dtype().num().is_float() => a.item::<f64>()?.into(),
        Nested::Values(a) if a.dtype().num().is_complex() => a.item::<c128>()?.into(),
        other => asarray(other)?.into(),
    })
}

/// A statistic of the elements next to both ends, of `lengths` of them or of all (`_get_stats`).
pub(super) fn statistic(area: &Area, lengths: Option<(usize, usize)>, mode: PadMode) -> Result<()> {
    let (start, stop) = (area.before, area.len() - area.after);
    let all = (stop - start) as usize;
    let (before, after) = lengths.map_or((all, all), |(b, a)| (b.min(all), a.min(all)));
    if (before == 0 || after == 0) && matches!(mode, PadMode::Maximum | PadMode::Minimum) {
        bail!(Value, "stat_length of 0 yields no value for padding");
    }
    let statistic = |a: NdArray| -> Result<NdArray> {
        let extremum = MaxOpts { keepdims: true, ..Default::default() };
        let result = match mode {
            PadMode::Maximum => a.max_with(area.axis, &extremum)?,
            PadMode::Minimum => a.min_with(area.axis, &extremum)?,
            PadMode::Mean => {
                a.mean_with(area.axis, &MeanOpts { keepdims: true, ..Default::default() })?
            }
            _ => median_with(&a, area.axis, &MedianOpts { keepdims: true, ..Default::default() })?,
        };
        if issubdtype(area.array.dtype(), AbstractType::Integer) {
            result.round_with(0, &RoundOpts { out: Some(result.clone()), ..Default::default() })?;
        }
        Ok(result)
    };
    let first = statistic(area.part(start, start + before as isize)?)?;
    let last = if before == all && after == all {
        first.clone()
    } else {
        statistic(area.part(stop - after as isize, stop)?)?
    };
    area.set(first, last)
}

/// Copies in alternating directions, as many as needed (`_set_reflect_both`).
pub(super) fn reflect(
    padded: &Padded,
    axis: usize,
    width: (usize, usize),
    is_odd: bool,
    repeats_edge: bool,
) -> Result<()> {
    let mut area = padded.axis(axis, width)?;
    let period = area.len() - area.before - area.after;
    if period == 1 {
        // There is nothing to reflect: repeat the element. NumPy does this for the whole array,
        // with zeros or whatever is there for axes that have not been filled yet.
        let area = padded.whole(axis, width);
        let (before, after) = area.edges()?;
        return area.set(before, after);
    }
    while area.before > 0 || area.after > 0 {
        let (before, after) = (area.before, area.after);
        let len = area.len();
        let old = len - after - before;
        // Only full periods are copied, from an area that grows with each round.
        let (old, offset) = if repeats_edge {
            (old / period * period, 1)
        } else {
            ((old - 1) / (period - 1) * (period - 1), 0)
        };
        let mirrored = |chunk: NdArray, edge: isize| -> Result<NdArray> {
            if !is_odd {
                return Ok(chunk);
            }
            umath::subtract(umath::multiply(2, area.part(edge, edge + 1)?)?, chunk)
        };
        let mut rest = (before, after);
        if before > 0 {
            let n = old.min(before);
            let chunk = area.reversed(before - offset + n + 1, n)?;
            area.set_part(before - n, before, mirrored(chunk, before)?)?;
            rest.0 -= n;
        }
        if after > 0 {
            let n = old.min(after);
            let end = len - after;
            let chunk = area.reversed(end + offset - 1, n)?;
            area.set_part(end, end + n, mirrored(chunk, end - 1)?)?;
            rest.1 -= n;
        }
        (area.before, area.after) = rest;
    }
    Ok(())
}

/// Copies from the other end, as many as needed (`_set_wrap_both`).
pub(super) fn wrap(mut area: Area, original_period: usize) -> Result<()> {
    let original_period = original_period as isize;
    while area.before > 0 || area.after > 0 {
        let (before, after) = (area.before, area.after);
        let end = area.len() - after;
        // Only full periods are copied, from an area that grows with each round.
        let period = (end - before) / original_period * original_period;
        if before > 0 {
            let n = period.min(before);
            let chunk = area.part(before + period - n, before + period)?;
            area.set_part(before - n, before, chunk)?;
            area.before -= n;
        }
        if after > 0 {
            let n = period.min(after);
            let chunk = area.part(end - period, end - period + n)?;
            area.set_part(end, end + n, chunk)?;
            area.after -= n;
        }
    }
    Ok(())
}
