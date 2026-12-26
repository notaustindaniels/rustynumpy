//! Reductions over several axes for functions that know one axis only: `_ureduce` in
//! `lib/_function_base_impl.py`.

use rustynumpy_core::args::normalize_axis_tuple;
use rustynumpy_core::array::moveaxis;
use rustynumpy_core::index::Ellipsis;
use rustynumpy_core::{Axis, Index, NdArray, NewAxis, Result, TypeNum, bail};

use super::scalars::{type_name, unboxed};

/// What the function gets to work on.
pub(crate) struct Lanes {
    pub a: NdArray,
    pub weights: Option<NdArray>,
    /// The axis to reduce; `None` stands for the flattened array.
    pub axis: Option<usize>,
    /// Does the axis stand for several ones (or none) of the original array?
    pub is_merged: bool,
    /// Where the result has to go.
    pub out: Option<NdArray>,
}

/// Reduce `a` over the axes with a function that takes one axis, whose result has the other
/// axes in their order. Several axes are merged into one, the last. The result is `out` if that
/// is given.
pub(crate) fn reduce(
    a: &NdArray,
    weights: Option<NdArray>,
    axis: &Axis,
    out: Option<&NdArray>,
    keepdims: bool,
    function: impl FnOnce(Lanes) -> Result<NdArray>,
) -> Result<NdArray> {
    let ndim = a.ndim();
    let axes: Option<Vec<usize>> = match axis {
        Axis::None => None,
        Axis::One(axis) => Some(normalize_axis_tuple(&[*axis], ndim, None, false)?.to_vec()),
        Axis::Many(axes) => Some(normalize_axis_tuple(axes, ndim, None, false)?.to_vec()),
    };
    let is_reduced = |i: usize| axes.as_ref().is_none_or(|axes| axes.contains(&i));
    // The axes of the results are the last ones: those of `q` come before them.
    let index = |reduced: Index| {
        let axes = (0..ndim).map(|i| if is_reduced(i) { reduced.clone() } else { (..).into() });
        std::iter::once(Ellipsis.into()).chain(axes).collect::<Vec<Index>>()
    };
    let mut lanes =
        Lanes { a: a.clone(), weights, axis: None, is_merged: false, out: out.cloned() };
    if keepdims && let Some(out) = out {
        lanes.out = Some(out.index(&index(0.into()))?);
    }
    match &axes {
        None => {}
        Some(axes) if axes.len() == 1 => lanes.axis = Some(axes[0]),
        Some(_) => {
            let keep: Vec<isize> =
                (0..ndim).filter(|&i| !is_reduced(i)).map(|i| i as isize).collect();
            let merge = |a: &NdArray| -> Result<NdArray> {
                let front: Vec<isize> = (0..keep.len() as isize).collect();
                let a = moveaxis(a, &keep, &front)?;
                let kept = a.shape()[..keep.len()].iter().map(|&n| n as isize);
                a.reshape(kept.chain([-1]).collect::<Vec<isize>>())
            };
            lanes.a = merge(a)?;
            lanes.weights = lanes.weights.as_ref().map(merge).transpose()?;
            lanes.axis = Some(keep.len());
            lanes.is_merged = true;
        }
    }
    let result = function(lanes)?;
    match out {
        Some(out) => Ok(out.clone()),
        None if keepdims => {
            if result.ndim() == 0 && result.dtype().num() == TypeNum::Object {
                // What NumPy has here is no array.
                bail!(Type, "'{}' object is not subscriptable", type_name(&result)?);
            }
            result.index(&index(NewAxis.into()))
        }
        None => unboxed(result),
    }
}
