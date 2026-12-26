//! Counting the elements in each bin (`histogram` in `lib/_histograms_impl.py`).

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::AstypeOpts;
use rustynumpy_core::create::{concatenate, zeros};
use rustynumpy_core::dtype::can_cast_dtypes;
use rustynumpy_core::raw::{BincountOpts, bincount_with};
use rustynumpy_core::sorting::{SearchSide, SearchsortedOpts};
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::{self, ufuncs};
use rustynumpy_core::{DType, NdArray, Operand, Result, TypeNum};

use super::edges::{BinEdges, unsigned_subtract, within};
use crate::statistics::scalars::neighbour_differences;

/// How many elements are processed at once.
const BLOCK: usize = 65536;

/// Sum of the weights, or number, of the elements of the flat array `a` in each bin.
pub(super) fn count(a: &NdArray, weights: Option<&NdArray>, bins: &BinEdges) -> Result<NdArray> {
    let dtype = weights.map_or(DType::INTP, |w| w.dtype().clone());
    // `bincount` does not take `longdouble`, which can be cast to `complex128` here because it is
    // no wider than `float64`.
    let is_simple = dtype.num() != TypeNum::LongDouble
        && (can_cast_dtypes(&dtype, &DType::F64, Casting::Safe)
            || can_cast_dtypes(&dtype, &DType::C128, Casting::Safe));
    let blocks = (0..a.size()).step_by(BLOCK).map(|start| {
        let block = |a: &NdArray| a.i(start..(start + BLOCK).min(a.size()));
        Ok((block(a)?, weights.map(block).transpose()?))
    });
    match &bins.uniform {
        Some((first, last, n)) if is_simple => {
            let counts = zeros(*n, &dtype)?;
            let width = unsigned_subtract(last, first)?;
            for block in blocks {
                let (a, weights) = block?;
                let (a, weights) = within(&a, weights, first, last)?;
                let places = places(&a, first, &width, *n, &bins.edges)?;
                add_block(&counts, &places, weights, *n)?;
            }
            Ok(counts)
        }
        _ => count_sorted(blocks, &bins.edges, &dtype, weights.is_some()),
    }
}

/// The number of the bin for each element of `a`, all of which are between the outer edges.
fn places(
    a: &NdArray,
    first: &Operand,
    width: &NdArray,
    n: usize,
    edges: &NdArray,
) -> Result<NdArray> {
    // The conversion comes after the comparisons with the outer edges, which it can move
    // elements to.
    let a = a.astype_with(edges.dtype(), &AstypeOpts { copy: false, ..Default::default() })?;
    let places = umath::divide(unsigned_subtract(&(&a).into(), first)?, width)?;
    let places = umath::multiply(places, n)?.astype(DType::INTP)?;
    let change = |by: isize, mask: NdArray| {
        let opts = UFuncOpts {
            out: [Some(places.clone())].into_iter().collect(),
            mask: Some(mask),
            ..Default::default()
        };
        ufuncs::ADD.call_with(&[(&places).into(), by.into()], &opts).map(drop)
    };
    // The highest edge belongs to the last bin.
    change(-1, places.eq(n)?)?;
    // Rounding can lead to a neighbour of the right bin.
    change(-1, a.lt(edges.i(&places)?)?)?;
    let is_behind = a.ge(edges.i(umath::add(&places, 1)?)?)?;
    change(1, umath::bitwise_and(is_behind, places.ne(n as isize - 1)?)?)?;
    Ok(places)
}

/// Add the weights of a block to `counts`.
fn add_block(counts: &NdArray, places: &NdArray, weights: Option<NdArray>, n: usize) -> Result<()> {
    let sums = |weights: Option<NdArray>| {
        bincount_with(
            places,
            &BincountOpts { weights, minlength: n as isize, ..Default::default() },
        )
    };
    let add = |to: &NdArray, values: NdArray| ufuncs::ADD.call_into([to.into(), values.into()], to);
    match weights {
        Some(w) if w.dtype().num().is_complex() => {
            add(&counts.real()?, sums(Some(w.real()?))?)?;
            add(&counts.imag()?, sums(Some(w.imag()?))?)
        }
        weights => add(counts, sums(weights)?.astype(counts.dtype())?),
    }
}

/// Count with the help of sorted blocks, for bins of any width and weights of any dtype.
fn count_sorted(
    blocks: impl Iterator<Item = Result<(NdArray, Option<NdArray>)>>,
    edges: &NdArray,
    dtype: &DType,
    has_weights: bool,
) -> Result<NdArray> {
    let cumulated = zeros(edges.shape(), dtype)?;
    let zero = if has_weights { Some(zeros(1, dtype)?) } else { None };
    for block in blocks {
        let (a, weights) = block?;
        let below = match (weights, &zero) {
            (Some(weights), Some(zero)) => {
                let order = a.argsort(-1)?;
                let sums = weights.i(&order)?.cumsum(None)?;
                let sums = concatenate(&[zero.clone(), sums], 0)?;
                sums.i(places_of_edges(&a.i(&order)?, edges)?)?
            }
            _ => {
                let a = a.copy()?;
                a.sort(-1)?;
                places_of_edges(&a, edges)?
            }
        };
        ufuncs::ADD.call_into([(&cumulated).into(), below.into()], &cumulated)?;
    }
    neighbour_differences(&cumulated)
}

/// `_search_sorted_inclusive`: where the edges are in the sorted elements. Those that equal the
/// last edge come before it, so that the last bin includes them.
fn places_of_edges(sorted: &NdArray, edges: &NdArray) -> Result<NdArray> {
    let right = SearchsortedOpts { side: SearchSide::Right, ..Default::default() };
    let lower = sorted.searchsorted(edges.i(..-1)?)?;
    concatenate(&[lower, sorted.searchsorted_with(edges.i(-1..)?, &right)?], 0)
}
