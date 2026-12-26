//! `meshgrid` (`lib/_function_base_impl.py`), `indices`, `fromfunction`
//! (`_core/numeric.py`), `mgrid`, `ogrid` and `ix_` (`lib/_index_tricks_impl.py`).

use std::borrow::Borrow;
use std::ops::{Range, RangeFrom, RangeTo};
use std::str::FromStr;

use num_bigint::BigInt;
use num_traits::ToPrimitive;

use super::stack::parts;
use crate::args::{Dims, IntoShape, NewShape, SignedArg};
use crate::array::{NdArray, broadcast_arrays};
use crate::create::{
    ArangeOpts, arange, arange_with, empty, python_divide, python_subtract, python_type, truncate,
};
use crate::dtype::{DType, IntoDType, ResultArg, TypeNum, result_type};
use crate::element::c128;
use crate::error::{Error, ErrorKind, Result};
use crate::index::funcs::nonzero;
use crate::index::{Index, NewAxis};
use crate::operand::{Operand, WeakScalar};
use crate::pyint::PyInt;
use crate::umath::ufuncs;
use crate::{bail, err};

/// The `indexing` argument of [`meshgrid_with`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Indexing {
    /// `'xy'`: the first array runs along the second axis, as in a drawing.
    #[default]
    Xy,
    /// `'ij'`: every array has the axis of its position.
    Ij,
}

impl FromStr for Indexing {
    type Err = Error;
    fn from_str(s: &str) -> Result<Indexing> {
        match s {
            "xy" => Ok(Indexing::Xy),
            "ij" => Ok(Indexing::Ij),
            _ => bail!(Value, "Valid values for `indexing` are 'xy' and 'ij'."),
        }
    }
}

/// Options of [`meshgrid_with`].
#[derive(Clone, Debug)]
pub struct MeshgridOpts {
    /// Without a copy, the results are views of the arguments, and many of their elements
    /// share one place in memory.
    pub copy: bool,
    /// Do not broadcast the results: all axes but one have length 1.
    pub sparse: bool,
    pub indexing: Indexing,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MeshgridOpts {
    fn default() -> Self {
        MeshgridOpts { copy: true, sparse: false, indexing: Indexing::Xy, __more: () }
    }
}

/// The coordinates of all points of a grid that is given by the coordinates along each
/// of its axes.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::meshgrid};
/// let (x, y) = (NdArray::from_vec(vec![1, 2, 3]), NdArray::from_vec(vec![10, 20]));
/// let grid = meshgrid(&[x, y])?;
/// assert_eq!(grid[0].to_vec::<i32>()?, [1, 2, 3, 1, 2, 3]);
/// assert_eq!(grid[1].to_vec::<i32>()?, [10, 10, 10, 20, 20, 20]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn meshgrid<A: Borrow<NdArray>>(arrays: &[A]) -> Result<Vec<NdArray>> {
    meshgrid_with(arrays, &MeshgridOpts::default())
}

/// `np.meshgrid(*arrays, copy=copy, sparse=sparse, indexing=indexing)`
pub fn meshgrid_with<A: Borrow<NdArray>>(
    arrays: &[A],
    opts: &MeshgridOpts,
) -> Result<Vec<NdArray>> {
    let ndim = arrays.len();
    let swapped = opts.indexing == Indexing::Xy && ndim > 1;
    let reshaped = |(i, a): (usize, &A)| {
        let mut shape = NewShape::from_elem(1, ndim);
        shape[if swapped && i < 2 { 1 - i } else { i }] = -1;
        a.borrow().reshape(&shape[..])
    };
    let mut output = arrays.iter().enumerate().map(reshaped).collect::<Result<Vec<_>>>()?;
    if !opts.sparse && ndim > 0 {
        output = broadcast_arrays(&output)?;
    }
    if opts.copy { output.iter().map(NdArray::copy).collect() } else { Ok(output) }
}

/// Options of [`indices_with`].
#[derive(Clone, Debug)]
pub struct IndicesOpts {
    pub dtype: DType,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for IndicesOpts {
    fn default() -> Self {
        IndicesOpts { dtype: DType::I64, __more: () }
    }
}

/// The positions of all elements of an array of the given shape: entry `i` of the result
/// has that shape and contains the positions along axis `i`.
pub fn indices(dimensions: impl IntoShape) -> Result<NdArray> {
    indices_with(dimensions, &IndicesOpts::default())
}

/// `np.indices(dimensions, dtype)`. See [`indices_sparse`] for `sparse=True`.
pub fn indices_with(dimensions: impl IntoShape, opts: &IndicesOpts) -> Result<NdArray> {
    let dimensions = dimensions.into_shape();
    let mut shape = Dims::from_slice(&[dimensions.len()]);
    shape.extend_from_slice(&dimensions);
    let res = empty(&shape, &opts.dtype)?;
    for (i, positions) in indices_sparse(&dimensions, &opts.dtype)?.iter().enumerate() {
        res.set_i(i, positions)?;
    }
    Ok(res)
}

/// The positions along each axis, as arrays that broadcast to the given shape:
/// `np.indices(dimensions, dtype, sparse=True)`.
pub fn indices_sparse(dimensions: impl IntoShape, dtype: impl IntoDType) -> Result<Vec<NdArray>> {
    let (dimensions, dtype) = (dimensions.into_shape(), dtype.into_dtype()?);
    let positions = |(i, &n): (usize, &usize)| {
        let mut shape = NewShape::from_elem(1, dimensions.len());
        shape[i] = n as isize;
        super::count_to(n as isize, &dtype)?.reshape(&shape[..])
    };
    dimensions.iter().enumerate().map(positions).collect()
}

/// Options of [`fromfunction_with`].
#[derive(Clone, Debug)]
pub struct FromFunctionOpts {
    /// Dtype of the positions.
    pub dtype: DType,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FromFunctionOpts {
    fn default() -> Self {
        FromFunctionOpts { dtype: DType::F64, __more: () }
    }
}

/// Call a function once with the positions of all elements of an array of the given
/// shape: one array for each axis. Whatever it returns is the result.
///
/// ```
/// use rustynumpy_core::{manip::fromfunction, umath};
/// let sums = fromfunction(|p| umath::add(&p[0], &p[1]), [2, 2])?;
/// assert_eq!(sums.to_vec::<f64>()?, [0.0, 1.0, 1.0, 2.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromfunction<R>(
    function: impl FnOnce(&[NdArray]) -> Result<R>,
    shape: impl IntoShape,
) -> Result<R> {
    fromfunction_with(function, shape, &FromFunctionOpts::default())
}

/// `np.fromfunction(function, shape, dtype=dtype)`
pub fn fromfunction_with<R>(
    function: impl FnOnce(&[NdArray]) -> Result<R>,
    shape: impl IntoShape,
    opts: &FromFunctionOpts,
) -> Result<R> {
    let all =
        indices_with(shape, &IndicesOpts { dtype: opts.dtype.clone(), ..Default::default() })?;
    function(&parts(&all)?)
}

/// `start:stop:step` with any numbers, for [`mgrid`], [`ogrid`], [`r_`](super::r_) and
/// [`c_`](super::c_). Arrays without axes count as NumPy's scalars.
#[derive(Clone, Debug, Default)]
pub struct GridSlice {
    /// 0 by default.
    pub start: Option<Operand>,
    pub stop: Option<Operand>,
    /// Distance between the numbers, 1 by default. The absolute value of a complex step is
    /// the number of points instead, and `stop` is one of them then.
    pub step: Option<Operand>,
}

impl GridSlice {
    /// `start:stop`
    pub fn new(start: impl Into<Operand>, stop: impl Into<Operand>) -> GridSlice {
        GridSlice { start: Some(start.into()), stop: Some(stop.into()), step: None }
    }

    /// The same slice with another step.
    pub fn by(mut self, step: impl Into<Operand>) -> GridSlice {
        self.step = Some(step.into());
        self
    }

    /// `n` points from `start` to `stop`: `start:stop:nj`.
    pub fn points(self, n: usize) -> GridSlice {
        self.by(c128::new(0.0, n as f64))
    }

    pub(super) fn first(&self) -> Operand {
        self.start.clone().unwrap_or_else(|| 0.into())
    }

    /// The absolute value of a complex step, and that as an integer.
    pub(super) fn count(&self) -> Result<Option<(Operand, PyInt)>> {
        let step = match &self.step {
            Some(step @ Operand::Weak(WeakScalar::Complex(_))) => step,
            Some(step @ Operand::Array(a)) if a.ndim() == 0 && a.dtype().num().is_complex() => step,
            _ => return Ok(None),
        };
        let length = ufuncs::ABSOLUTE.call([step.clone()])?;
        let value: f64 = length.astype(DType::F64)?.item()?;
        let n = truncate(value)?;
        let length = if matches!(step, Operand::Weak(_)) { value.into() } else { length.into() };
        Ok(Some((length, n)))
    }

    /// `np.arange(start, stop, step)`
    pub(super) fn range(&self) -> Result<NdArray> {
        let step = self.step.clone().unwrap_or_else(|| 1.into());
        match &self.stop {
            Some(stop) => arange(self.first(), stop, step),
            // `arange` takes its first argument as the end then.
            None => arange(0, self.first(), step),
        }
    }

    /// Distance of `n` points: `(stop - start) / (n - 1)`.
    fn distance(&self, n: &PyInt) -> Result<Operand> {
        if n.as_i64() == Some(1) {
            return Ok(1.into());
        }
        let intervals =
            (n.to_bigint() - BigInt::from(1)).to_f64().expect("a count that was a float");
        python_divide(&self.extent()?, &intervals.into(), false)
    }

    /// The error for `None - start`
    pub(super) fn no_end(&self) -> Error {
        let start = self.first();
        // NumPy leaves the subtraction to the Python numbers, if there are any.
        let number = match &start {
            Operand::Weak(v) => Some(python_type(v)),
            Operand::Array(a) => match a.dtype().num() {
                TypeNum::LongDouble | TypeNum::CLongDouble => None,
                TypeNum::Bool => Some("bool"),
                num if num.is_integer() => Some("int"),
                num if num.is_float() => Some("float"),
                num if num.is_complex() => Some("complex"),
                _ => None,
            },
        };
        let name = match (number, &start) {
            (None, Operand::Array(a)) => format!("numpy.{}", a.dtype().name()),
            (number, _) => number.unwrap_or_default().to_owned(),
        };
        err!(Type, "unsupported operand type(s) for -: 'NoneType' and '{name}'")
    }

    /// `stop - start`
    fn extent(&self) -> Result<Operand> {
        let Some(stop) = &self.stop else { return Err(self.no_end()) };
        python_subtract(stop, &self.first(), false)
    }

    /// What `result_type` makes of the end: `None` stands for `float64` there.
    fn stop_type(&self) -> ResultArg {
        self.stop.as_ref().map_or(DType::F64.into(), ResultArg::from)
    }
}

macro_rules! ranges {
    ($($t:ty),*) => {$(
        impl From<Range<$t>> for GridSlice {
            fn from(r: Range<$t>) -> GridSlice { GridSlice::new(r.start, r.end) }
        }
        impl From<RangeTo<$t>> for GridSlice {
            fn from(r: RangeTo<$t>) -> GridSlice {
                GridSlice { stop: Some(r.end.into()), ..Default::default() }
            }
        }
        impl From<RangeFrom<$t>> for GridSlice {
            fn from(r: RangeFrom<$t>) -> GridSlice {
                GridSlice { start: Some(r.start.into()), ..Default::default() }
            }
        }
    )*};
}
ranges!(i32, i64, isize, usize, f64);

/// The number of points along each axis, and the dtype to compute with.
fn grid_shape(slices: &[GridSlice]) -> Result<(Vec<PyInt>, DType)> {
    let mut size = Vec::with_capacity(slices.len());
    // The dtype is at least the one of `arange`.
    let mut numbers: Vec<ResultArg> = vec![0.into()];
    for s in slices {
        let step = match s.count()? {
            Some((step, n)) => {
                size.push(n);
                step
            }
            None => {
                let step = s.step.clone().unwrap_or_else(|| 1.into());
                size.push(ceil(&python_divide(&s.extent()?, &step, false)?)?);
                step
            }
        };
        numbers.extend([s.first().into(), s.stop_type(), step.into()]);
    }
    Ok((size, result_type(numbers)?))
}

/// `math.ceil(v)`
fn ceil(v: &Operand) -> Result<PyInt> {
    let v = match v {
        Operand::Weak(WeakScalar::Complex(_)) => {
            bail!(Type, "must be real number, not complex")
        }
        Operand::Array(a) if a.ndim() > 0 => {
            bail!(Type, "only 0-dimensional arrays can be converted to Python scalars")
        }
        v => v.to_array()?.astype(DType::F64)?.item::<f64>()?,
    };
    truncate(v.ceil())
}

/// The argument of `arange(n)`.
pub(super) fn arange_length(n: &PyInt) -> Result<isize> {
    match n.as_i64() {
        Some(n) => Ok(n as isize),
        None => bail!(Value, "Maximum allowed size exceeded"),
    }
}

/// The argument of `np.empty(size)`: numbers that are too large come before negative ones.
fn grid_lengths(size: &[PyInt]) -> Result<Vec<usize>> {
    let Some(size) = size.iter().map(PyInt::as_i64).collect::<Option<Vec<i64>>>() else {
        bail!(Value, "Maximum allowed dimension exceeded")
    };
    size.into_iter().map(|n| super::length(n as isize)).collect()
}

/// The numbers of one axis from the positions along it: `a * step + start`.
fn scaled(a: &NdArray, s: &GridSlice) -> Result<NdArray> {
    let step = match s.count()? {
        Some((_, n)) => s.distance(&n)?,
        None => s.step.clone().unwrap_or_else(|| 1.into()),
    };
    let scaled = ufuncs::MULTIPLY.call([a.into(), step])?;
    ufuncs::ADD.call([scaled.into(), s.first()])
}

/// NumPy takes type and index errors as a sign that there is just one slice, which it
/// then does not find.
fn not_a_slice(e: Error) -> Error {
    use ErrorKind::*;
    match e.kind() {
        Type
        | Index
        | Axis
        | DTypePromotion
        | UFuncNoLoop
        | UFuncBinaryResolution
        | UFuncInputCasting
        | UFuncOutputCasting => {
            err!(Attribute, "'tuple' object has no attribute 'step'")
        }
        _ => e,
    }
}

/// The coordinates of all points of a grid, given by a slice for each axis:
/// `np.mgrid[a, b, ...]`. Entry `i` of the result has the coordinates along axis `i`.
///
/// `np.mgrid[a]` with only one slice and no comma gives a one-dimensional array: that is
/// [`grid_slice`].
///
/// ```
/// use rustynumpy_core::manip::{GridSlice, mgrid};
/// let grid = mgrid(&[(0..2).into(), GridSlice::new(-1, 1).points(3)])?;
/// assert_eq!(grid.shape(), [2, 2, 3]);
/// assert_eq!(grid.to_vec::<f64>()?, [0., 0., 0., 1., 1., 1., -1., 0., 1., -1., 0., 1.]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn mgrid(slices: &[GridSlice]) -> Result<NdArray> {
    let dense = || {
        let (size, dtype) = grid_shape(slices)?;
        let grid =
            indices_with(&grid_lengths(&size)?, &IndicesOpts { dtype, ..Default::default() })?;
        for (part, s) in parts(&grid)?.iter().zip(slices) {
            part.assign(&scaled(part, s)?)?;
        }
        Ok(grid)
    };
    dense().map_err(not_a_slice)
}

/// Like [`mgrid`], but every axis has an array of its own: they broadcast to the shape
/// of the grid.
pub fn ogrid(slices: &[GridSlice]) -> Result<Vec<NdArray>> {
    let sparse = || -> Result<Vec<NdArray>> {
        let (size, dtype) = grid_shape(slices)?;
        let opts = ArangeOpts { dtype: Some(dtype), ..Default::default() };
        let axis = |(k, s): (usize, &GridSlice)| {
            let mut index = vec![Index::from(NewAxis); slices.len()];
            index[k] = (..).into();
            scaled(&arange_with(0, arange_length(&size[k])?, 1, &opts)?, s)?.index(&index)
        };
        slices.iter().enumerate().map(axis).collect()
    };
    sparse().map_err(not_a_slice)
}

/// The numbers of a single slice: `np.mgrid[start:stop:step]`, which is the same as
/// `np.ogrid[start:stop:step]`.
pub fn grid_slice(slice: impl Into<GridSlice>) -> Result<NdArray> {
    let s = slice.into();
    let Some((step, n)) = s.count()? else { return s.range() };
    let distance = s.distance(&n)?;
    let dtype = Some(result_type([s.first().into(), s.stop_type(), step.into()])?);
    let positions =
        arange_with(0, arange_length(&n)?, 1, &ArangeOpts { dtype, ..Default::default() })?;
    let scaled = ufuncs::MULTIPLY.call([positions.into(), distance])?;
    ufuncs::ADD.call([scaled.into(), s.first()])
}

/// Index of the elements in all combinations of the given positions along each axis:
/// `a.i(&ix_(&[rows, columns])?)` is a sub-matrix. Masks stand for the positions of their
/// true elements.
///
/// ```
/// use rustynumpy_core::{NdArray, create::arange, manip::ix_};
/// let a = arange(0, 10, 1)?.reshape((2, 5))?;
/// let (rows, columns) = (NdArray::from_vec(vec![true, true]), NdArray::from_vec(vec![2, 4]));
/// assert_eq!(a.i(&ix_(&[rows, columns])?)?.to_vec::<i64>()?, [2, 4, 7, 9]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn ix_<A: Borrow<NdArray>>(args: &[A]) -> Result<Vec<NdArray>> {
    let axis = |(k, a): (usize, &A)| {
        let a = a.borrow();
        if a.ndim() != 1 {
            bail!(Value, "Cross index must be 1 dimensional");
        }
        let positions = if a.dtype().num().is_bool() { &nonzero(a)?[0] } else { a };
        let mut shape = NewShape::from_elem(1, args.len());
        shape[k] = positions.size().to_isize();
        positions.reshape(&shape[..])
    };
    args.iter().enumerate().map(axis).collect()
}
