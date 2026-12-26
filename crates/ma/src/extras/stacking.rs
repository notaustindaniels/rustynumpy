//! Functions that apply one of NumPy's to data and mask alike (`count_masked`, `masked_all`,
//! `atleast_1d`, `vstack` and their neighbours in `ma/extras.py`).

use rustynumpy_core::args::IntoShape;
use rustynumpy_core::create::{self, Nested};
use rustynumpy_core::dtype::IntoDType;
use rustynumpy_core::manip::{self, JoinOpts, Sections, StackOpts};
use rustynumpy_core::{Axis, Casting, DType, NdArray, Result, array};

use crate::functions::MaOut;
use crate::functions::args::data_of;
use crate::masks::{getmaskarray, make_mask_descr};
use crate::{MaArg, MaskArg, MaskedArray, MaskedValue};

/// The number of masked elements along `axis`; `None` stands for all axes.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::count_masked};
/// let x = MaskedArray::with_mask([[1, 2], [3, 4]], [[true, false], [true, false]])?;
/// assert_eq!(count_masked(&x, 0)?.to_vec::<i64>()?, [2, 0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn count_masked(arr: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<NdArray> {
    getmaskarray(arr)?.sum(axis)
}

/// A new array in which every element is masked, in all fields. NumPy leaves the data undefined;
/// here they are zeros, or `None` for objects.
///
/// ```
/// use rustynumpy_ma::extras::masked_all;
/// let mut x = masked_all((2, 2), "f4")?;
/// assert_eq!(x.count(None)?.item::<i64>()?, 0);
/// x.set_i((0, 0), 1.0)?;
/// assert_eq!(x.compressed()?.to_vec::<f32>()?, [1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn masked_all(shape: impl IntoShape, dtype: impl IntoDType) -> Result<MaskedArray> {
    let data = create::empty(shape, dtype)?;
    let mask = create::ones(data.shape(), make_mask_descr(data.dtype())?)?;
    MaskedArray::with_mask(data, mask)
}

/// A new array with the shape, the dtype and the fill value of `arr` in which every element is
/// masked. The data are those of [`masked_all`].
pub fn masked_all_like(arr: impl Into<MaArg>) -> Result<MaskedArray> {
    let arr = arr.into();
    let data = create::empty_like(&data_of(&arr)?)?;
    let mut out = match arr.as_masked_array() {
        Some(arr) => MaskedArray::finalize(data, &arr)?.view()?,
        None => MaskedArray::from_ndarray(data)?,
    };
    let mask = create::ones(out.shape(), make_mask_descr(out.dtype())?)?;
    out.set_raw_mask(mask);
    Ok(out)
}

/// `f` of the data, masked by `f` of the mask.
fn of_one<R>(a: MaArg, f: impl Fn(&NdArray) -> Result<R>) -> Result<MaskedArray>
where
    MaArg: From<R>,
    MaskArg: From<R>,
{
    let data = f(&data_of(&a)?)?;
    MaskedArray::with_mask(data, f(&getmaskarray(&a)?)?)
}

/// [`of_one`] for a function of a list of arrays.
fn of_many<T: Into<MaArg>>(
    arrays: impl IntoIterator<Item = T>,
    f: impl Fn(&[NdArray]) -> Result<NdArray>,
) -> Result<MaskedArray> {
    let (data, masks) = parts(arrays)?;
    MaskedArray::with_mask(f(&data)?, f(&masks()?)?)
}

/// The data of all arrays, and a function for their masks: errors about the data come first.
#[allow(clippy::type_complexity)]
fn parts<T: Into<MaArg>>(
    arrays: impl IntoIterator<Item = T>,
) -> Result<(Vec<NdArray>, impl Fn() -> Result<Vec<NdArray>>)> {
    let arrays: Vec<MaArg> = arrays.into_iter().map(Into::into).collect();
    let data = arrays.iter().map(data_of).collect::<Result<_>>()?;
    Ok((data, move || arrays.iter().map(getmaskarray).collect()))
}

/// `a` with at least one dimension.
///
/// This and the other functions that treat data and mask alike return a masked array whatever
/// they get. It has the default fill value and a mask that is not [`NOMASK`](crate::NOMASK).
pub fn atleast_1d(a: impl Into<MaArg>) -> Result<MaskedArray> {
    of_one(a.into(), |a| Ok(array::atleast_1d(a)))
}

/// `a` with at least two dimensions: a vector becomes a row.
pub fn atleast_2d(a: impl Into<MaArg>) -> Result<MaskedArray> {
    of_one(a.into(), |a| Ok(array::atleast_2d(a)))
}

/// `a` with at least three dimensions: a vector of N elements gets the shape `(1, N, 1)`, a matrix
/// `(M, N, 1)`.
pub fn atleast_3d(a: impl Into<MaArg>) -> Result<MaskedArray> {
    of_one(a.into(), |a| Ok(array::atleast_3d(a)))
}

/// Put arrays on top of each other: joined along the first axis, vectors as rows.
///
/// ```
/// use rustynumpy_ma::{MaArg, MaskedArray, extras::vstack};
/// let x = MaskedArray::with_mask([1, 2], [false, true])?;
/// let y = vstack([MaArg::from(x), [3, 4].into()])?;
/// assert_eq!(y.filled(-1)?.to_vec::<i64>()?, [1, -1, 3, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn vstack<T: Into<MaArg>>(arrays: impl IntoIterator<Item = T>) -> Result<MaskedArray> {
    vstack_with(arrays, &JoinOpts::default())
}
/// `np.ma.vstack(arrays, dtype=dtype, casting=casting)`. The rule for the conversion must allow
/// that of the masks to `dtype`, too.
pub fn vstack_with<T: Into<MaArg>>(
    arrays: impl IntoIterator<Item = T>,
    opts: &JoinOpts,
) -> Result<MaskedArray> {
    of_many(arrays, |a| manip::vstack_with(a, opts))
}

/// The same as [`vstack`].
pub fn row_stack<T: Into<MaArg>>(arrays: impl IntoIterator<Item = T>) -> Result<MaskedArray> {
    vstack(arrays)
}
/// The same as [`vstack_with`].
pub fn row_stack_with<T: Into<MaArg>>(
    arrays: impl IntoIterator<Item = T>,
    opts: &JoinOpts,
) -> Result<MaskedArray> {
    vstack_with(arrays, opts)
}

/// Put arrays next to each other: joined along the second axis, or the first one of vectors.
pub fn hstack<T: Into<MaArg>>(arrays: impl IntoIterator<Item = T>) -> Result<MaskedArray> {
    hstack_with(arrays, &JoinOpts::default())
}
/// `np.ma.hstack(arrays, dtype=dtype, casting=casting)`, see [`vstack_with`].
pub fn hstack_with<T: Into<MaArg>>(
    arrays: impl IntoIterator<Item = T>,
    opts: &JoinOpts,
) -> Result<MaskedArray> {
    of_many(arrays, |a| manip::hstack_with(a, opts))
}

/// Join arrays along the second axis, vectors as columns.
pub fn column_stack<T: Into<MaArg>>(arrays: impl IntoIterator<Item = T>) -> Result<MaskedArray> {
    of_many(arrays, manip::column_stack)
}

/// Put arrays behind each other: joined along the third axis, after [`atleast_3d`].
pub fn dstack<T: Into<MaArg>>(arrays: impl IntoIterator<Item = T>) -> Result<MaskedArray> {
    of_many(arrays, manip::dstack)
}

/// Keyword arguments of [`stack_with`].
#[derive(Clone, Debug)]
pub struct MaStackOpts {
    /// Where to put the result; excludes `dtype`. As in NumPy, the masks are written to this array
    /// after the data, so that in the end the data are 1 where the result is masked, and 0
    /// elsewhere.
    pub out: Option<MaOut>,
    /// Dtype of the result; the common one of the arrays by default.
    pub dtype: Option<DType>,
    /// Rule that the conversion to `dtype` or `out` must obey, that of the masks included.
    pub casting: Casting,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaStackOpts {
    fn default() -> Self {
        MaStackOpts { out: None, dtype: None, casting: Casting::SameKind, __more: () }
    }
}

/// Join arrays of the same shape along a new axis.
pub fn stack<T: Into<MaArg>>(
    arrays: impl IntoIterator<Item = T>,
    axis: impl Into<Axis>,
) -> Result<MaskedArray> {
    stack_with(arrays, axis, &MaStackOpts::default())
}
/// `np.ma.stack(arrays, axis, out, dtype=dtype, casting=casting)`
pub fn stack_with<T: Into<MaArg>>(
    arrays: impl IntoIterator<Item = T>,
    axis: impl Into<Axis>,
    opts: &MaStackOpts,
) -> Result<MaskedArray> {
    let (MaStackOpts { out, dtype, casting, __more: () }, axis) = (opts, axis.into());
    let opts = StackOpts {
        out: out.as_ref().map(|out| out.data().clone()),
        dtype: dtype.clone(),
        casting: *casting,
        ..Default::default()
    };
    let (data, masks) = parts(arrays)?;
    let data = manip::stack_with(&data, axis.clone(), &opts)?;
    let mask = manip::stack_with(&masks()?, axis, &opts)?;
    match out {
        Some(out) => MaskedArray::with_mask(MaskedValue::from(out.clone()), mask),
        None => MaskedArray::with_mask(data, mask),
    }
}

/// Split an array along its second axis, or a vector, and join the parts to *one* array with one
/// more dimension. NumPy returns this instead of a list, and therefore fails if the parts have
/// different shapes.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::hsplit};
/// let x = MaskedArray::with_mask([1, 2, 3, 4], [false, true, false, false])?;
/// assert_eq!(hsplit(&x, 2)?.shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn hsplit(
    ary: impl Into<MaArg>,
    indices_or_sections: impl Into<Sections>,
) -> Result<MaskedArray> {
    let sections = indices_or_sections.into();
    of_one(ary.into(), |a| {
        let parts = manip::hsplit(a, sections.clone())?;
        Ok(Nested::List(parts.into_iter().map(Nested::Array).collect()))
    })
}

/// A matrix with the elements of `v` on the diagonal number `k`, counted upwards from the main
/// one.
pub fn diagflat(v: impl Into<MaArg>, k: isize) -> Result<MaskedArray> {
    of_one(v.into(), |v| manip::diagflat(v, k))
}
