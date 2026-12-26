//! `eye`, `identity`, `tri`, `tril`, `triu`, `vander` and the index functions
//! `mask_indices`, `tril_indices`, ... (`lib/_twodim_base_impl.py`).

use super::{indices_sparse, length};
use crate::args::{Order, SignedArg};
use crate::array::{AstypeOpts, NdArray, broadcast_to};
use crate::bail;
use crate::create::{
    ArangeOpts, ArrayOpts, arange_with, array_with, empty, ones, zeros, zeros_order,
};
use crate::dtype::{DType, TypeNum, promote_types};
use crate::error::Result;
use crate::index::funcs::{DiagonalOpts, nonzero, where_};
use crate::index::{Index, NewAxis};
use crate::pyint::PyInt;
use crate::s;
use crate::ufunc::AccumulateOpts;
use crate::umath::ufuncs;

/// Options of [`eye_with`].
#[derive(Clone, Debug)]
pub struct EyeOpts {
    /// Number of columns; that of the rows by default.
    pub m: Option<isize>,
    /// Which diagonal has the ones: positive numbers are above the main diagonal.
    pub k: isize,
    pub dtype: DType,
    /// `C` or `F`.
    pub order: Order,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for EyeOpts {
    fn default() -> Self {
        EyeOpts { m: None, k: 0, dtype: DType::F64, order: Order::C, __more: () }
    }
}

/// Matrix of `n` rows and columns with ones on the diagonal and zeros elsewhere.
pub fn eye(n: impl SignedArg) -> Result<NdArray> {
    eye_with(n, &EyeOpts::default())
}

/// `np.eye(n, m, k, dtype, order)`
pub fn eye_with(n: impl SignedArg, opts: &EyeOpts) -> Result<NdArray> {
    let rows = n.to_isize();
    let columns = opts.m.unwrap_or(rows);
    let a = zeros_order([length(rows)?, length(columns)?], &opts.dtype, opts.order)?;
    if opts.k >= columns {
        return Ok(a);
    }
    if opts.dtype.num() == TypeNum::Void && opts.dtype.is_unsized() {
        // The size of the elements would be that of the number, but it cannot be one.
        array_with(1, &ArrayOpts { dtype: Some(opts.dtype.clone()), ..Default::default() })?;
    }
    if a.ndim() == 2 {
        a.diagonal_mut(&DiagonalOpts { offset: opts.k, ..Default::default() })?
            .assign_operand(&1.into())?;
        return Ok(a);
    }
    // The dtype has a shape, which became part of the array: NumPy counts through all
    // its elements as if there were just two axes.
    let last = columns.saturating_sub(opts.k).min(rows).max(0);
    let part = a.i(..last)?;
    let one = NdArray::from_elem(1i64);
    let start = if opts.k >= 0 {
        opts.k as usize
    } else {
        opts.k.unsigned_abs().saturating_mul(columns as usize)
    };
    for i in (start..part.size()).step_by(columns as usize + 1) {
        part.view_element(i).assign(&one)?;
    }
    Ok(a)
}

/// Options of [`identity_with`].
#[derive(Clone, Debug)]
pub struct IdentityOpts {
    pub dtype: DType,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for IdentityOpts {
    fn default() -> Self {
        IdentityOpts { dtype: DType::F64, __more: () }
    }
}

/// The identity matrix of `n` rows and columns: the same as [`eye`].
pub fn identity(n: impl SignedArg) -> Result<NdArray> {
    eye(n)
}

/// `np.identity(n, dtype)`
pub fn identity_with(n: impl SignedArg, opts: &IdentityOpts) -> Result<NdArray> {
    eye_with(n, &EyeOpts { dtype: opts.dtype.clone(), ..Default::default() })
}

/// Options of [`tri_with`].
#[derive(Clone, Debug)]
pub struct TriOpts {
    /// Number of columns; that of the rows by default.
    pub m: Option<isize>,
    /// The last diagonal that has ones: positive numbers are above the main diagonal.
    pub k: isize,
    pub dtype: DType,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for TriOpts {
    fn default() -> Self {
        TriOpts { m: None, k: 0, dtype: DType::F64, __more: () }
    }
}

/// Matrix of `n` rows and columns with ones on the diagonal and below, and zeros above.
pub fn tri(n: impl SignedArg) -> Result<NdArray> {
    tri_with(n, &TriOpts::default())
}

/// `np.tri(n, m, k, dtype)`
pub fn tri_with(n: impl SignedArg, opts: &TriOpts) -> Result<NdArray> {
    let n = n.to_isize();
    let mask = lower(n, opts.m.unwrap_or(n), opts.k as i128)?;
    mask.astype_with(&opts.dtype, &AstypeOpts { copy: false, ..Default::default() })
}

/// The mask of the elements on the `k`-th diagonal and below.
fn lower(n: isize, m: isize, k: i128) -> Result<NdArray> {
    let count = |low: i128, high: i128| {
        // Small integers are compared faster.
        let fits = |min: i64, max: i64| high <= max as i128 && low >= min as i128;
        let dtype = if fits(i8::MIN as i64, i8::MAX as i64) {
            DType::I8
        } else if fits(i16::MIN as i64, i16::MAX as i64) {
            DType::I16
        } else if fits(i32::MIN as i64, i32::MAX as i64) {
            DType::I32
        } else {
            DType::I64
        };
        let opts = ArangeOpts { dtype: Some(dtype), ..Default::default() };
        arange_with(PyInt::from(low), PyInt::from(high), 1, &opts)
    };
    ufuncs::GREATER_EQUAL.outer(count(0, n as i128)?, count(-k, m as i128 - k)?)
}

/// [`lower`] for the matrices in the last two axes of an array.
fn lower_of(a: &NdArray, k: i128) -> Result<NdArray> {
    match *a.shape() {
        [] => bail!(Type, "tri() missing 1 required positional argument: 'N'"),
        [n] => lower(n as isize, n as isize, k),
        [.., n, m] => lower(n as isize, m as isize, k),
    }
}

/// Copy of an array with zeros above the `k`-th diagonal of the matrices in the last two
/// axes.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::tril};
/// let a = NdArray::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
/// assert_eq!(tril(&a, 0)?.to_vec::<i32>()?, [1, 0, 3, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn tril(m: &NdArray, k: isize) -> Result<NdArray> {
    where_(&lower_of(m, k as i128)?, m, &zeros(1, m.dtype())?)
}

/// Copy of an array with zeros below the `k`-th diagonal of the matrices in the last two
/// axes.
pub fn triu(m: &NdArray, k: isize) -> Result<NdArray> {
    where_(&lower_of(m, k as i128 - 1)?, &zeros(1, m.dtype())?, m)
}

/// Options of [`vander_with`].
#[derive(Clone, Debug, Default)]
pub struct VanderOpts {
    /// Number of columns; that of the elements by default.
    pub n: Option<isize>,
    /// Do the powers increase from left to right?
    pub increasing: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Vandermonde matrix: the columns are the powers of a one-dimensional array, from the
/// highest one down to 0.
pub fn vander(x: &NdArray) -> Result<NdArray> {
    vander_with(x, &VanderOpts::default())
}

/// `np.vander(x, n, increasing)`
pub fn vander_with(x: &NdArray, opts: &VanderOpts) -> Result<NdArray> {
    if x.ndim() != 1 {
        bail!(Value, "x must be a one-dimensional array or sequence.");
    }
    let dtype = promote_types(x.dtype(), &DType::I64)?;
    let n = opts.n.map_or(Ok(x.size()), length)?;
    let v = empty((x.size(), n), dtype)?;
    let powers = if opts.increasing { v.clone() } else { v.i(s![.., ..;-1])? };
    if n > 0 {
        powers.set_i(s![.., 0], 1)?;
    }
    if n > 1 {
        let rest = powers.i(s![.., 1..])?;
        rest.assign(&x.i(s![.., NewAxis])?)?;
        let opts = AccumulateOpts { axis: 1.into(), out: Some(rest.clone()), ..Default::default() };
        ufuncs::MULTIPLY.accumulate_with(&rest, &opts)?;
    }
    Ok(v)
}

/// Index of the elements that a function like [`triu`] keeps: it is called with a
/// matrix of ones and `k`, and the positions are those where its result is not zero.
pub fn mask_indices(
    n: impl SignedArg,
    mask_func: impl FnOnce(&NdArray, isize) -> Result<NdArray>,
    k: isize,
) -> Result<Vec<NdArray>> {
    let n = length(n.to_isize())?;
    let kept = mask_func(&ones((n, n), DType::I64)?, k)?;
    nonzero(&ufuncs::NOT_EQUAL.call([kept.into(), 0.into()])?)
}

/// The positions of the true elements of a mask, one array for each axis.
fn positions(mask: &NdArray) -> Result<Vec<NdArray>> {
    let select = |i: &NdArray| broadcast_to(i, mask.shape())?.index(&[Index::from(mask)]);
    indices_sparse(mask.shape(), DType::I64)?.iter().map(select).collect()
}

/// Index of the lower triangle of a matrix with `n` rows and `m` columns, which are as
/// many as the rows by default. It starts at the `k`-th diagonal.
///
/// ```
/// use rustynumpy_core::{manip::tril_indices};
/// let index = tril_indices(2, 0, None)?;
/// assert_eq!(index[0].to_vec::<i64>()?, [0, 1, 1]);
/// assert_eq!(index[1].to_vec::<i64>()?, [0, 0, 1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn tril_indices(n: impl SignedArg, k: isize, m: Option<isize>) -> Result<Vec<NdArray>> {
    let n = n.to_isize();
    positions(&lower(n, m.unwrap_or(n), k as i128)?)
}

/// [`tril_indices`] for a matrix.
pub fn tril_indices_from(a: &NdArray, k: isize) -> Result<Vec<NdArray>> {
    let (n, m) = matrix_shape(a)?;
    tril_indices(n, k, Some(m))
}

/// Index of the upper triangle of a matrix: see [`tril_indices`].
pub fn triu_indices(n: impl SignedArg, k: isize, m: Option<isize>) -> Result<Vec<NdArray>> {
    let n = n.to_isize();
    let below = lower(n, m.unwrap_or(n), k as i128 - 1)?;
    positions(&ufuncs::LOGICAL_NOT.call([below.into()])?)
}

/// [`triu_indices`] for a matrix.
pub fn triu_indices_from(a: &NdArray, k: isize) -> Result<Vec<NdArray>> {
    let (n, m) = matrix_shape(a)?;
    triu_indices(n, k, Some(m))
}

fn matrix_shape(a: &NdArray) -> Result<(isize, isize)> {
    match *a.shape() {
        [n, m] => Ok((n as isize, m as isize)),
        _ => bail!(Value, "input array must be 2-d"),
    }
}
