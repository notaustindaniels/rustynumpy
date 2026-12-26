//! `zeros`, `ones`, `empty`, `full` and their `_like` forms (`ctors.c`,
//! `_core/numeric.py`).

use super::copyto::{CopytoOpts, copyto_with};
use super::setitem::to_object;
use crate::args::{Casting, IntoShape, Order};
use crate::array::{NdArray, sized};
use crate::dtype::{DType, ExtKind, IntoDType, TypeNum};
use crate::error::Result;
use crate::operand::{Operand, WeakScalar};

/// Options of [`full_with`].
#[derive(Clone, Debug)]
pub struct FullOpts {
    /// Dtype of the result; that of the value by default.
    pub dtype: Option<DType>,
    /// `C` or `F`.
    pub order: Order,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FullOpts {
    fn default() -> Self {
        FullOpts { dtype: None, order: Order::C, __more: () }
    }
}

/// Options of [`zeros_like_with`], [`ones_like_with`], [`empty_like_with`] and
/// [`full_like_with`]. What is not given comes from the array.
#[derive(Clone, Debug)]
pub struct LikeOpts {
    pub dtype: Option<DType>,
    /// Memory order; `K` follows the array as closely as possible.
    pub order: Order,
    pub shape: Option<Vec<usize>>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for LikeOpts {
    fn default() -> Self {
        LikeOpts { dtype: None, order: Order::K, shape: None, __more: () }
    }
}

const UNSAFE: CopytoOpts = CopytoOpts { casting: Casting::Unsafe, where_: None, __more: () };

/// Array of zeros. String dtypes without a length get one of 1.
///
/// ```
/// use rustynumpy_core::{DType, create::zeros};
/// let a = zeros([2, 3], DType::F32)?;
/// assert_eq!(a.to_vec::<f32>()?, [0.0; 6]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn zeros(shape: impl IntoShape, dtype: impl IntoDType) -> Result<NdArray> {
    zeros_order(shape, dtype, Order::C)
}

/// [`zeros`] with memory order `C` or `F`.
pub fn zeros_order(shape: impl IntoShape, dtype: impl IntoDType, order: Order) -> Result<NdArray> {
    let a = empty_order(shape, dtype, order)?;
    set_objects_to_zero(&a)?;
    Ok(a)
}

/// New array whose contents are meant to be overwritten. Reading them is not
/// undefined behaviour: they are zeros, or `None` in object arrays.
pub fn empty(shape: impl IntoShape, dtype: impl IntoDType) -> Result<NdArray> {
    empty_order(shape, dtype, Order::C)
}

/// [`empty`] with memory order `C` or `F`.
pub fn empty_order(shape: impl IntoShape, dtype: impl IntoDType, order: Order) -> Result<NdArray> {
    let dtype = dtype.into_dtype()?;
    require_c_or_f(order)?;
    NdArray::zeros_order(shape, sized(&dtype), order)
}

/// [`empty_order`] for contents that are about to be written.
///
/// # Safety
/// See [`NdArray::uninit`].
unsafe fn uninit_order(
    shape: impl IntoShape,
    dtype: impl IntoDType,
    order: Order,
) -> Result<NdArray> {
    let dtype = dtype.into_dtype()?;
    require_c_or_f(order)?;
    // SAFETY: the caller keeps the promise.
    unsafe { NdArray::uninit(shape, sized(&dtype), order) }
}

fn require_c_or_f(order: Order) -> Result<()> {
    if matches!(order, Order::C | Order::F) {
        return Ok(());
    }
    crate::bail!(Value, "only 'C' or 'F' order is permitted")
}

/// Array of ones, which are `b"1"` for strings.
pub fn ones(shape: impl IntoShape, dtype: impl IntoDType) -> Result<NdArray> {
    ones_order(shape, dtype, Order::C)
}

/// [`ones`] with memory order `C` or `F`.
pub fn ones_order(shape: impl IntoShape, dtype: impl IntoDType, order: Order) -> Result<NdArray> {
    // SAFETY: `copyto_with` writes all elements.
    let a = unsafe { uninit_order(shape, dtype, order)? };
    copyto_with(&a, 1, &UNSAFE)?;
    Ok(a)
}

/// Array with the value everywhere. Integers give `int64`, floats `float64`. The
/// value can be an array too, which is broadcast.
///
/// ```
/// use rustynumpy_core::create::full;
/// assert_eq!(full(3, 7)?.to_vec::<i64>()?, [7, 7, 7]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn full(shape: impl IntoShape, fill_value: impl Into<Operand>) -> Result<NdArray> {
    full_with(shape, fill_value, &FullOpts::default())
}

/// `np.full(shape, fill_value, dtype, order)`. Conversions to the dtype are not
/// checked, but plain numbers must fit.
pub fn full_with(
    shape: impl IntoShape,
    fill_value: impl Into<Operand>,
    opts: &FullOpts,
) -> Result<NdArray> {
    let mut value = fill_value.into();
    let dtype = match &opts.dtype {
        Some(d) => d.clone(),
        None => {
            // `np.full` converts the value to an array to find the dtype.
            let array = value.to_array()?;
            let dtype = array.dtype().clone();
            value = array.into();
            dtype
        }
    };
    // SAFETY: `copyto_with` writes all elements.
    let a = unsafe { uninit_order(shape, dtype, opts.order)? };
    copyto_with(&a, value, &UNSAFE)?;
    Ok(a)
}

/// Zeros with the shape, dtype and memory layout of `a`.
pub fn zeros_like(a: &NdArray) -> Result<NdArray> {
    zeros_like_with(a, &LikeOpts::default())
}

/// `np.zeros_like(a, dtype, order, shape=shape)`
pub fn zeros_like_with(a: &NdArray, opts: &LikeOpts) -> Result<NdArray> {
    let out = empty_like_with(a, opts)?;
    set_objects_to_zero(&out)?;
    Ok(out)
}

/// [`empty`] with the shape, dtype and memory layout of `a`.
pub fn empty_like(a: &NdArray) -> Result<NdArray> {
    empty_like_with(a, &LikeOpts::default())
}

/// `np.empty_like(a, dtype, order, shape=shape)`
pub fn empty_like_with(a: &NdArray, opts: &LikeOpts) -> Result<NdArray> {
    a.zeros_like(opts.shape.as_deref(), opts.dtype.as_ref().unwrap_or(a.dtype()), opts.order)
}

/// Ones with the shape, dtype and memory layout of `a`.
pub fn ones_like(a: &NdArray) -> Result<NdArray> {
    ones_like_with(a, &LikeOpts::default())
}

/// `np.ones_like(a, dtype, order, shape=shape)`
pub fn ones_like_with(a: &NdArray, opts: &LikeOpts) -> Result<NdArray> {
    full_like_with(a, 1, opts)
}

/// Array like `a` with the value everywhere, converted to the dtype of `a`.
pub fn full_like(a: &NdArray, fill_value: impl Into<Operand>) -> Result<NdArray> {
    full_like_with(a, fill_value, &LikeOpts::default())
}

/// `np.full_like(a, fill_value, dtype, order, shape=shape)`
pub fn full_like_with(
    a: &NdArray,
    fill_value: impl Into<Operand>,
    opts: &LikeOpts,
) -> Result<NdArray> {
    let dtype = opts.dtype.as_ref().unwrap_or(a.dtype());
    // SAFETY: `copyto_with` writes all elements.
    let out = unsafe { a.uninit_like(opts.shape.as_deref(), dtype, opts.order)? };
    copyto_with(&out, fill_value, &UNSAFE)?;
    Ok(out)
}

/// Replace `None` by the integer 0 in a new array, also in object fields.
fn set_objects_to_zero(a: &NdArray) -> Result<()> {
    let mut offsets = Vec::new();
    object_offsets(a.dtype(), 0, &mut offsets);
    if offsets.is_empty() || a.size() == 0 {
        return Ok(());
    }
    let zero = to_object(&WeakScalar::Int(0.into()))?;
    // The elements of a new array fill its memory.
    let start = a.data_ptr();
    for i in 0..a.size() {
        for &offset in &offsets {
            // SAFETY: an object within element `i`.
            unsafe { zero.clone().store(start.add(i * a.itemsize() + offset)) };
        }
    }
    Ok(())
}

/// Where the objects of an element are.
fn object_offsets(dtype: &DType, at: usize, out: &mut Vec<usize>) {
    if !dtype.is_refcounted() {
        return;
    }
    match dtype.ext_kind() {
        ExtKind::Struct { fields, .. } => {
            for f in fields {
                object_offsets(&f.dtype, at + f.offset, out);
            }
        }
        ExtKind::SubArray { base, shape } => {
            for i in 0..shape.iter().product() {
                object_offsets(base, at + i * base.itemsize(), out);
            }
        }
        _ if dtype.num() == TypeNum::Object => out.push(at),
        _ => {}
    }
}
