//! `np.array` and the functions that convert only if needed
//! (`_array_fromobject_generic` in `multiarraymodule.c`, `PyArray_FromArray` in
//! `ctors.c`, `_core/_asarray.py`).

use std::str::FromStr;

use super::literal::build;
use super::nested::{IntoArray, Nested};
use crate::args::{Casting, Dims, MAXDIMS, Order, Strides};
use crate::array::{ArrayFlags, NdArray, require_cast, same_layout};
use crate::dtype::DType;
use crate::error::{Error, ErrorKind, Result};

/// Options of [`ascontiguousarray_with`], [`asfortranarray_with`] and
/// [`require_with`].
#[derive(Clone, Debug, Default)]
pub struct AsContiguousOpts {
    pub dtype: Option<DType>,
    #[doc(hidden)]
    pub __more: (),
}

/// `npy_no_copy_err_msg`
pub(super) const NO_COPY: &str = "Unable to avoid copy while creating an array as requested.\n\
    If using `np.array(obj, copy=False)` replace it with `np.asarray(obj)` to allow a copy when \
    needed (no behavior change in NumPy 1.x).\n\
    For more details, see https://numpy.org/devdocs/numpy_2_0_migration_guide.html\
    #adapting-to-changes-in-the-copy-keyword.";

/// Options of [`array_with`].
#[derive(Clone, Debug)]
pub struct ArrayOpts {
    pub dtype: Option<DType>,
    /// `Some(true)` always copies, `None` only if necessary; `Some(false)` fails
    /// if a copy would be necessary.
    pub copy: Option<bool>,
    pub order: Order,
    /// The result has at least so many dimensions: ones are put in front.
    pub ndmin: isize,
    /// Lists nested deeper than this are elements, which only object arrays can
    /// hold.
    pub ndmax: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ArrayOpts {
    fn default() -> Self {
        ArrayOpts {
            dtype: None,
            copy: Some(true),
            order: Order::K,
            ndmin: 0,
            ndmax: MAXDIMS as isize,
            __more: (),
        }
    }
}

/// Options of [`asarray_with`] and [`asanyarray_with`].
#[derive(Clone, Debug)]
pub struct AsarrayOpts {
    pub dtype: Option<DType>,
    pub order: Order,
    /// See [`ArrayOpts::copy`].
    pub copy: Option<bool>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AsarrayOpts {
    fn default() -> Self {
        AsarrayOpts { dtype: None, order: Order::K, copy: None, __more: () }
    }
}

/// New array from Rust values or another array: `np.array(value)`.
///
/// Integer literals without a suffix are `i32` in Rust and give an `int32` array.
///
/// ```
/// use rustynumpy_core::create::array;
/// let a = array([[1.0, 2.0], [3.0, 4.0]])?;
/// assert_eq!(a.shape(), [2, 2]);
/// let words = array(["ab", "abcd"])?;
/// assert_eq!(words.itemsize(), 16);
/// assert!(array(vec![vec![1], vec![1, 2]]).is_err());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn array(value: impl IntoArray) -> Result<NdArray> {
    array_with(value, &ArrayOpts::default())
}

/// `np.array(value, dtype, copy, order, ndmin, ndmax)`
///
/// ```
/// use rustynumpy_core::{DType, create::{ArrayOpts, array_with}};
/// let opts = ArrayOpts { dtype: Some(DType::U8), ..Default::default() };
/// assert_eq!(array_with([1, 2, 255], &opts)?.to_vec::<u8>()?, [1, 2, 255]);
/// let e = array_with([256], &opts).unwrap_err();
/// assert_eq!(e.message(), "Python integer 256 out of bounds for uint8");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn array_with(value: impl IntoArray, opts: &ArrayOpts) -> Result<NdArray> {
    if !(0..=MAXDIMS as isize).contains(&opts.ndmax) {
        crate::bail!(Value, "ndmax must be in the range [0, NPY_MAXDIMS ({MAXDIMS})] ");
    }
    if opts.ndmin > opts.ndmax {
        crate::bail!(Value, "ndmin must be <= ndmax ({})", opts.ndmax);
    }
    let dtype = opts.dtype.as_ref();
    let value = match value.into_nested() {
        // On their own these are no elements.
        Nested::Object(_, v) if matches!(*v, Nested::Array(_) | Nested::Scalars(_)) => *v,
        value => value,
    };
    let out = match value {
        Nested::Array(a) => convert(&a, dtype, opts)?,
        // Elements with fields are references to an array.
        Nested::Scalars(a) if dtype.is_none() && a.ndim() == 0 && a.dtype().has_fields() => {
            a.view()
        }
        // In contrast to those inside of a list, a NumPy scalar on its own is cast.
        Nested::Scalars(a)
            if let Some(d) = dtype
                && a.ndim() == 0
                && opts.copy != Some(false)
                && d.num().is_signed() =>
        {
            a.converted(d, opts.order)?
        }
        value => {
            let can_copy = opts.copy != Some(false);
            build(&value, dtype, opts.order, opts.ndmax as usize, can_copy)?
        }
    };
    prepend_ones(out, opts.ndmin.max(0) as usize, opts.order)
}

fn convert(a: &NdArray, dtype: Option<&DType>, opts: &ArrayOpts) -> Result<NdArray> {
    let (order, copy) = (opts.order, opts.copy);
    let fits = copy != Some(true) && a.has_order(order);
    let Some(dtype) = dtype else {
        return match copy {
            _ if fits => Ok(a.clone()),
            Some(false) => Err(Error::value(NO_COPY)),
            _ => a.copy_order(order),
        };
    };
    let dtype = &a.adapted(dtype)?;
    if same_layout(a.dtype(), dtype) {
        if fits {
            return Ok(with_dtype(a, dtype));
        }
        if copy == Some(false) {
            crate::bail!(Value, "Unable to avoid copy while creating a new array.");
        }
        return a.copy_order(order);
    }
    if a.ndim() > opts.ndmax as usize {
        crate::bail!(Value, "object too deep for desired array");
    }
    require_cast(a.dtype(), dtype, Casting::Unsafe, a.ndim() == 0)?;
    if copy == Some(false) {
        return Err(Error::value(NO_COPY));
    }
    let fortran = a.is_f_contiguous() && !a.is_c_contiguous();
    let order = match order {
        Order::K | Order::A if fortran => Order::F,
        Order::A => Order::K,
        order => order,
    };
    a.converted(dtype, order)
}

/// The same elements seen with a dtype that describes them equally.
fn with_dtype(a: &NdArray, dtype: &DType) -> NdArray {
    let identical = match (a.dtype().ext(), dtype.ext()) {
        (None, None) => a.dtype().is_same(dtype),
        (Some(x), Some(y)) => std::ptr::eq(x, y),
        _ => false,
    };
    if identical {
        return a.clone();
    }
    // SAFETY: only dtypes with the same memory layout are given.
    unsafe { a.view_raw(a.data_ptr(), dtype.clone(), a.shape().into(), a.strides().into()) }
}

/// View with leading axes of length one.
fn prepend_ones(a: NdArray, ndmin: usize, order: Order) -> Result<NdArray> {
    let Some(missing) = ndmin.checked_sub(a.ndim()).filter(|&n| n > 0) else { return Ok(a) };
    let fortran = a.is_f_contiguous() && !a.is_c_contiguous();
    let step = if order == Order::F || fortran || a.ndim() == 0 {
        a.itemsize() as isize
    } else {
        a.strides()[0].wrapping_mul(a.shape()[0] as isize)
    };
    let mut shape = Dims::from_elem(1, missing);
    let mut strides = Strides::from_elem(step, missing);
    shape.extend_from_slice(a.shape());
    strides.extend_from_slice(a.strides());
    a.view_layout(0, shape, strides)
}

/// The value as an array; arrays are returned as they are: `np.asarray(value)`.
pub fn asarray(value: impl IntoArray) -> Result<NdArray> {
    asarray_with(value, &AsarrayOpts::default())
}

/// `np.asarray(value, dtype, order, copy=copy)`: copies only if the array does
/// not have the dtype and memory order already.
///
/// ```
/// use rustynumpy_core::{DType, create::{AsarrayOpts, array, asarray_with}};
/// let a = array([1.5, 2.5])?;
/// let same = asarray_with(&a, &AsarrayOpts { dtype: Some(DType::F64), ..Default::default() })?;
/// assert_eq!(same.data_ptr(), a.data_ptr());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn asarray_with(value: impl IntoArray, opts: &AsarrayOpts) -> Result<NdArray> {
    let AsarrayOpts { dtype, order, copy, .. } = opts.clone();
    array_with(value, &ArrayOpts { dtype, order, copy, ..Default::default() })
}

/// The same as [`asarray`]: there are no array subclasses.
pub fn asanyarray(value: impl IntoArray) -> Result<NdArray> {
    asarray(value)
}

/// The same as [`asarray_with`]: there are no array subclasses.
pub fn asanyarray_with(value: impl IntoArray, opts: &AsarrayOpts) -> Result<NdArray> {
    asarray_with(value, opts)
}

/// C contiguous array of at least one dimension, copied only if necessary.
pub fn ascontiguousarray(value: impl IntoArray) -> Result<NdArray> {
    ascontiguousarray_with(value, &AsContiguousOpts::default())
}

/// `np.ascontiguousarray(value, dtype)`
pub fn ascontiguousarray_with(value: impl IntoArray, opts: &AsContiguousOpts) -> Result<NdArray> {
    let dtype = opts.dtype.clone();
    let opts = ArrayOpts { dtype, copy: None, order: Order::C, ndmin: 1, ..Default::default() };
    array_with(value, &opts)
}

/// Fortran contiguous array of at least one dimension, copied only if necessary.
pub fn asfortranarray(value: impl IntoArray) -> Result<NdArray> {
    asfortranarray_with(value, &AsContiguousOpts::default())
}

/// `np.asfortranarray(value, dtype)`
pub fn asfortranarray_with(value: impl IntoArray, opts: &AsContiguousOpts) -> Result<NdArray> {
    let dtype = opts.dtype.clone();
    let opts = ArrayOpts { dtype, copy: None, order: Order::F, ndmin: 1, ..Default::default() };
    array_with(value, &opts)
}

/// `np.copy(value)`: in contrast to [`NdArray::copy`] the memory order is kept.
pub fn copy(value: impl IntoArray) -> Result<NdArray> {
    copy_order(value, Order::K)
}

/// `np.copy(value, order)`
pub fn copy_order(value: impl IntoArray, order: Order) -> Result<NdArray> {
    array_with(value, &ArrayOpts { order, ..Default::default() })
}

/// What [`require`] can ask for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Requirement {
    /// `C`, `C_CONTIGUOUS`, `CONTIGUOUS`
    CContiguous,
    /// `F`, `F_CONTIGUOUS`, `FORTRAN`
    FContiguous,
    /// `A`, `ALIGNED`
    Aligned,
    /// `W`, `WRITEABLE`
    Writeable,
    /// `O`, `OWNDATA`
    OwnData,
    /// `E`, `ENSUREARRAY`: no subclass, which is always true here.
    EnsureArray,
}

/// The names that `np.require` accepts, in upper or lower case.
impl FromStr for Requirement {
    type Err = Error;
    fn from_str(name: &str) -> Result<Requirement> {
        let upper = name.to_uppercase();
        Ok(match &*upper {
            "C" | "C_CONTIGUOUS" | "CONTIGUOUS" => Requirement::CContiguous,
            "F" | "F_CONTIGUOUS" | "FORTRAN" => Requirement::FContiguous,
            "A" | "ALIGNED" => Requirement::Aligned,
            "W" | "WRITEABLE" => Requirement::Writeable,
            "O" | "OWNDATA" => Requirement::OwnData,
            "E" | "ENSUREARRAY" => Requirement::EnsureArray,
            _ => return Err(Error::new(ErrorKind::Key, format!("'{upper}'"))),
        })
    }
}

/// The value as an array with certain properties, copied only if necessary:
/// `np.require(value, requirements=...)`.
pub fn require(value: impl IntoArray, requirements: &[Requirement]) -> Result<NdArray> {
    require_with(value, requirements, &AsContiguousOpts::default())
}

/// `np.require(value, dtype, requirements)`
pub fn require_with(
    value: impl IntoArray,
    requirements: &[Requirement],
    opts: &AsContiguousOpts,
) -> Result<NdArray> {
    let dtype = opts.dtype.clone();
    let wants = |r| requirements.contains(&r);
    let order = match (wants(Requirement::CContiguous), wants(Requirement::FContiguous)) {
        _ if requirements.is_empty() => Order::K,
        (true, true) => crate::bail!(Value, "Cannot specify both \"C\" and \"F\" order"),
        (true, _) => Order::C,
        (_, true) => Order::F,
        _ => Order::A,
    };
    let a = array_with(value, &ArrayOpts { dtype, order, copy: None, ..Default::default() })?;
    let has = |r: &Requirement| match r {
        Requirement::Aligned => a.is_aligned(),
        Requirement::Writeable => a.is_writeable(),
        Requirement::OwnData => a.flags().contains(ArrayFlags::OWNDATA),
        Requirement::CContiguous | Requirement::FContiguous | Requirement::EnsureArray => true,
    };
    if requirements.iter().all(has) { Ok(a) } else { a.copy_order(order) }
}
