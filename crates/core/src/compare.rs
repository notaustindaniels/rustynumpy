//! Comparison operators on arrays of any dtype (`array_richcompare` in `arrayobject.c`) and
//! `clip` (`fromnumeric.py`, `_methods.py`).

use crate::args::{Casting, Order};
use crate::array::NdArray;
use crate::array::{broadcast, broadcast_operands};
use crate::bail;
use crate::create::{IntoArray, asarray};
use crate::dtype::{DType, Field, TypeArg, TypeNum, promote_types};
use crate::error::{ErrorKind, Result};
use crate::object::CmpOp;
use crate::operand::{Operand, WeakScalar};
use crate::pyint::PyInt;
use crate::strided::{LoopNest, NestOrder};
use crate::ufunc::{DTypeSignature, UFunc, UFuncOpts};
use crate::umath::ufuncs;
use crate::with_integer_type;

const NOT_VOID: &str = "Cannot compare structured or void to non-void arrays.";

impl CmpOp {
    /// The ufunc behind the operator.
    pub fn ufunc(self) -> &'static UFunc {
        match self {
            CmpOp::Lt => &ufuncs::LESS,
            CmpOp::Le => &ufuncs::LESS_EQUAL,
            CmpOp::Eq => &ufuncs::EQUAL,
            CmpOp::Ne => &ufuncs::NOT_EQUAL,
            CmpOp::Gt => &ufuncs::GREATER,
            CmpOp::Ge => &ufuncs::GREATER_EQUAL,
        }
    }
}

impl NdArray {
    /// Compare elementwise, as the operators `==`, `<`, ... of Python do.
    ///
    /// In contrast to the ufuncs, `==` and `!=` work for structured and other void dtypes,
    /// and elements whose dtypes have nothing in common, such as numbers and strings,
    /// are unequal instead of an error.
    pub fn rich_compare(&self, other: &Operand, op: CmpOp) -> Result<NdArray> {
        match self.try_rich_compare(other, op)? {
            Some(result) => Ok(result),
            // Python asks the other array next, which refuses to compare itself.
            None => bail!(Type, "{NOT_VOID}"),
        }
    }

    /// [`NdArray::rich_compare`] without the reflected comparison: `None` where the method
    /// `ndarray.__eq__` returns `NotImplemented`.
    pub fn try_rich_compare(&self, other: &Operand, op: CmpOp) -> Result<Option<NdArray>> {
        let is_eq = op == CmpOp::Eq;
        let equality = is_eq || op == CmpOp::Ne;
        let array = match other {
            Operand::Array(a) => Some(a),
            Operand::Weak(_) => None,
        };
        let is_void = |a: &NdArray| a.dtype().num() == TypeNum::Void;
        if equality && is_void(self) {
            let Some(other) = array.filter(|a| is_void(a)) else { bail!(Type, "{NOT_VOID}") };
            return void_compare(self, other, op).map(Some);
        }
        match op.ufunc().call([self.into(), other.clone()]) {
            Err(e) if equality && is_no_loop(e.kind()) => {}
            result => return result.map(Some),
        }
        if array.is_some_and(is_void) {
            return Ok(None);
        }
        let shape = broadcast_operands(&[self.shape(), other.shape()])?;
        let operands: Vec<&NdArray> = [self].into_iter().chain(array).collect();
        let result = bool_array(&shape, &operands)?;
        fill_bytes(&result, !is_eq);
        Ok(Some(result))
    }
}

/// Is this a `_UFuncNoLoopError`?
fn is_no_loop(kind: ErrorKind) -> bool {
    matches!(kind, ErrorKind::UFuncNoLoop | ErrorKind::UFuncBinaryResolution)
}

/// New array for the result of an operation on `operands`, in their memory order.
/// The caller has to write all elements.
fn bool_array(shape: &[usize], operands: &[&NdArray]) -> Result<NdArray> {
    let strides: Vec<_> = operands
        .iter()
        .map(|a| a.broadcast_strides(shape).expect("the operands broadcast to the result"))
        .collect();
    let strides: Vec<&[isize]> = strides.iter().map(|s| &s[..]).collect();
    // SAFETY: the callers fill the array.
    unsafe { NdArray::uninit_k_order(shape, DType::BOOL, &strides) }
}

/// Set all elements of a new boolean array.
fn fill_bytes(a: &NdArray, value: bool) {
    // SAFETY: the array owns this many contiguous bytes, and nobody else sees it.
    unsafe { a.data_ptr().write_bytes(value as u8, a.size()) };
}

/// `==` or `!=` of two arrays of type void (`_void_compare`).
fn void_compare(a: &NdArray, b: &NdArray, op: CmpOp) -> Result<NdArray> {
    match (a.dtype().fields(), b.dtype().fields()) {
        (Some(x), Some(y)) => {
            if promote_types(a.dtype(), b.dtype()).is_err() {
                bail!(
                    Type,
                    "Cannot compare structured arrays unless they have a common dtype.  I.e. \
                     `np.result_type(arr1, arr2)` must be defined."
                );
            }
            compare_fields(a, b, x.iter().zip(y), op)
        }
        (None, None) => compare_bytes(a, b, op),
        _ => bail!(
            Type,
            "Cannot compare structured with unstructured void arrays. (unreachable error, \
             please report to NumPy devs.)"
        ),
    }
}

/// The array without its fields if they have no references: a view of one field of a structure
/// looks at the dtypes of all.
fn as_bytes(a: &NdArray) -> Result<NdArray> {
    match a.itemsize() {
        n if n > 0 && !a.dtype().has_object() => a.view_dtype(DType::void(n)),
        _ => Ok(a.clone()),
    }
}

/// Structured arrays are equal where all fields are.
fn compare_fields<'a>(
    a: &NdArray,
    b: &NdArray,
    // By position. Dtypes with a common dtype have the same number of fields.
    fields: impl Iterator<Item = (&'a Field, &'a Field)>,
    op: CmpOp,
) -> Result<NdArray> {
    let is_eq = op == CmpOp::Eq;
    let combine = if is_eq { &ufuncs::LOGICAL_AND } else { &ufuncs::LOGICAL_OR };
    let ndim = a.ndim().max(b.ndim());
    let mut result: Option<NdArray> = None;
    let (bytes_a, bytes_b) = (as_bytes(a)?, as_bytes(b)?);
    for (field_a, field_b) in fields {
        let x = bytes_a.getfield(&field_a.dtype, field_a.offset as isize)?;
        let y = bytes_b.getfield(&field_b.dtype, field_b.offset as isize)?;
        // Fields that are subarrays append their dimensions.
        if x.shape()[a.ndim()..] != y.shape()[b.ndim()..] {
            bail!(
                Type,
                "Cannot compare subarrays with different shapes. (unreachable error, please \
                 report to NumPy devs.)"
            );
        }
        let mut equal = x.rich_compare(&y.into(), op)?;
        if equal.ndim() > ndim {
            equal = reduce_inner(&equal, ndim, is_eq)?;
        }
        result = Some(match result {
            None => equal,
            // By reference: the result is a new array in the memory order of both.
            Some(before) => combine.call([(&before).into(), (&equal).into()])?,
        });
    }
    if let Some(result) = result {
        return Ok(result);
    }
    let shape = broadcast(&[a.shape(), b.shape()])?;
    // SAFETY: filled below.
    let result = unsafe { NdArray::uninit(&shape[..], DType::BOOL, Order::C)? };
    fill_bytes(&result, is_eq);
    Ok(result)
}

/// `all` or `any` of a boolean array over the axes from `ndim` on.
fn reduce_inner(a: &NdArray, ndim: usize, all: bool) -> Result<NdArray> {
    let (shape, strides) = (&a.shape()[..ndim], &a.strides()[..ndim]);
    // SAFETY: filled on the next line.
    let result = unsafe { NdArray::uninit_k_order(shape, DType::BOOL, &[strides])? };
    fill_bytes(&result, all);
    let mut out = result.strides().to_vec();
    out.resize(a.ndim(), 0);
    let operands = [(a.data_ptr(), a.strides()), (result.data_ptr(), &out[..])];
    let nest = LoopNest::new(a.shape(), &operands, NestOrder::Any);
    // SAFETY: the nest stays inside both arrays; `result` is a new one.
    unsafe {
        nest.run(|p, s, n| {
            for i in 0..n as isize {
                let x = *p[0].wrapping_offset(i * s[0]) != 0;
                let o = p[1].wrapping_offset(i * s[1]).cast::<bool>();
                *o = if all { *o & x } else { *o | x };
            }
            Ok(())
        })?;
    }
    Ok(result)
}

/// Voids without fields are equal if all their bytes are.
fn compare_bytes(a: &NdArray, b: &NdArray, op: CmpOp) -> Result<NdArray> {
    let width = a.itemsize();
    if width != b.itemsize() {
        bail!(
            Type,
            "cannot compare unstructured voids of different length. Use bytes to compare. \
             (This may return array of False in the future.)"
        );
    }
    let shape = broadcast_operands(&[a.shape(), b.shape()])?;
    let result = bool_array(&shape, &[a, b])?;
    let sa = a.broadcast_strides(&shape).expect("checked above");
    let sb = b.broadcast_strides(&shape).expect("checked above");
    let is_eq = op == CmpOp::Eq;
    let operands =
        [(a.data_ptr(), &sa[..]), (b.data_ptr(), &sb[..]), (result.data_ptr(), result.strides())];
    // SAFETY: every element of `a` and `b` has `width` bytes, and `result` is a new array.
    unsafe {
        LoopNest::new(&shape, &operands, NestOrder::Any).run(|p, s, n| {
            for i in 0..n as isize {
                let x = std::slice::from_raw_parts(p[0].wrapping_offset(i * s[0]), width);
                let y = std::slice::from_raw_parts(p[1].wrapping_offset(i * s[1]), width);
                *p[2].wrapping_offset(i * s[2]) = ((x == y) == is_eq) as u8;
            }
            Ok(())
        })?;
    }
    Ok(result)
}

/// A bound of [`clip`]. Anything that can be the argument of a ufunc converts to a bound.
#[derive(Clone, Debug, Default)]
pub enum Bound {
    /// Not given.
    #[default]
    Missing,
    /// `None`: no bound on this side.
    None,
    Value(Operand),
}

impl<T: Into<Operand>> From<T> for Bound {
    fn from(value: T) -> Bound {
        Bound::Value(value.into())
    }
}

impl Bound {
    fn is_missing(&self) -> bool {
        matches!(self, Bound::Missing)
    }
    fn value(&self) -> Option<&Operand> {
        match self {
            Bound::Value(v) => Some(v),
            _ => None,
        }
    }
}

/// The bounds of [`clip_with`]: either `a_min` and `a_max`, or `min`, `max` or none of them.
#[derive(Clone, Debug, Default)]
pub struct ClipBounds {
    pub a_min: Bound,
    pub a_max: Bound,
    pub min: Bound,
    pub max: Bound,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`clip_with`], which go to the ufunc that does the work.
#[derive(Clone, Debug)]
pub struct ClipOpts {
    pub out: Option<NdArray>,
    /// `where=`: other elements of `out` stay as they are.
    pub where_: Option<NdArray>,
    pub casting: Casting,
    pub order: Order,
    pub dtype: Option<TypeArg>,
    /// `signature=`: empty, or one entry per operand. There are four, or three if a bound is
    /// missing.
    pub signature: DTypeSignature,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ClipOpts {
    fn default() -> ClipOpts {
        ClipOpts {
            out: None,
            where_: None,
            casting: Casting::SameKind,
            order: Order::K,
            dtype: None,
            signature: DTypeSignature::new(),
            __more: (),
        }
    }
}

/// `np.clip(a, a_min, a_max)`: `a` with the values outside of an interval replaced by its
/// ends. If `a_min > a_max` the result is `a_max` everywhere.
pub fn clip(
    a: impl IntoArray,
    a_min: impl Into<Bound>,
    a_max: impl Into<Bound>,
) -> Result<NdArray> {
    let (a_min, a_max) = (a_min.into(), a_max.into());
    clip_with(a, &ClipBounds { a_min, a_max, ..Default::default() }, &ClipOpts::default())
}

/// `np.clip` with keyword arguments.
pub fn clip_with(a: impl IntoArray, bounds: &ClipBounds, opts: &ClipOpts) -> Result<NdArray> {
    let ClipBounds { a_min, a_max, min, max, __more: () } = bounds;
    let (lower, upper) = match (a_min.is_missing(), a_max.is_missing()) {
        (true, true) => (min, max),
        (true, false) => bail!(Type, "clip() missing 1 required positional argument: 'a_min'"),
        (false, true) => bail!(Type, "clip() missing 1 required positional argument: 'a_max'"),
        _ if !min.is_missing() || !max.is_missing() => bail!(
            Value,
            "Passing `min` or `max` keyword argument when `a_min` and `a_max` are provided is \
             forbidden."
        ),
        _ => (a_min, a_max),
    };
    let a = asarray(a)?;
    match clip_array(&a, lower, upper, opts) {
        // `fromnumeric._wrapfunc` calls the method again after a `TypeError`, which shows if
        // the conversion of a bound warns.
        Err(e) if e.is_type_error() => clip_array(&a, lower, upper, opts),
        result => result,
    }
}

impl NdArray {
    /// `a.clip(min, max)`, see [`clip`]. A bound may be [`Bound::None`].
    pub fn clip(&self, min: impl Into<Bound>, max: impl Into<Bound>) -> Result<NdArray> {
        self.clip_with(min, max, &ClipOpts::default())
    }
    /// `a.clip(min, max, out=..., where=..., ...)`
    pub fn clip_with(
        &self,
        min: impl Into<Bound>,
        max: impl Into<Bound>,
        opts: &ClipOpts,
    ) -> Result<NdArray> {
        clip_array(self, &min.into(), &max.into(), opts)
    }
}

/// `_methods._clip`
fn clip_array(a: &NdArray, min: &Bound, max: &Bound, opts: &ClipOpts) -> Result<NdArray> {
    let (mut min, mut max) = (min.value(), max.value());
    // A Python integer beyond the range of the dtype is no bound; the ufunc would raise.
    if a.dtype().num().is_integer() {
        if let Some(Operand::Weak(WeakScalar::Int(v))) = min
            && reaches_end(v, a.dtype().num(), false)
        {
            min = None;
        }
        if let Some(Operand::Weak(WeakScalar::Int(v))) = max
            && reaches_end(v, a.dtype().num(), true)
        {
            max = None;
        }
    }
    let ufunc: &UFunc = match (min, max) {
        (None, None) => &ufuncs::POSITIVE,
        (None, Some(_)) => &ufuncs::MINIMUM,
        (Some(_), None) => &ufuncs::MAXIMUM,
        (Some(_), Some(_)) => &ufuncs::CLIP,
    };
    let ClipOpts { out, where_, casting, order, dtype, signature, __more: () } = opts;
    let signature = match dtype {
        None => signature.clone(),
        Some(_) if !signature.is_empty() => {
            bail!(Type, "cannot specify both 'signature' and 'dtype'")
        }
        Some(dtype) => ufunc.signature_from_dtype(dtype.clone())?,
    };
    let call = UFuncOpts {
        out: out.clone().map(Some).into_iter().collect(),
        mask: where_.clone(),
        casting: *casting,
        order: *order,
        signature,
        ..Default::default()
    };
    let inputs: Vec<Operand> =
        [Some(a.into()), min.cloned(), max.cloned()].into_iter().flatten().collect();
    let mut out = ufunc.call_with(&inputs, &call)?;
    Ok(out.pop().expect("a ufunc returns all outputs"))
}

/// Is `v` at least the largest (`upper`) or at most the smallest number of an integer type? Then it
/// is no bound for [`clip`]. `false` for all other types.
pub fn reaches_end(v: &PyInt, num: TypeNum, upper: bool) -> bool {
    macro_rules! check {
        ($T:ty) => {
            // The smallest value fits an `i64` for every type, the largest one an `u64`.
            if upper {
                v.cmp_u64(<$T>::MAX as u64).is_ge()
            } else {
                v.cmp_i64(<$T>::MIN as i64).is_le()
            }
        };
    }
    with_integer_type!(num, T => check!(T), _ => false)
}
