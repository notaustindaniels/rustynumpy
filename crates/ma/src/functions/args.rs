//! Arguments and results that the functions share (`ma/core.py`).

use rustynumpy_core::create::{ArrayOpts, CopytoOpts, Nested};
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::errstate::{self, ErrMode, ErrState, FpFlags};
use rustynumpy_core::{DType, NdArray, Operand, Result, create, ufuncs};

use crate::array::filled;
use crate::masks::{Mask, assign_flat};
use crate::{MaArg, MaskedArray, MaskedValue};

/// The array for the result of a function (`out=`).
#[derive(Clone, Debug)]
// Handles are few and do not live long.
#[allow(clippy::large_enum_variant)]
pub enum MaOut {
    /// Gets the data only.
    Array(NdArray),
    /// Gets data and mask.
    Masked(MaskedArray),
}

impl From<NdArray> for MaOut {
    fn from(a: NdArray) -> MaOut {
        MaOut::Array(a)
    }
}
impl From<&NdArray> for MaOut {
    fn from(a: &NdArray) -> MaOut {
        MaOut::Array(a.clone())
    }
}
impl From<MaskedArray> for MaOut {
    fn from(a: MaskedArray) -> MaOut {
        MaOut::Masked(a)
    }
}
impl From<&MaskedArray> for MaOut {
    fn from(a: &MaskedArray) -> MaOut {
        MaOut::Masked(a.clone())
    }
}

impl From<MaOut> for MaskedValue {
    fn from(out: MaOut) -> MaskedValue {
        match out {
            MaOut::Array(a) => MaskedValue::Value(a),
            MaOut::Masked(a) => MaskedValue::Array(a),
        }
    }
}

impl MaOut {
    pub(super) fn data(&self) -> &NdArray {
        match self {
            MaOut::Array(a) => a,
            MaOut::Masked(a) => a.data(),
        }
    }

    /// `out.flat = value`
    pub(super) fn set_flat(&mut self, value: &MaskedValue) -> Result<()> {
        match self {
            MaOut::Array(a) => match value {
                // NumPy converts the values to a masked array, with its fill value.
                MaskedValue::Array(value) if value.dtype() != a.dtype() => {
                    let value = MaskedArray::finalize(value.data().astype(a.dtype())?, value)?;
                    assign_flat(a, value.data())
                }
                value => assign_flat(a, &value.data()),
            },
            MaOut::Masked(a) => a.set_flat(value),
        }
    }
}

/// Write to the mask of a reduction's output: `outmask.flat = mask`.
pub(super) fn set_out_mask(out: &mut MaskedArray, mask: &Mask) -> Result<()> {
    if out.mask().is_nomask() {
        out.set_raw_mask(create::zeros(out.shape(), DType::BOOL)?);
    }
    let current = out.mask().as_array().expect("there is a mask now");
    match mask {
        Mask::NoMask => assign_flat(current, &NdArray::from_elem(false)),
        Mask::Array(m) => assign_flat(current, m),
    }
}

/// The data as an array (`getdata`). Plain numbers are `int64`, `float64` or `complex128`.
pub(super) fn data_of(a: &MaArg) -> Result<NdArray> {
    a.to_operand()?.to_array()
}

/// `filled(a, value)`, with numbers as in [`data_of`].
pub(super) fn filled_of(a: &MaArg, value: impl Into<MaArg>) -> Result<NdArray> {
    match a {
        MaArg::Masked | MaArg::Array(_) => filled(a, value),
        a => data_of(a),
    }
}

/// `filled(a)`
pub(super) fn filled_default_of(a: &MaArg) -> Result<NdArray> {
    match a {
        MaArg::Masked | MaArg::Array(_) => crate::array::filled_default(a),
        a => data_of(a),
    }
}

/// `np.ma.asanyarray(a)`
pub(super) fn masked_of(a: impl Into<MaArg>) -> Result<MaskedArray> {
    match a.into() {
        MaArg::Array(a) => Ok(a),
        a => crate::array::asanyarray(a),
    }
}

/// The first masked array of a list, whose attributes the result gets.
pub(super) fn first_masked<'a>(args: impl IntoIterator<Item = &'a MaArg>) -> Option<MaskedArray> {
    args.into_iter().find_map(MaArg::as_masked_array)
}

/// `result.view(MaskedArray)` for something that may be a scalar.
pub(super) fn viewed(a: NdArray) -> Result<MaskedValue> {
    if a.ndim() == 0 {
        return Ok(MaskedValue::Value(a));
    }
    Ok(MaskedArray::from_ndarray(a)?.into())
}

/// A masked array with a mask from an operation, which nobody else has.
pub(super) fn with_raw_mask(a: NdArray, mask: Mask) -> Result<MaskedArray> {
    let mut a = MaskedArray::from_ndarray(a)?;
    a.set_raw_mask(mask);
    Ok(a)
}

/// `np.copyto(dst, src, where=mask)`
pub(super) fn copy_where(dst: &NdArray, src: impl Into<Operand>, mask: &NdArray) -> Result<()> {
    create::copyto_with(dst, src, &CopytoOpts { where_: Some(mask.clone()), ..Default::default() })
}

/// `a.any()` for an array of truth values.
pub(super) fn any(a: &NdArray) -> Result<bool> {
    a.any(None)?.item()
}

/// Is anything in the mask true, in any field?
pub(super) fn any_true(mask: &Mask) -> Result<bool> {
    match mask {
        Mask::NoMask => Ok(false),
        Mask::Array(m) if m.dtype().num().is_bool() => any(m),
        Mask::Array(m) => any(&crate::masks::flatten_mask(m)?),
    }
}

/// `~a`
pub(super) fn not(a: &NdArray) -> Result<NdArray> {
    rustynumpy_core::umath::invert(a)
}

/// A condition for `where=`: lists and numbers become truth values, arrays have to consist of
/// them.
pub(super) fn condition(a: &MaArg) -> Result<NdArray> {
    match a.array_dtype() {
        Some(_) => a.to_ndarray(),
        None => {
            let opts = ArrayOpts { dtype: Some(DType::BOOL), copy: None, ..Default::default() };
            a.to_ndarray_with(&opts)
        }
    }
}

/// `with np.errstate(divide='ignore', invalid='ignore')`
pub(super) fn quietly<R>(f: impl FnOnce() -> Result<R>) -> Result<R> {
    let state = errstate::current()?;
    if state.divide == ErrMode::Ignore && state.invalid == ErrMode::Ignore {
        return f();
    }
    let state = ErrState { divide: ErrMode::Ignore, invalid: ErrMode::Ignore, ..state };
    errstate::with(state, f)
}

/// `a - b` for two scalars of NumPy, whose arithmetic reports errors under names of its own and
/// notices the overflow of integers.
pub(super) fn subtract_scalars(a: &NdArray, b: &NdArray) -> Result<NdArray> {
    let (mut out, mut flags) =
        ufuncs::SUBTRACT.call_status(&[a.into(), b.into()], &Default::default())?;
    let out = out.pop().expect("a ufunc returns all outputs");
    if out.dtype().num().is_integer() {
        let exact = |a: &NdArray| -> Result<i128> {
            Ok(match a.dtype().kind() {
                'u' => a.astype(DType::U64)?.item::<u64>()?.into(),
                _ => a.astype(DType::I64)?.item::<i64>()?.into(),
            })
        };
        if exact(a)? - exact(b)? != exact(&out)? {
            flags |= FpFlags::OVERFLOW;
        }
    }
    errstate::report("scalar subtract", flags)?;
    Ok(out)
}

/// `type(v).__name__` for error messages, in full for the types of NumPy if `full`.
pub(super) fn type_name(v: &MaArg, full: bool) -> String {
    let numpy = |name: &str| if full { format!("numpy.{name}") } else { name.to_owned() };
    match v {
        MaArg::Masked => "MaskedConstant".into(),
        MaArg::Array(_) => "MaskedArray".into(),
        MaArg::List(_) | MaArg::Nested(Nested::List(_)) => "list".into(),
        MaArg::Tuple(_) | MaArg::Nested(Nested::Tuple(_)) => "tuple".into(),
        MaArg::Nested(Nested::Int(_)) => "int".into(),
        MaArg::Nested(Nested::Array(_)) => numpy("ndarray"),
        MaArg::Nested(Nested::Scalars(a) | Nested::Values(a)) if a.ndim() > 0 => "list".into(),
        MaArg::Nested(Nested::Scalars(a)) => scalar_type_name(a.dtype(), full),
        MaArg::Nested(Nested::Values(a)) => match a.dtype().kind() {
            'b' => "bool",
            'f' => "float",
            'c' => "complex",
            'S' => "bytes",
            'U' => "str",
            _ => "int",
        }
        .into(),
    }
}

/// Name of the type of NumPy's scalars of a dtype.
pub(super) fn scalar_type_name(dtype: &DType, full: bool) -> String {
    let name = match dtype.kind() {
        // Their dtypes have other names.
        _ if dtype.num() == TypeNum::LongLong => "longlong".to_owned(),
        _ if dtype.num() == TypeNum::ULongLong => "ulonglong".to_owned(),
        _ if dtype.num() == TypeNum::LongDouble => "longdouble".to_owned(),
        _ if dtype.num() == TypeNum::CLongDouble => "clongdouble".to_owned(),
        'S' => "bytes_".to_owned(),
        'U' => "str_".to_owned(),
        'V' => "void".to_owned(),
        'M' => "datetime64".to_owned(),
        'm' => "timedelta64".to_owned(),
        _ => dtype.name(),
    };
    if full { format!("numpy.{name}") } else { name }
}
