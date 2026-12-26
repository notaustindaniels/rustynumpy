//! Array elements to values and back: the `getitem` and `setitem` functions of
//! `arraytypes.c.src`, `PyArray_Pack` and the discovery of dtypes for single objects
//! (`array_coercion.c`, `dtypemeta.c`, `common.c`, `datetime.c`).

use super::{Constant, Value, get, nested};
use crate::args::{Casting, Order, Strides};
use crate::array::NdArray;
use crate::bail;
use crate::cast;
use crate::cast::strings::{
    check_ascii_bytes, check_ascii_chars, check_utf8_chars, decode_utf8, longdouble_from_text,
};
use crate::create::{self, IntoArray, Nested, store_weak, weak_from_scalar};
use crate::datetime::calendar::{
    DateTimeItem, NAT, TimeDeltaItem, check_datetime64_metadata_cast, datetime_item,
    timedelta_from_parts, timedelta_item,
};
use crate::datetime::iso::{datetime_from_string, timedelta_from_string};
use crate::dtype::{DType, DTypeClass, DateTimeMeta, DateTimeUnit, NaKind, TypeNum};
use crate::element::{Element, c128};
use crate::error::{ErrorKind, Result};
use crate::object::{ObjectRef, clone_elements, release_elements};
use crate::operand::WeakScalar;
use crate::scalar::Scalar;
use crate::storage::Storage;
use crate::strings::vstring;

/// The natural value of an element, as `item` gives it. Types without one stay NumPy scalars.
pub(super) fn from_scalar(v: &Scalar) -> Result<Value> {
    Ok(match v {
        Scalar::Bool(v) => Value::Bool(*v),
        Scalar::LongDouble(_) | Scalar::CLongDouble(_) => Value::Scalar(v.clone()),
        Scalar::Bytes(v) => Value::Bytes(v.clone()),
        Scalar::Str(v) => Value::text(v),
        Scalar::VString(Some(v)) => Value::Str(v.clone()),
        Scalar::VString(None) => Value::None,
        Scalar::DateTime(v, meta) => match datetime_item(*v, *meta)? {
            DateTimeItem::None => Value::None,
            DateTimeItem::Int(v) => Value::Int(v.into()),
            DateTimeItem::Date(v) => Value::Date(v),
            DateTimeItem::DateTime(v) => Value::DateTime(v),
        },
        Scalar::TimeDelta(v, meta) => match timedelta_item(*v, *meta)? {
            TimeDeltaItem::None => Value::None,
            TimeDeltaItem::Int(v) => Value::Int(v.into()),
            TimeDeltaItem::Delta(v) => Value::TimeDelta(v),
        },
        // SAFETY: the only element of the array.
        Scalar::Void(v) => unsafe { load(v.dtype(), v.data_ptr())? },
        Scalar::Object(o) => get(o).clone(),
        number => weak_from_scalar(number)?.into(),
    })
}

/// The number that a scalar stands for, a `float` even for a `longdouble`.
pub(super) fn natural_number(v: &Scalar) -> Result<Value> {
    match v {
        Scalar::LongDouble(_) | Scalar::CLongDouble(_) => Ok(weak_from_scalar(v)?.into()),
        v => from_scalar(v),
    }
}

/// The element at `src` as a value (`PyArray_GETITEM`).
///
/// # Safety
/// `src` must hold an initialised element of `dtype`.
pub(super) unsafe fn load(dtype: &DType, src: *const u8) -> Result<Value> {
    if dtype.is_native()
        && let Some(number) = unsafe { Scalar::read_number(dtype.num(), src) }
    {
        return from_scalar(&number);
    }
    match dtype.num() {
        // SAFETY: an object of this runtime.
        TypeNum::Object => {
            let object = unsafe { ObjectRef::load(src) };
            return Ok(get(&object).clone());
        }
        TypeNum::VString => {
            // SAFETY: guaranteed by the caller.
            return Ok(match unsafe { vstring::get(src) } {
                Some(text) => Value::Str(text.to_owned()),
                None => {
                    let na = dtype.vstring_params().na.as_ref();
                    let na = na.and_then(|na| na.object.downcast_ref::<Constant>());
                    na.cloned().map_or(Value::None, Value::from)
                }
            });
        }
        _ => {}
    }
    if let Some(fields) = dtype.fields() {
        // SAFETY: fields lie inside the element.
        let items = fields.iter().map(|f| unsafe { load(&f.dtype, src.add(f.offset)) });
        return Ok(Value::Tuple(items.collect::<Result<_>>()?));
    }
    let (base, shape) = dtype.subarray_parts().unwrap_or((dtype, &[]));
    let strides: Strides = crate::args::c_strides(shape, base.itemsize());
    // SAFETY: the memory is only read, before this function returns: every value is a copy.
    let element = unsafe {
        let storage = Storage::foreign(src.cast_mut(), dtype.itemsize(), false, Box::new(()));
        let storage = storage.with_references(dtype);
        let data = storage.as_ptr();
        NdArray::from_raw_parts(storage, data, base.clone(), shape.into(), strides, false)
    };
    if dtype.subarray_parts().is_some() {
        return Ok(Value::Array(element.copy()?));
    }
    match element.to_scalar()? {
        Scalar::Void(v) if v.dtype().num() == TypeNum::Void => {
            Ok(Value::Bytes(v.tobytes(Order::C)?))
        }
        // Elements of user-defined dtypes.
        v @ Scalar::Void(_) => Ok(Value::Scalar(v)),
        v => from_scalar(&v),
    }
}

/// A value on its way to becoming an array. Lists are taken apart, and every value without a
/// dtype of its own is an object.
pub(super) fn to_nested(v: &Value) -> Result<Nested> {
    let items = |v: &[Value]| nested("", 1, || v.iter().map(to_nested).collect::<Result<_>>());
    Ok(match v {
        Value::Bool(v) => v.into_nested(),
        Value::List(v) => Nested::List(items(v)?),
        Value::Tuple(v) => Nested::Tuple(items(v)?),
        Value::Str(_) | Value::WideStr(_) => {
            let text = Scalar::Str(v.code_points().expect("a text"));
            Nested::Values(NdArray::from_scalar(&text))
        }
        Value::Bytes(v) => Nested::Values(NdArray::from_scalar(&Scalar::Bytes(v.clone()))),
        Value::Scalar(v) => v.into_nested(),
        Value::Array(v) => v.into_nested(),
        v => match v.number() {
            Some(number) => number.into_nested(),
            None => ObjectRef::from(v.clone()).into_nested(),
        },
    })
}

/// [`to_nested`] of an object, which stays available at every level.
pub(super) fn object_to_nested(object: &ObjectRef) -> Result<Nested> {
    let value = get(object);
    let items = |v: &[Value]| -> Result<Vec<Nested>> {
        nested("", 1, || v.iter().map(|v| object_to_nested(&v.clone().into())).collect())
    };
    let content = match value {
        Value::List(v) => Nested::List(items(v)?),
        Value::Tuple(v) => Nested::Tuple(items(v)?),
        value => match to_nested(value)? {
            Nested::Values(v) if v.dtype().num() == TypeNum::Object => {
                return Ok(object.clone().into_nested());
            }
            content => content,
        },
    };
    Ok(Nested::Object(object.clone(), Box::new(content)))
}

/// `arr[()] = value` for the element at `dst` (`PyArray_Pack`).
///
/// # Safety
/// `dst` must hold an initialised element of `dtype`.
pub(super) unsafe fn store(object: &ObjectRef, dtype: &DType, dst: *mut u8) -> Result<()> {
    use TypeNum::*;
    let num = dtype.num();
    if num == Object {
        // SAFETY: an object element.
        unsafe { object.clone().store(dst) };
        return Ok(());
    }
    let value = get(object);
    let is_list = value.items().is_some();
    if let Some(fields) = dtype.fields()
        && !value.is_numpy()
    {
        // The others go to every field.
        let items = match value {
            Value::Tuple(items) if items.len() == fields.len() => Some(items),
            Value::Tuple(items) => bail!(
                Value,
                "could not assign tuple of length {} to structure with {} fields.",
                items.len(),
                fields.len()
            ),
            _ => None,
        };
        for (i, f) in fields.iter().enumerate() {
            // SAFETY: fields lie inside the element.
            unsafe {
                match items {
                    Some(items) => store_entry(&items[i], &f.dtype, dst.add(f.offset))?,
                    None => store(object, &f.dtype, dst.add(f.offset))?,
                }
            }
        }
        return Ok(());
    }
    if let Some((base, shape)) = dtype.subarray_parts() {
        return nested("", 10, || {
            let made = NdArray::zeros(shape, base)?;
            create::assign_value(&made, to_nested(value)?)?;
            // SAFETY: a new array with the elements of the subarray in C order.
            unsafe { move_element(&made, dtype, dst) };
            Ok(())
        });
    }
    // `str` of a list or array is a text like any other.
    let is_nested = is_list || matches!(value, Value::Array(a) if a.ndim() > 0);
    if (value.is_numpy() || is_nested || num == User) && !(is_nested && num == VString) {
        return nested("", 10, || {
            let made = NdArray::zeros((), dtype)?;
            // User-defined dtypes take what they have a cast for.
            if num == User && !(value.is_numpy() || value.number().is_some() || value.is_text()) {
                bail!(Type, "cannot convert '{}' object to {dtype:?}", value.type_name());
            }
            create::assign_element(&made, &to_nested(value)?)?;
            // SAFETY: a new array with one element.
            unsafe { move_element(&made, dtype, dst) };
            Ok(())
        });
    }
    // SAFETY: guaranteed by the caller for all branches.
    unsafe {
        match num {
            Bool => bool::write(dst, super::compare::is_true(value)?),
            VString => return store_vstring(value, dtype, dst),
            String | Unicode => return store_text(value, dtype, dst),
            DateTime | TimeDelta => {
                let ticks = to_ticks(value, dtype)?;
                i64::write(dst, if dtype.is_swapped() { ticks.swap_bytes() } else { ticks });
            }
            Void => {
                let Value::Bytes(bytes) = value else {
                    let name = value.type_name();
                    bail!(Type, "a bytes-like object is required, not '{name}'");
                };
                let n = bytes.len().min(dtype.itemsize());
                dst.write_bytes(0, dtype.itemsize());
                dst.copy_from_nonoverlapping(bytes.as_ptr(), n);
            }
            _ => return store_weak(&to_number(value, num)?, dtype, dst),
        }
    }
    Ok(())
}

/// [`store`] for an entry of a tuple: NumPy scalars are converted in another way than by a cast.
///
/// # Safety
/// As for [`store`].
unsafe fn store_entry(value: &Value, dtype: &DType, dst: *mut u8) -> Result<()> {
    let is_single = matches!(value, Value::Array(a) if a.ndim() == 0);
    if dtype.num() == TypeNum::Object || !(is_single || matches!(value, Value::Scalar(_))) {
        // SAFETY: guaranteed by the caller.
        return unsafe { store(&value.clone().into(), dtype, dst) };
    }
    let made = NdArray::zeros((), dtype)?;
    match value {
        Value::Array(a) => create::set_item_array(&made, dtype, a)?,
        Value::Scalar(v) => create::set_item(&made, dtype, v)?,
        _ => unreachable!("checked above"),
    }
    // SAFETY: a new array with one element.
    unsafe { move_element(&made, dtype, dst) };
    Ok(())
}

/// Move the element (or subarray) that a new contiguous array consists of.
///
/// # Safety
/// `made` must hold one element of `dtype`, and `dst` an initialised one.
unsafe fn move_element(made: &NdArray, dtype: &DType, dst: *mut u8) {
    unsafe {
        let mut old = vec![0u64; dtype.itemsize().div_ceil(8)];
        let old: *mut u8 = old.as_mut_ptr().cast();
        old.copy_from_nonoverlapping(dst, dtype.itemsize());
        dst.copy_from_nonoverlapping(made.data_ptr(), dtype.itemsize());
        clone_elements(dst, dtype, 1);
        release_elements(old, dtype, 1);
    }
}

/// `int(value)`, `float(value)` or `complex(value)`, whichever suits the type.
fn to_number(value: &Value, num: TypeNum) -> Result<WeakScalar> {
    if let Some(v) = value.number() {
        return Ok(v);
    }
    let name = value.type_name();
    match value {
        Value::None if num.is_float() => Ok(WeakScalar::Float(f64::NAN)),
        Value::None if num.is_complex() => Ok(WeakScalar::Complex(c128::new(f64::NAN, f64::NAN))),
        Value::Str(_) | Value::WideStr(_) if num == TypeNum::LongDouble => {
            let text = value.code_points().expect("a text");
            longdouble_from_text(&text, false).map(WeakScalar::Float)
        }
        Value::Bytes(v) if num == TypeNum::LongDouble => {
            let bytes: Vec<u32> = v.iter().map(|&c| c.into()).collect();
            longdouble_from_text(&bytes, true).map(WeakScalar::Float)
        }
        Value::Str(_) | Value::WideStr(_) => {
            create::parse_number(&Scalar::Str(value.code_points().expect("a text")), num)
        }
        Value::Bytes(v) => create::parse_number(&Scalar::Bytes(v.clone()), num),
        _ if num.is_integer() => bail!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not '{name}'"
        ),
        _ if num.is_complex() => bail!(Type, "must be real number, not {name}"),
        _ => bail!(Type, "float() argument must be a string or a real number, not '{name}'"),
    }
}

/// `STRING_setitem`, `UNICODE_setitem`: text that does not fit is cut off.
unsafe fn store_text(value: &Value, dtype: &DType, dst: *mut u8) -> Result<()> {
    let size = dtype.itemsize();
    let is_bytes = dtype.num() == TypeNum::String;
    let text = match value {
        Value::Bytes(v) if is_bytes => {
            // SAFETY: the element has this size.
            unsafe {
                dst.write_bytes(0, size);
                dst.copy_from_nonoverlapping(v.as_ptr(), v.len().min(size));
            }
            return Ok(());
        }
        Value::Bytes(v) => {
            let text: Vec<u32> = v.iter().map(|&c| c.into()).collect();
            check_ascii_bytes(&text)?;
            text
        }
        value => value.str_code_points()?,
    };
    if is_bytes {
        check_ascii_chars(&text)?;
        for i in 0..size {
            // SAFETY: as above.
            unsafe { dst.add(i).write(text.get(i).map_or(0, |&c| c as u8)) };
        }
        return Ok(());
    }
    for i in 0..size / 4 {
        let c = text.get(i).copied().unwrap_or(0);
        // SAFETY: the element has this many characters.
        unsafe { u32::write(dst.add(4 * i), if dtype.is_swapped() { c.swap_bytes() } else { c }) };
    }
    Ok(())
}

/// The text in UTF-8, which has no lone surrogates.
fn utf8(text: &[u32]) -> Result<String> {
    check_utf8_chars(text)?;
    let char = |&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER);
    Ok(text.iter().map(char).collect())
}

/// `stringdtype_setitem`
unsafe fn store_vstring(value: &Value, dtype: &DType, dst: *mut u8) -> Result<()> {
    let params = dtype.vstring_params();
    if let Some(na) = &params.na {
        // The missing value is found by identity or, unless it is a string, as an equal one.
        let is_na = match (&na.kind, value) {
            (NaKind::Nan, Value::Float(v)) => v.is_nan(),
            (NaKind::Nan, Value::Scalar(v)) => {
                matches!(weak_from_scalar(v), Ok(WeakScalar::Float(v)) if v.is_nan())
            }
            (NaKind::Str(text), Value::Str(v)) => text == v,
            _ => na
                .object
                .downcast_ref::<Constant>()
                .is_some_and(|na| Value::from(na.clone()) == *value),
        };
        if is_na {
            // SAFETY: an element of a `StringDType`.
            unsafe { vstring::set(dst, None) };
            return Ok(());
        }
    }
    let text = match value {
        Value::Str(v) => v.clone(),
        Value::WideStr(v) => utf8(v)?,
        _ if params.no_coerce => {
            bail!(Value, "StringDType only allows string data when string coercion is disabled.")
        }
        Value::Bytes(v) => decode_utf8(v)?.to_owned(),
        value => utf8(&value.str_code_points()?)?,
    };
    // SAFETY: as above.
    unsafe { vstring::set(dst, Some(&text)) };
    Ok(())
}

/// UTF-8 for the parsers of times, which only know ASCII anyway.
fn time_text(value: &Value) -> Option<Result<Vec<u8>>> {
    match value {
        Value::Str(v) => Some(Ok(v.clone().into_bytes())),
        Value::WideStr(v) => Some(utf8(v).map(Into::into)),
        Value::Bytes(v) => Some(decode_utf8(v).map(|text| text.as_bytes().to_vec())),
        _ => None,
    }
}

/// `convert_pyobject_to_datetime`, `convert_pyobject_to_timedelta`
fn to_ticks(value: &Value, dtype: &DType) -> Result<i64> {
    let meta = dtype.datetime_meta();
    let is_delta = dtype.num() == TypeNum::TimeDelta;
    if let Some(text) = time_text(value) {
        let parse = if is_delta { timedelta_from_string } else { datetime_from_string };
        return Ok(parse(&text?, Some(meta), Casting::SameKind)?.0);
    }
    let point = |fields: &crate::datetime::calendar::DateTimeFields, unit, what: &str| {
        let unit = DateTimeMeta::new(unit, 1);
        check_datetime64_metadata_cast(what, unit, meta, Casting::SameKind)?;
        fields.to_value(meta)
    };
    match value {
        Value::None => {
            if !is_delta && meta.base == DateTimeUnit::Generic {
                crate::datetime::iso::warn_if_generic(meta)?;
            }
            return Ok(NAT);
        }
        Value::Date(v) if !is_delta => return point(v, DateTimeUnit::D, "datetime.date object"),
        Value::DateTime(v) if !is_delta => {
            return point(v, DateTimeUnit::Us, "datetime.datetime object");
        }
        Value::TimeDelta(v) if is_delta => {
            let (value, _) =
                timedelta_from_parts(v.day, v.sec, v.us, Some(meta), Casting::SameKind)?;
            return Ok(value);
        }
        _ => {}
    }
    match value.number() {
        Some(number @ WeakScalar::Int(_)) => create::weak_to_ticks(&number, dtype),
        _ => {
            let what = if is_delta { "timedelta" } else { "datetime" };
            bail!(Value, "Could not convert object to NumPy {what}")
        }
    }
}

/// `np.dtype(value)` for those values of the default runtime that stand for a dtype.
pub(super) fn to_dtype(value: &Value) -> Option<DType> {
    match &*value.without_text_type() {
        Value::DType(v) => Some(v.clone()),
        Value::None => Some(DType::F64),
        Value::Str(text) => DType::from_text(text, false).ok(),
        Value::Bytes(text) => DType::from_text(std::str::from_utf8(text).ok()?, false).ok(),
        // Structured dtypes are not written as lists here, but this is the one without fields.
        Value::List(items) if items.is_empty() => DType::from_list(&[], false).ok(),
        // It has an attribute `dtype`.
        Value::Scalar(v) => Some(v.dtype()),
        _ => None,
    }
}

/// The dtype of class `to` that a value needs (`find_scalar_descr`).
pub(super) fn discover_dtype(value: &Value, to: DTypeClass) -> Result<DType> {
    let is_text = to == TypeNum::String || to == TypeNum::Unicode;
    if let Value::Scalar(v) = value
        && !(is_text && matches!(v, Scalar::DateTime(..)))
    {
        // The dtype of the scalar decides, not its value.
        return cast::adapt_dtype(&NdArray::from_scalar(v), to);
    }
    if is_text {
        let n = match value {
            Value::Bytes(v) => v.len(),
            value => value.str_code_points()?.len(),
        };
        return Ok(if to == TypeNum::String { DType::bytes(n) } else { DType::str_(n) });
    }
    if to == TypeNum::Void {
        let Value::Bytes(v) = value else {
            bail!(Type, "A bytes-like object is required, not '{}'", value.type_name());
        };
        return Ok(DType::void(v.len()));
    }
    let unit = |unit| DateTimeMeta::new(unit, 1);
    if to == TypeNum::DateTime {
        if let Some(text) = time_text(value) {
            return Ok(DType::datetime(
                match datetime_from_string(&text?, None, Casting::Unsafe) {
                    Ok((_, meta)) => meta,
                    // It is reported when the text is converted.
                    Err(e) if e.kind() == ErrorKind::Value => DateTimeMeta::GENERIC,
                    Err(e) => return Err(e),
                },
            ));
        }
        return Ok(DType::datetime(match value {
            Value::Date(_) => unit(DateTimeUnit::D),
            Value::DateTime(_) => unit(DateTimeUnit::Us),
            _ => DateTimeMeta::GENERIC,
        }));
    }
    if to == TypeNum::TimeDelta && matches!(value, Value::TimeDelta(_)) {
        return Ok(DType::timedelta(unit(DateTimeUnit::Us)));
    }
    Ok(to.default_dtype())
}
