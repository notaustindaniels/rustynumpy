//! Storing Rust values in arrays: elements (`PyArray_Pack`), nested lists
//! (`PyArray_CopyObject`, `PyArray_AssignFromCache`) and `a.fill`.

use super::literal::{build, build_into};
use super::nested::{IntoArray, Nested};
use super::setitem::{self, store_ascii, store_weak};
use crate::args::{Casting, Order, Strides, c_strides, checked_nbytes, with_subarray};
use crate::array::NdArray;
use crate::cast;
use crate::datetime::calendar::{DateTimeItem, TimeDeltaItem, datetime_item, timedelta_item};
use crate::datetime::convert::{TimeSource, to_time};
use crate::dtype::{DType, Field, TypeNum};
use crate::element::{Element, c128};
use crate::error::{Error, Result};
use crate::errstate;
use crate::object::{ObjectRef, runtime};
use crate::operand::{Operand, WeakScalar};
use crate::printing::scalar_str;
use crate::pytext;
use crate::scalar::Scalar;
use crate::warnings::{self, Category};
use rustynumpy_math::fpe::FpFlags;

/// `dst[...] = value`: lists become an array that is broadcast. Values are
/// converted like Python objects, but arrays without checks.
pub(crate) fn assign_value(dst: &NdArray, value: Nested) -> Result<()> {
    dst.require_writeable("assignment destination")?;
    match value.content() {
        Nested::Array(a) => dst.assign(a),
        _ => build_into(dst, &value),
    }
}

/// `dst[()] = value` for an array without dimensions: a single element takes no
/// list, unless its dtype has fields or a subarray.
pub(crate) fn assign_element(dst: &NdArray, value: &Nested) -> Result<()> {
    dst.require_writeable("assignment destination")?;
    pack(dst, dst.dtype(), value)
}

/// `dst.fill(value)`: convert a single element and copy it everywhere.
pub(crate) fn fill(dst: &NdArray, value: impl IntoArray) -> Result<()> {
    dst.require_writeable("assignment destination")?;
    let element = NdArray::zeros((), dst.dtype())?;
    match value.as_weak() {
        // SAFETY: a new element of the dtype.
        Some(v) => unsafe { store_weak(&v, dst.dtype(), element.data_ptr())? },
        None => pack(&element, dst.dtype(), &value.into_nested())?,
    }
    dst.assign(&element)
}

/// Write `value` to `out`, an array of `ndim` dimensions of `dtype` elements. If
/// that is a subarray dtype, `out` has its dimensions too.
pub(super) fn store(out: &NdArray, dtype: &DType, ndim: usize, value: &Nested) -> Result<()> {
    if ndim == 0 {
        return pack(out, dtype, value);
    }
    match value.content() {
        Nested::List(items) | Nested::Tuple(items) => {
            for (i, item) in items.iter().enumerate() {
                store(&row(out, i)?, dtype, ndim - 1, item)?;
            }
            Ok(())
        }
        Nested::Scalars(a) | Nested::Values(a) if a.ndim() > ndim => {
            // The elements are lists themselves.
            for i in 0..a.shape()[0] {
                store(&row(out, i)?, dtype, ndim - 1, &value.content().same_kind(row(a, i)?))?;
            }
            Ok(())
        }
        value => store_block(out, value),
    }
}

/// `a[i]`
fn row(a: &NdArray, i: usize) -> Result<NdArray> {
    let offset = i as isize * a.strides()[0];
    a.view_layout(offset, a.shape()[1..].into(), a.strides()[1..].into())
}

impl Nested {
    /// Number of entries, if this is a list.
    fn list_len(&self) -> Option<usize> {
        match self {
            Nested::List(v) | Nested::Tuple(v) => Some(v.len()),
            Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) => a.shape().first().copied(),
            Nested::Int(_) => None,
            Nested::Object(_, content) => content.list_len(),
        }
    }

    /// The same variant with another block.
    fn same_kind(&self, a: NdArray) -> Nested {
        match self {
            Nested::Scalars(_) => Nested::Scalars(a),
            Nested::Values(_) => Nested::Values(a),
            _ => Nested::Array(a),
        }
    }
}

/// Write an array or block of values to the array elements it belongs to.
fn store_block(out: &NdArray, value: &Nested) -> Result<()> {
    let to = out.dtype().num();
    match value {
        Nested::Array(a) => {
            if a.ndim() == 0 && a.dtype().has_fields() {
                require_record_cast(a.dtype(), out.dtype())?;
            }
            if a.ndim() > out.ndim() {
                // Next to lists that are less deep, in an object array.
                return out.assign(a);
            }
            out.assign(&a.with_inner_ones(out.ndim() - a.ndim())?)
        }
        Nested::Scalars(a) if to == TypeNum::Object && a.dtype().num() != TypeNum::Object => {
            // They keep their types, in contrast to the elements of arrays.
            let boxed = NdArray::zeros(a.shape(), DType::OBJECT)?;
            for i in 0..a.size() {
                let element = Nested::Scalars(a.view_element(i));
                // SAFETY: an element of the new array.
                unsafe { to_object(&element)?.store(boxed.ptr_flat(i)) };
            }
            out.assign(&boxed.with_inner_ones(out.ndim() - a.ndim())?)
        }
        Nested::Scalars(a) if to.is_signed() && a.dtype().num().is_number() => {
            store_numbers(out, a, true)
        }
        Nested::Scalars(a) if to.is_signed() && a.dtype().num().is_datetime() => {
            store_times(out, a)
        }
        Nested::Scalars(a) if to.is_signed() && a.dtype().has_fields() => {
            Err(not_an_integer("tuple"))
        }
        Nested::Scalars(a)
            if a.dtype().has_fields() && to == TypeNum::Void && !out.dtype().has_fields() =>
        {
            // The bytes of the record, whatever its fields are.
            let raw = DType::void(a.itemsize());
            // SAFETY: the same elements, which are only read, and any bytes are valid.
            let bytes =
                unsafe { a.view_raw(a.data_ptr(), raw, a.shape().into(), a.strides().into()) };
            out.assign(&bytes.with_inner_ones(out.ndim() - a.ndim())?)
        }
        Nested::Scalars(a) if a.dtype().has_fields() => {
            require_record_cast(a.dtype(), out.dtype())?;
            out.assign(&a.with_inner_ones(out.ndim() - a.ndim())?)
        }
        Nested::Scalars(a) if becomes_time(a.dtype().num(), to) => store_each_time(out, a),
        Nested::Scalars(a)
            if a.dtype().num() == TypeNum::DateTime
                && matches!(to, TypeNum::String | TypeNum::Unicode) =>
        {
            store_dates_as_text(out, a)
        }
        Nested::Scalars(a) => out.assign(&a.with_inner_ones(out.ndim() - a.ndim())?),
        Nested::Values(a) => store_python(out, a),
        Nested::Int(v) => out.assign_operand(&Operand::Weak(WeakScalar::Int(v.clone()))),
        Nested::Object(_, content) => store_block(out, content),
        Nested::List(_) | Nested::Tuple(_) => unreachable!("not a block"),
    }
}

/// Do times of type `to` convert objects of the type `from` themselves
/// (`datetime_known_scalar_types`)? Other scalars go the way of arrays.
fn becomes_time(from: TypeNum, to: TypeNum) -> bool {
    let is_text = matches!(from, TypeNum::String | TypeNum::Unicode);
    to.is_datetime() && from == to || to == TypeNum::DateTime && is_text
}

/// Convert text or times one by one to times (`DATETIME_setitem`, `TIMEDELTA_setitem`). In
/// contrast to arrays, scalars have to follow the casting rule `same_kind`.
fn store_each_time(out: &NdArray, values: &NdArray) -> Result<()> {
    out.require_writeable("assignment destination")?;
    let dtype = out.dtype();
    let is_timedelta = dtype.num() == TypeNum::TimeDelta;
    let n = values.size();
    let repeat = out.size() / n.max(1);
    let with_nulls = text_with_nulls(values);
    for i in 0..n {
        let source = match &with_nulls {
            Some(text) => TimeSource::from_scalar(text),
            // SAFETY: an element of `values`.
            None => TimeSource::from_scalar(&unsafe { values.scalar_at(values.ptr_flat(i))? }),
        };
        let meta = Some(dtype.datetime_meta());
        let (value, _) = to_time(&source, is_timedelta, meta, Casting::SameKind)?;
        let value = if dtype.is_swapped() { value.swap_bytes() } else { value };
        for k in 0..repeat {
            // SAFETY: an element of `out`, which has 8 bytes.
            unsafe { i64::write(out.ptr_flat(i * repeat + k), value) };
        }
    }
    Ok(())
}

/// Store `str(date)` for each date, cut to the length of the elements. An array of dates is
/// not converted if they do not fit (`string_known_scalar_types`).
fn store_dates_as_text(out: &NdArray, dates: &NdArray) -> Result<()> {
    out.require_writeable("assignment destination")?;
    let repeat = out.size() / dates.size().max(1);
    for i in 0..dates.size() {
        let text = scalar_str(&dates.view_element(i).to_scalar()?)?;
        for k in 0..repeat {
            // SAFETY: an element of `out`, which has a string dtype.
            unsafe { store_ascii(&text, out.dtype(), out.ptr_flat(i * repeat + k)) };
        }
    }
    Ok(())
}

/// Write a block of [`Nested::Values`]: as an array where that makes no difference.
fn store_python(out: &NdArray, a: &NdArray) -> Result<()> {
    let (from, to) = (a.dtype().num(), out.dtype().num());
    if from.is_number() && !casts_like_python(a, to) {
        return store_numbers(out, a, false);
    }
    let is_text = from == TypeNum::Unicode || from == TypeNum::String;
    if let Some(fields) = out.dtype().fields() {
        return fields.iter().try_for_each(|field| store_python(&view_field(out, field)?, a));
    }
    if is_text && to.is_datetime() {
        return store_each_time(out, a);
    }
    if to == TypeNum::Void && from != TypeNum::String && a.size() > 0 {
        let name = if is_text { "str" } else { "bool" };
        crate::bail!(Type, "a bytes-like object is required, not '{name}'");
    }
    // `longdouble` is not converted by `float()`.
    let is_long = matches!(to, TypeNum::LongDouble | TypeNum::CLongDouble);
    if is_text && to.is_number() && !to.is_bool() && !is_long {
        return store_each(out, a, |text| parse_number(text, to));
    }
    if let Some(text) = text_with_nulls(a)
        && let Some(value) = keep_nulls(&text, to)?
    {
        return out.assign(&value);
    }
    let assign = || out.assign(&a.with_inner_ones(out.ndim() - a.ndim())?);
    match to.real_part() {
        // Of the elements stored one by one only an overflow is reported.
        TypeNum::Half | TypeNum::Float => {
            errstate::ignoring(FpFlags::UNDERFLOW | FpFlags::INVALID, assign)
        }
        _ => assign(),
    }
}

/// A single text that ends with null characters, which array elements lose.
fn text_with_nulls(a: &NdArray) -> Option<Scalar> {
    let num = a.dtype().num();
    if a.ndim() > 0 || !matches!(num, TypeNum::String | TypeNum::Unicode) {
        return None;
    }
    // SAFETY: the memory of the only element. `Nested::Values` are in native byte order.
    unsafe {
        let (start, size) = (a.data_ptr(), a.itemsize());
        if num == TypeNum::String {
            let text: Vec<u8> = (0..size).map(|i| u8::read(start.add(i))).collect();
            text.ends_with(&[0]).then_some(Scalar::Bytes(text))
        } else {
            let text: Vec<u32> = (0..size / 4).map(|i| u32::read(start.add(4 * i))).collect();
            text.ends_with(&[0]).then_some(Scalar::Str(text))
        }
    }
}

/// The element for text that ends with null characters, if the dtype takes them into
/// account.
fn keep_nulls(text: &Scalar, to: TypeNum) -> Result<Option<NdArray>> {
    let value = match to {
        TypeNum::Bool => Scalar::Bool(true),
        TypeNum::Object => Scalar::Object(runtime().from_scalar(text)?),
        TypeNum::VString => {
            let decoded: Option<String> = match text {
                Scalar::Str(v) => v.iter().map(|&c| char::from_u32(c)).collect(),
                Scalar::Bytes(v) => String::from_utf8(v.clone()).ok(),
                _ => None,
            };
            // The array conversion reports what cannot be decoded.
            let Some(text) = decoded else { return Ok(None) };
            Scalar::VString(Some(text))
        }
        _ => return Ok(None),
    };
    Ok(Some(NdArray::from_scalar(&value)))
}

/// `int(text)`, `float(text)` or `complex(text)`, whichever suits the type.
pub(crate) fn parse_number(text: &Scalar, to: TypeNum) -> Result<WeakScalar> {
    let to_chars = |v: &[u8]| v.iter().map(|&c| c as u32).collect::<Vec<_>>();
    Ok(match text {
        Scalar::Str(v) if to.is_integer() => WeakScalar::Int(pytext::int_from_str(v, 10)?.into()),
        Scalar::Str(v) if to.is_float() => WeakScalar::Float(pytext::float_from_str(v)?),
        Scalar::Str(v) => WeakScalar::Complex(pytext::complex_from_str(v)?),
        Scalar::Bytes(v) if to.is_integer() => {
            // White space and digits beyond ASCII are only known in `str`.
            let chars: &[u32] = if v.is_ascii() { &to_chars(v) } else { &[] };
            match pytext::int_from_str(chars, 10) {
                Ok(v) => WeakScalar::Int(v.into()),
                Err(e) if !e.message().starts_with("invalid literal") => return Err(e),
                Err(_) => {
                    let shown: String = pytext::repr_bytes(v).chars().take(200).collect();
                    crate::bail!(Value, "invalid literal for int() with base 10: {shown}")
                }
            }
        }
        Scalar::Bytes(v) if to.is_float() => WeakScalar::Float(pytext::float_from_bytes(v)?),
        Scalar::Bytes(v) => WeakScalar::Complex(match std::str::from_utf8(v) {
            Ok(v) => pytext::complex_from_str(&v.chars().map(u32::from).collect::<Vec<_>>())?,
            // The array conversion says where it is wrong.
            Err(_) => NdArray::from_scalar(text).astype(DType::C128)?.item()?,
        }),
        other => crate::bail!(Type, "{:?} is not text", other.dtype()),
    })
}

/// Does casting the array give the same as storing its elements as Python
/// numbers one by one?
fn casts_like_python(a: &NdArray, to: TypeNum) -> bool {
    let from = a.dtype().num();
    match from {
        // Only times treat the numbers 0 and 1 in another way.
        TypeNum::Bool => !to.is_datetime(),
        TypeNum::Double | TypeNum::CDouble => {
            to.is_complex() || from == TypeNum::Double && to.is_float()
        }
        // A detour over float64 can round twice.
        _ if to.is_float() || to.is_complex() => {
            from == TypeNum::Int || matches!(to.real_part(), TypeNum::Double | TypeNum::LongDouble)
        }
        _ if to.is_integer() => {
            let bits = 8 * to.itemsize() as u32;
            let (lo, hi) = match (to.is_unsigned(), bits) {
                (true, 64) => (0, i64::MAX),
                (true, _) => (0, (1i64 << bits) - 1),
                (false, _) => (i64::MIN >> (64 - bits), i64::MAX >> (64 - bits)),
            };
            let fits = |v: i64| lo <= v && v <= hi;
            match from {
                TypeNum::Int => a.iter::<i32>().is_ok_and(|mut it| it.all(|v| fits(v as i64))),
                _ => a.iter::<i64>().is_ok_and(|mut it| it.all(fits)),
            }
        }
        _ => false,
    }
}

/// `PyArray_Pack`: write `value` to the only element of `out`. The dimensions of
/// `out`, if there are any, are those of a subarray dtype.
fn pack(out: &NdArray, dtype: &DType, value: &Nested) -> Result<()> {
    if dtype.num() == TypeNum::Object {
        // A cast would lose the type.
        let object = to_object(value)?;
        // SAFETY: the only element, or the dimensions of `out` would be those of a subarray.
        unsafe { object.store(out.data_ptr()) };
        return Ok(());
    }
    let value = value.content();
    let is_list = match value {
        Nested::Tuple(items) if dtype.has_fields() => return store_tuple(out, dtype, items),
        Nested::List(_) | Nested::Tuple(_) => true,
        Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) => a.ndim() > 0,
        Nested::Int(_) | Nested::Object(..) => false,
    };
    if !is_list {
        return store_block(out, value);
    }
    match dtype.array_parts() {
        (base, sub) if !sub.is_empty() => {
            let opts = Order::C;
            let part = match value {
                Nested::Array(a) => a.clone(),
                value => build(value, Some(base), opts, sub.len(), true)?,
            };
            out.assign(&part)
        }
        _ => pack_list(out, dtype, value),
    }
}

/// `setitem` of a list or an array with dimensions, which only few dtypes take.
fn pack_list(out: &NdArray, dtype: &DType, value: &Nested) -> Result<()> {
    use TypeNum::*;
    const SEQUENCE: &str = "setting an array element with a sequence.";
    let array = if let Nested::Array(a) = value { Some(a) } else { None };
    if let Some(fields) = dtype.fields() {
        return match array {
            Some(a) if a.size() == 1 => out.assign(&a.view_element(0)),
            Some(_) => Err(Error::value(SEQUENCE)),
            None => fields.iter().try_for_each(|field| pack_field(out, field, value)),
        };
    }
    let list = if matches!(value, Nested::Tuple(_)) { "tuple" } else { "list" };
    let num = dtype.num();
    Err(match (num, array) {
        (Bool, None) => {
            let any = !matches!(value.list_len(), Some(0));
            return out.assign(&NdArray::from_elem(any));
        }
        (Bool, Some(a)) if a.size() == 1 => return out.assign(&a.view_element(0)),
        (Void, Some(a)) if !a.is_c_contiguous() => Error::value("ndarray is not C-contiguous"),
        (Void, Some(a)) => {
            let mut bytes = a.tobytes(Order::C)?;
            bytes.resize(dtype.itemsize(), 0);
            return out.assign(&NdArray::from_scalar(&Scalar::Bytes(bytes)));
        }
        (Void, None) => Error::type_(format!("a bytes-like object is required, not '{list}'")),
        // SAFETY: the only element of `out`. This is `str(value)` if the dtype allows it.
        (VString, _) => unsafe {
            return runtime().store(&to_object(value)?, dtype, out.data_ptr());
        },
        (String | Unicode, _) => Error::value(&SEQUENCE[..SEQUENCE.len() - 1]),
        (DateTime, _) => Error::value("Could not convert object to NumPy datetime"),
        (TimeDelta, _) => Error::value("Could not convert object to NumPy timedelta"),
        (_, None) if num.is_integer() => not_an_integer(list),
        (_, None) if num.is_complex() => Error::type_(format!("must be real number, not {list}")),
        (LongDouble, None) => Error::type_(format!(
            "float() argument must be a string or a real number, not '{list}'"
        )),
        (_, Some(_)) if num.is_complex() || num == LongDouble => {
            Error::type_("only 0-dimensional arrays can be converted to Python scalars")
        }
        _ => Error::value(SEQUENCE),
    })
}

/// The Python object for a value, with lists of lists. Arrays stay arrays, and NumPy scalars
/// keep their types.
fn to_object(value: &Nested) -> Result<ObjectRef> {
    let a = match value {
        Nested::Object(object, _) => return Ok(object.clone()),
        Nested::List(items) | Nested::Tuple(items) => {
            let items = items.iter().map(to_object).collect::<Result<_>>()?;
            return runtime().sequence(items, matches!(value, Nested::Tuple(_)));
        }
        Nested::Int(v) => return setitem::to_object(&WeakScalar::Int(v.clone())),
        Nested::Array(a) => return runtime().from_array(a),
        Nested::Scalars(a) | Nested::Values(a) => a,
    };
    if a.ndim() > 0 {
        let rows = 0..a.shape()[0];
        let items = rows.map(|i| to_object(&value.same_kind(row(a, i)?))).collect::<Result<_>>()?;
        return runtime().sequence(items, false);
    }
    let element = match text_with_nulls(a) {
        Some(text) => text,
        None => a.to_scalar()?,
    };
    match (element, value) {
        (Scalar::Object(v), _) => Ok(v),
        (v, Nested::Scalars(_)) => runtime().from_numpy_scalar(&v),
        (v, _) => runtime().from_scalar(&v),
    }
}

/// Assign the entries of a tuple to the fields of the only element of `out`.
fn store_tuple(out: &NdArray, dtype: &DType, items: &[Nested]) -> Result<()> {
    let fields = dtype.fields().unwrap_or_default();
    if items.len() != fields.len() {
        crate::bail!(
            Value,
            "could not assign tuple of length {} to structure with {} fields.",
            items.len(),
            fields.len()
        );
    }
    fields.iter().zip(items).try_for_each(|(field, item)| {
        let out = view_field(out, field)?;
        match item {
            Nested::Scalars(a) if a.ndim() == 0 => set_item(&out, &field.dtype, &a.to_scalar()?),
            Nested::Array(a) if a.ndim() == 0 => set_item_array(&out, &field.dtype, a),
            item => pack(&out, &field.dtype, item),
        }
    })
}

/// `setitem` of a NumPy scalar: this is how the entries of tuples are stored. [`pack`] would
/// convert it like an element of an array, but here only the functions of Python (`int()`,
/// `float()`, `str()`) do, which check the range of integers.
///
/// The dimensions of `out`, if there are any, are those of a subarray dtype.
pub(crate) fn set_item(out: &NdArray, dtype: &DType, value: &Scalar) -> Result<()> {
    let as_scalar = || pack(out, dtype, &Nested::Scalars(NdArray::from_scalar(value)));
    if matches!(value, Scalar::Void(_) | Scalar::Object(_)) {
        return as_scalar();
    }
    if let Some(fields) = dtype.fields() {
        return fields
            .iter()
            .try_for_each(|field| set_item(&view_field(out, field)?, &field.dtype, value));
    }
    let num = dtype.num();
    let time = matches!(value, Scalar::DateTime(..) | Scalar::TimeDelta(..));
    let text = matches!(value, Scalar::Str(_) | Scalar::Bytes(_));
    let number = match num {
        TypeNum::String | TypeNum::Unicode if time => {
            let text = crate::printing::scalar_str(value)?;
            let text = Scalar::Str(text.chars().map(u32::from).collect());
            return pack(out, dtype, &Nested::Values(NdArray::from_scalar(&text)));
        }
        _ if num.is_datetime() && !text => match value {
            Scalar::TimeDelta(..) if num == TypeNum::TimeDelta => return as_scalar(),
            Scalar::DateTime(..) if num == TypeNum::DateTime => return as_scalar(),
            _ if num == TypeNum::TimeDelta && value.num().is_integer() => weak_from_scalar(value)?,
            _ => return Err(not_a_time(num)),
        },
        _ if num.is_bool() || !num.is_number() || text => return as_scalar(),
        _ if time => ticks_of(value, if num.is_integer() { "int" } else { "float" })?,
        _ => match weak_from_scalar(value)? {
            number if num.is_complex() => number,
            number => real_number(number)?,
        },
    };
    // SAFETY: the only element of `out`: numbers and times are no subarrays.
    unsafe { store_weak(&number, dtype, out.data_ptr()) }
}

/// [`set_item`] of an array without dimensions, which only times do not take.
pub(crate) fn set_item_array(out: &NdArray, dtype: &DType, value: &NdArray) -> Result<()> {
    let num = dtype.num();
    if num.is_datetime() && value.dtype().num() != num {
        return Err(not_a_time(num));
    }
    pack(out, dtype, &Nested::Array(value.clone()))
}

fn not_a_time(num: TypeNum) -> Error {
    let what = if num == TypeNum::TimeDelta { "timedelta" } else { "datetime" };
    Error::value(format!("Could not convert object to NumPy {what}"))
}

/// [`pack`] for a field of the only element of `out`.
fn pack_field(out: &NdArray, field: &Field, value: &Nested) -> Result<()> {
    pack(&view_field(out, field)?, &field.dtype, value)
}

/// View of a field of all elements. The dimensions of a subarray come last.
fn view_field(a: &NdArray, field: &Field) -> Result<NdArray> {
    let (base, sub) = field.dtype.array_parts();
    let shape = with_subarray(a.shape(), &sub)?;
    checked_nbytes(&shape, base.itemsize())?;
    let mut strides = Strides::from_slice(a.strides());
    strides.extend(c_strides(&sub, base.itemsize()));
    let data = a.data_ptr().wrapping_add(field.offset);
    // SAFETY: a field of the elements, whose subarray is C contiguous.
    Ok(unsafe { a.view_raw(data, base.clone(), shape, strides) })
}

/// Convert numbers one after the other like Python objects. `typed` ones are NumPy
/// scalars.
fn store_numbers(out: &NdArray, numbers: &NdArray, typed: bool) -> Result<()> {
    store_each(out, numbers, |number| {
        let value = weak_from_scalar(number)?;
        if typed { real_number(value) } else { Ok(value) }
    })
}

/// Convert the elements of `values` to Python numbers and store these one after the
/// other. `out` may have more dimensions at the end, along which they are repeated.
fn store_each(
    out: &NdArray,
    values: &NdArray,
    number: impl Fn(&Scalar) -> Result<WeakScalar>,
) -> Result<()> {
    out.require_writeable("assignment destination")?;
    let n = values.size();
    if n == 0 {
        return Ok(());
    }
    let repeat = out.size() / n;
    let with_nulls = text_with_nulls(values);
    for i in 0..n {
        let value = match &with_nulls {
            Some(text) => number(text)?,
            // SAFETY: an element of `values`.
            None => number(&unsafe { values.scalar_at(values.ptr_flat(i))? })?,
        };
        for k in 0..repeat {
            // SAFETY: an element of `out`.
            unsafe { store_weak(&value, out.dtype(), out.ptr_flat(i * repeat + k))? };
        }
    }
    Ok(())
}

/// The value of a NumPy scalar for `int()` and `float()`: complex ones have these in
/// contrast to Python's complex numbers.
pub(super) fn real_number(value: WeakScalar) -> Result<WeakScalar> {
    let WeakScalar::Complex(v) = value else { return Ok(value) };
    warnings::warn(
        Category::Complex,
        "Casting complex values to real discards the imaginary part",
    )?;
    Ok(WeakScalar::Float(v.re))
}

/// Signed integers take NumPy scalars by their `int()`. A time has one if its unit
/// gives it no equivalent in the `datetime` module.
fn store_times(out: &NdArray, times: &NdArray) -> Result<()> {
    let numbers = NdArray::zeros(times.shape(), DType::I64)?;
    for i in 0..times.size() {
        let WeakScalar::Int(item) = ticks_of(&times.view_element(i).to_scalar()?, "int")? else {
            unreachable!("ticks are integers");
        };
        // SAFETY: an element of the new array.
        unsafe { i64::write(numbers.ptr_flat(i), item.as_i64().expect("ticks have 64 bits")) };
    }
    store_numbers(out, &numbers, true)
}

/// `int(value)` or `float(value)` of a time, where `function` is the name of either.
fn ticks_of(value: &Scalar, function: &str) -> Result<WeakScalar> {
    let name = match value {
        Scalar::DateTime(v, meta) => match datetime_item(*v, *meta)? {
            DateTimeItem::Int(v) => return Ok(WeakScalar::Int(v.into())),
            DateTimeItem::None => "NoneType",
            DateTimeItem::Date(_) => "datetime.date",
            DateTimeItem::DateTime(_) => "datetime.datetime",
        },
        Scalar::TimeDelta(v, meta) => match timedelta_item(*v, *meta)? {
            TimeDeltaItem::Int(v) => return Ok(WeakScalar::Int(v.into())),
            TimeDeltaItem::None => "NoneType",
            TimeDeltaItem::Delta(_) => "datetime.timedelta",
        },
        other => crate::bail!(Type, "{:?} is not a time", other.dtype()),
    };
    Err(if function == "int" {
        not_an_integer(name)
    } else {
        Error::type_(format!("float() argument must be a string or a real number, not '{name}'"))
    })
}

fn not_an_integer(python_type: &str) -> Error {
    Error::type_(format!(
        "int() argument must be a string, a bytes-like object or a real number, not \
         '{python_type}'"
    ))
}

/// Fails if elements with fields have no conversion to `to` at all.
pub(super) fn require_record_cast(from: &DType, to: &DType) -> Result<()> {
    match cast::cast_info(from, to)? {
        Some(_) => Ok(()),
        None => Err(Error::type_(format!("Cannot cast array data from {from:?} to {to:?}."))),
    }
}

/// The Python number of a numeric scalar.
pub(crate) fn weak_from_scalar(value: &Scalar) -> Result<WeakScalar> {
    use Scalar::*;
    Ok(match value {
        Bool(v) => WeakScalar::Int((*v as i64).into()),
        I8(v) => WeakScalar::Int((*v).into()),
        U8(v) => WeakScalar::Int((*v).into()),
        I16(v) => WeakScalar::Int((*v).into()),
        U16(v) => WeakScalar::Int((*v).into()),
        I32(v) => WeakScalar::Int((*v).into()),
        U32(v) => WeakScalar::Int((*v).into()),
        I64(v) | LongLong(v) => WeakScalar::Int((*v).into()),
        U64(v) | ULongLong(v) => WeakScalar::Int((*v).into()),
        F16(v) => WeakScalar::Float(v.to_f64()),
        F32(v) => WeakScalar::Float(*v as f64),
        F64(v) | LongDouble(v) => WeakScalar::Float(*v),
        C64(v) => WeakScalar::Complex(c128::new(v.re as f64, v.im as f64)),
        C128(v) | CLongDouble(v) => WeakScalar::Complex(*v),
        _ => crate::bail!(Type, "{:?} is not a number", value.dtype()),
    })
}
