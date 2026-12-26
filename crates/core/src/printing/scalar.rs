//! `str`, `repr` and `format` of NumPy's scalars (`_core/src/multiarray/scalartypes.c.src`,
//! `_void_scalar_to_string` of `_core/arrayprint.py`).

use std::cell::RefCell;
use std::fmt;

use num_bigint::BigInt;

use super::element::{ElementFormat, ElementOptions, Elements, vstring_repr};
use super::number::{TextKind, write_number};
use super::options::{Legacy, current, legacy_mode};
use super::python::item_text;
use crate::array::NdArray;
use crate::datetime::calendar::{DateTimeFields, NAT};
use crate::datetime::iso::{IsoOptions, make_iso_8601_datetime};
use crate::dtype::{DTypeClass, DateTimeMeta, DateTimeUnit, ScalarType, TypeNum};
use crate::err;
use crate::error::{Error, Result};
use crate::object::{self, ObjectRef};
use crate::pytext::{self, FormatArg};
use crate::scalar::Scalar;

/// `str(x)`
///
/// Fails for texts with surrogates, which a `String` cannot hold, and where Python code that
/// belongs to an object or a user-defined dtype fails. A missing value of a `StringDType` does
/// not know its missing-value object and counts as `None` here.
///
/// ```
/// use rustynumpy_core::printing::{scalar_repr, scalar_str};
/// use rustynumpy_core::Scalar;
///
/// assert_eq!(scalar_str(&Scalar::F32(0.1)).unwrap(), "0.1");
/// assert_eq!(scalar_repr(&Scalar::F32(0.1)).unwrap(), "np.float32(0.1)");
/// ```
pub fn scalar_str(x: &Scalar) -> Result<String> {
    scalar_text(x, TextKind::Str, legacy_mode()?)
}

/// `repr(x)`, with the limits of [`scalar_str`].
pub fn scalar_repr(x: &Scalar) -> Result<String> {
    scalar_text(x, TextKind::Repr, legacy_mode()?)
}

/// `str(x)` or `repr(x)`
pub(super) fn scalar_text(x: &Scalar, kind: TextKind, legacy: Legacy) -> Result<String> {
    let repr = kind == TextKind::Repr;
    // Since version 2, the `repr` names the type.
    let typed = repr && legacy > Legacy::V1_25;
    let wrap = |name: &str, text: String| match typed {
        true => format!("np.{name}({text})"),
        false => text,
    };
    match x {
        Scalar::Bool(v) if typed => Ok(if *v { "np.True_" } else { "np.False_" }.to_owned()),
        Scalar::Bytes(v) => {
            let end = v.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
            Ok(wrap("bytes_", pytext::repr_bytes(&v[..end])))
        }
        Scalar::Str(v) => {
            let end = v.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
            match repr {
                true => Ok(wrap("str_", pytext::repr_str(&v[..end]))),
                false => pytext::format_spec(&FormatArg::Str(&v[..end]), ""),
            }
        }
        Scalar::VString(None) => Ok("None".to_owned()),
        Scalar::VString(Some(v)) if repr => {
            Ok(pytext::repr_str(&v.chars().map(u32::from).collect::<Vec<_>>()))
        }
        Scalar::VString(Some(v)) => Ok(v.clone()),
        Scalar::DateTime(v, meta) => datetime_text(*v, *meta, kind, legacy),
        Scalar::TimeDelta(v, meta) => Ok(timedelta_text(*v, *meta, kind, legacy)),
        Scalar::Void(v) => void_text(v, kind),
        Scalar::Object(o) => object_text(o, kind),
        _ => {
            let number = x.number_to_array().expect("all other scalars are numbers");
            // SAFETY: a native array of one number.
            Ok(unsafe { number_text(x.num(), number.data_ptr(), kind, legacy) })
        }
    }
}

/// `str(x)` or, with `repr`, `repr(x)` of the number at an address, for the Python extension, where
/// it is quicker than [`scalar_str`] and [`scalar_repr`].
///
/// # Safety
/// `at` must be the address of a number or a `bool` of type `num` in native byte order.
pub unsafe fn scalar_text_at(num: TypeNum, at: *const u8, repr: bool, legacy: Legacy) -> String {
    let kind = if repr { TextKind::Repr } else { TextKind::Str };
    // SAFETY: passed on.
    unsafe { number_text(num, at, kind, legacy) }
}

/// # Safety
/// As for [`scalar_text_at`].
unsafe fn number_text(num: TypeNum, at: *const u8, kind: TextKind, legacy: Legacy) -> String {
    let typed = kind == TextKind::Repr && legacy > Legacy::V1_25;
    // Room for the longest name and most numbers.
    let mut text = String::with_capacity(48);
    if num == TypeNum::Bool && typed {
        // SAFETY: the caller promises a `bool`, which is not zero if it is true.
        text.push_str(if unsafe { *at } != 0 { "np.True_" } else { "np.False_" });
        return text;
    }
    let quoted = matches!(num, TypeNum::LongDouble | TypeNum::CLongDouble);
    if typed {
        text.push_str("np.");
        text.push_str(match num {
            TypeNum::LongDouble => "longdouble",
            TypeNum::CLongDouble => "clongdouble",
            // Integers are named after their size.
            TypeNum::Long | TypeNum::LongLong => "int64",
            TypeNum::ULong | TypeNum::ULongLong => "uint64",
            _ => num.name(),
        });
        text.push_str(if quoted { "('" } else { "(" });
    }
    let start = text.len();
    // SAFETY: passed on.
    unsafe { write_number(&mut text, num, at, legacy, kind) };
    if typed {
        // Complex numbers have parentheses of their own.
        if num.is_complex() && text[start..].starts_with('(') {
            text.pop();
            text.remove(start);
        }
        text.push_str(if quoted { "')" } else { ")" });
    }
    text
}

/// Where the names of the time types come from in a `repr`.
fn module(legacy: Legacy) -> &'static str {
    if legacy > Legacy::V1_25 { "np" } else { "numpy" }
}

fn datetime_text(v: i64, meta: DateTimeMeta, kind: TextKind, legacy: Legacy) -> Result<String> {
    let options = IsoOptions { unit: Some(meta.base), ..IsoOptions::default() };
    let iso = make_iso_8601_datetime(&DateTimeFields::from_value(v, meta)?, &options)?;
    if kind == TextKind::Str {
        return Ok(iso);
    }
    // Usually the text says what the unit is.
    let implied = match meta.base {
        DateTimeUnit::Generic => true,
        DateTimeUnit::H => false,
        _ => meta.num == 1,
    };
    let unit = match implied && v != NAT {
        true => String::new(),
        false => format!(",'{}'", meta.metastr(true)),
    };
    Ok(format!("{}.datetime64('{iso}'{unit})", module(legacy)))
}

fn timedelta_text(v: i64, meta: DateTimeMeta, kind: TextKind, legacy: Legacy) -> String {
    if kind == TextKind::Repr {
        let value = if v == NAT { "'NaT'".to_owned() } else { v.to_string() };
        let unit = match meta.base {
            DateTimeUnit::Generic => String::new(),
            _ => format!(",'{}'", meta.metastr(true)),
        };
        return format!("{}.timedelta64({value}{unit})", module(legacy));
    }
    if v == NAT {
        return "NaT".to_owned();
    }
    let unit = match meta.base {
        DateTimeUnit::Y => "years",
        DateTimeUnit::M => "months",
        DateTimeUnit::W => "weeks",
        DateTimeUnit::D => "days",
        DateTimeUnit::H => "hours",
        DateTimeUnit::Min => "minutes",
        DateTimeUnit::S => "seconds",
        DateTimeUnit::Ms => "milliseconds",
        DateTimeUnit::Us => "microseconds",
        DateTimeUnit::Ns => "nanoseconds",
        DateTimeUnit::Ps => "picoseconds",
        DateTimeUnit::Fs => "femtoseconds",
        DateTimeUnit::As => "attoseconds",
        DateTimeUnit::Generic => "generic time units",
    };
    format!("{} {unit}", v.wrapping_mul(meta.num.into()))
}

/// `str` or `repr` of an object.
pub(super) fn object_text(o: &ObjectRef, kind: TextKind) -> Result<String> {
    match kind {
        TextKind::Str => object::runtime().str(o),
        TextKind::Repr => object::runtime().repr(o),
    }
}

/// `str` or `repr` of a void element, given as an array without axes.
pub(super) fn void_text(v: &NdArray, kind: TextKind) -> Result<String> {
    let dtype = v.dtype();
    if let DTypeClass::User(u) = dtype.class() {
        // SAFETY: the only element of the array.
        return unsafe {
            match kind {
                TextKind::Str => u.get().element_str(dtype, v.data_ptr()),
                TextKind::Repr => u.get().element_repr(dtype, v.data_ptr()),
            }
        };
    }
    let options = current()?;
    let old = options.legacy <= Legacy::V1_25;
    if dtype.is_record() && options.legacy <= Legacy::V1_13 {
        return item_text(v, TextKind::Str);
    }
    if !dtype.has_fields() {
        // SAFETY: the bytes of the element.
        let bytes = unsafe { std::slice::from_raw_parts(v.data_ptr(), v.itemsize()) };
        let hex: String = bytes.iter().map(|b| format!("\\x{b:02X}")).collect();
        return Ok(match (kind, old) {
            (TextKind::Str, _) => format!("b'{hex}'"),
            (TextKind::Repr, true) => format!("void(b'{hex}')"),
            (TextKind::Repr, false) => format!("np.void(b'{hex}')"),
        });
    }
    let mut element = ElementOptions::new(&options);
    element.plain_floats = !old;
    let format = ElementFormat::for_fields(&Elements::all(v), &element)?;
    let mut text = String::new();
    // SAFETY: the element the format was made for.
    unsafe { format.write(&mut text, v.data_ptr())? };
    if old || kind == TextKind::Str {
        return Ok(text);
    }
    let class = match dtype.scalar_type() {
        None => "np.void".to_owned(),
        Some(ScalarType::Record) => "np.record".to_owned(),
        Some(ScalarType::Other { module, name, .. }) => {
            format!("{}.{name}", module.replace("numpy", "np"))
        }
    };
    Ok(format!("{class}({text}, dtype={})", dtype.with_scalar_type(None)))
}

thread_local! {
    /// The objects whose text is being made.
    static ACTIVE: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Text of the only element of `a`, as `str(a)` shows it. Bytes have quotes.
pub(super) fn text_of(a: &NdArray, kind: TextKind) -> Result<String> {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            ACTIVE.with_borrow_mut(|active| active.pop());
        }
    }
    let item = a.to_scalar()?;
    let legacy = legacy_mode()?;
    match &item {
        // Without this, an array that contains itself would never end.
        Scalar::Object(o) if kind == TextKind::Str => {
            let key = o.as_raw() as usize;
            if key != 0 {
                if ACTIVE.with_borrow(|active| active.contains(&key)) {
                    return Ok("...".to_owned());
                }
                ACTIVE.with_borrow_mut(|active| active.push(key));
                let _pop = Pop;
                return object_text(o, kind);
            }
            object_text(o, kind)
        }
        Scalar::Bytes(_) if kind == TextKind::Str => scalar_text(&item, TextKind::Repr, legacy),
        Scalar::VString(v) => match (kind, &a.dtype().vstring_params().na) {
            (TextKind::Repr, _) => Ok(vstring_repr(a.dtype(), v.as_deref())),
            (TextKind::Str, Some(na)) if v.is_none() => Ok(na.name.clone()),
            _ => Ok(v.clone().unwrap_or_default()),
        },
        _ => scalar_text(&item, kind, legacy),
    }
}

/// `format(x, spec)`: numbers are formatted like Python's `bool`, `int`, `float` and
/// `complex`, everything else like its `str`.
///
/// ```
/// use rustynumpy_core::printing::scalar_format;
/// use rustynumpy_core::Scalar;
///
/// assert_eq!(scalar_format(&Scalar::I32(42), "#06x").unwrap(), "0x002a");
/// assert_eq!(scalar_format(&Scalar::F64(2.5), "8.2f").unwrap(), "    2.50");
/// ```
pub fn scalar_format(x: &Scalar, spec: &str) -> Result<String> {
    let float = |v: f64| pytext::format_spec(&FormatArg::Float(v), spec);
    let int = |v: i128| pytext::format_spec(&FormatArg::Int(BigInt::from(v)), spec);
    match x {
        Scalar::Bool(v) => pytext::format_spec(&FormatArg::Bool(*v), spec),
        Scalar::I8(v) => int((*v).into()),
        Scalar::U8(v) => int((*v).into()),
        Scalar::I16(v) => int((*v).into()),
        Scalar::U16(v) => int((*v).into()),
        Scalar::I32(v) => int((*v).into()),
        Scalar::U32(v) => int((*v).into()),
        Scalar::I64(v) | Scalar::LongLong(v) => int((*v).into()),
        Scalar::U64(v) | Scalar::ULongLong(v) => int((*v).into()),
        Scalar::F16(v) => float(v.to_f64()),
        Scalar::F32(v) => float((*v).into()),
        Scalar::F64(v) | Scalar::LongDouble(v) => float(*v),
        Scalar::C64(v) => {
            let v = crate::element::c128::new(v.re.into(), v.im.into());
            pytext::format_spec(&FormatArg::Complex(v), spec)
        }
        Scalar::C128(v) | Scalar::CLongDouble(v) => {
            pytext::format_spec(&FormatArg::Complex(*v), spec)
        }
        Scalar::Str(v) => pytext::format_spec(&FormatArg::Str(v), spec).map_err(|e| {
            // Python's `str` tells the name of the subclass.
            Error::new(e.kind(), e.message().replace("of type 'str'", "of type 'numpy.str_'"))
        }),
        Scalar::Object(o) => {
            let runtime = object::runtime();
            let spec = runtime.from_scalar(&Scalar::Str(spec.chars().map(u32::from).collect()))?;
            match runtime.call_method(o, "__format__", &[&spec])? {
                object::MethodCall::Returned(text) => runtime.str(&text),
                object::MethodCall::NoAttribute(e) => Err(e),
                object::MethodCall::NotCallable(name) => {
                    Err(err!(Type, "'{name}' object is not callable"))
                }
            }
        }
        _ => {
            let text: Vec<u32> = scalar_str(x)?.chars().map(u32::from).collect();
            pytext::format_spec(&FormatArg::Str(&text), spec)
        }
    }
}

/// Write a text, or what went wrong with it, because these traits must not fail.
pub(crate) fn write_or_error(f: &mut fmt::Formatter<'_>, text: Result<String>) -> fmt::Result {
    match text {
        Ok(text) => f.pad(&text),
        Err(e) => write!(f, "<unprintable: {e}>"),
    }
}

/// `str(x)`; see [`scalar_str`]. Errors become part of the text.
impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, scalar_str(self))
    }
}

/// `repr(x)`; see [`scalar_repr`]. Errors become part of the text.
impl fmt::Debug for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, scalar_repr(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::create::ones;
    use crate::dtype::DType;

    #[test]
    fn text_of_numbers_at_any_address() {
        use TypeNum::*;
        for num in [
            Bool,
            Byte,
            UByte,
            Short,
            UShort,
            Int,
            UInt,
            Long,
            ULong,
            LongLong,
            ULongLong,
            Half,
            Float,
            Double,
            LongDouble,
            CFloat,
            CDouble,
            CLongDouble,
        ] {
            let number = ones((), DType::builtin(num)).unwrap();
            // One byte behind an address that is aligned for every type.
            let mut memory = [0u64; 5];
            let at = unsafe { memory.as_mut_ptr().cast::<u8>().add(1) };
            unsafe { at.copy_from_nonoverlapping(number.data_ptr(), number.itemsize()) };
            let x = number.to_scalar().unwrap();
            for (repr, want) in [(false, scalar_str(&x)), (true, scalar_repr(&x))] {
                let text = unsafe { scalar_text_at(num, at, repr, Legacy::Off) };
                assert_eq!(text, want.unwrap(), "{num:?}");
            }
        }
    }
}
