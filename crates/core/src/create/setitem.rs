//! Storing Python numbers in array elements: the `setitem` functions of
//! `arraytypes.c.src`, `datetime.c` and `stringdtype/dtype.c` for `int`, `float`
//! and `complex`.

use num_bigint::BigInt;
use num_traits::FromPrimitive;

use crate::array::NdArray;
use crate::cast::{self, CastOpts};
use crate::dtype::{DType, DateTimeUnit, ExtKind, NaKind, TypeNum};
use crate::element::{Complex, Element, c64, c128, f16};
use crate::error::{Error, Result};
use crate::errstate;
use crate::object::{BinOp, ObjectRef, runtime};
use crate::operand::WeakScalar;
use crate::pyint::PyInt;
use crate::pytext;
use crate::scalar::Scalar;
use crate::strings::vstring;
use crate::warnings::{self, Category};
use rustynumpy_math::fpe::FpFlags;
use rustynumpy_math::half;

/// See [`WeakScalar::to_array`].
pub(crate) fn weak_to_array(value: &WeakScalar, dtype: &DType) -> Result<NdArray> {
    // Most calls ask for the natural dtype of the number.
    match (value, dtype.num()) {
        (WeakScalar::Float(v), TypeNum::Double) if dtype.is_native() => {
            return Ok(NdArray::from_elem(*v));
        }
        (WeakScalar::Complex(v), TypeNum::CDouble) if dtype.is_native() => {
            return Ok(NdArray::from_elem(*v));
        }
        (WeakScalar::Int(v), TypeNum::Long) if dtype.is_native() => {
            if let Some(v) = v.as_i64() {
                return Ok(NdArray::from_elem(v));
            }
        }
        _ => {}
    }
    let out = NdArray::zeros((), dtype)?;
    // A subarray dtype has become dimensions of `out`.
    let item = out.itemsize();
    for i in 0..out.size() {
        unsafe { store_weak(value, out.dtype(), out.data_ptr().add(i * item))? };
    }
    Ok(out)
}

/// `element[()] = value`
///
/// # Safety
/// `dst` must hold an initialised element of `dtype`.
pub(crate) unsafe fn store_weak(value: &WeakScalar, dtype: &DType, dst: *mut u8) -> Result<()> {
    use TypeNum::*;
    let num = dtype.num();
    unsafe {
        match num {
            Bool => {
                bool::write(
                    dst,
                    match value {
                        WeakScalar::Int(v) => !v.is_zero(),
                        WeakScalar::Float(v) => *v != 0.0,
                        WeakScalar::Complex(v) => v.re != 0.0 || v.im != 0.0,
                    },
                );
            }
            n if n.is_integer() => {
                let v = to_integer(value, n)?;
                match n.itemsize() {
                    1 => u8::write(dst, v as u8),
                    2 => u16::write(dst, v as u16),
                    4 => u32::write(dst, v as u32),
                    _ => u64::write(dst, v),
                }
            }
            Half => {
                let v = to_float(value)?;
                let h = half::from_f64(v);
                report_overflow(h.is_infinite() && v.is_finite())?;
                f16::write(dst, h);
            }
            Float => {
                let v = to_float(value)?;
                report_overflow((v as f32).is_infinite() && v.is_finite())?;
                f32::write(dst, v as f32);
            }
            Double => f64::write(dst, to_float(value)?),
            LongDouble => f64::write(
                dst,
                match value {
                    WeakScalar::Int(v) => match v.to_f64() {
                        Ok(v) => v,
                        Err(_) => {
                            warnings::warn(
                                Category::Runtime,
                                "overflow encountered in conversion from python long",
                            )?;
                            if v.is_negative() { f64::NEG_INFINITY } else { f64::INFINITY }
                        }
                    },
                    _ => to_float(value)?,
                },
            ),
            CFloat => {
                let v = to_complex(value)?;
                let r: c64 = Complex::new(v.re as f32, v.im as f32);
                let over = |a: f64, b: f32| a.is_finite() && b.is_infinite();
                report_overflow(over(v.re, r.re) || over(v.im, r.im))?;
                c64::write(dst, r);
            }
            CDouble | CLongDouble => c128::write(dst, to_complex(value)?),
            Object => {
                to_object(value)?.store(dst);
                return Ok(());
            }
            String | Unicode => {
                store_ascii(&number_text(value), dtype, dst);
                return Ok(());
            }
            VString => {
                let params = dtype.vstring_params();
                if let (WeakScalar::Float(v), Some(na)) = (value, &params.na)
                    && v.is_nan()
                    && na.kind == NaKind::Nan
                {
                    vstring::set(dst, None);
                    return Ok(());
                }
                if params.no_coerce {
                    crate::bail!(
                        Value,
                        "StringDType only allows string data when string coercion is disabled."
                    );
                }
                vstring::set(dst, Some(&number_text(value)));
                return Ok(());
            }
            DateTime | TimeDelta => i64::write(dst, to_ticks(value, dtype)?),
            User => return cast_natural(value, dtype, dst),
            _ => match dtype.ext_kind() {
                ExtKind::Struct { fields, .. } => {
                    for f in fields {
                        store_weak(value, &f.dtype, dst.add(f.offset))?;
                    }
                    return Ok(());
                }
                ExtKind::SubArray { base, shape } => {
                    let n: usize = shape.iter().product();
                    for i in 0..n {
                        store_weak(value, base, dst.add(i * base.itemsize()))?;
                    }
                    return Ok(());
                }
                _ => {
                    let name = python_type(value);
                    crate::bail!(Type, "a bytes-like object is required, not '{name}'");
                }
            },
        }
        if dtype.is_swapped() {
            swap_bytes(dst, dtype);
        }
    }
    Ok(())
}

/// `str(value)`
pub(crate) fn number_text(value: &WeakScalar) -> String {
    match value {
        WeakScalar::Int(v) => v.to_string(),
        WeakScalar::Float(v) => pytext::repr_f64(*v),
        WeakScalar::Complex(v) => pytext::repr_complex(v.re, v.im),
    }
}

/// Name of the Python type of a number.
pub(crate) fn python_type(value: &WeakScalar) -> &'static str {
    match value {
        WeakScalar::Int(_) => "int",
        WeakScalar::Float(_) => "float",
        WeakScalar::Complex(_) => "complex",
    }
}

fn report_overflow(happened: bool) -> Result<()> {
    if happened { errstate::report("cast", FpFlags::OVERFLOW) } else { Ok(()) }
}

/// Reverse the bytes of one element, or of each part of a complex number and
/// each character of a string.
///
/// # Safety
/// `ptr` must hold an element of `dtype`, which has a byte order.
pub(crate) unsafe fn swap_bytes(ptr: *mut u8, dtype: &DType) {
    let size = dtype.itemsize();
    let unit = match dtype.num() {
        TypeNum::Unicode => 4,
        n if n.is_complex() => size / 2,
        _ => size,
    };
    for part in 0..size / unit.max(1) {
        for i in 0..unit / 2 {
            unsafe { ptr.add(part * unit + i).swap(ptr.add(part * unit + unit - 1 - i)) };
        }
    }
}

/// Bits of the number as an integer of type `num`, after NumPy's range checks.
fn to_integer(value: &WeakScalar, num: TypeNum) -> Result<u64> {
    let truncated;
    let v = match value {
        WeakScalar::Int(v) => v,
        WeakScalar::Float(v) => {
            truncated = truncate(*v)?;
            &truncated
        }
        WeakScalar::Complex(_) => crate::bail!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not 'complex'"
        ),
    };
    let out_of_bounds = || {
        Error::overflow(format!("Python integer {v} out of bounds for {}", num.canonical().name()))
    };
    let wide = matches!(num, TypeNum::UInt | TypeNum::ULong | TypeNum::ULongLong);
    if wide && let Some(v) = v.as_u64() {
        return if num == TypeNum::UInt && v > u32::MAX as u64 {
            Err(out_of_bounds())
        } else {
            Ok(v)
        };
    }
    let Some(small) = v.as_i64() else {
        return Err(Error::overflow(match num {
            TypeNum::LongLong | TypeNum::ULongLong => "int too big to convert",
            _ => "Python int too large to convert to C long",
        }));
    };
    let bits = 8 * num.itemsize() as u32;
    let fits = if num.is_unsigned() {
        !wide && small >= 0 && small < 1 << bits
    } else {
        bits == 64 || (-1i64 << (bits - 1)..1i64 << (bits - 1)).contains(&small)
    };
    if fits { Ok(small as u64) } else { Err(out_of_bounds()) }
}

/// `int(v)`
pub(crate) fn truncate(v: f64) -> Result<PyInt> {
    if v.is_nan() {
        crate::bail!(Value, "cannot convert float NaN to integer");
    }
    if v.is_infinite() {
        crate::bail!(Overflow, "cannot convert float infinity to integer");
    }
    if v.abs() < 9e18 {
        return Ok((v as i64).into());
    }
    Ok(BigInt::from_f64(v).expect("a finite number").into())
}

/// `float(value)`
pub(crate) fn to_float(value: &WeakScalar) -> Result<f64> {
    match value {
        WeakScalar::Int(v) => v.to_f64(),
        WeakScalar::Float(v) => Ok(*v),
        WeakScalar::Complex(_) => {
            crate::bail!(Type, "float() argument must be a string or a real number, not 'complex'")
        }
    }
}

/// `complex(value)`
pub(crate) fn to_complex(value: &WeakScalar) -> Result<c128> {
    match value {
        WeakScalar::Complex(v) => Ok(*v),
        real => Ok(Complex::new(to_float(real)?, 0.0)),
    }
}

/// The Python object with this value.
pub(crate) fn to_object(value: &WeakScalar) -> Result<ObjectRef> {
    let rt = runtime();
    match value {
        WeakScalar::Float(v) => rt.from_scalar(&Scalar::F64(*v)),
        WeakScalar::Complex(v) => rt.from_scalar(&Scalar::C128(*v)),
        WeakScalar::Int(v) => {
            if let Some(v) = v.as_i64() {
                return rt.from_scalar(&Scalar::I64(v));
            }
            if let Some(v) = v.as_u64() {
                return rt.from_scalar(&Scalar::U64(v));
            }
            // Put larger numbers together from digits in base 2**32.
            let (sign, digits) = v.to_bigint().to_u32_digits();
            let int = |v: i64| rt.from_scalar(&Scalar::I64(v));
            let (base, mut sum) = (int(1 << 32)?, int(0)?);
            for &d in digits.iter().rev() {
                sum = rt.binary(BinOp::Mul, &sum, &base)?;
                sum = rt.binary(BinOp::Add, &sum, &int(d as i64)?)?;
            }
            if sign == num_bigint::Sign::Minus {
                sum = rt.binary(BinOp::Sub, &int(0)?, &sum)?;
            }
            Ok(sum)
        }
    }
}

/// `convert_pyobject_to_datetime` and `convert_pyobject_to_timedelta`
pub(crate) fn to_ticks(value: &WeakScalar, dtype: &DType) -> Result<i64> {
    let is_delta = dtype.num() == TypeNum::TimeDelta;
    let WeakScalar::Int(v) = value else {
        let what = if is_delta { "timedelta" } else { "datetime" };
        crate::bail!(Value, "Could not convert object to NumPy {what}");
    };
    let generic = dtype.datetime_meta().base == DateTimeUnit::Generic;
    if generic && !is_delta {
        crate::bail!(Value, "Converting an integer to a NumPy datetime requires a specified unit");
    }
    let v = v.as_i64().ok_or_else(|| Error::overflow("int too big to convert"))?;
    if generic {
        warnings::warn(
            Category::Deprecation,
            "The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in \
             the future. This includes implicit conversion of bare integers (e.g. `+ 1`). \
             Please use a specific unit instead.",
        )?;
    }
    Ok(v)
}

/// Store ASCII text in a string element, cutting off what does not fit.
///
/// # Safety
/// `dst` must hold an element of `dtype`, which is `S` or `U`.
pub(super) unsafe fn store_ascii(text: &str, dtype: &DType, dst: *mut u8) {
    let size = dtype.itemsize();
    unsafe {
        dst.write_bytes(0, size);
        if dtype.num() == TypeNum::String {
            dst.copy_from_nonoverlapping(text.as_ptr(), text.len().min(size));
        } else {
            for (i, b) in text.bytes().take(size / 4).enumerate() {
                let c = if dtype.is_swapped() { (b as u32).swap_bytes() } else { b as u32 };
                u32::write(dst.add(4 * i), c);
            }
        }
    }
}

/// Convert through the array dtype a number has by itself.
unsafe fn cast_natural(value: &WeakScalar, dtype: &DType, dst: *mut u8) -> Result<()> {
    let from = weak_to_array(value, &value.discovered_dtype())?;
    let kernel = cast::get_cast(from.dtype(), dtype, CastOpts::default())?;
    kernel.checked(|| unsafe { kernel.call(from.data_ptr(), 0, dst, 0, 1) })
}
