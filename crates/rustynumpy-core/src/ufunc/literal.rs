//! Python's `int`, `float` and `complex` as operands.
//!
//! Such a scalar adapts to the dtypes it is combined with (NEP 50): it takes part
//! in promotion as one of the abstract classes [`DTypeClass::PyInt`],
//! [`DTypeClass::PyFloat`] and [`DTypeClass::PyComplex`], and is converted once
//! the loop is known. Ported from `abstractdtypes.c` and the `setitem` functions
//! in `arraytypes.c.src`.

use crate::dtype::{DType, DTypeClass, DatetimeUnit, TypeNum};
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::Casting;
use crate::object::{self, ObjPtr};
use crate::refs;
use crate::transfer::{cast_element, swap_bytes};
use crate::warn::{self, WarningKind};
use rnp_datetime::error::DatetimeWarning;
use rnp_math::fpstatus::FpFlags;
use rnp_math::{CLongDouble, Float as _, LongDouble, c64, c128, f16};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Value {
    Int(i128),
    /// An integer beyond `i128`, of which only the host knows the digits.
    Huge {
        negative: bool,
    },
    Float(f64),
    Complex(c128),
}

/// A Python scalar whose type is exactly `int`, `float` or `complex`.
#[derive(Clone, Copy, Debug)]
pub struct Literal {
    value: Value,
    object: Option<ObjPtr>,
}

impl Literal {
    pub fn int(value: i128) -> Literal {
        Literal {
            value: Value::Int(value),
            object: None,
        }
    }

    pub fn float(value: f64) -> Literal {
        Literal {
            value: Value::Float(value),
            object: None,
        }
    }

    pub fn complex(value: c128) -> Literal {
        Literal {
            value: Value::Complex(value),
            object: None,
        }
    }

    /// An integer that does not fit into `i128`.
    ///
    /// # Safety
    /// See [`Literal::with_object`].
    pub unsafe fn huge_int(negative: bool, object: ObjPtr) -> Literal {
        Literal {
            value: Value::Huge { negative },
            object: Some(object),
        }
    }

    /// Remembers the host's object, which object arrays will hold.
    ///
    /// # Safety
    /// `object` must be the scalar that this value was read from, and stay alive
    /// for as long as this value is in use.
    pub unsafe fn with_object(self, object: ObjPtr) -> Literal {
        Literal {
            object: Some(object),
            ..self
        }
    }

    /// The abstract class that stands for the scalar in promotion.
    pub fn class(&self) -> DTypeClass {
        match self.value {
            Value::Int(_) | Value::Huge { .. } => DTypeClass::PyInt,
            Value::Float(_) => DTypeClass::PyFloat,
            Value::Complex(_) => DTypeClass::PyComplex,
        }
    }

    /// The dtype of `np.asarray(scalar)`.
    pub fn array_dtype(&self) -> DType {
        DType::builtin(match self.value {
            Value::Int(value) if isize::try_from(value).is_ok() => TypeNum::INTP,
            Value::Int(value) if i64::try_from(value).is_ok() => TypeNum::LongLong,
            Value::Int(value) if u64::try_from(value).is_ok() => TypeNum::ULongLong,
            Value::Int(_) | Value::Huge { .. } => TypeNum::Object,
            Value::Float(_) => TypeNum::Double,
            Value::Complex(_) => TypeNum::CDouble,
        })
    }

    /// The dtype of the scalar in a loop for the class of `default`, the dtype that scalars
    /// get if their value does not matter (`discover_descr_from_pyobject`). It does matter for
    /// strings, which are as long as the text of the number.
    pub(super) fn fit(&self, default: DType) -> Result<DType> {
        match default.num() {
            TypeNum::String if self.object.is_some() => Ok(DType::bytes(self.text_length()?)),
            TypeNum::Unicode if self.object.is_some() => Ok(DType::unicode(self.text_length()?)),
            TypeNum::Void => Err(Error::type_(format!(
                "A bytes-like object is required, not '{}'",
                self.type_name()
            ))),
            _ => Ok(default),
        }
    }

    /// The length of `str(scalar)`. Only the host knows the text, and cuts it off where the
    /// element ends.
    fn text_length(&self) -> Result<usize> {
        let mut capacity = 64;
        loop {
            let mut text = vec![0; capacity];
            // SAFETY: there is room for an element of this size.
            unsafe { self.store(&DType::bytes(capacity), text.as_mut_ptr())? };
            if let Some(length) = text.iter().position(|&byte| byte == 0) {
                return Ok(length);
            }
            capacity *= 8;
        }
    }

    /// Where an integer lies in relation to the values of the integer type `num`:
    /// 0 if it is one of them, -1 if it is smaller than all of them, 1 if larger
    /// (`get_value_range`).
    pub(super) fn compared_to_range(&self, num: TypeNum) -> i32 {
        let bits = 8 * num.itemsize() as u32;
        let (min, max) = if num.is_unsigned() {
            (0, (1_i128 << bits) - 1)
        } else {
            (-(1_i128 << (bits - 1)), (1_i128 << (bits - 1)) - 1)
        };
        match self.value {
            Value::Int(value) => (value > max) as i32 - (value < min) as i32,
            Value::Huge { negative: true } => -1,
            Value::Huge { negative: false } => 1,
            Value::Float(_) | Value::Complex(_) => 0,
        }
    }

    /// Converts the scalar to one element of `dtype` (`PyArray_SETITEM`).
    ///
    /// # Safety
    /// `out` must be writable for an element of `dtype`, and zeroed if elements
    /// of that dtype own something.
    pub unsafe fn store(&self, dtype: &DType, out: *mut u8) -> Result<()> {
        use Value::*;
        let num = dtype.num();
        // SAFETY: `out` has room for an element of this type.
        unsafe {
            match self.value {
                Int(value) if num.is_integer() => store_int(value, dtype, out),
                Float(value) if num.is_integer() => store_int(truncate(value)?, dtype, out),
                Int(value) if num.is_datetime() => store_ticks(value, dtype, out),
                Int(value) if num == TypeNum::LongDouble && rnp_math::NATIVE_EXTENDED => {
                    // PyArray_SETITEM converts a Python integer directly to long
                    // double. Going through double would drop low bits above 2**53.
                    let x = if let Ok(v) = i64::try_from(value) {
                        LongDouble::from_i64(v)
                    } else {
                        crate::format::parse::numpyos::native_strtold(value.to_string().as_bytes())
                            .value
                    };
                    out.cast::<LongDouble>().write_unaligned(x);
                    to_byte_order(dtype, out);
                    Ok(())
                }
                Int(value) if num.is_float() || num.is_complex() => {
                    store_real(value as f64, dtype, out)
                }
                Float(value) if num.is_float() || num.is_complex() => store_real(value, dtype, out),
                Complex(value) if num.is_complex() => store_complex(value, dtype, out),
                Complex(_) if num.is_integer() => Err(Error::type_(
                    "int() argument must be a string, a bytes-like object or a real number, not \
                     'complex'",
                )),
                Complex(_) if num.is_float() => Err(Error::type_(
                    "float() argument must be a string or a real number, not 'complex'",
                )),
                _ if num.is_bool() => {
                    let truth = match self.value {
                        Int(value) => value != 0,
                        Huge { .. } => true,
                        Float(value) => value != 0.0,
                        Complex(value) => value.re != 0.0 || value.im != 0.0,
                    };
                    out.write(truth as u8);
                    Ok(())
                }
                Float(_) | Complex(_) if num.is_datetime() => Err(Error::value(format!(
                    "Could not convert object to NumPy {}",
                    if num == TypeNum::Datetime {
                        "datetime"
                    } else {
                        "timedelta"
                    }
                ))),
                _ => match self.object {
                    Some(object) => (object::vtable()?.setitem)(dtype, object, out),
                    None => Err(Error::type_(format!(
                        "cannot store a Python {} as {dtype:?}",
                        self.type_name()
                    ))),
                },
            }
        }
    }

    /// The name of the Python type.
    fn type_name(&self) -> &'static str {
        match self.value {
            Value::Int(_) | Value::Huge { .. } => "int",
            Value::Float(_) => "float",
            Value::Complex(_) => "complex",
        }
    }
}

/// `int(value)`
fn truncate(value: f64) -> Result<i128> {
    if value.is_nan() {
        return Err(Error::value("cannot convert float NaN to integer"));
    }
    if value.is_infinite() {
        return Err(Error::overflow("cannot convert float infinity to integer"));
    }
    // What this saturates is out of range for all dtypes.
    Ok(value as i128)
}

/// The integer if `dtype` can hold it. NumPy goes through a C `long`, or a
/// `long long` for these types, so that numbers beyond those fail with Python's
/// own messages (`_safe_pyint_setitem`).
fn checked_int(value: i128, dtype: &DType) -> Result<i128> {
    let num = dtype.num();
    if Literal::int(value).compared_to_range(num) == 0 {
        return Ok(value);
    }
    let through_long_long = matches!(num, TypeNum::LongLong | TypeNum::ULongLong);
    let unsigned = matches!(num, TypeNum::UInt | TypeNum::ULong | TypeNum::ULongLong);
    let fits = if through_long_long || size_of::<std::ffi::c_long>() == 8 {
        i64::try_from(value).is_ok() || unsigned && u64::try_from(value).is_ok()
    } else {
        i32::try_from(value).is_ok() || unsigned && u32::try_from(value).is_ok()
    };
    Err(Error::overflow(match (fits, through_long_long) {
        (true, _) => format!("Python integer {value} out of bounds for {dtype}"),
        (false, true) => "int too big to convert".into(),
        (false, false) => "Python int too large to convert to C long".into(),
    }))
}

/// # Safety
/// `out` must be writable for an element of the integer `dtype`.
unsafe fn store_int(value: i128, dtype: &DType, out: *mut u8) -> Result<()> {
    let bits = checked_int(value, dtype)?.to_ne_bytes();
    // The low bytes of the two's complement number.
    let size = dtype.itemsize();
    let low = if cfg!(target_endian = "little") {
        &bits[..size]
    } else {
        &bits[16 - size..]
    };
    // SAFETY: guaranteed by the caller.
    unsafe {
        out.copy_from_nonoverlapping(low.as_ptr(), size);
        to_byte_order(dtype, out);
    }
    Ok(())
}

/// Takes an integer for a number of units.
///
/// # Safety
/// `out` must be writable for an element of `dtype`, a datetime or timedelta.
unsafe fn store_ticks(value: i128, dtype: &DType, out: *mut u8) -> Result<()> {
    let is_generic = dtype
        .datetime_meta()
        .is_some_and(|meta| meta.unit == DatetimeUnit::Generic);
    if is_generic && dtype.num() == TypeNum::Datetime {
        return Err(Error::value(
            "Converting an integer to a NumPy datetime requires a specified unit",
        ));
    }
    let ticks = i64::try_from(value).map_err(|_| Error::overflow("int too big to convert"))?;
    if is_generic {
        let message = DatetimeWarning::GenericUnit.message();
        warn::warn(WarningKind::Deprecation, message)?;
    }
    // SAFETY: guaranteed by the caller.
    unsafe {
        out.cast::<i64>().write_unaligned(ticks);
        to_byte_order(dtype, out);
    }
    Ok(())
}

/// # Safety
/// `out` must be writable for an element of the floating point or complex
/// `dtype`.
unsafe fn store_real(value: f64, dtype: &DType, out: *mut u8) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    let is_infinite = unsafe {
        match dtype.num() {
            TypeNum::Half => {
                let narrow = f16::from_f64(value);
                out.cast::<f16>().write_unaligned(narrow);
                narrow.is_infinite()
            }
            TypeNum::Float => {
                let narrow = value as f32;
                out.cast::<f32>().write_unaligned(narrow);
                narrow.is_infinite()
            }
            TypeNum::LongDouble => {
                out.cast::<LongDouble>()
                    .write_unaligned(LongDouble::from_f64(value));
                false
            }
            num if num.is_complex() => {
                return store_complex(c128::new(value, 0.0), dtype, out);
            }
            _ => {
                out.cast::<f64>().write_unaligned(value);
                value.is_infinite()
            }
        }
    };
    // SAFETY: as above.
    unsafe { to_byte_order(dtype, out) };
    report_overflow(is_infinite && value.is_finite())
}

/// # Safety
/// `out` must be writable for an element of the complex `dtype`.
unsafe fn store_complex(value: c128, dtype: &DType, out: *mut u8) -> Result<()> {
    let mut overflow = false;
    if dtype.num() == TypeNum::CFloat {
        let narrow = c64::new(value.re as f32, value.im as f32);
        overflow = narrow.re.is_infinite() && value.re.is_finite()
            || narrow.im.is_infinite() && value.im.is_finite();
        // SAFETY: guaranteed by the caller.
        unsafe { out.cast::<c64>().write_unaligned(narrow) };
    } else if dtype.num() == TypeNum::CLongDouble {
        let wide = CLongDouble::new(
            LongDouble::from_f64(value.re),
            LongDouble::from_f64(value.im),
        );
        // SAFETY: the destination holds one complex long double.
        unsafe { out.cast::<CLongDouble>().write_unaligned(wide) };
    } else {
        // SAFETY: as above.
        unsafe { out.cast::<c128>().write_unaligned(value) };
    }
    // SAFETY: as above.
    unsafe { to_byte_order(dtype, out) };
    report_overflow(overflow)
}

fn report_overflow(overflow: bool) -> Result<()> {
    if overflow {
        errstate::report("cast", FpFlags::OVERFLOW)
    } else {
        Ok(())
    }
}

/// Swaps the bytes of a native number if `dtype` is not native.
///
/// # Safety
/// `out` must hold a number of `dtype`'s type.
unsafe fn to_byte_order(dtype: &DType, out: *mut u8) {
    if dtype.is_swapped() {
        let unit = if dtype.num().is_complex() {
            dtype.itemsize() / 2
        } else {
            dtype.itemsize()
        };
        // SAFETY: guaranteed by the caller.
        swap_bytes(
            unsafe { std::slice::from_raw_parts_mut(out, dtype.itemsize()) },
            unit,
        );
    }
}

/// Checks the replacement of a Python scalar by an element of `dtype`
/// (part of `npy_update_operand_for_scalar`).
pub(super) fn check_conversion(literal: DTypeClass, dtype: &DType, casting: Casting) -> Result<()> {
    if casting == Casting::Equiv
        && !dtype.num().is_object()
        && !literal.default_dtype().equiv(dtype)
    {
        let name = match literal {
            DTypeClass::PyInt => "int",
            DTypeClass::PyFloat => "float",
            _ => "complex",
        };
        return Err(Error::type_(format!(
            "cannot cast Python {name} to {dtype} under the casting rule 'equiv'"
        )));
    }
    Ok(())
}

/// An element of its own, for a converted Python scalar or a cast 0-d array.
pub(super) struct Cell {
    /// Some ufuncs write to their inputs, which may be such an element.
    bytes: UnsafeCell<MaybeUninit<CLongDouble>>,
    dtype: DType,
}

impl Cell {
    /// Whether an element of the dtype fits.
    pub(super) fn can_hold(dtype: &DType) -> bool {
        dtype.itemsize() <= size_of::<CLongDouble>()
            && dtype.alignment() <= align_of::<CLongDouble>()
    }

    /// An element of zeros, for a dtype that fits.
    pub(super) fn zeroed(dtype: DType) -> Cell {
        debug_assert!(Cell::can_hold(&dtype));
        Cell {
            bytes: UnsafeCell::new(MaybeUninit::zeroed()),
            dtype,
        }
    }

    /// Converts a scalar to a dtype that fits.
    pub(super) fn new(literal: &Literal, dtype: DType) -> Result<Cell> {
        if !Cell::can_hold(&dtype) {
            return Err(Error::type_(format!(
                "cannot store a Python {} as {dtype:?}",
                literal.type_name()
            )));
        }
        let cell = Cell::zeroed(dtype);
        // SAFETY: the cell is large enough, and zeroed.
        unsafe { literal.store(&cell.dtype, cell.as_ptr())? };
        Ok(cell)
    }

    /// Casts an element to a dtype that fits.
    ///
    /// # Safety
    /// `element` must be a valid element of `from`.
    pub(super) unsafe fn cast(from: &DType, element: *const u8, dtype: DType) -> Result<Cell> {
        let cell = Cell::zeroed(dtype);
        // SAFETY: guaranteed by the caller; the cell is large enough, and zeroed.
        unsafe { cast_element(from, element, &cell.dtype, cell.as_ptr())? };
        Ok(cell)
    }

    pub(super) fn dtype(&self) -> &DType {
        &self.dtype
    }

    /// Where the element is, until the cell is moved.
    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.bytes.get().cast()
    }
}

impl Drop for Cell {
    fn drop(&mut self) {
        if self.dtype.has_refs() {
            // SAFETY: the cell holds a valid element, or zeros. It was made for
            // a loop that needs the host.
            unsafe { refs::clear_strided(&self.dtype, self.as_ptr(), 0, 1) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{LONG_IS_64, dtype_for_scalar};
    use TypeNum::*;

    fn stored<T: Copy + Default>(literal: Literal, num: TypeNum) -> Result<T> {
        let mut out = T::default();
        assert_eq!(size_of::<T>(), num.itemsize());
        // SAFETY: `out` has the size of the type.
        unsafe { literal.store(&DType::builtin(num), (&raw mut out).cast())? };
        Ok(out)
    }

    #[test]
    fn integers_must_fit() {
        assert_eq!(stored::<i8>(Literal::int(-128), Byte).unwrap(), -128);
        assert_eq!(
            stored::<u64>(Literal::int(u64::MAX as i128), ULongLong).unwrap(),
            u64::MAX
        );
        assert_eq!(
            stored::<f32>(Literal::int(16777217), Float).unwrap(),
            16777216.0
        );
        assert_eq!(
            stored::<c128>(Literal::int(-3), CDouble).unwrap(),
            c128::new(-3.0, 0.0)
        );

        let error = |value, num| {
            let dtype = DType::builtin(num);
            let mut out = [0_u8; size_of::<rnp_math::CLongDouble>()];
            // SAFETY: there is room for any number.
            let result = unsafe { Literal::int(value).store(&dtype, out.as_mut_ptr()) };
            result.unwrap_err().message().to_owned()
        };
        // np.array(1, dtype) + value
        assert_eq!(
            error(300, UByte),
            "Python integer 300 out of bounds for uint8"
        );
        assert_eq!(
            error(-1, UInt),
            "Python integer -1 out of bounds for uint32"
        );
        assert_eq!(
            error(-1, ULongLong),
            "Python integer -1 out of bounds for uint64"
        );
        if LONG_IS_64 {
            assert_eq!(
                error(1 << 40, UShort),
                "Python integer 1099511627776 out of bounds for uint16"
            );
            assert_eq!(
                error(1 << 63, UInt),
                "Python integer 9223372036854775808 out of bounds for uint32"
            );
            assert_eq!(
                error(1 << 63, UShort),
                "Python int too large to convert to C long"
            );
            assert_eq!(
                error(1 << 63, Long),
                "Python int too large to convert to C long"
            );
            assert_eq!(
                error(1 << 64, ULong),
                "Python int too large to convert to C long"
            );
            assert_eq!(
                error(-1 << 70, ULong),
                "Python int too large to convert to C long"
            );
        }
        assert_eq!(error(1 << 63, LongLong), "int too big to convert");
        assert_eq!(error(1 << 64, ULongLong), "int too big to convert");
        assert_eq!(error(1 << 63, Timedelta), "int too big to convert");
    }

    #[test]
    fn signatures_can_ask_for_narrowing() {
        // np.add(value, 0, signature=(dtype, None, None))
        assert_eq!(stored::<i16>(Literal::float(-2.9), Short).unwrap(), -2);
        assert_eq!(stored::<u8>(Literal::float(f64::NAN), Bool).unwrap(), 1);
        assert_eq!(stored::<u8>(Literal::int(0), Bool).unwrap(), 0);
        let message = |literal, num| {
            stored::<i64>(literal, num)
                .unwrap_err()
                .message()
                .to_owned()
        };
        assert_eq!(
            message(Literal::float(f64::NAN), TypeNum::INT64),
            "cannot convert float NaN to integer"
        );
        assert_eq!(
            message(Literal::float(f64::INFINITY), TypeNum::INT64),
            "cannot convert float infinity to integer"
        );
        assert_eq!(
            message(Literal::float(1e40), LongLong),
            "int too big to convert"
        );
        assert_eq!(
            message(Literal::complex(c128::new(1.0, 0.0)), Double),
            "float() argument must be a string or a real number, not 'complex'"
        );
    }

    #[test]
    fn byte_order_is_respected() {
        let swapped = DType::of::<u32>().new_byteorder(crate::dtype::ByteOrderChange::Swap);
        let mut out = [0_u8; 4];
        // SAFETY: `out` has the size of the type.
        unsafe {
            Literal::int(0x0102_0304)
                .store(&swapped, out.as_mut_ptr())
                .unwrap()
        };
        assert_eq!(out, 0x0102_0304_u32.swap_bytes().to_ne_bytes());
    }

    #[test]
    fn scalars_adapt_to_the_loop() {
        let find = |literal: DTypeClass, wanted| {
            dtype_for_scalar(&literal.default_dtype(), literal, DTypeClass::Num(wanted)).num()
        };
        assert_eq!(find(DTypeClass::PyInt, Byte), Byte);
        assert_eq!(find(DTypeClass::PyInt, Bool), TypeNum::INTP);
        assert_eq!(find(DTypeClass::PyInt, Half), Half);
        assert_eq!(find(DTypeClass::PyInt, Timedelta), Timedelta);
        assert_eq!(find(DTypeClass::PyInt, Datetime), TypeNum::INTP);
        assert_eq!(find(DTypeClass::PyInt, Object), Object);
        assert_eq!(find(DTypeClass::PyFloat, Long), Double);
        assert_eq!(find(DTypeClass::PyFloat, CFloat), CFloat);
        assert_eq!(find(DTypeClass::PyComplex, Half), CFloat);
        assert_eq!(find(DTypeClass::PyComplex, Long), CDouble);
    }
}
