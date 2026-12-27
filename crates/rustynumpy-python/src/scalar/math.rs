//! Operators of scalars (`scalarmath.c.src`, and the generic ones of
//! `scalartypes.c.src`).
//!
//! Two numbers of the same type, or of types that convert safely, are computed
//! with directly. Everything else goes through the ufuncs.

use super::api::{Number, dtype_num, number_of};
use super::methods::{Path, operation_path, part_type};
use super::types::bool_singleton;
use super::{GENERIC, ScalarObject, builtin_type, is_scalar, typenum_of, value};
use crate::array::ctors::from_scalar;
use crate::array::element::setitem;
use crate::array::number::{Op, apply};
use crate::prelude::*;
use crate::support::CALLS;
use crate::support::binop::gives_up;
use crate::support::slots::borrow_as;
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyValueError;
use pyo3::impl_::trampoline::{
    MethodDef, binaryfunc, inquiry, richcmpfunc, ternaryfunc, unaryfunc,
};
use pyo3::types::{PyComplex, PyFloat, PyInt};
use rustynumpy_core::dtype::can_cast_safely;
use rustynumpy_core::math::fpstatus::{FpFlags, capture, raise_invalid};
use rustynumpy_core::math::{
    CLongDouble as C, LongDouble as L, c64, c128, cmath, f16, half_ops, int, real,
};
use rustynumpy_core::warn::{self, WarningKind};
use std::ffi::{c_int, c_long, c_ulong};
use std::marker::PhantomData;

/// The result of an operator.
enum Outcome<T> {
    One(T),
    Two(T, T),
    NegativePower,
}

/// The representation of a numeric scalar.
trait Value: rustynumpy_core::Element + Copy {
    /// The type of the absolute value.
    type Magnitude: Copy;

    /// Converts a value that has a safe cast to this type.
    fn convert(number: Number) -> Self;

    /// Converts a Python number, if that is possible without any errors.
    fn from_int(value: i64) -> Option<Self>;
    fn from_float(value: f64) -> Option<Self>;

    fn to_f64(self) -> f64;
    fn binary(op: Op, a: Self, b: Self) -> (Outcome<Self>, FpFlags);
    fn unary(op: Op, a: Self) -> (Self, FpFlags);
    fn absolute(self) -> (Self::Magnitude, FpFlags);
    fn compare(self, other: Self, op: CompareOp) -> bool;
    fn is_nonzero(self) -> bool;
}

fn ordered<T: PartialOrd>(a: T, b: T, op: CompareOp) -> bool {
    match op {
        CompareOp::Lt => a < b,
        CompareOp::Le => a <= b,
        CompareOp::Eq => a == b,
        CompareOp::Ne => a != b,
        CompareOp::Gt => a > b,
        CompareOp::Ge => a >= b,
    }
}

/// Like the operators of C, those for the order raise the "invalid" flag for NaN.
/// A ufunc that compares scalars in an object array reports it.
fn ordered_floats<T: PartialOrd>(a: T, b: T, op: CompareOp) -> bool {
    if !matches!(op, CompareOp::Eq | CompareOp::Ne) && a.partial_cmp(&b).is_none() {
        raise_invalid();
    }
    ordered(a, b, op)
}

macro_rules! integers {
    ($($t:ty)*) => {$(
        impl Value for $t {
            type Magnitude = $t;

            #[inline]
            fn convert(number: Number) -> $t {
                match number {
                    Number::Int(value) => value as $t,
                    Number::UInt(value) => value as $t,
                    _ => unreachable!("only integers convert to integers"),
                }
            }

            #[inline]
            fn from_int(value: i64) -> Option<$t> {
                <$t>::try_from(value).ok()
            }

            fn from_float(_value: f64) -> Option<$t> {
                None
            }

            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }

            #[inline(always)]
            fn binary(op: Op, a: $t, b: $t) -> (Outcome<$t>, FpFlags) {
                let (result, flags) = match op {
                    Op::add => int::scalar::add(a, b),
                    Op::subtract => int::scalar::subtract(a, b),
                    Op::multiply => int::scalar::multiply(a, b),
                    Op::floor_divide => int::scalar::floor_divide(a, b),
                    Op::remainder => int::scalar::remainder(a, b),
                    Op::divmod => {
                        let ((quotient, remainder), flags) = int::scalar::divmod(a, b);
                        return (Outcome::Two(quotient, remainder), flags);
                    }
                    Op::power => match int::scalar::power(a, b) {
                        Ok(result) => (result, FpFlags::NONE),
                        Err(_) => return (Outcome::NegativePower, FpFlags::NONE),
                    },
                    Op::left_shift => (int::left_shift(a, b), FpFlags::NONE),
                    Op::right_shift => (int::right_shift(a, b), FpFlags::NONE),
                    Op::bitwise_and => (a & b, FpFlags::NONE),
                    Op::bitwise_or => (a | b, FpFlags::NONE),
                    Op::bitwise_xor => (a ^ b, FpFlags::NONE),
                    _ => unreachable!("not a binary operator of integers"),
                };
                (Outcome::One(result), flags)
            }

            #[inline(always)]
            fn unary(op: Op, a: $t) -> ($t, FpFlags) {
                match op {
                    Op::negative => int::scalar::negative(a),
                    Op::invert => (!a, FpFlags::NONE),
                    _ => (a, FpFlags::NONE),
                }
            }

            #[inline]
            fn absolute(self) -> ($t, FpFlags) {
                int::scalar::absolute(self)
            }

            #[inline(always)]
            fn compare(self, other: $t, op: CompareOp) -> bool {
                ordered(self, other, op)
            }

            #[inline]
            fn is_nonzero(self) -> bool {
                self != 0
            }
        }
    )*};
}
integers! { i8 u8 i16 u16 i32 u32 i64 u64 }

/// The parts that all floating point types share. `$narrow` rounds a `f64`.
macro_rules! float_value {
    (
        $t:ty, $narrow:expr, $wide:expr, $binary:expr, $negative:path, $absolute:path, $compare:path
    ) => {
        impl Value for $t {
            type Magnitude = $t;

            #[inline]
            fn convert(number: Number) -> $t {
                $narrow(match number {
                    Number::Int(value) => value as f64,
                    Number::UInt(value) => value as f64,
                    Number::Float(value) => value,
                    Number::Complex(..) => unreachable!("complex numbers only convert to such"),
                })
            }

            #[inline]
            fn from_int(value: i64) -> Option<$t> {
                Self::from_float(value as f64)
            }

            #[inline]
            fn from_float(value: f64) -> Option<$t> {
                let result: $t = $narrow(value);
                // Overflow needs a warning.
                (result.is_finite() || !value.is_finite()).then_some(result)
            }

            #[inline]
            fn to_f64(self) -> f64 {
                $wide(self)
            }

            #[inline(always)]
            fn binary(op: Op, a: $t, b: $t) -> (Outcome<$t>, FpFlags) {
                capture(|| $binary(op, a, b))
            }

            #[inline(always)]
            fn unary(op: Op, a: $t) -> ($t, FpFlags) {
                (
                    if matches!(op, Op::negative) {
                        $negative(a)
                    } else {
                        a
                    },
                    FpFlags::NONE,
                )
            }

            #[inline]
            fn absolute(self) -> ($t, FpFlags) {
                ($absolute(self), FpFlags::NONE)
            }

            #[inline(always)]
            fn compare(self, other: $t, op: CompareOp) -> bool {
                $compare(self, other, op)
            }

            #[inline]
            fn is_nonzero(self) -> bool {
                self != $narrow(0.0)
            }
        }
    };
}

#[inline(always)]
fn float_binary<T: rustynumpy_core::math::Float>(op: Op, a: T, b: T) -> Outcome<T> {
    Outcome::One(match op {
        Op::add => a + b,
        Op::subtract => a - b,
        Op::multiply => a * b,
        Op::divide => a / b,
        Op::floor_divide => real::floor_divide(a, b),
        Op::remainder => real::remainder(a, b),
        Op::power => real::power(a, b),
        Op::divmod => {
            let (quotient, remainder) = real::divmod(a, b);
            return Outcome::Two(quotient, remainder);
        }
        _ => unreachable!("not a binary operator of floats"),
    })
}

#[inline(always)]
fn half_binary(op: Op, a: f16, b: f16) -> Outcome<f16> {
    Outcome::One(match op {
        Op::add => half_ops::add(a, b),
        Op::subtract => half_ops::subtract(a, b),
        Op::multiply => half_ops::multiply(a, b),
        Op::divide => half_ops::divide(a, b),
        // Division by -0.0 has the flags of the remainder, too.
        Op::floor_divide if b.to_bits() == 0 => half_ops::divide(a, b),
        Op::floor_divide => half_ops::divmod(a, b).0,
        Op::remainder => half_ops::divmod(a, b).1,
        Op::power => half_ops::via_f32_2(a, b, real::power),
        Op::divmod => {
            let (quotient, remainder) = half_ops::divmod(a, b);
            return Outcome::Two(quotient, remainder);
        }
        _ => unreachable!("not a binary operator of floats"),
    })
}

float_value!(
    f16,
    f16::from_f64,
    f16::to_f64,
    half_binary,
    half_ops::negative,
    half_ops::absolute,
    ordered
);
float_value!(
    f32,
    |x: f64| x as f32,
    f64::from,
    float_binary,
    real::negative,
    real::absolute,
    ordered_floats
);
float_value!(
    f64,
    |x: f64| x,
    |x: f64| x,
    float_binary,
    real::negative,
    real::absolute,
    ordered_floats
);

macro_rules! complex_value {
    ($t:ty, $part:ty) => {
        impl Value for $t {
            type Magnitude = $part;

            #[inline]
            fn convert(number: Number) -> $t {
                let (re, im) = match number {
                    Number::Int(value) => (value as f64, 0.0),
                    Number::UInt(value) => (value as f64, 0.0),
                    Number::Float(value) => (value, 0.0),
                    Number::Complex(re, im) => (re, im),
                };
                <$t>::new(
                    <$part as rustynumpy_core::math::Float>::from_f64(re),
                    <$part as rustynumpy_core::math::Float>::from_f64(im),
                )
            }

            #[inline]
            fn from_int(value: i64) -> Option<$t> {
                if size_of::<$part>() > size_of::<f64>() {
                    let re = <$part as rustynumpy_core::math::Float>::from_i64(value);
                    return Some(<$t>::new(re, Default::default()));
                }
                Self::from_float(value as f64)
            }

            #[inline]
            fn from_float(value: f64) -> Option<$t> {
                <$part as Value>::from_float(value).map(|re| <$t>::new(re, Default::default()))
            }

            #[inline]
            fn to_f64(self) -> f64 {
                <$part as Value>::to_f64(self.re)
            }

            #[inline(always)]
            fn binary(op: Op, a: $t, b: $t) -> (Outcome<$t>, FpFlags) {
                capture(|| {
                    Outcome::One(match op {
                        Op::add => cmath::add(a, b),
                        Op::subtract => cmath::subtract(a, b),
                        Op::multiply => cmath::multiply(a, b),
                        Op::divide => cmath::divide(a, b),
                        Op::power => cmath::power(a, b),
                        _ => unreachable!("not a binary operator of complex numbers"),
                    })
                })
            }

            #[inline(always)]
            fn unary(op: Op, a: $t) -> ($t, FpFlags) {
                (
                    if matches!(op, Op::negative) {
                        cmath::negative(a)
                    } else {
                        a
                    },
                    FpFlags::NONE,
                )
            }

            #[inline]
            fn absolute(self) -> ($part, FpFlags) {
                (cmath::absolute(self), FpFlags::NONE)
            }

            /// Compares the imaginary parts if the real ones are equal.
            #[inline(always)]
            fn compare(self, other: $t, op: CompareOp) -> bool {
                match self.re == other.re {
                    true => ordered_floats(self.im, other.im, op),
                    false => ordered_floats(self.re, other.re, op),
                }
            }

            #[inline]
            fn is_nonzero(self) -> bool {
                self.re != <$part>::default() || self.im != <$part>::default()
            }
        }
    };
}
complex_value!(c64, f32);
complex_value!(c128, f64);

rustynumpy_core::math::extended_only! {
    use rustynumpy_core::math::Float as Real;
    float_value!(L, L::from_f64, <L as Real>::to_f64, float_binary, real::negative, real::absolute, ordered_floats);
    complex_value!(C,L);
}

/// A numeric scalar type.
trait Kind: 'static {
    const NUM: TypeNum;
    type Value: Value;
}

macro_rules! kinds {
    ($($name:ident = $value:ty,)*) => {
        $(struct $name; impl Kind for $name { const NUM: TypeNum = TypeNum::$name; type Value = $value; })*

        /// Number protocol of a concrete type; null to inherit from `generic`.
        pub fn table_for(num: TypeNum) -> *mut ffi::PyNumberMethods {
            let table = match num {
                $(TypeNum::$name => table::<$name>(),)*
                TypeNum::Bool => bool_table(),
                _ => return std::ptr::null_mut(),
            };
            crate::support::leak_table([table])
        }

        /// `tp_richcompare` of a concrete type.
        pub fn richcompare_for(num: TypeNum) -> ffi::richcmpfunc {
            match num {
                $(TypeNum::$name => richcmpfunc::<Slot<$name, 0>>,)*
                _ => slot!(richcompare PyAny, super::methods::richcompare),
            }
        }
    };
}
kinds! {
    Byte = i8, UByte = u8, Short = i16, UShort = u16, Int = i32, UInt = u32, Long = c_long,
    ULong = c_ulong, LongLong = i64, ULongLong = u64, Half = f16, Float = f32, Double = f64,
    LongDouble = L, CFloat = c64, CDouble = c128, CLongDouble = C,
}

fn type_of<K: Kind>() -> *mut ffi::PyTypeObject {
    builtin_type(K::NUM).as_ptr()
}

/// Creates a scalar of type `num`, whose representation is `T`.
#[inline]
fn create<T: Copy>(py: Python<'_>, num: TypeNum, value: T) -> PyResult<Obj<'_>> {
    // SAFETY: allocates an instance and fills in its only field.
    unsafe {
        let ty = builtin_type(num).as_ptr();
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, 0);
        let scalar = Bound::from_owned_ptr_or_err(py, ptr)?;
        (&raw mut (*ptr.cast::<ScalarObject<T>>()).obval).write(value);
        Ok(scalar)
    }
}

fn not_implemented(py: Python<'_>) -> PyResult<Obj<'_>> {
    Ok(py.NotImplemented().into_bound(py))
}

/// What became of the other operand (`conversion_result`).
enum Conversion<T> {
    Done(T),
    /// This type converts safely to that of the other operand, whose operator
    /// takes over.
    Defer,
    /// A Python number that does not simply fit.
    PythonNumber,
    /// The operation needs a third type, or the object is not a number.
    Generic,
}

/// Converts the other operand (`convert_to_byte` and so on). Also returns whether
/// it could be a type that wants to handle the operator itself.
#[inline]
fn convert<K: Kind>(obj: &Obj<'_>) -> PyResult<(Conversion<K::Value>, bool)> {
    use Conversion::*;
    // SAFETY: live objects; the type determines the representation.
    unsafe {
        if obj.get_type_ptr() == type_of::<K>() {
            return Ok((Done(value(obj)), false));
        }
        if ffi::PyObject_TypeCheck(obj.as_ptr(), type_of::<K>()) != 0 {
            return Ok((Done(value(obj)), true));
        }
    }
    if let Ok(truth) = obj.cast::<PyBool>() {
        return Ok((
            Done(K::Value::convert(Number::UInt(truth.is_true().into()))),
            false,
        ));
    }
    if let Ok(float) = obj.cast_exact::<PyFloat>() {
        if !K::NUM.is_inexact() {
            return Ok((Generic, false));
        }
        return Ok((
            K::Value::from_float(float.value()).map_or(PythonNumber, Done),
            false,
        ));
    }
    if obj.is_exact_instance_of::<PyInt>() {
        if rustynumpy_core::math::NATIVE_EXTENDED && K::NUM == TypeNum::LongDouble {
            return Ok((PythonNumber, false));
        }
        let mut overflow = 0;
        // SAFETY: a live integer.
        let value = unsafe { ffi::PyLong_AsLongLongAndOverflow(obj.as_ptr(), &mut overflow) };
        let value = if overflow == 0 {
            K::Value::from_int(value)
        } else {
            None
        };
        return Ok((value.map_or(PythonNumber, Done), false));
    }
    if let Ok(complex) = obj.cast_exact::<PyComplex>() {
        return Ok(match K::NUM {
            TypeNum::CDouble | TypeNum::CLongDouble => (
                Done(K::Value::convert(Number::Complex(
                    complex.real(),
                    complex.imag(),
                ))),
                false,
            ),
            TypeNum::CFloat => (PythonNumber, false),
            _ => (Generic, false),
        });
    }
    let Some(num) = typenum_of(obj) else {
        return Ok((Generic, true));
    };
    if rustynumpy_core::math::NATIVE_EXTENDED
        && num.is_numeric()
        && matches!(K::NUM, TypeNum::LongDouble | TypeNum::CLongDouble)
        && can_cast_safely(num, K::NUM)
        && dtype_num(obj)? == num
    {
        // Do not pass an int64 or the real part of a complex scalar
        // through a Python double. Both fit exactly in a long double.
        let mut result = std::mem::MaybeUninit::<K::Value>::uninit();
        // SAFETY: both types are built-in numeric scalars. The source
        // object is live and the destination has the target layout.
        let converted = unsafe {
            rustynumpy_core::transfer::cast_element(
                DType::builtin_ref(num),
                super::value_ptr(obj.as_ptr(), num),
                DType::builtin_ref(K::NUM),
                result.as_mut_ptr().cast(),
            )
            .or_raise()?;
            result.assume_init()
        };
        return Ok((
            Done(converted),
            obj.get_type_ptr() != builtin_type(num).as_ptr(),
        ));
    }
    // A scalar can count as an object in spite of its value.
    let number = (dtype_num(obj)? == num).then(|| number_of(obj, num));
    let Some(number) = number.flatten() else {
        return Ok((Generic, true));
    };
    let conversion = if can_cast_safely(num, K::NUM) {
        Done(K::Value::convert(number))
    } else if can_cast_safely(K::NUM, num) {
        Defer
    } else {
        Generic
    };
    Ok((conversion, obj.get_type_ptr() != builtin_type(num).as_ptr()))
}

/// Converts a Python number to a builtin type like assigning to an array does,
/// which can warn and raise.
#[cold]
fn convert_checked<T: Copy>(num: TypeNum, obj: &Obj<'_>) -> PyResult<T> {
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: `T` represents the type; all numbers are valid when zeroed.
    unsafe {
        setitem(DType::builtin_ref(num), obj, value.as_mut_ptr().cast())?;
        Ok(value.assume_init())
    }
}

/// Reports floating point errors of an operation called `"scalar …"`.
#[inline]
fn check(name: &'static str, flags: FpFlags) -> PyResult<()> {
    if flags.is_empty() {
        Ok(())
    } else {
        rustynumpy_core::errstate::report(name, flags).or_raise()
    }
}

fn name_of(op: Op) -> &'static str {
    match op {
        Op::add => "scalar add",
        Op::subtract => "scalar subtract",
        Op::multiply => "scalar multiply",
        Op::divide => "scalar divide",
        Op::floor_divide => "scalar floor_divide",
        Op::remainder => "scalar remainder",
        Op::divmod => "scalar divmod",
        Op::power => "scalar power",
        Op::negative => "scalar negative",
        Op::absolute => "scalar absolute",
        _ => "scalar operation",
    }
}

#[inline]
fn binary<'py, K: Kind>(a: &Obj<'py>, b: &Obj<'py>, op: Op) -> PyResult<Obj<'py>> {
    let py = a.py();
    if K::NUM.is_complex() && matches!(op, Op::floor_divide | Op::remainder | Op::divmod) {
        // Complex numbers have no remainder, whatever the other operand is. The slots only
        // exist in order not to inherit those of `generic`.
        return not_implemented(py);
    }
    let own = type_of::<K>();
    // Python calls this with an instance on either side.
    let forward = if a.get_type_ptr() == own {
        true
    } else if b.get_type_ptr() == own {
        false
    } else {
        // SAFETY: valid pointers.
        unsafe { ffi::PyObject_TypeCheck(a.as_ptr(), own) != 0 }
    };
    let (slf, other) = if forward { (a, b) } else { (b, a) };
    let (conversion, may_defer) = convert::<K>(other)?;
    if may_defer && gives_up(a, b, own, false, |table| op.slot(table)) {
        return not_implemented(py);
    }
    // SAFETY: an instance of the type.
    let slf = unsafe { value::<K::Value>(slf) };
    if matches!(op, Op::divide) && K::NUM.is_integer() {
        let other = match conversion {
            Conversion::Done(other) => other.to_f64(),
            Conversion::PythonNumber => convert_checked(TypeNum::Double, other)?,
            Conversion::Defer => return not_implemented(py),
            Conversion::Generic => return generic_binary(a, b, op),
        };
        let slf = slf.to_f64();
        let (x, y) = if forward { (slf, other) } else { (other, slf) };
        let (result, flags) = capture(|| x / y);
        check(name_of(op), flags)?;
        return create(py, TypeNum::Double, result);
    }
    let other = match conversion {
        Conversion::Done(other) => other,
        Conversion::PythonNumber => convert_checked(K::NUM, other)?,
        Conversion::Defer => return not_implemented(py),
        Conversion::Generic => return generic_binary(a, b, op),
    };
    let (x, y) = if forward { (slf, other) } else { (other, slf) };
    let (outcome, flags) = K::Value::binary(op, x, y);
    match outcome {
        Outcome::One(result) => {
            check(name_of(op), flags)?;
            create(py, K::NUM, result)
        }
        Outcome::Two(first, second) => {
            check(name_of(op), flags)?;
            let results = [create(py, K::NUM, first)?, create(py, K::NUM, second)?];
            Ok(PyTuple::new(py, results)?.into_any())
        }
        Outcome::NegativePower => Err(PyValueError::new_err(
            "Integers to negative integer powers are not allowed.",
        )),
    }
}

fn unary<'py, K: Kind>(slf: &Obj<'py>, op: Op) -> PyResult<Obj<'py>> {
    let py = slf.py();
    // SAFETY: an instance of the type.
    let slf = unsafe { value::<K::Value>(slf) };
    if matches!(op, Op::absolute) {
        let (result, flags) = slf.absolute();
        check(name_of(op), flags)?;
        return create(py, part_type(K::NUM).unwrap_or(K::NUM), result);
    }
    let (result, flags) = K::Value::unary(op, slf);
    check(name_of(op), flags)?;
    create(py, K::NUM, result)
}

/// Complex numbers lose their imaginary part with a warning.
fn warn_if_complex<K: Kind>() -> PyResult<()> {
    match K::NUM.is_complex() {
        true => warn::warn(
            WarningKind::Complex,
            "Casting complex values to real discards the imaginary part",
        )
        .or_raise(),
        false => Ok(()),
    }
}

fn to_int<'py, K: Kind>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    if matches!(K::NUM, TypeNum::LongDouble | TypeNum::CLongDouble) {
        warn_if_complex::<K>()?;
        // SAFETY: the first part of a complex scalar is a real scalar.
        let x = unsafe { value::<L>(slf) };
        return super::methods::long_integer(py, x);
    }
    match number_of(slf, K::NUM) {
        Some(Number::Int(value)) => Ok(value.into_pyobject(py)?.into_any()),
        Some(Number::UInt(value)) => Ok(value.into_pyobject(py)?.into_any()),
        Some(Number::Float(value) | Number::Complex(value, _)) => {
            warn_if_complex::<K>()?;
            // SAFETY: returns a new reference, or raises for NaN and infinity.
            unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyLong_FromDouble(value)) }
        }
        None => unreachable!("a method of numbers"),
    }
}

fn to_float<'py, K: Kind>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    warn_if_complex::<K>()?;
    // SAFETY: an instance of the type.
    let value = unsafe { value::<K::Value>(slf) };
    Ok(PyFloat::new(slf.py(), value.to_f64()).into_any())
}

fn richcompare<'py, K: Kind>(
    slf: &Obj<'py>,
    other: &Obj<'py>,
    op: CompareOp,
) -> PyResult<Obj<'py>> {
    let py = slf.py();
    // SAFETY: an instance of the type.
    let a = unsafe { value::<K::Value>(slf) };
    let (conversion, may_defer) = convert::<K>(other)?;
    if may_defer && crate::support::binop::should_defer(slf, other, false) {
        return not_implemented(py);
    }
    let b = match conversion {
        Conversion::Done(b) => b,
        Conversion::Defer => return not_implemented(py),
        Conversion::Generic => {
            let _call = CALLS.begin();
            return super::methods::richcompare(slf, other, op);
        }
        // Integers of any size compare exactly.
        Conversion::PythonNumber if K::NUM.is_integer() => {
            let result = to_int::<K>(slf)?.rich_compare(other, op)?.is_truthy()?;
            return Ok(bool_singleton(py, result));
        }
        Conversion::PythonNumber => convert_checked(K::NUM, other)?,
    };
    Ok(bool_singleton(py, a.compare(b, op)))
}

/// Implements the slots of a type. For binary and unary operators `OP` is the
/// position of the operator in [`Op::ALL`].
struct Slot<K, const OP: usize>(PhantomData<K>);

impl<K: Kind, const OP: usize> MethodDef<binaryfunc::Func> for Slot<K, OP> {
    const METH: binaryfunc::Func = {
        unsafe fn run<K: Kind, const OP: usize>(
            py: Python<'_>,
            a: *mut ffi::PyObject,
            b: *mut ffi::PyObject,
        ) -> PyResult<*mut ffi::PyObject> {
            // SAFETY: called with live objects, one of which is an instance.
            let (a, b) = unsafe { (borrow_as::<PyAny>(py, &a), borrow_as::<PyAny>(py, &b)) };
            binary::<K>(a, b, Op::ALL[OP]).map(Bound::into_ptr)
        }
        run::<K, OP>
    };
}

impl<K: Kind, const OP: usize> MethodDef<ternaryfunc::Func> for Slot<K, OP> {
    const METH: ternaryfunc::Func = {
        unsafe fn run<K: Kind, const OP: usize>(
            py: Python<'_>,
            a: *mut ffi::PyObject,
            b: *mut ffi::PyObject,
            modulo: *mut ffi::PyObject,
        ) -> PyResult<*mut ffi::PyObject> {
            // SAFETY: called with live objects, one of which is an instance.
            let (a, b) = unsafe { (borrow_as::<PyAny>(py, &a), borrow_as::<PyAny>(py, &b)) };
            let result = if modulo == py.None().as_ptr() {
                binary::<K>(a, b, Op::ALL[OP])
            } else {
                not_implemented(py)
            };
            result.map(Bound::into_ptr)
        }
        run::<K, OP>
    };
}

/// The positions that stand for conversions instead of an operator.
const INT: usize = usize::MAX;
const FLOAT: usize = usize::MAX - 1;

impl<K: Kind, const OP: usize> MethodDef<unaryfunc::Func> for Slot<K, OP> {
    const METH: unaryfunc::Func = {
        unsafe fn run<K: Kind, const OP: usize>(
            py: Python<'_>,
            slf: *mut ffi::PyObject,
        ) -> PyResult<*mut ffi::PyObject> {
            // SAFETY: called with a live instance.
            let slf = unsafe { borrow_as::<PyAny>(py, &slf) };
            let result = match OP {
                INT => to_int::<K>(slf),
                FLOAT => to_float::<K>(slf),
                _ => unary::<K>(slf, Op::ALL[OP]),
            };
            result.map(Bound::into_ptr)
        }
        run::<K, OP>
    };
}

impl<K: Kind> MethodDef<inquiry::Func> for Slot<K, 0> {
    const METH: inquiry::Func = {
        unsafe fn run<K: Kind>(py: Python<'_>, slf: *mut ffi::PyObject) -> PyResult<c_int> {
            // SAFETY: called with a live instance.
            let value = unsafe { value::<K::Value>(borrow_as::<PyAny>(py, &slf)) };
            Ok(value.is_nonzero().into())
        }
        run::<K>
    };
}

impl<K: Kind> MethodDef<richcmpfunc::Func> for Slot<K, 0> {
    const METH: richcmpfunc::Func = {
        unsafe fn run<K: Kind>(
            py: Python<'_>,
            slf: *mut ffi::PyObject,
            other: *mut ffi::PyObject,
            op: c_int,
        ) -> PyResult<*mut ffi::PyObject> {
            // SAFETY: called with a live instance and object.
            let (slf, other) =
                unsafe { (borrow_as::<PyAny>(py, &slf), borrow_as::<PyAny>(py, &other)) };
            let op = CompareOp::from_raw(op).expect("valid comparison opcode");
            richcompare::<K>(slf, other, op).map(Bound::into_ptr)
        }
        run::<K>
    };
}

fn table<K: Kind>() -> ffi::PyNumberMethods {
    macro_rules! op {
        ($kind:ident, $op:ident) => {
            Some($kind::<Slot<K, { Op::$op as usize }>>)
        };
    }
    macro_rules! undefined {
        () => {
            Some(slot!(binary |a: &Obj<'py>, _: &Obj<'py>| not_implemented(a.py())))
        };
    }
    let integer = K::NUM.is_integer();
    // SAFETY: null slots are valid; they are inherited from `generic`.
    let mut table: ffi::PyNumberMethods = unsafe { std::mem::zeroed() };
    table.nb_add = op!(binaryfunc, add);
    table.nb_subtract = op!(binaryfunc, subtract);
    table.nb_multiply = op!(binaryfunc, multiply);
    table.nb_remainder = op!(binaryfunc, remainder);
    table.nb_divmod = op!(binaryfunc, divmod);
    table.nb_floor_divide = op!(binaryfunc, floor_divide);
    table.nb_true_divide = op!(binaryfunc, divide);
    table.nb_power = op!(ternaryfunc, power);
    table.nb_negative = op!(unaryfunc, negative);
    table.nb_positive = op!(unaryfunc, positive);
    table.nb_absolute = op!(unaryfunc, absolute);
    table.nb_int = Some(unaryfunc::<Slot<K, INT>>);
    table.nb_float = Some(unaryfunc::<Slot<K, FLOAT>>);
    table.nb_bool = Some(inquiry::<Slot<K, 0>>);
    if K::NUM.is_complex() {
        // Null would mean to inherit those of `generic`, which ask the ufuncs.
        table.nb_remainder = undefined!();
        table.nb_divmod = undefined!();
        table.nb_floor_divide = undefined!();
    }
    if integer {
        table.nb_index = Some(unaryfunc::<Slot<K, INT>>);
        table.nb_invert = op!(unaryfunc, invert);
        table.nb_lshift = op!(binaryfunc, left_shift);
        table.nb_rshift = op!(binaryfunc, right_shift);
        table.nb_and = op!(binaryfunc, bitwise_and);
        table.nb_or = op!(binaryfunc, bitwise_or);
        table.nb_xor = op!(binaryfunc, bitwise_xor);
    }
    table
}

/// Bitwise operators of `np.bool`.
fn bool_binary<'py>(a: &Obj<'py>, b: &Obj<'py>, op: Op) -> PyResult<Obj<'py>> {
    let own = builtin_type(TypeNum::Bool).as_ptr();
    if a.get_type_ptr() != own || b.get_type_ptr() != own {
        return generic_binary(a, b, op);
    }
    // SAFETY: both are `np.bool`.
    let (x, y) = unsafe { (value::<u8>(a), value::<u8>(b)) };
    let result = match op {
        Op::bitwise_and => x & y,
        Op::bitwise_or => x | y,
        _ => x ^ y,
    };
    Ok(bool_singleton(a.py(), result != 0))
}

fn bool_table() -> ffi::PyNumberMethods {
    // SAFETY: null slots are valid; they are inherited from `generic`.
    let empty: ffi::PyNumberMethods = unsafe { std::mem::zeroed() };
    ffi::PyNumberMethods {
        // SAFETY: only called with instances.
        nb_bool: Some(slot!(truth PyAny, |slf: &Obj<'py>| Ok(unsafe { value::<u8>(slf) } != 0))),
        nb_and: Some(slot!(binary |a: &Obj<'py>, b: &Obj<'py>| bool_binary(a, b, Op::bitwise_and))),
        nb_or: Some(slot!(binary |a: &Obj<'py>, b: &Obj<'py>| bool_binary(a, b, Op::bitwise_or))),
        nb_xor: Some(slot!(binary |a: &Obj<'py>, b: &Obj<'py>| bool_binary(a, b, Op::bitwise_xor))),
        ..empty
    }
}

/// Binary operators of scalars in general (`gentype_add` and so on).
fn generic_binary<'py>(a: &Obj<'py>, b: &Obj<'py>, op: Op) -> PyResult<Obj<'py>> {
    let _call = CALLS.begin();
    let py = a.py();
    match op {
        // `str` and `bytes` do this better.
        Op::add if a.is_instance_of::<PyBytes>() || a.is_instance_of::<PyString>() => {
            return not_implemented(py);
        }
        Op::multiply if only_repeats(a) || only_repeats(b) => return not_implemented(py),
        _ => {}
    }
    if gives_up(a, b, GENERIC.as_ptr(), false, |table| op.slot(table)) {
        return not_implemented(py);
    }
    let forward = !is_scalar(b);
    let (slf, other) = if forward { (a, b) } else { (b, a) };
    match operation_path(slf, other)? {
        Path::Other(other) => apply(op, &if forward { [a, &other] } else { [&other, b] }),
        Path::Scalar(slf) => {
            let (a, b) = if forward { (&slf, b) } else { (a, &slf) };
            // SAFETY: live objects; returns a new reference or fails.
            unsafe {
                let result = match op {
                    Op::power => ffi::PyNumber_Power(a.as_ptr(), b.as_ptr(), ffi::Py_None()),
                    _ => op.python()(a.as_ptr(), b.as_ptr()),
                };
                Bound::from_owned_ptr_or_err(py, result)
            }
        }
        Path::NotImplemented => not_implemented(py),
    }
}

/// Whether multiplying an object means to repeat it.
fn only_repeats(obj: &Obj<'_>) -> bool {
    if is_scalar(obj) {
        return false;
    }
    // SAFETY: a valid type, whose tables are null or valid.
    unsafe {
        let ty = &*obj.get_type_ptr();
        ty.tp_as_sequence
            .as_ref()
            .is_some_and(|sequence| sequence.sq_repeat.is_some())
            && ty
                .tp_as_number
                .as_ref()
                .is_none_or(|number| number.nb_multiply.is_none())
    }
}

/// Unary operators and conversions of scalars in general: those of a 0-d array.
fn generic_unary<'py>(
    slf: &Obj<'py>,
    slot: impl Fn(&ffi::PyNumberMethods) -> Option<ffi::unaryfunc>,
) -> PyResult<Obj<'py>> {
    let array = from_scalar(slf, None)?;
    // SAFETY: arrays have all these operators.
    unsafe {
        let table = &*(*crate::array::ARRAY_TYPE.as_ptr()).tp_as_number;
        let result = slot(table).expect("arrays have all operators")(array.as_ptr());
        Bound::from_owned_ptr_or_err(slf.py(), result)
    }
}

fn generic_truth(slf: &Obj<'_>) -> PyResult<bool> {
    from_scalar(slf, None)?.is_truthy()
}

/// Number protocol shared by all scalars.
pub fn generic_table() -> ffi::PyNumberMethods {
    macro_rules! binary {
        ($op:ident) => {
            Some(slot!(binary |a: &Obj<'py>, b: &Obj<'py>| generic_binary(a, b, Op::$op)))
        };
    }
    macro_rules! unary {
        ($slot:ident) => {
            Some(slot!(unary PyAny, |slf: &Obj<'py>| generic_unary(slf, |table| table.$slot)))
        };
    }
    // SAFETY: null slots are valid.
    let empty: ffi::PyNumberMethods = unsafe { std::mem::zeroed() };
    ffi::PyNumberMethods {
        nb_add: binary!(add),
        nb_subtract: binary!(subtract),
        nb_multiply: binary!(multiply),
        nb_remainder: binary!(remainder),
        nb_divmod: binary!(divmod),
        nb_power: Some(
            slot!(ternary |a: &Obj<'py>, b: &Obj<'py>, modulo: &Obj<'py>| {
                if modulo.is_none() { generic_binary(a, b, Op::power) } else { not_implemented(a.py()) }
            }),
        ),
        nb_negative: unary!(nb_negative),
        nb_positive: unary!(nb_positive),
        nb_absolute: unary!(nb_absolute),
        nb_bool: Some(slot!(truth PyAny, generic_truth)),
        nb_invert: unary!(nb_invert),
        nb_lshift: binary!(left_shift),
        nb_rshift: binary!(right_shift),
        nb_and: binary!(bitwise_and),
        nb_xor: binary!(bitwise_xor),
        nb_or: binary!(bitwise_or),
        nb_int: unary!(nb_int),
        nb_float: unary!(nb_float),
        nb_floor_divide: binary!(floor_divide),
        nb_true_divide: binary!(divide),
        ..empty
    }
}
