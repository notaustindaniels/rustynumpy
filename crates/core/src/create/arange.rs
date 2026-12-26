//! `np.arange` (`PyArray_ArangeObj` in `ctors.c`, the `fill` functions of
//! `arraytypes.c.src`).

use std::sync::{Arc, Mutex, PoisonError};

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive};
use rustynumpy_math::fpe::FpFlags;

use super::pack::{real_number, weak_from_scalar};
use super::setitem::{python_type, store_weak, to_complex, to_float};
use crate::args::Order;
use crate::array::NdArray;
use crate::dtype::{DType, DTypeClass, ResultArg, TypeNum, promote_types, result_type};
use crate::element::{Complex, Element, c64, c128, f16};
use crate::error::{Error, ErrorKind, Result};
use crate::errstate::{self, ErrCall, ErrMode};
use crate::object::{BinOp, ObjectRef, runtime};
use crate::operand::{Operand, WeakScalar};
use crate::umath;

/// Options of [`arange_with`].
#[derive(Clone, Debug, Default)]
pub struct ArangeOpts {
    /// Dtype of the result. By default the common one of the arguments, and at
    /// least `int64`.
    pub dtype: Option<DType>,
    /// Which of `start`, `stop` and `step` are arrays without axes, not NumPy's scalars. Those
    /// wrap around silently, while scalars warn about "overflow encountered in scalar add".
    pub arrays: [bool; 3],
    #[doc(hidden)]
    pub __more: (),
}

/// Evenly spaced values from `start` to before `stop`: `np.arange(start, stop,
/// step)`.
///
/// ```
/// use rustynumpy_core::create::arange;
/// assert_eq!(arange(0, 5, 2)?.to_vec::<i64>()?, [0, 2, 4]);
/// assert_eq!(arange(1.0, 0.0, -0.5)?.to_vec::<f64>()?, [1.0, 0.5]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn arange(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    step: impl Into<Operand>,
) -> Result<NdArray> {
    arange_with(start, stop, step, &ArangeOpts::default())
}

/// `np.arange(start, stop, step, dtype)`. `bool` counts as the integers 0 and 1.
pub fn arange_with(
    start: impl Into<Operand>,
    stop: impl Into<Operand>,
    step: impl Into<Operand>,
    opts: &ArangeOpts,
) -> Result<NdArray> {
    let (start, stop, step) = (start.into(), stop.into(), step.into());
    let given = opts.dtype.as_ref();
    let is_datetime = |v: &Operand| matches!(v, Operand::Array(a) if a.dtype().num().is_datetime());
    if given.is_some_and(|d| d.num().is_datetime())
        || given.is_none() && [&start, &stop, &step].into_iter().any(is_datetime)
    {
        return datetime_arange(&start, &stop, &step, given);
    }

    let dtype = match given {
        Some(d) => d.clone(),
        None => {
            let mut common = DType::I64;
            for v in [&start, &stop, &step] {
                common = match v {
                    Operand::Array(a) => promote_types(&common, a.dtype())?,
                    Operand::Weak(v) => promote_types(&common, &v.discovered_dtype())?,
                };
            }
            common
        }
    };
    let native = dtype.to_native();
    let num = native.num();
    let user_fill = match native.class() {
        DTypeClass::User(class) => class.get().fill(),
        _ => None,
    };
    if !(num.is_bool() || num.is_number() || num == TypeNum::Object || user_fill.is_some()) {
        return Err(Error::type_(format!(
            "arange() not supported for inputs with DType {}.",
            dtype.class()
        )));
    }

    let (length, next) = length_and_next([&start, &stop, &step], opts.arrays, num.is_complex())
        .map_err(|e| if e.kind() == ErrorKind::Overflow { too_long() } else { e })?;
    // SAFETY: the elements exist, all are written, and `out` is new.
    let out = unsafe {
        let out = NdArray::uninit(length, &native, Order::C)?;
        let first = out.data_ptr();
        if length > 0 {
            store_operand(&start, opts.arrays[0], &native, first)?;
        }
        if length > 1 {
            store_operand(&next, false, &native, first.add(native.itemsize()))?;
        }
        if length > 2 {
            match user_fill {
                Some(fill) => fill(&native, first, length)?,
                None => fill(num, first, length)?,
            }
        }
        out
    };
    if dtype.is_equivalent(&native) { Ok(out) } else { out.astype(dtype) }
}

/// Continue the arithmetic progression that the first two elements of a new one-dimensional array
/// begin, as `arange` does for its results.
pub fn continue_arange(out: &NdArray) -> Result<()> {
    let num = out.dtype().num();
    if out.ndim() != 1 || !out.is_c_contiguous() || !out.dtype().is_native() {
        crate::bail!(Runtime, "only arrays that `arange` makes can be continued");
    }
    let user_fill = match out.dtype().class() {
        DTypeClass::User(class) => class.get().fill(),
        _ => None,
    };
    if !(num.is_bool() || num.is_number() || num == TypeNum::Object || user_fill.is_some()) {
        crate::bail!(Type, "arange() not supported for inputs with DType {}.", out.dtype().class());
    }
    if out.size() > 2 {
        // SAFETY: the elements lie next to each other, and the first two are written.
        unsafe {
            match user_fill {
                Some(fill) => fill(out.dtype(), out.data_ptr(), out.size())?,
                None => fill(num, out.data_ptr(), out.size())?,
            }
        }
    }
    Ok(())
}

/// `datetime_arange`: at least one argument or the dtype is a time.
fn datetime_arange(
    _start: &Operand,
    _stop: &Operand,
    _step: &Operand,
    _dtype: Option<&DType>,
) -> Result<NdArray> {
    crate::bail!(NotImplemented, "arange of datetime64 and timedelta64 is not implemented yet")
}

fn too_long() -> Error {
    Error::value("Maximum allowed size exceeded")
}

/// Write an element. Object arrays keep the types of scalars, and arrays without axes (`is_array`)
/// as they are.
unsafe fn store_operand(
    value: &Operand,
    is_array: bool,
    dtype: &DType,
    dst: *mut u8,
) -> Result<()> {
    let value = match value {
        Operand::Weak(v) => v.clone(),
        Operand::Array(a)
            if dtype.num() == TypeNum::Object && a.dtype().num() != TypeNum::Object =>
        {
            let object = match is_array {
                true => runtime().from_array(a)?,
                // Python's `bool` comes as an array, too.
                false if a.dtype().num().is_bool() => runtime().from_scalar(&a.to_scalar()?)?,
                false => runtime().from_numpy_scalar(&a.to_scalar()?)?,
            };
            unsafe { object.store(dst) };
            return Ok(());
        }
        Operand::Array(a)
            if matches!(dtype.num(), TypeNum::Object | TypeNum::User)
                || a.dtype().num() == TypeNum::Object =>
        {
            let element = a.astype(dtype)?;
            let kernel = crate::cast::get_cast(dtype, dtype, Default::default())?;
            return unsafe { kernel.call(element.data_ptr(), 0, dst, 0, 1) };
        }
        Operand::Array(a) => match weak_from_scalar(&a.to_scalar()?)? {
            v if dtype.num().is_complex() || dtype.num().is_bool() => v,
            v => real_number(v)?,
        },
    };
    unsafe { store_weak(&value, dtype, dst) }
}

/// `_calc_length`: number of elements, and the second of them if there is any.
fn length_and_next(
    [start, stop, step]: [&Operand; 3],
    arrays: [bool; 3],
    complex: bool,
) -> Result<(usize, Operand)> {
    let (start, stop, step) = (&plain(start)?, &plain(stop)?, &plain(step)?);
    let [start_array, stop_array, step_array] = arrays;
    // Every result is a scalar, if it has no axes.
    let distance = subtract(stop, start, stop_array || start_array)?;
    let moves = is_nonzero(&distance)?;
    let steps = divide(&distance, step, step_array)?;
    let length = match as_number(&steps, complex)? {
        WeakScalar::Complex(v) if complex => ceil(v.re)?.min(ceil(v.im)?),
        WeakScalar::Complex(_) => {
            crate::bail!(Type, "must be real number, not complex")
        }
        v => {
            let v = to_float(&v)?;
            // The quotient can underflow, and the step can be infinite.
            if moves && !is_nonzero(&steps)? { !v.is_sign_negative() as isize } else { ceil(v)? }
        }
    };
    if length <= 0 {
        return Ok((0, 0.into()));
    }
    Ok((length as usize, add(start, step, start_array || step_array)?))
}

/// `_arange_safe_ceil_to_intp`
fn ceil(v: f64) -> Result<isize> {
    let v = v.ceil();
    if v.is_nan() {
        crate::bail!(Value, "arange: cannot compute length");
    }
    if (isize::MIN as f64..=isize::MAX as f64).contains(&v) {
        Ok(v as isize)
    } else {
        Err(too_long())
    }
}

/// Python's arithmetic takes `bool` as an integer.
fn plain(v: &Operand) -> Result<Operand> {
    match v {
        Operand::Array(a) if a.ndim() == 0 && a.dtype().num().is_bool() => {
            Ok(Operand::Weak(weak_from_scalar(&a.to_scalar()?)?))
        }
        v => Ok(v.clone()),
    }
}

/// `float(v)`, or the complex number if `complex` ones are possible.
fn as_number(v: &Operand, complex: bool) -> Result<WeakScalar> {
    match v {
        Operand::Weak(v) => Ok(v.clone()),
        Operand::Array(a) if a.ndim() > 0 => {
            crate::bail!(Type, "only 0-dimensional arrays can be converted to Python scalars")
        }
        Operand::Array(a) if matches!(a.dtype().num(), TypeNum::Object | TypeNum::User) => {
            Ok(WeakScalar::Float(a.astype(DType::F64)?.item()?))
        }
        Operand::Array(a) => {
            let v = weak_from_scalar(&a.to_scalar()?)?;
            // Of NumPy's complex scalars, only `complex128` is a Python `complex`.
            if complex && a.dtype().num() == TypeNum::CDouble { Ok(v) } else { real_number(v) }
        }
    }
}

fn is_nonzero(v: &Operand) -> Result<bool> {
    match v {
        Operand::Weak(WeakScalar::Int(v)) => Ok(!v.is_zero()),
        Operand::Weak(v) => {
            let v = to_complex(v)?;
            Ok(v.re != 0.0 || v.im != 0.0)
        }
        Operand::Array(a) if a.size() == 0 => crate::bail!(
            Value,
            "The truth value of an empty array is ambiguous. Use `array.size > 0` to check that \
             an array is not empty."
        ),
        Operand::Array(a) if a.size() != 1 => crate::bail!(
            Value,
            "The truth value of an array with more than one element is ambiguous. Use a.any() or \
             a.all()"
        ),
        Operand::Array(a) => a.astype(DType::BOOL)?.item(),
    }
}

// Python's arithmetic for two plain numbers; everything else goes through ufuncs.

/// Ufuncs know no arithmetic of text, but Python names its operator.
fn reject_text(op: char, a: &Operand, b: &Operand) -> Result<()> {
    let name = |v: &Operand| match v {
        Operand::Weak(v) => Some(python_type(v)),
        Operand::Array(a) if a.dtype().num() == TypeNum::Unicode => Some("str"),
        Operand::Array(a) if a.dtype().num() == TypeNum::String => Some("bytes"),
        Operand::Array(_) => None,
    };
    match (a, b, name(a), name(b)) {
        (Operand::Weak(_), Operand::Weak(_), ..) => Ok(()),
        (_, _, Some(a), Some(b)) => {
            crate::bail!(Type, "unsupported operand type(s) for {op}: '{a}' and '{b}'")
        }
        _ => Ok(()),
    }
}

/// Keeps the errors of a ufunc, to report them under another name.
#[derive(Default)]
struct Raised(Mutex<FpFlags>);
impl ErrCall for Raised {
    fn call(&self, _: &str, flags: FpFlags) -> Result<()> {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) |= flags;
        Ok(())
    }
    fn write(&self, _: &str) -> Result<()> {
        Ok(())
    }
}

/// The arithmetic of NumPy's scalars (`scalarmath.c.src`): results of the ufunc, but errors have
/// a name of their own, and integers report an overflow. `exact` is the result for integers,
/// where it can be another one than that of the ufunc.
///
/// There is only the ufunc if one of the numbers is an array (`arrays`), if NumPy's `bool` has
/// to do the work, and if the common dtype is not the one of a NumPy scalar.
pub(crate) fn scalar_arithmetic(
    name: &str,
    a: &Operand,
    b: &Operand,
    arrays: bool,
    ufunc: impl FnOnce(&Operand, &Operand) -> Result<NdArray>,
    exact: impl FnOnce(BigInt, BigInt) -> Option<BigInt>,
) -> Result<Operand> {
    let is_bool = |v: &Operand| matches!(v, Operand::Array(a) if a.dtype().num().is_bool());
    let is_number = |v: &Operand| match v {
        Operand::Weak(_) => true,
        Operand::Array(a) => a.ndim() == 0 && (a.dtype().num().is_number() || is_bool(v)),
    };
    let by_bool = is_bool(a) || is_bool(b) && matches!(a, Operand::Weak(_));
    if arrays || by_bool || !is_number(a) || !is_number(b) {
        return Ok(ufunc(a, b)?.into());
    }
    let dtype = result_type([ResultArg::from(a), ResultArg::from(b)])?;
    let has_it = |v: &Operand| matches!(v, Operand::Array(a) if a.dtype().num() == dtype.num());
    if !has_it(a) && !has_it(b) {
        return Ok(ufunc(a, b)?.into());
    }
    // The conversion of Python's number to a small float overflows under a name of its own.
    let converted = |v: &Operand| match v {
        Operand::Weak(w) if dtype.num().is_float() || dtype.num().is_complex() => {
            Ok(w.to_array(&dtype)?.into())
        }
        v => Ok::<Operand, Error>(v.clone()),
    };
    let (a, b) = (&converted(a)?, &converted(b)?);
    let raised = Arc::new(Raised::default());
    let mut state = errstate::current()?.with_mode(errstate::ALL, ErrMode::Call);
    state.call = Some(raised.clone());
    let result = Operand::from(errstate::with(state, || ufunc(a, b))?);
    let mut flags = *raised.0.lock().unwrap_or_else(PoisonError::into_inner);
    let integer = |v: &Operand| match v {
        Operand::Weak(WeakScalar::Int(v)) => Ok(Some(v.to_bigint())),
        Operand::Array(a) if a.dtype().num().is_integer() || a.dtype().num().is_bool() => {
            weak_from_scalar(&a.to_scalar()?).map(|v| match v {
                WeakScalar::Int(v) => Some(v.to_bigint()),
                _ => None,
            })
        }
        _ => Ok(None),
    };
    if let (Some(x), Some(y), Some(r)) = (integer(a)?, integer(b)?, integer(&result)?)
        && exact(x, y).is_some_and(|exact| exact != r)
    {
        flags |= FpFlags::OVERFLOW;
    }
    errstate::report(name, flags)?;
    Ok(result)
}

/// `float64` is a Python `float`, so `complex` numbers on its left calculate without NumPy.
fn for_complex(a: &Operand, b: &Operand, arrays: bool) -> Result<Operand> {
    match (a, b) {
        (Operand::Weak(WeakScalar::Complex(_)), Operand::Array(v))
            if !arrays && v.ndim() == 0 && v.dtype().num() == TypeNum::Double =>
        {
            Ok(Operand::Weak(weak_from_scalar(&v.to_scalar()?)?))
        }
        _ => Ok(b.clone()),
    }
}

pub(crate) fn subtract(a: &Operand, b: &Operand, arrays: bool) -> Result<Operand> {
    let b = &for_complex(a, b, arrays)?;
    let (Operand::Weak(x), Operand::Weak(y)) = (a, b) else {
        reject_text('-', a, b)?;
        return scalar_arithmetic(
            "scalar subtract",
            a,
            b,
            arrays,
            |a, b| umath::subtract(a, b),
            |x, y| Some(x - y),
        );
    };
    Ok(Operand::Weak(match (x, y) {
        (WeakScalar::Int(x), WeakScalar::Int(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) if x.checked_sub(y).is_some() => WeakScalar::Int((x - y).into()),
            _ => WeakScalar::Int((x.to_bigint() - y.to_bigint()).into()),
        },
        (WeakScalar::Complex(_), _) | (_, WeakScalar::Complex(_)) => {
            WeakScalar::Complex(to_complex(x)? - to_complex(y)?)
        }
        _ => WeakScalar::Float(to_float(x)? - to_float(y)?),
    }))
}

fn add(a: &Operand, b: &Operand, arrays: bool) -> Result<Operand> {
    let b = &for_complex(a, b, arrays)?;
    let (Operand::Weak(x), Operand::Weak(y)) = (a, b) else {
        return scalar_arithmetic(
            "scalar add",
            a,
            b,
            arrays,
            |a, b| umath::add(a, b),
            |x, y| Some(x + y),
        );
    };
    Ok(Operand::Weak(match (x, y) {
        (WeakScalar::Int(x), WeakScalar::Int(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) if x.checked_add(y).is_some() => WeakScalar::Int((x + y).into()),
            _ => WeakScalar::Int((x.to_bigint() + y.to_bigint()).into()),
        },
        (WeakScalar::Complex(_), _) | (_, WeakScalar::Complex(_)) => {
            WeakScalar::Complex(to_complex(x)? + to_complex(y)?)
        }
        _ => WeakScalar::Float(to_float(x)? + to_float(y)?),
    }))
}

/// Python's `a / b`. `arrays`: arrays without axes are arrays and not NumPy's scalars, which
/// matters for warnings.
pub fn divide(a: &Operand, b: &Operand, arrays: bool) -> Result<Operand> {
    let b = &for_complex(a, b, arrays)?;
    let (Operand::Weak(x), Operand::Weak(y)) = (a, b) else {
        reject_text('/', a, b)?;
        // The quotient of integers is a float, for which there is no exact result to compare.
        return scalar_arithmetic(
            "scalar divide",
            a,
            b,
            arrays,
            |a, b| umath::true_divide(a, b),
            |_, _| None,
        );
    };
    Ok(Operand::Weak(match (x, y) {
        (WeakScalar::Int(x), WeakScalar::Int(y)) => {
            if y.is_zero() {
                crate::bail!(ZeroDivision, "division by zero");
            }
            WeakScalar::Float(match (x.as_i64(), y.as_i64()) {
                (Some(x), Some(y))
                    if (x as f64) as i128 == x as i128 && (y as f64) as i128 == y as i128 =>
                {
                    x as f64 / y as f64
                }
                _ => divide_big(&x.to_bigint(), &y.to_bigint())?,
            })
        }
        (WeakScalar::Complex(_), _) | (_, WeakScalar::Complex(_)) => {
            WeakScalar::Complex(divide_complex(to_complex(x)?, to_complex(y)?)?)
        }
        _ => {
            let (x, y) = (to_float(x)?, to_float(y)?);
            if y == 0.0 {
                crate::bail!(ZeroDivision, "float division by zero");
            }
            WeakScalar::Float(x / y)
        }
    }))
}

/// Correctly rounded quotient of two integers.
fn divide_big(x: &BigInt, y: &BigInt) -> Result<f64> {
    let negative = x.is_negative() != y.is_negative();
    let (x, y) = (x.magnitude(), y.magnitude());
    // Shift so that the quotient has 66 or 67 bits, more than enough to round.
    let shift = 66 + y.bits() as i64 - x.bits() as i64;
    let (mut x, mut y) = (x.clone(), y.clone());
    if shift > 0 {
        x <<= shift;
    } else {
        y <<= -shift;
    }
    let sticky = &x % &y != BigInt::ZERO.magnitude().clone();
    let q = (x / y).to_u128().expect("67 bits") | sticky as u128;
    let mut v = q as f64;
    let mut left = -shift;
    while left != 0 && v != 0.0 && v.is_finite() {
        let part = left.clamp(-1000, 1000);
        // The power of two from its exponent: `powi` need not be exact.
        v *= f64::from_bits(((1023 + part) as u64) << 52);
        left -= part;
    }
    if v.is_infinite() {
        crate::bail!(Overflow, "integer division result too large for a float");
    }
    Ok(if negative { -v } else { v })
}

/// `_Py_c_quot`
fn divide_complex(a: c128, b: c128) -> Result<c128> {
    if b.re == 0.0 && b.im == 0.0 {
        crate::bail!(ZeroDivision, "complex division by zero");
    }
    Ok(if b.re.abs() >= b.im.abs() {
        let ratio = b.im / b.re;
        let denom = b.re + b.im * ratio;
        Complex::new((a.re + a.im * ratio) / denom, (a.im - a.re * ratio) / denom)
    } else if b.im.abs() >= b.re.abs() {
        let ratio = b.re / b.im;
        let denom = b.re * ratio + b.im;
        Complex::new((a.re * ratio + a.im) / denom, (a.im * ratio - a.re) / denom)
    } else {
        Complex::new(f64::NAN, f64::NAN)
    })
}

/// Continue the sequence that starts with the first two elements.
///
/// # Safety
/// `ptr` must point to `n > 2` contiguous native elements of the type.
unsafe fn fill(num: TypeNum, ptr: *mut u8, n: usize) -> Result<()> {
    unsafe fn each<T: Element, D>(
        ptr: *mut u8,
        n: usize,
        delta: impl Fn(T, T) -> D,
        value: impl Fn(T, &D, usize) -> T,
    ) {
        unsafe {
            let start = T::read(ptr);
            let delta = delta(start, T::read(ptr.add(size_of::<T>())));
            for i in 2..n {
                T::write(ptr.add(i * size_of::<T>()), value(start, &delta, i));
            }
        }
    }
    macro_rules! integers {
        ($t:ty) => {{
            let (mut v, second) = (<$t>::read(ptr), <$t>::read(ptr.add(size_of::<$t>())));
            let delta = second.wrapping_sub(v);
            for i in 0..n {
                <$t>::write(ptr.add(i * size_of::<$t>()), v);
                v = v.wrapping_add(delta);
            }
        }};
    }
    macro_rules! floats {
        ($t:ty) => {
            each::<$t, $t>(ptr, n, |a, b| b - a, |a, d, i| a + i as $t * d)
        };
    }
    macro_rules! complex {
        ($t:ty, $part:ty) => {
            each::<$t, $t>(
                ptr,
                n,
                |a, b| b - a,
                |a, d, i| {
                    let i = i as $part;
                    Complex::new(a.re + i * d.re, a.im + i * d.im)
                },
            )
        };
    }
    unsafe {
        match num {
            TypeNum::Byte => integers!(i8),
            TypeNum::UByte => integers!(u8),
            TypeNum::Short => integers!(i16),
            TypeNum::UShort => integers!(u16),
            TypeNum::Int => integers!(i32),
            TypeNum::UInt => integers!(u32),
            TypeNum::Long | TypeNum::LongLong => integers!(i64),
            TypeNum::ULong | TypeNum::ULongLong => integers!(u64),
            TypeNum::Half => each::<f16, (f32, f32)>(
                ptr,
                n,
                |a, b| (a.to_f32(), b.to_f32() - a.to_f32()),
                |_, (a, d), i| f16::from_f32(a + i as f32 * d),
            ),
            TypeNum::Float => floats!(f32),
            TypeNum::Double | TypeNum::LongDouble => floats!(f64),
            TypeNum::CFloat => complex!(c64, f32),
            TypeNum::CDouble | TypeNum::CLongDouble => complex!(c128, f64),
            TypeNum::Bool => crate::bail!(
                Type,
                "arange() is only supported for booleans when the result has at most length 2."
            ),
            _ => {
                let size = size_of::<crate::object::RawObject>();
                let rt = runtime();
                let mut last = ObjectRef::load(ptr);
                let delta = rt.binary(BinOp::Sub, &ObjectRef::load(ptr.add(size)), &last)?;
                // The second element again, which can differ from the stored one.
                last = rt.binary(BinOp::Add, &last, &delta)?;
                for i in 2..n {
                    last = rt.binary(BinOp::Add, &last, &delta)?;
                    last.clone().store(ptr.add(i * size));
                }
            }
        }
    }
    Ok(())
}
