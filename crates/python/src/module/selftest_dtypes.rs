//! Dtypes for the tests of [`user`]: one registered like NumPy's `rational`, and one with a class
//! and parameters like its `_ScaledFloatTestDType`. Tests compare them with those two.

use std::sync::{Arc, OnceLock};

use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyFloat, PyType};
use rustynumpy_core::cast::{CastInfo, CastLevel, CastLoop, CastOpts};
use rustynumpy_core::dtype::{
    DType, DTypeClass, ExtKind, TypeNum, UserClass, UserDType, promote_legacy_user,
};
use rustynumpy_core::dtype_ops::{DTypeOps, dtype_ops};
use rustynumpy_core::error::{Error, ErrorKind, Result};

use crate::dtype::user::{Conversion, register, register_class};
use crate::dtype::{DTYPE, Descriptor, fresh, of};
use crate::parse_tuple;
use crate::runtime::args::number;
use crate::runtime::{Method, Object, OrRaise, StaticType, TypeBuilder, slot};

fn void_ops() -> &'static DTypeOps {
    static OPS: OnceLock<DTypeOps> = OnceLock::new();
    OPS.get_or_init(|| dtype_ops(&DType::VOID0))
}

// ---------------------------------------------------------------------------------------------
// fractions

/// Two `i32`: the numerator and the denominator minus one.
struct Fraction;
static FRACTION: Fraction = Fraction;

fn safe(from: DTypeClass, to: DTypeClass) -> bool {
    use TypeNum::*;
    match (from.type_num(), to.type_num()) {
        (Some(from), None) => matches!(from, Bool | Byte | Short | Int | Long),
        (None, Some(to)) => to == Double,
        _ => true,
    }
}

impl UserDType for Fraction {
    fn class_name(&self) -> &str {
        "numpy.dtype[rational]"
    }
    fn name(&self, _: &DType) -> String {
        "rational".to_owned()
    }
    fn kind(&self) -> char {
        'V'
    }
    fn char(&self) -> char {
        'r'
    }
    fn itemsize(&self) -> usize {
        8
    }
    fn alignment(&self) -> usize {
        4
    }
    fn cast_info(
        &self,
        from: &DType,
        to: DTypeClass,
        given: Option<&DType>,
    ) -> Result<Option<CastInfo>> {
        use TypeNum::*;
        let common = |n| matches!(n, Bool | Byte | Short | Int | Long | Void | Object);
        let exists = match (from.class().type_num(), to.type_num()) {
            (Some(n), None) => common(n),
            (None, Some(n)) => common(n) || matches!(n, Float | Double),
            _ => true,
        };
        let level = match from.class() {
            own if own == to => CastLevel::No,
            _ if matches!(to.type_num(), Some(Void | Object)) => CastLevel::Safe,
            other if safe(other, to) => CastLevel::Safe,
            _ => CastLevel::Unsafe,
        };
        let target = match (to.type_num(), given) {
            (_, Some(dtype)) => dtype.clone(),
            (Some(Void), None) => DType::void(8),
            _ => to.default_dtype(),
        };
        let mut info = CastInfo::new(target, level);
        if to.type_num() == Some(Void) {
            info.view_offset = Some(0);
        }
        Ok(exists.then_some(info))
    }
    fn cast_loop(&self, from: &DType, to: &DType, _: CastOpts) -> Result<CastLoop> {
        let (from, to) = (from.num(), to.num());
        Ok(CastLoop::from_closure(move |src, src_stride, dst, dst_stride, n| {
            for i in 0..n as isize {
                // SAFETY: the caller passes `n` elements on each side.
                unsafe {
                    convert(from, src.offset(i * src_stride), to, dst.offset(i * dst_stride))?
                }
            }
            Ok(())
        }))
    }
    fn promote(&self, own: &DType, other: &DType) -> Result<Option<DType>> {
        let DTypeClass::User(class) = own.class() else { unreachable!("own class") };
        Ok(promote_legacy_user(class, other.class(), safe).map(|c| c.default_dtype()))
    }
    fn ops(&self) -> &DTypeOps {
        void_ops()
    }
}

/// # Safety
/// Both addresses must hold an element of the type.
unsafe fn convert(from: TypeNum, src: *const u8, to: TypeNum, dst: *mut u8) -> Result<()> {
    macro_rules! read {
        ($T:ty) => {
            // SAFETY: passed on.
            [unsafe { src.cast::<$T>().read_unaligned() } as i32, 0]
        };
    }
    macro_rules! write {
        ($value:expr) => {{
            let value = $value;
            // SAFETY: passed on.
            unsafe {
                std::ptr::copy_nonoverlapping((&raw const value).cast(), dst, size_of_val(&value))
            }
        }};
    }
    let missing = || Err(Error::new(ErrorKind::NotImplemented, "no such cast in this test"));
    let [n, d] = match from {
        TypeNum::Bool | TypeNum::Byte => read!(i8),
        TypeNum::Short => read!(i16),
        TypeNum::Int => read!(i32),
        TypeNum::Long => read!(i64),
        // SAFETY: passed on.
        TypeNum::User => unsafe { src.cast::<[i32; 2]>().read_unaligned() },
        _ => return missing(),
    };
    let quotient = f64::from(n) / (f64::from(d) + 1.0);
    match to {
        TypeNum::Bool => write!(u8::from(n != 0)),
        TypeNum::Byte => write!(quotient as i8),
        TypeNum::Short => write!(quotient as i16),
        TypeNum::Int => write!(quotient as i32),
        TypeNum::Long => write!(quotient as i64),
        TypeNum::Float => write!(quotient as f32),
        TypeNum::Double => write!(quotient),
        TypeNum::User => write!([n, d]),
        _ => return missing(),
    }
    Ok(())
}

static FRACTION_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();

unsafe fn load_fraction<'py>(py: Python<'py>, _: &DType, src: *const u8) -> PyResult<Object<'py>> {
    // SAFETY: an element.
    let [n, d] = unsafe { src.cast::<[i32; 2]>().read_unaligned() };
    let class = FRACTION_TYPE.get(py).expect("the dtype was registered with it").bind(py);
    class.call1((n, d + 1))
}

unsafe fn store_fraction(object: &Object<'_>, _: &DType, dst: *mut u8) -> PyResult<()> {
    let py = object.py();
    let class = FRACTION_TYPE.get(py).expect("the dtype was registered with it").bind(py);
    let pair: [i32; 2] = match object.is_instance(class)? {
        true => [object.getattr("n")?.extract()?, object.getattr("d")?.extract()?],
        false => {
            // SAFETY: a valid object; the result is a new reference or null.
            let index = unsafe {
                Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyNumber_Index(object.as_ptr()))?
            };
            [index.extract()?, 1]
        }
    };
    if pair[1] < 1 {
        return Err(PyZeroDivisionError::new_err("denominator"));
    }
    // SAFETY: an element.
    unsafe { dst.cast::<[i32; 2]>().write_unaligned([pair[0], pair[1] - 1]) };
    Ok(())
}

/// `register_fraction(type)`: the dtype for objects with `n` and `d`, made by `type(n, d)`.
pub fn register_fraction<'py>(_: &Object<'py>, ty: &Object<'py>) -> PyResult<Object<'py>> {
    let py = ty.py();
    let ty = ty.cast::<PyType>()?;
    let known = FRACTION_TYPE.get_or_init(py, || ty.clone().unbind());
    let conversion = Conversion {
        load: load_fraction,
        store: store_fraction,
        cast_name: None,
        is_known: None,
        discover: None,
    };
    let class = register(py, &FRACTION, conversion, known.bind(py))?;
    crate::dtype::object(py, &class.dtype(None))
}

// ---------------------------------------------------------------------------------------------
// scaled numbers

/// `f64` that stand for themselves times the parameter.
struct Scaled;
static SCALED: Scaled = Scaled;

const SCALED_NAME: &str = "numpy._ScaledFloatTestDType";

fn scaling(dtype: &DType) -> f64 {
    let ExtKind::User { params: Some(params), .. } = dtype.ext_kind() else { return 1.0 };
    params.downcast_ref::<f64>().copied().unwrap_or(1.0)
}

fn scaled(class: UserClass, scaling: f64) -> DType {
    class.dtype((scaling != 1.0).then(|| Arc::new(scaling) as _))
}

impl UserDType for Scaled {
    fn class_name(&self) -> &str {
        SCALED_NAME
    }
    fn name(&self, dtype: &DType) -> String {
        format!("_ScaledFloatTestDType{}", dtype.itemsize() * 8)
    }
    fn repr(&self, dtype: &DType) -> Option<String> {
        Some(format!("_ScaledFloatTestDType(scaling={:?})", scaling(dtype)))
    }
    fn kind(&self) -> char {
        '\0'
    }
    fn char(&self) -> char {
        '\0'
    }
    fn itemsize(&self) -> usize {
        8
    }
    fn alignment(&self) -> usize {
        8
    }
    fn is_legacy(&self) -> bool {
        false
    }
    fn is_parametric(&self) -> bool {
        true
    }
    fn is_equivalent(&self, a: &DType, b: &DType) -> bool {
        scaling(a) == scaling(b)
    }
    fn cast_info(
        &self,
        from: &DType,
        to: DTypeClass,
        given: Option<&DType>,
    ) -> Result<Option<CastInfo>> {
        Ok(match (from.class().type_num(), to.type_num()) {
            (None, None) => {
                let target = given.unwrap_or(from).clone();
                let level = match (scaling(from), scaling(&target)) {
                    (a, b) if a == b => CastLevel::No,
                    (a, b) if a == -b => CastLevel::Equiv,
                    _ => CastLevel::SameKind,
                };
                Some(CastInfo::new(target, level))
            }
            // NumPy's cast has a factor of 1. The rest is another cast before or after.
            (Some(TypeNum::Double), None) | (None, Some(TypeNum::Double)) => {
                let factor = if from.num() == TypeNum::Double { given } else { Some(from) };
                let level = match factor.map_or(1.0, scaling) {
                    1.0 => CastLevel::No,
                    -1.0 => CastLevel::Equiv,
                    _ => CastLevel::SameKind,
                };
                Some(CastInfo::new(given.cloned().unwrap_or_else(|| to.default_dtype()), level))
            }
            (None, Some(TypeNum::Bool)) => Some(CastInfo::new(DType::BOOL, CastLevel::Unsafe)),
            _ => None,
        })
    }
    fn cast_loop(&self, from: &DType, to: &DType, _: CastOpts) -> Result<CastLoop> {
        let factor = scaling(from) / scaling(to);
        let truth = to.num() == TypeNum::Bool;
        Ok(CastLoop::from_closure(move |src, src_stride, dst, dst_stride, n| {
            if !truth && (!factor.is_finite() || factor == 0.0) {
                let text = "error raised inside the core-loop: non-finite factor!";
                return Err(Error::new(ErrorKind::Type, text));
            }
            for i in 0..n as isize {
                // SAFETY: the caller passes `n` elements on each side.
                unsafe {
                    let value = src.offset(i * src_stride).cast::<f64>().read_unaligned();
                    let dst = dst.offset(i * dst_stride);
                    match truth {
                        true => dst.write(u8::from(value != 0.0)),
                        false => dst.cast::<f64>().write_unaligned(value * factor),
                    }
                }
            }
            Ok(())
        }))
    }
    fn promote(&self, own: &DType, other: &DType) -> Result<Option<DType>> {
        let larger = || if scaling(own) >= scaling(other) { own } else { other };
        Ok(match other.num() {
            TypeNum::User if other.class() == own.class() => Some(larger().clone()),
            TypeNum::Double => Some(own.class().default_dtype()),
            _ => None,
        })
    }
    fn ops(&self) -> &DTypeOps {
        void_ops()
    }
}

unsafe fn load_scaled<'py>(
    py: Python<'py>,
    dtype: &DType,
    src: *const u8,
) -> PyResult<Object<'py>> {
    // SAFETY: an element.
    let value = unsafe { src.cast::<f64>().read_unaligned() };
    Ok(PyFloat::new(py, value * scaling(dtype)).into_any())
}

unsafe fn store_scaled(object: &Object<'_>, dtype: &DType, dst: *mut u8) -> PyResult<()> {
    if !object.is_exact_instance_of::<PyFloat>() {
        return Err(PyNotImplementedError::new_err("Currently only accepts floats"));
    }
    let value = object.extract::<f64>()? / scaling(dtype);
    // SAFETY: an element.
    unsafe { dst.cast::<f64>().write_unaligned(value) };
    Ok(())
}

fn scaled_cast_name(from: DTypeClass, to: DTypeClass) -> Option<(&'static str, bool)> {
    Some(match (from.type_num(), to.type_num()) {
        (None, None) => ("sfloat_to_sfloat_cast", true),
        (Some(TypeNum::Double), None) => ("float_to_sfloat_cast", false),
        (None, Some(TypeNum::Double)) => ("sfloat_to_float_cast", false),
        (None, Some(TypeNum::Bool)) => ("sfloat_to_bool_cast", false),
        _ => return None,
    })
}

fn is_float(ty: &Bound<'_, PyType>) -> bool {
    ty.is(ty.py().get_type::<PyFloat>())
}

static SCALED_CLASS: OnceLock<UserClass> = OnceLock::new();

static SCALED_TYPE: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._ScaledFloatTestDType")
        .base(&DTYPE.get(py)?)
        .instances_of::<Descriptor>()
        .slots(&[slot::tp_new(|cls, args, kwargs| {
            parse_tuple!(args, kwargs, c"|d:_ScaledFloatTestDType", [c"scaling"],
                scaling: number(1.0));
            made(cls.py(), scaling)
        })])
        .methods(&[
            Method::one_arg(c"scaled_by", |slf, factor| {
                if !factor.is_instance_of::<PyFloat>() {
                    let text = "Scaling factor must be a python float.";
                    return Err(PyTypeError::new_err(text));
                }
                made(slf.py(), own_scaling(slf) * factor.extract::<f64>()?)
            }),
            Method::no_args(c"get_scaling", |slf| {
                Ok(PyFloat::new(slf.py(), own_scaling(slf)).into_any())
            }),
            Method::no_args(c"__reduce__", |slf| {
                Ok((slf.get_type(), (own_scaling(slf),)).into_pyobject(slf.py())?.into_any())
            }),
        ])
        .build(py)
});

fn own_scaling(slf: &Object<'_>) -> f64 {
    of(slf).map_or(1.0, scaling)
}

fn made(py: Python<'_>, scaling: f64) -> PyResult<Object<'_>> {
    static PLAIN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let class = *SCALED_CLASS.get().ok_or_else(|| PyTypeError::new_err("not registered yet"))?;
    let new = || fresh(py, scaled(class, scaling));
    match scaling == 1.0 {
        true => Ok(PLAIN.get_or_try_init(py, || new().map(Bound::unbind))?.bind(py).clone()),
        false => new(),
    }
}

/// `scaled_dtype()`: the class
pub fn scaled_dtype<'py>(module: &Object<'py>) -> PyResult<Object<'py>> {
    let py = module.py();
    let class = SCALED_TYPE.get(py)?;
    if SCALED_CLASS.get().is_none() {
        let cast_name = Some(scaled_cast_name as fn(_, _) -> _);
        // Other numbers become `float64` or `int64` first.
        let is_known = Some(is_float as fn(&Bound<'_, PyType>) -> bool);
        let conversion = Conversion {
            load: load_scaled,
            store: store_scaled,
            cast_name,
            is_known,
            discover: None,
        };
        let registered = register_class(py, &SCALED, conversion, &class, None)?;
        SCALED_CLASS.set(registered).map_err(|_| Error::runtime("registered twice")).or_raise()?;
    }
    Ok(class.into_any())
}
