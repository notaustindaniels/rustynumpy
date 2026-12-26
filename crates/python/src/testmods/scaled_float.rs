//! `_get_sfloat_dtype()`: numbers with a factor, like a unit, as an example of a dtype of the new
//! style with parameters (`_core/src/umath/_scaled_float_dtype.c`).

use std::cmp::Ordering;
use std::sync::{Arc, OnceLock};

use pyo3::exceptions::{PyNotImplementedError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyFloat;
use rustynumpy_core::bail;
use rustynumpy_core::cast::{CastInfo, CastLevel, CastLoop, CastOpts};
use rustynumpy_core::dtype::{
    ClassPattern, DType, DTypeClass, ExtKind, TypeNum, UserClass, UserDType,
};
use rustynumpy_core::dtype_ops::{CompareFn, DTypeOps};
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{
    Classes, LoopCtx, LoopDef, LoopFlags, ResolveArgs, Resolved, UFunc, table,
};

use super::objects;
use crate::dtype::user::{Conversion, register_class};
use crate::dtype::{DTYPE, Descriptor, fresh, of};
use crate::parse_tuple;
use crate::runtime::args::number;
use crate::runtime::{Method, Object, OrRaise, StaticType, TypeBuilder, slot};

/// A number is `value * scaling`, and only the value is stored.
struct ScaledFloat;
static SCALED_FLOAT: ScaledFloat = ScaledFloat;

/// The class, once [`GET`] was called for the first time.
static CLASS: OnceLock<UserClass> = OnceLock::new();

fn scaling(dtype: &DType) -> f64 {
    let ExtKind::User { params: Some(params), .. } = dtype.ext_kind() else { return 1.0 };
    params.downcast_ref::<f64>().copied().unwrap_or(1.0)
}

fn scaled(class: UserClass, scaling: f64) -> DType {
    class.dtype((scaling != 1.0).then(|| Arc::new(scaling) as _))
}

/// Of two dtypes that with the larger factor (`sfloat_common_instance`).
fn common<'a>(a: &'a DType, b: &'a DType) -> &'a DType {
    if scaling(a) >= scaling(b) { a } else { b }
}

/// Raised by the loops, not before, to see that their errors arrive.
fn check_factor(factor: f64) -> Result<()> {
    if factor.is_finite() && factor != 0.0 {
        return Ok(());
    }
    bail!(Type, "error raised inside the core-loop: non-finite factor!")
}

// ---------------------------------------------------------------------------------------------
// the dtype

impl UserDType for ScaledFloat {
    fn class_name(&self) -> &str {
        "numpy._ScaledFloatTestDType"
    }
    fn name(&self, dtype: &DType) -> String {
        format!("_ScaledFloatTestDType{}", dtype.itemsize() * 8)
    }
    fn repr(&self, dtype: &DType) -> Option<String> {
        let factor = Python::attach(|py| Ok(PyFloat::new(py, scaling(dtype)).repr()?.to_string()));
        let factor = factor.unwrap_or_else(|_: PyErr| scaling(dtype).to_string());
        Some(format!("_ScaledFloatTestDType(scaling={factor})"))
    }
    fn kind(&self) -> char {
        '\0'
    }
    fn char(&self) -> char {
        '\0'
    }
    fn itemsize(&self) -> usize {
        size_of::<f64>()
    }
    fn alignment(&self) -> usize {
        align_of::<f64>()
    }
    fn is_legacy(&self) -> bool {
        false
    }
    fn is_parametric(&self) -> bool {
        true
    }
    fn is_numeric(&self) -> bool {
        true
    }
    fn is_equivalent(&self, a: &DType, b: &DType) -> bool {
        scaling(a) == scaling(b)
    }

    /// The cast from and to `float64` is one without a factor. Together with that between two
    /// factors it is as safe as the latter.
    fn cast_info(
        &self,
        from: &DType,
        to: DTypeClass,
        given: Option<&DType>,
    ) -> Result<Option<CastInfo>> {
        let own = |dtype: &DType| dtype.class() == DTypeClass::User(own_class());
        if [from.class(), to].iter().any(|c| matches!(c, DTypeClass::User(c) if *c != own_class()))
        {
            return Ok(None);
        }
        let factors = match (from.num(), to.type_num()) {
            (TypeNum::User, None) => (scaling(from), scaling(given.unwrap_or(from))),
            (TypeNum::Double, None) => (1.0, given.map_or(1.0, scaling)),
            (TypeNum::User, Some(TypeNum::Double)) => (scaling(from), 1.0),
            (TypeNum::User, Some(TypeNum::Bool)) => {
                // The conversion calls itself unsafe, but `casting="same_kind"` does not ask it.
                return Ok(Some(CastInfo::new(DType::BOOL, CastLevel::SameKind)));
            }
            (TypeNum::Object, None) if given.is_none() => bail!(
                Type,
                "casting from object to the parametric DType {to} requires the specified output \
                 dtype instance. This may be a NumPy issue, since the correct instance should be \
                 discovered automatically, however."
            ),
            _ => {
                let target = given.cloned().unwrap_or_else(|| to.default_dtype());
                return Ok(objects::cast_info(from, &target));
            }
        };
        let swapped = from.is_swapped() || given.is_some_and(DType::is_swapped);
        let level = match factors {
            (a, b) if a == b && !swapped => CastLevel::No,
            (a, b) if a == b => CastLevel::Equiv,
            (a, b) if a == -b => CastLevel::Equiv,
            _ => CastLevel::SameKind,
        };
        let target = match given {
            Some(dtype) => dtype.clone(),
            None if own(from) && to == from.class() => from.clone(),
            None => to.default_dtype(),
        };
        Ok(Some(CastInfo::new(target, level)))
    }

    fn cast_loop(&self, from: &DType, to: &DType, _: CastOpts) -> Result<CastLoop> {
        if let Some(kernel) = objects::cast_loop(from, to) {
            return Ok(kernel);
        }
        let own = |dtype: &DType| {
            dtype.num() == TypeNum::Double || dtype.class() == DTypeClass::User(own_class())
        };
        if !own(from) || !(own(to) || to.num() == TypeNum::Bool) {
            bail!(Type, "Cannot cast array data from {from:?} to {to:?}.");
        }
        let factor = scaling(from) / scaling(to);
        let (swap_from, swap_to) = (from.is_swapped(), to.is_swapped());
        let truth = to.num() == TypeNum::Bool;
        Ok(CastLoop::from_closure(move |src, src_stride, dst, dst_stride, n| {
            if !truth {
                check_factor(factor)?;
            }
            for i in 0..n as isize {
                let dst = dst.wrapping_offset(i * dst_stride);
                // SAFETY: the caller passes `n` elements on each side.
                unsafe {
                    let bits = src.wrapping_offset(i * src_stride).cast::<u64>().read_unaligned();
                    let bits = if swap_from { bits.swap_bytes() } else { bits };
                    let value = f64::from_bits(bits);
                    if truth {
                        dst.write((value != 0.0).into());
                        continue;
                    }
                    let bits = (value * factor).to_bits();
                    let bits = if swap_to { bits.swap_bytes() } else { bits };
                    dst.cast::<u64>().write_unaligned(bits);
                }
            }
            Ok(())
        }))
    }

    fn promote(&self, own: &DType, other: &DType) -> Result<Option<DType>> {
        Ok(match other.num() {
            _ if other.class() == own.class() => Some(common(own, other).clone()),
            TypeNum::Double => Some(own.class().default_dtype()),
            _ => None,
        })
    }

    /// There is no order outside of `np.sort` and `np.argsort`, and elements are true if any bit is
    /// set.
    fn ops(&self) -> &DTypeOps {
        const OPS: &DTypeOps =
            &DTypeOps { compare: None, nonzero: None, argmax: None, argmin: None };
        OPS
    }
    fn sort_loop(&self) -> Option<CompareFn> {
        Some(compare)
    }
}

/// NaN comes last.
unsafe fn compare(_: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    // SAFETY: two elements.
    let (a, b) = unsafe { (a.cast::<f64>().read_unaligned(), b.cast::<f64>().read_unaligned()) };
    Ok(a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())))
}

unsafe fn load<'py>(py: Python<'py>, dtype: &DType, src: *const u8) -> PyResult<Object<'py>> {
    // SAFETY: an element.
    let value = unsafe { src.cast::<f64>().read_unaligned() };
    Ok(PyFloat::new(py, value * scaling(dtype)).into_any())
}

unsafe fn store(object: &Object<'_>, dtype: &DType, dst: *mut u8) -> PyResult<()> {
    if !object.is_exact_instance_of::<PyFloat>() {
        return Err(PyNotImplementedError::new_err("Currently only accepts floats"));
    }
    let value = object.extract::<f64>()? / scaling(dtype);
    // SAFETY: an element.
    unsafe { dst.cast::<f64>().write_unaligned(value) };
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// ufuncs

/// The product has the product of the factors. If an output is given, a cast follows.
fn multiply_dtypes(args: &ResolveArgs) -> Result<Resolved> {
    let [a, b] = inputs(args)?;
    let product = scaled(own_class(), scaling(a) * scaling(b));
    Ok(Resolved::new([a.clone(), b.clone(), product]))
}

unsafe fn multiply(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    // SAFETY: the caller passes operands of the dtypes of the loop.
    unsafe { each(args, dims, steps, |a, b| a * b) };
    Ok(())
}

/// The sum has the dtype of the output, or the larger one of the factors. The loop does the casts.
fn add_dtypes(args: &ResolveArgs) -> Result<Resolved> {
    let [a, b] = inputs(args)?;
    let out = args.given[2].as_ref().unwrap_or(common(a, b));
    let [x, y, z] = [a, b, out].map(scaling);
    let level = if x == z && y == z {
        CastLevel::No
    } else if x.abs() == z.abs() && y.abs() == z.abs() {
        CastLevel::Equiv
    } else {
        CastLevel::SameKind
    };
    Ok(Resolved { level, ..Resolved::new([a.clone(), b.clone(), out.clone()]) })
}

unsafe fn add(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let out = scaling(&ctx.dtypes[2]);
    let (x, y) = (scaling(&ctx.dtypes[0]) / out, scaling(&ctx.dtypes[1]) / out);
    check_factor(x)?;
    check_factor(y)?;
    // SAFETY: the caller passes operands of the dtypes of the loop.
    unsafe { each(args, dims, steps, |a, b| a * x + b * y) };
    Ok(())
}

/// Uses the loop for `float64` with one factor for all operands (`translate_loop_descrs`).
fn hypot_dtypes(args: &ResolveArgs) -> Result<Resolved> {
    let [a, b] = inputs(args)?;
    let dtype = common(a, b);
    Ok(Resolved::new([dtype.clone(), dtype.clone(), dtype.clone()]))
}

unsafe fn hypot(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    // SAFETY: the caller passes operands of the dtypes of the loop.
    unsafe { each(args, dims, steps, rustynumpy_math::real::hypot) };
    Ok(())
}

/// Reductions start from zero like those of `float64` (`wrapping_method_get_identity_function`).
unsafe fn hypot_initial(_: &LoopCtx, _: bool, out: *mut u8) -> Result<bool> {
    // SAFETY: the caller passes room for an element.
    unsafe { out.cast::<f64>().write_unaligned(0.0) };
    Ok(true)
}

fn inputs<'a>(args: &ResolveArgs<'a>) -> Result<[&'a DType; 2]> {
    match args.given {
        [Some(a), Some(b), _] => Ok([a, b]),
        _ => bail!(Runtime, "the dtypes of both inputs are needed"),
    }
}

/// # Safety
/// `args` must have `dims[0]` elements of `f64` for two inputs and an output.
unsafe fn each(args: &[*mut u8], dims: &[usize], steps: &[isize], f: impl Fn(f64, f64) -> f64) {
    for i in 0..dims[0] as isize {
        let at = |k: usize| args[k].wrapping_offset(i * steps[k]).cast::<f64>();
        // SAFETY: up to the caller.
        unsafe { at(2).write_unaligned(f(at(0).read_unaligned(), at(1).read_unaligned())) };
    }
}

/// `float64` counts as a scaled number (`promote_to_sfloat`).
fn promote(
    _: &UFunc,
    _: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let own = DTypeClass::User(own_class());
    Ok(Some(signature.iter().map(|fixed| fixed.or(Some(own))).collect()))
}

/// `sfloat_init_ufuncs`
fn add_loops(class: UserClass) -> Result<()> {
    let own = DTypeClass::User(class);
    table::MULTIPLY.add_loop(LoopDef::new([own; 3], multiply).resolve(multiply_dtypes))?;
    table::ADD.add_loop(LoopDef::new([own; 3], add).resolve(add_dtypes))?;
    let wrapped = LoopDef::new([own; 3], hypot).resolve(hypot_dtypes).initial(hypot_initial);
    table::HYPOT.add_loop(wrapped.flags(LoopFlags::REORDERABLE))?;
    let (own, double) = (ClassPattern::Is(own), ClassPattern::Is(TypeNum::Double.into()));
    table::MULTIPLY.add_promoter([own, double, ClassPattern::Any], promote)?;
    table::MULTIPLY.add_promoter([double, own, ClassPattern::Any], promote)
}

// ---------------------------------------------------------------------------------------------
// Python

/// `numpy._ScaledFloatTestDType`
static CLASS_OBJECT: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._ScaledFloatTestDType")
        .base(&DTYPE.get(py)?)
        .instances_of::<Descriptor>()
        .slots(&[
            slot::tp_new(|cls, args, kwargs| {
                parse_tuple!(args, kwargs, c"|d:_ScaledFloatTestDType", [c"scaling"],
                    scaling: number(1.0));
                made(cls.py(), scaling)
            }),
            slot::tp_repr(shown),
            slot::tp_str(shown),
        ])
        .methods(&[
            Method::one_arg(c"scaled_by", |slf, factor| {
                if !factor.is_instance_of::<PyFloat>() {
                    let text = "Scaling factor must be a python float.";
                    return Err(PyTypeError::new_err(text));
                }
                let scaling = own_scaling(slf) * factor.extract::<f64>()?;
                fresh(slf.py(), scaled(own_class(), scaling))
            })
            .doc(
                c"Method to get a dtype copy with different scaling, mainly to avoid having to \
                  implement many ways to create new instances.",
            ),
            Method::no_args(c"get_scaling", |slf| {
                Ok(PyFloat::new(slf.py(), own_scaling(slf)).into_any())
            }),
            Method::no_args(c"__reduce__", |slf| {
                Ok((slf.get_type(), (own_scaling(slf),)).into_pyobject(slf.py())?.into_any())
            }),
        ])
        .build(py)
});

fn shown<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let text = of(slf).and_then(|dtype| SCALED_FLOAT.repr(dtype)).unwrap_or_default();
    Ok(pyo3::types::PyString::new(slf.py(), &text).into_any())
}

fn own_class() -> UserClass {
    *CLASS.get().expect("nobody has the dtype before it is registered")
}

fn own_scaling(slf: &Object<'_>) -> f64 {
    of(slf).map_or(1.0, scaling)
}

/// The dtype with this factor. There is one object for a factor of 1.
fn made(py: Python<'_>, scaling: f64) -> PyResult<Object<'_>> {
    static PLAIN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let new = || fresh(py, scaled(own_class(), scaling));
    if scaling != 1.0 {
        return new();
    }
    Ok(PLAIN.get_or_try_init(py, || new().map(Bound::unbind))?.bind(py).clone())
}

/// `sfloat_init_casts`
fn cast_name(from: DTypeClass, to: DTypeClass) -> Option<(&'static str, bool)> {
    Some(match (from.type_num(), to.type_num()) {
        (None, None) => ("sfloat_to_sfloat_cast", true),
        (Some(TypeNum::Double), None) => ("float_to_sfloat_cast", false),
        (None, Some(TypeNum::Double)) => ("sfloat_to_float_cast", false),
        (None, Some(TypeNum::Bool)) => ("sfloat_to_bool_cast", false),
        _ => return None,
    })
}

/// `_get_sfloat_dtype()`: the class. The first call registers it.
pub const GET: Method = Method::no_args(c"_get_sfloat_dtype", |slf| {
    let py = slf.py();
    let object = CLASS_OBJECT.get(py)?;
    if CLASS.get().is_none() {
        let conversion = Conversion {
            load,
            store,
            cast_name: Some(cast_name),
            is_known: Some(|ty| ty.is(ty.py().get_type::<PyFloat>())),
            discover: None,
        };
        let class = register_class(py, &SCALED_FLOAT, conversion, &object, None)?;
        if CLASS.set(class).is_ok() {
            add_loops(class).or_raise()?;
        }
    }
    Ok(object.into_any())
});
