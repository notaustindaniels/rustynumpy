//! `_ScaledFloatTestDType` (`_scaled_float_dtype.c`): the example of a parametric dtype.
//!
//! Elements are `f64`. What they stand for is that number times the scaling of the dtype.

use crate::descr::DTypeMetaObject;
use crate::descr::methods::typestr;
use crate::descr::user::{Hooks, create_class};
use crate::prelude::*;
use crate::support::StaticType;
use crate::support::docs::{Docs, document};
use pyo3::exceptions::{PyNotImplementedError, PyTypeError};
use pyo3::sync::PyOnceLock;
use pyo3::types::PyFloat;
use rustynumpy_core::dtype::user::{
    Cast, Layout, Params, Resolved, SortMethod, UserClass, add_cast, register,
};
use rustynumpy_core::dtype::{DTypeClass, ItemFlags};
use rustynumpy_core::flags::SortFlags;
use rustynumpy_core::format::scalar::python_float_repr;
use rustynumpy_core::sort_kernels::{SortError, SortKind, generic};
use rustynumpy_core::transfer::{LoopFlags, Transfer};
use rustynumpy_core::ufunc::{ArrayMethod, ClassPattern, LoopCtx, LoopFn, Resolution, registry};
use rustynumpy_core::{Result, loops};
use smallvec::smallvec;
use std::any::Any;
use std::cmp::Ordering;
use std::sync::{Arc, OnceLock};

static CLASS: StaticType<DTypeMetaObject> = StaticType::new();
static NUM: OnceLock<TypeNum> = OnceLock::new();

const DOCS: &Docs = &[(
    "scaled_by",
    c"Method to get a dtype copy with different scaling, mainly to avoid having to implement \
      many ways to create new instances.",
)];

/// `_get_sfloat_dtype()`. The dtype is not there before the first call.
pub fn get_sfloat_dtype<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none(full_name!("._core._multiarray_umath._get_sfloat_dtype"))?;
    static READY: PyOnceLock<()> = PyOnceLock::new();
    READY.get_or_try_init(py, || {
        let hooks = Hooks {
            class: &CLASS,
            scalar_type: None,
            getitem,
            setitem,
            // SAFETY: only takes an address.
            knows: |ty| ty == unsafe { &raw mut ffi::PyFloat_Type },
        };
        let layout = Layout {
            flags: ItemFlags::USE_GETITEM | ItemFlags::USE_SETITEM,
            params: Some(Arc::new(1.0)),
            ..Layout::of::<f64>()
        };
        // SAFETY: all functions make do with any bits, and access nothing but the elements they
        // are given. Offsets of 0 are right for numbers that are the same.
        unsafe {
            let num = register(ScaledFloat(hooks), layout).or_raise()?;
            NUM.set(num).expect("this only happens once");
            create_class(py, num, qualified!("._ScaledFloatTestDType"), |t| {
                let methods = methods!(PyDescr {
                    "scaled_by" => scaled_by,
                    "get_scaling" => get_scaling,
                    "__reduce__" => reduce,
                });
                t.tp_methods = document(methods, DOCS);
                t.tp_new = Some(slot!(new new));
                t.tp_repr = Some(slot!(unary PyDescr, typestr));
                t.tp_str = Some(slot!(unary PyDescr, typestr));
            })?;
            add_casts(num).or_raise()?;
            add_loops(num);
        }
        PyResult::Ok(())
    })?;
    Ok(CLASS.bind(py).into_any())
}

struct ScaledFloat(Hooks);

impl UserClass for ScaledFloat {
    fn name(&self) -> &str {
        full_name!("._ScaledFloatTestDType")
    }

    fn kind(&self) -> u8 {
        0
    }

    fn is_parametric(&self) -> bool {
        true
    }

    fn is_numeric(&self) -> bool {
        true
    }

    fn common_dtype(&self, own: TypeNum, other: DTypeClass) -> Option<DTypeClass> {
        (other == DTypeClass::Num(TypeNum::Double)).then_some(DTypeClass::Num(own))
    }

    fn common_instance(&self, a: &DType, b: &DType) -> Result<DType> {
        Ok(larger_scaling(a, b).clone())
    }

    fn describe(&self, dtype: &DType) -> String {
        let scaling = python_float_repr(scaling(dtype));
        format!("_ScaledFloatTestDType(scaling={scaling})")
    }

    fn sort(&self) -> Option<&dyn SortMethod> {
        Some(&Sort)
    }

    fn host(&self) -> Option<&(dyn Any + Send + Sync)> {
        Some(&self.0)
    }
}

/// # Panics
/// If the dtype is of another class.
fn scaling(dtype: &DType) -> f64 {
    let params = dtype.user_params().and_then(|params| params.downcast_ref());
    *params.expect("all instances have a scaling")
}

/// The dtype with another scaling.
fn with_scaling(dtype: &DType, scaling: f64) -> DType {
    let params: Params = Arc::new(scaling);
    dtype.with_user_params(params)
}

fn larger_scaling<'a>(a: &'a DType, b: &'a DType) -> &'a DType {
    if scaling(a) >= scaling(b) { a } else { b }
}

unsafe fn getitem<'py>(py: Python<'py>, dtype: &DType, data: *const u8) -> PyResult<Obj<'py>> {
    // SAFETY: guaranteed by the caller.
    let value = unsafe { data.cast::<f64>().read_unaligned() };
    Ok(PyFloat::new(py, value * scaling(dtype)).into_any())
}

unsafe fn setitem(dtype: &DType, obj: &Obj<'_>, data: *mut u8) -> PyResult<()> {
    let value = obj
        .cast_exact::<PyFloat>()
        .map_err(|_| PyNotImplementedError::new_err("Currently only accepts floats"))?
        .value();
    // SAFETY: guaranteed by the caller.
    unsafe { data.cast::<f64>().write_unaligned(value / scaling(dtype)) };
    Ok(())
}

// --- The Python class ---

/// `_ScaledFloatTestDType(scaling=1.0)`
fn new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    let ([], [scaling]) = args.parse_c("_ScaledFloatTestDType", [], ["scaling"])?;
    let default = PyDescr::builtin(py, own_type());
    Ok(
        match scaling.map(|scaling| scaling.extract()).transpose()? {
            None | Some(1.0) => default,
            Some(scaling) => PyDescr::from_dtype(py, &with_scaling(default.dtype(), scaling)),
        }
        .into_any(),
    )
}

/// The type number, which is there as soon as any instance is.
fn own_type() -> TypeNum {
    *NUM.get().expect("the class is registered")
}

fn scaled_by<'py>(slf: &Bound<'py, PyDescr>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let factor = args.one("_ScaledFloatTestDType.scaled_by")?;
    let factor = factor
        .cast::<PyFloat>()
        .map_err(|_| PyTypeError::new_err("Scaling factor must be a python float."))?;
    let dtype = with_scaling(slf.dtype(), scaling(slf.dtype()) * factor.value());
    Ok(PyDescr::from_dtype(slf.py(), &dtype).into_any())
}

fn get_scaling<'py>(slf: &Bound<'py, PyDescr>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("_ScaledFloatTestDType.get_scaling")?;
    Ok(PyFloat::new(slf.py(), scaling(slf.dtype())).into_any())
}

fn reduce<'py>(slf: &Bound<'py, PyDescr>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none("_ScaledFloatTestDType.__reduce__")?;
    let state = (slf.get_type(), (scaling(slf.dtype()),));
    Ok(state.into_pyobject(slf.py())?.into_any())
}

// --- Casts ---

fn add_casts(own: TypeNum) -> Result<()> {
    let (double, bool) = (TypeNum::Double, TypeNum::Bool);
    // SAFETY: elements can have any bits, and those of this type are the same as `f64`. The
    // methods return dtypes of the classes given here.
    unsafe {
        add_cast(own, own, Rescale)?;
        add_cast(double, own, Relabel { to: own })?;
        add_cast(own, double, Relabel { to: double })?;
        add_cast(own, bool, ToBool)
    }
}

/// Tested when a loop runs, although it could be earlier: this is an example of a loop that
/// fails.
fn check_factor(factor: f64) -> Result<()> {
    if factor.is_finite() && factor != 0.0 {
        Ok(())
    } else {
        let message = "error raised inside the core-loop: non-finite factor!";
        Err(Error::new(ErrorKind::Type, message))
    }
}

/// Between two scalings (`sfloat_to_sfloat_cast`).
struct Rescale;

impl Cast for Rescale {
    fn casting(&self) -> Casting {
        Casting::SameKind
    }

    fn resolve(&self, from: &DType, to: Option<&DType>) -> Result<Resolved> {
        let to = to.unwrap_or(from);
        let (a, b) = (scaling(from), scaling(to));
        let (safety, view_offset) = if a == b {
            (Casting::No, Some(0))
        } else if a == -b {
            // Changing the sign does not lose precision.
            (Casting::Equiv, None)
        } else {
            (Casting::SameKind, None)
        };
        Ok(Resolved {
            from: from.clone(),
            to: to.clone(),
            safety,
            view_offset,
        })
    }

    fn transfer(&self, from: &DType, to: &DType) -> Result<Box<dyn Transfer>> {
        Ok(Box::new(Multiply(scaling(from) / scaling(to))))
    }
}

struct Multiply(f64);

impl Transfer for Multiply {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        check_factor(self.0)?;
        for i in 0..n as isize {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let value = src.offset(i * ss).cast::<f64>().read_unaligned();
                let dst = dst.offset(i * ds).cast::<f64>();
                dst.write_unaligned(value * self.0);
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::UNALIGNED_OK
    }
}

/// From and to `f64`, which is the same as the instance with a scaling of 1. Others need
/// [`Rescale`] in addition (`float_to_sfloat_cast`, `sfloat_to_float_cast`).
struct Relabel {
    to: TypeNum,
}

impl Cast for Relabel {
    fn casting(&self) -> Casting {
        Casting::SameKind
    }

    fn resolve(&self, from: &DType, _: Option<&DType>) -> Result<Resolved> {
        Ok(Resolved {
            from: from.num().into(),
            to: self.to.into(),
            safety: Casting::No,
            view_offset: Some(0),
        })
    }

    fn transfer(&self, _: &DType, _: &DType) -> Result<Box<dyn Transfer>> {
        Ok(Box::new(Map(|value: f64| value)))
    }
}

/// `sfloat_to_bool_cast`
struct ToBool;

impl Cast for ToBool {
    fn casting(&self) -> Casting {
        Casting::SameKind
    }

    /// Reports another level than [`casting`](Self::casting), as NumPy does. It only matters
    /// for levels that the latter does not allow.
    fn resolve(&self, from: &DType, _: Option<&DType>) -> Result<Resolved> {
        Ok(Resolved {
            from: from.clone(),
            to: TypeNum::Bool.into(),
            safety: Casting::Unsafe,
            view_offset: None,
        })
    }

    fn transfer(&self, _: &DType, _: &DType) -> Result<Box<dyn Transfer>> {
        Ok(Box::new(Map(|value: f64| value != 0.0)))
    }
}

/// Applies a function to aligned elements.
struct Map<T>(fn(f64) -> T);

impl<T> Transfer for Map<T> {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        for i in 0..n as isize {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let value = src.offset(i * ss).cast::<f64>().read();
                dst.offset(i * ds).cast::<T>().write((self.0)(value));
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NO_FP_ERRORS
    }
}

// --- Sorting ---

/// Sorts by the numbers in memory, and NaN to the end, as if scalings could not be negative.
struct Sort;

fn kind_of(flags: SortFlags) -> Result<SortKind> {
    if flags == SortFlags::STABLE {
        Ok(SortKind::Stable)
    } else if flags == SortFlags::NONE {
        Ok(SortKind::Quick)
    } else {
        Err(Error::runtime("unsupported sort kind"))
    }
}

/// # Safety
/// Both must be readable elements.
unsafe fn compare(a: *const u8, b: *const u8) -> Result<Ordering> {
    // SAFETY: guaranteed by the caller.
    let (a, b) = unsafe { (a.cast::<f64>().read(), b.cast::<f64>().read()) };
    Ok(a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())))
}

fn sort_error(error: SortError<Error>) -> Error {
    match error {
        SortError::Compare(error) => error,
        SortError::NoMemory => Error::new(ErrorKind::Memory, ""),
    }
}

impl SortMethod for Sort {
    fn check(&self, flags: SortFlags) -> Result<()> {
        kind_of(flags).map(drop)
    }

    unsafe fn sort(&self, _: &DType, flags: SortFlags, data: *mut u8, n: usize) -> Result<()> {
        let size = size_of::<f64>();
        // SAFETY: guaranteed by the caller. Copies of elements are aligned as well.
        unsafe { generic::sort(data, n, size, kind_of(flags)?, |a, b| compare(a, b)) }
            .map_err(sort_error)
    }

    unsafe fn argsort(
        &self,
        _: &DType,
        flags: SortFlags,
        data: *const u8,
        indices: &mut [isize],
    ) -> Result<()> {
        let (perm, n, size) = (indices.as_mut_ptr(), indices.len(), size_of::<f64>());
        // SAFETY: guaranteed by the caller.
        unsafe { generic::argsort(data, perm, n, size, kind_of(flags)?, |a, b| compare(a, b)) }
            .map_err(sort_error)
    }
}

// --- Ufuncs ---

fn add_loops(own: TypeNum) {
    let find = |name| registry::get(name).expect("a builtin ufunc");
    let own = DTypeClass::Num(own);
    let method = |name| ArrayMethod::new(name, 2, &[own; 3]);

    // The scalings are multiplied as well. Conversions to other scalings are left to casts.
    let multiply = find("multiply");
    let scaled_product = ArrayMethod {
        resolve: |_, given| {
            let [a, b] = inputs(given);
            let product = with_scaling(a, scaling(a) * scaling(b));
            Ok(Resolution {
                dtypes: smallvec![a.clone(), b.clone(), product],
                casting: Casting::No,
            })
        },
        func: Some(LoopFn::Strided(multiply_loop)),
        ..method("sfloat_multiply")
    };
    // SAFETY: the elements are of type `f64`, for which the loop is.
    unsafe { multiply.add_method(scaled_product) };
    let double = DTypeClass::Num(TypeNum::Double);
    for (a, b) in [(own, double), (double, own)] {
        let inputs = [
            ClassPattern::Class(a),
            ClassPattern::Class(b),
            ClassPattern::Any,
        ];
        multiply.add_promoter(&inputs, |_, _, signature| {
            let own = DTypeClass::Num(own_type());
            Ok(Some(
                signature.iter().map(|given| given.unwrap_or(own)).collect(),
            ))
        });
    }

    // This loop converts all operands itself.
    let scaled_sum = ArrayMethod {
        casting: Casting::SameKind,
        resolve: |_, given| {
            let [a, b] = inputs(given);
            let out = given[2].as_ref().unwrap_or_else(|| larger_scaling(a, b));
            let scalings = [a, b].map(scaling);
            let result = scaling(out);
            let casting = if scalings == [result; 2] {
                Casting::No
            } else if scalings.map(f64::abs) == [result.abs(); 2] {
                Casting::Equiv
            } else {
                Casting::SameKind
            };
            Ok(Resolution {
                dtypes: smallvec![a.clone(), b.clone(), out.clone()],
                casting,
            })
        },
        func: Some(LoopFn::Strided(add_loop)),
        ..method("sfloat_add")
    };
    // SAFETY: as before.
    unsafe { find("add").add_method(scaled_sum) };

    // The loop for `f64`, for operands that have the same scaling. Like in NumPy, this is not
    // right for negative ones (`PyUFunc_AddWrappingLoop`).
    let hypotenuse = ArrayMethod {
        resolve: |_, given| {
            let [a, b] = inputs(given);
            Ok(Resolution {
                dtypes: smallvec![larger_scaling(a, b).clone(); 3],
                casting: Casting::No,
            })
        },
        // The memory is zeroed, and that is the identity.
        initial: |_, _, _, _, _| Ok(true),
        func: loops::get("hypot", "dd->d"),
        ..method("wrapped-method")
    };
    // SAFETY: as before.
    unsafe { find("hypot").add_method(hypotenuse) };
}

/// The dtypes of the inputs, which are always known.
fn inputs(given: &[Option<DType>]) -> [&DType; 2] {
    [&given[0], &given[1]].map(|input| input.as_ref().expect("inputs have dtypes"))
}

/// `multiply_sfloats`
///
/// # Safety
/// See [`StridedLoop`](rustynumpy_core::ufunc::StridedLoop).
unsafe fn multiply_loop(
    _: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    unsafe { zip(args, dims, steps, |a, b| a * b) };
    Ok(())
}

/// `add_sfloats`
///
/// # Safety
/// See [`StridedLoop`](rustynumpy_core::ufunc::StridedLoop).
unsafe fn add_loop(
    ctx: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    let [a, b, out] = [0, 1, 2].map(|i| scaling(&ctx.dtypes[i]));
    let (x, y) = (a / out, b / out);
    check_factor(x)?;
    check_factor(y)?;
    // SAFETY: guaranteed by the caller.
    unsafe { zip(args, dims, steps, |a, b| a * x + b * y) };
    Ok(())
}

/// # Safety
/// See [`StridedLoop`](rustynumpy_core::ufunc::StridedLoop).
unsafe fn zip(args: &[*mut u8], dims: &[isize], steps: &[isize], f: impl Fn(f64, f64) -> f64) {
    for i in 0..dims[0] {
        let [a, b, out] = [0, 1, 2].map(|k| args[k].wrapping_offset(i * steps[k]).cast::<f64>());
        // SAFETY: guaranteed by the caller.
        unsafe { out.write(f(a.read(), b.read())) };
    }
}
