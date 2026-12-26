//! Array creation functions of the module (`multiarraymodule.c`, `ctors.c`).

use super::coercion::{self, adapt_to_array};
use super::convert::swap_in_place;
use super::ctors::*;
use super::shape::resize_memory;
use super::{NewArray, new_array};
use crate::casting::{update_operand_for_scalar, weak_class};
use crate::datetime::convert::{self as datetime, PythonEnvironment};
use crate::descr::construct::{DTypeArg, optional_descr};
use crate::function_override::{dispatch_like, honour_like};
use crate::prelude::*;
use crate::support::convert::*;
use crate::support::{detach_unless, type_name_of};
use pyo3::basic::CompareOp;
use pyo3::exceptions::*;
use pyo3::types::{PyComplex, PyFloat};
use rustynumpy_core::datetime::arange::datetime_arange;
use rustynumpy_core::datetime::error::TimeKind;
use rustynumpy_core::datetime::meta::TimeType;
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::dtype::{
    DTypeClass, DatetimeUnit, dtype_for_scalar, is_view_safe_cast, promote_types,
};
use rustynumpy_core::match_numeric;
use rustynumpy_core::math::{c64, c128, f16};
use rustynumpy_core::transfer;

/// Whether an array has the memory layout that was asked for (`STRIDING_OK`).
fn has_order(array: &Arr<'_>, order: Order) -> bool {
    match order {
        Order::Any | Order::Keep => true,
        Order::C => array.flags().contains(ArrayFlags::C_CONTIGUOUS),
        Order::F => array.flags().contains(ArrayFlags::F_CONTIGUOUS),
    }
}

/// Fortran, but not C contiguous (`PyArray_ISFORTRAN`).
pub fn is_fortran(array: &Arr<'_>) -> bool {
    let flags = array.flags();
    flags.contains(ArrayFlags::F_CONTIGUOUS) && !flags.contains(ArrayFlags::C_CONTIGUOUS)
}

/// The arguments of `np.array`.
struct Request<'py> {
    dtype: DTypeArg<'py>,
    copy: CopyMode,
    order: Order,
    subok: bool,
    ndmin: usize,
    ndmax: usize,
}

/// `np.array(op, …)` (`_array_fromobject_generic`)
fn from_object_generic<'py>(op: &Obj<'py>, mut how: Request<'py>) -> PyResult<Obj<'py>> {
    how.dtype = how.dtype.for_object(op)?;
    let how = &how;
    let Request {
        copy,
        order,
        subok,
        ndmin,
        ndmax,
        ..
    } = *how;
    if ndmin > ndmax {
        return Err(PyValueError::new_err(format!(
            "ndmin must be <= ndmax ({ndmax})"
        )));
    }
    let mut wanted = Wanted::from(&how.dtype);
    let array = op.cast::<PyArray>().ok();
    if let Some(array) = array.filter(|array| subok || array.is_base_class())
        && let Some(result) = from_existing(array, how, &mut wanted)?
    {
        return prepend_ones(result, ndmin, order).map(Bound::into_any);
    }
    let mut flags = ArrayFlags::FORCECAST;
    match copy {
        CopyMode::Always => flags |= ArrayFlags::ENSURECOPY,
        CopyMode::Never => flags |= ArrayFlags::ENSURENOCOPY,
        CopyMode::IfNeeded => {}
    }
    if order == Order::C {
        flags |= ArrayFlags::C_CONTIGUOUS;
    } else if order == Order::F || array.is_some_and(is_fortran) {
        flags |= ArrayFlags::F_CONTIGUOUS;
    }
    if !subok {
        flags |= ArrayFlags::ENSUREARRAY;
    }
    let result = check_from_any(op, &wanted, 0, ndmax, flags.into())?;
    prepend_ones(result, ndmin, order).map(Bound::into_any)
}

/// Handles arrays whose elements do not have to be converted. Completes the
/// dtype and returns `None` for the others.
fn from_existing<'py>(
    array: &Arr<'py>,
    how: &Request<'py>,
    wanted: &mut Wanted,
) -> PyResult<Option<Arr<'py>>> {
    let py = array.py();
    let may_share = how.copy != CopyMode::Always && has_order(array, how.order);
    if how.dtype.is_none() {
        return match how.copy {
            _ if may_share => Ok(Some(array.clone())),
            CopyMode::Never => Err(no_copy_error()),
            _ => new_copy(array, how.order).map(Some),
        };
    }
    let descr = match (&how.dtype.descr, how.dtype.class) {
        (Some(descr), _) => descr.clone(),
        (None, Some(class)) => {
            let dtype = adapt_to_array(array, class)?;
            PyDescr::from_dtype(py, &dtype)
        }
        (None, None) => unreachable!("the argument was given"),
    };
    wanted.dtype = Some(descr.dtype().clone());
    let old = array.descr().clone();
    if !is_view_safe_cast(old.dtype(), descr.dtype()) {
        return Ok(None);
    }
    if !may_share {
        if how.copy == CopyMode::Never {
            return Err(PyValueError::new_err(
                "Unable to avoid copy while creating a new array.",
            ));
        }
        return new_copy(array, how.order).map(Some);
    }
    if old.is(&descr) {
        return Ok(Some(array.clone()));
    }
    let class = array.get_type();
    let memory = Memory {
        data: array.data(),
        strides: Some(&Dims::from_slice(array.strides())),
        flags: array.flags(),
        base: Some(array.clone().into_any()),
        subtype: Some(&class),
        finalize: Some(array.as_any()),
    };
    // SAFETY: the same memory with an equivalent dtype.
    unsafe { view_memory(&descr, &Dims::from_slice(array.dims()), memory).map(Some) }
}

/// Adds axes of length 1 in front (`_prepend_ones`).
fn prepend_ones<'py>(array: Arr<'py>, ndmin: usize, order: Order) -> PyResult<Arr<'py>> {
    let nd = array.ndim();
    if nd >= ndmin {
        return Ok(array);
    }
    let stride = if order == Order::F || is_fortran(&array) || nd == 0 {
        array.itemsize() as isize
    } else {
        array.strides()[0] * array.dims()[0]
    };
    let mut shape: Dims = smallvec::smallvec![1; ndmin - nd];
    shape.extend_from_slice(array.dims());
    let mut strides: Dims = smallvec::smallvec![stride; ndmin - nd];
    strides.extend_from_slice(array.strides());
    let class = array.get_type();
    let how = NewArray {
        subtype: Some(&class),
        flags: array
            .flags()
            .without(ArrayFlags::OWNDATA | ArrayFlags::WRITEBACKIFCOPY),
        base: Some(array.clone().into_any()),
        finalize: Some(array.as_any()),
    };
    // SAFETY: the same memory with more axes.
    unsafe { new_array(array.descr(), &shape, &strides, array.data(), how) }
}

pub fn array<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([object], [dtype, copy, order, subok, ndmin, ndmax, like]) = args.parse_required(
        "array",
        ["object"],
        [
            "|dtype", "$copy", "$order", "$subok", "$ndmin", "$ndmax", "$like",
        ],
    )?;
    let dtype = DTypeArg::optional(dtype)?;
    let copy = copy_arg(copy, CopyMode::Always)?;
    let order = order_arg(order, Order::Keep)?;
    let subok = bool_arg(subok, false)?;
    let ndmin = ndmin.map_or(Ok(0), python_int_arg)?;
    let ndmax = ndmax.map_or(Ok(MAXDIMS as i32), python_int_arg)?;
    honour_like!("array", like, args);
    if !(0..=MAXDIMS as i32).contains(&ndmax) {
        return Err(PyValueError::new_err(format!(
            "ndmax must be in the range [0, NPY_MAXDIMS ({MAXDIMS})] "
        )));
    }
    let (ndmin, ndmax) = (ndmin.max(0) as usize, ndmax as usize);
    from_object_generic(
        object,
        Request {
            dtype,
            copy,
            order,
            subok,
            ndmin,
            ndmax,
        },
    )
}

fn as_array<'py>(name: &str, args: &Args<'_, 'py>, subok: bool) -> PyResult<Obj<'py>> {
    let ([a], [dtype, order, device, copy, like]) = args.parse_required(
        name,
        ["a"],
        ["|dtype", "|order", "$device", "$copy", "$like"],
    )?;
    let dtype = DTypeArg::optional(dtype)?;
    let order = order_arg(order, Order::Keep)?;
    check_device(device)?;
    let copy = copy_arg(copy, CopyMode::IfNeeded)?;
    if let Some(like) = like.filter(|like| !like.is_none())
        && let Some(result) = dispatch_like(name, like, args)?
    {
        return Ok(result);
    }
    from_object_generic(
        a,
        Request {
            dtype,
            copy,
            order,
            subok,
            ndmin: 0,
            ndmax: MAXDIMS,
        },
    )
}

pub fn asarray<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    as_array("asarray", args, false)
}

pub fn asanyarray<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    as_array("asanyarray", args, true)
}

fn as_contiguous<'py>(name: &str, args: &Args<'_, 'py>, order: Order) -> PyResult<Obj<'py>> {
    let ([a], [dtype, like]) = args.parse_required(name, ["a"], ["|dtype", "$like"])?;
    let dtype = DTypeArg::optional(dtype)?;
    if let Some(like) = like.filter(|like| !like.is_none())
        && let Some(result) = dispatch_like(name, like, args)?
    {
        return Ok(result);
    }
    let how = Request {
        dtype,
        copy: CopyMode::IfNeeded,
        order,
        subok: false,
        ndmin: 1,
        ndmax: MAXDIMS,
    };
    from_object_generic(a, how)
}

pub fn ascontiguousarray<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    as_contiguous("ascontiguousarray", args, Order::C)
}

pub fn asfortranarray<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    as_contiguous("asfortranarray", args, Order::F)
}

pub fn copyto<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([dst, src], [casting, mask]) =
        args.parse_required("copyto", ["dst", "src"], ["|casting", "|where"])?;
    let casting = casting_arg(casting, Casting::SameKind)?;
    let Ok(dst) = dst.cast::<PyArray>() else {
        return Err(PyTypeError::new_err(format!(
            "copyto() argument 1 must be a numpy.ndarray, not {}",
            type_name_of(dst)
        )));
    };
    let mut array = as_any_array(src)?;
    if let Some(weak) = weak_class(src) {
        let is_nan = src.is_instance_of::<PyFloat>() && src.extract::<f64>()?.is_nan();
        let dtype = if !is_nan && dst.dtype().num() == TypeNum::Timedelta {
            dst.dtype().clone()
        } else {
            dtype_for_scalar(array.dtype(), weak, DTypeClass::Num(dst.dtype().num()))
        };
        array = update_operand_for_scalar(array, src, &dtype, casting)?;
    }
    let mask = match mask {
        Some(mask) => {
            let wanted = Wanted::from(&DType::boolean());
            Some(from_any(mask, &wanted, 0, MAXDIMS, Requirements::NONE)?.0)
        }
        None => None,
    };
    let mask = mask.as_ref().map(|mask| mask.raw());
    // Nothing happens if both are the same, so that even a read-only array will do.
    if array.ndim() == 0 || !transfer::is_same_view(&dst.raw(), &array.raw()) {
        dst.require_writeable("assignment destination")?;
    }
    // SAFETY: `dst` is writeable if it says so, and all arrays are kept alive.
    unsafe {
        transfer::assign_array(&dst.raw(), &array.raw(), mask.as_deref(), casting).or_raise()?;
    }
    Ok(py.None().into_bound(py))
}

/// `np.empty` and `np.zeros`
fn blank<'py>(name: &str, args: &Args<'_, 'py>, zeroed: bool) -> PyResult<Obj<'py>> {
    let py = args.py();
    let ([shape], [dtype, order, device, like]) =
        args.parse_required(name, ["shape"], ["|dtype", "|order", "$device", "$like"])?;
    let shape = shape_arg(shape)?;
    let dtype = DTypeArg::optional(dtype)?.concrete()?;
    let order = order_arg(order, Order::C)?;
    check_device(device)?;
    if let Some(like) = like.filter(|like| !like.is_none())
        && let Some(result) = dispatch_like(name, like, args)?
    {
        return Ok(result);
    }
    let layout = match order {
        Order::C => Layout::C,
        Order::F => Layout::F,
        _ => return Err(PyValueError::new_err("only 'C' or 'F' order is permitted")),
    };
    let descr = dtype.default_descr(py);
    let array = allocate(
        py,
        descr.dtype(),
        &shape,
        layout,
        Options {
            zeroed,
            ..Options::default()
        },
    )?;
    if !zeroed {
        fill_none(&array)?;
    }
    Ok(array.into_any())
}

pub fn empty<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    blank("empty", args, false)
}

pub fn zeros<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    blank("zeros", args, true)
}

pub fn empty_like<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([prototype], [dtype, order, subok, shape, device]) = args.parse_required(
        "empty_like",
        ["prototype"],
        ["|dtype", "|order", "|subok", "|shape", "$device"],
    )?;
    let prototype = as_any_array(prototype)?;
    let dtype = DTypeArg::optional(dtype)?.concrete()?;
    let order = order_arg(order, Order::Keep)?;
    let subok = subok.map_or(Ok(1), python_int_arg)? != 0;
    let shape = optional_shape_arg(shape)?;
    check_device(device)?;
    let descr = (!dtype.is_none()).then(|| dtype.default_descr(py));
    let array = new_like(
        &prototype,
        order,
        descr.as_ref().map(|descr| descr.dtype()),
        shape.as_deref(),
        subok,
    )?;
    Ok(array.into_any())
}

pub fn arange<'py>(_py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [mut start, mut stop, step, dtype, device, like] = args.parse(
        "arange",
        ["|start", "|stop", "|step", "|dtype", "$device", "$like"],
    )?;
    let descr = optional_descr(dtype)?;
    check_device(device)?;
    honour_like!("arange", like, args);
    if stop.is_none() {
        if args.positional.is_empty() {
            return Err(PyTypeError::new_err(
                "arange() requires stop to be specified.",
            ));
        }
    } else if start.is_none() {
        start = stop.take();
    }
    let start =
        start.ok_or_else(|| PyTypeError::new_err("arange() requires stop to be specified."))?;
    range(start, stop, step, descr).map(Bound::into_any)
}

fn is_time(obj: &Obj<'_>, kind: TimeKind) -> PyResult<bool> {
    use pyo3::types::{PyDate, PyDelta};
    let (num, is_builtin) = match kind {
        TimeKind::Datetime => (TypeNum::Datetime, obj.is_instance_of::<PyDate>()),
        TimeKind::Timedelta => (TypeNum::Timedelta, obj.is_instance_of::<PyDelta>()),
    };
    Ok(is_builtin
        || crate::scalar::typenum_of(obj) == Some(num)
        || obj
            .cast::<PyArray>()
            .is_ok_and(|array| array.dtype().num() == num))
}

/// `np.arange` (`PyArray_ArangeObj`)
fn range<'py>(
    start: &Obj<'py>,
    stop: Option<&Obj<'py>>,
    step: Option<&Obj<'py>>,
    descr: Option<Descr<'py>>,
) -> PyResult<Arr<'py>> {
    let py = start.py();
    let is_datetime = match &descr {
        Some(descr) => descr.dtype().num().is_datetime(),
        None => {
            let mut found = false;
            for obj in [Some(start), stop, step].into_iter().flatten() {
                found |= is_time(obj, TimeKind::Datetime)? || is_time(obj, TimeKind::Timedelta)?;
            }
            found
        }
    };
    if is_datetime {
        return datetime_range(start, stop, step, descr);
    }
    let stop = stop.filter(|stop| !stop.is_none());
    let step = step.filter(|step| !step.is_none());
    let descr = match descr {
        Some(descr) => descr,
        None => {
            let mut dtype = DType::builtin(TypeNum::INTP);
            for obj in [Some(start), stop, step].into_iter().flatten() {
                if let Some(found) =
                    coercion::discover(obj, MAXDIMS, None, None, CopyMode::IfNeeded)?.dtype
                {
                    dtype = promote_types(&dtype, &found).or_raise()?;
                }
            }
            PyDescr::from_dtype(py, &dtype)
        }
    };
    let dtype = descr.dtype();
    let num = dtype.num();
    // Bool, the other numbers and objects can always be filled in.
    let fill = dtype.user().and_then(|user| user.class().functions().fill);
    if num.is_flexible() || num == TypeNum::VString || num.is_user() && fill.is_none() {
        return Err(PyTypeError::new_err(format!(
            "arange() not supported for inputs with DType {}.",
            descr.get_type().str()?
        )));
    }
    let (zero, one) = (
        0i32.into_pyobject(py)?.into_any(),
        1i32.into_pyobject(py)?.into_any(),
    );
    let step = step.unwrap_or(&one);
    let (start, stop) = match stop {
        Some(stop) => (start, stop),
        None => (&zero, start),
    };
    let (length, next) = range_length(start, stop, step, num.is_complex()).map_err(|err| {
        if err.is_instance_of::<PyOverflowError>(py) {
            PyValueError::new_err("Maximum allowed size exceeded")
        } else {
            err
        }
    })?;
    let length = length.max(0) as usize;
    let native = if dtype.is_native() {
        dtype.clone()
    } else {
        dtype.new_byteorder(rustynumpy_core::dtype::ByteOrderChange::Native)
    };
    let array = allocate(
        py,
        &native,
        &[length as isize],
        Layout::C,
        Options::default(),
    )?;
    let (data, itemsize) = (array.data(), array.itemsize());
    // SAFETY: the array has `length` contiguous native elements.
    unsafe {
        if length > 0 {
            super::element::setitem(&native, start, data)?;
        }
        if length > 1 {
            let next = next.expect("there is a second element");
            super::element::setitem(&native, &next, data.add(itemsize))?;
        }
        if length > 2 {
            if let Some(fill) = fill {
                fill(data, length).or_raise()?;
            } else if num.is_object() {
                fill_objects(&array)?;
            } else if num.is_bool() {
                return Err(PyTypeError::new_err(
                    "arange() is only supported for booleans when the result has at most length 2.",
                ));
            } else {
                let data = data as usize;
                detach_unless(py, false, length, || {
                    fill_numbers(num, data as *mut u8, length)
                });
            }
        }
        if !dtype.is_native() {
            swap_in_place(&array.raw())?;
            super::set_descr(&array, &descr);
        }
    }
    Ok(array)
}

/// `ceil(value)` as a length (`_arange_safe_ceil_to_intp`).
fn ceil_length(value: f64) -> PyResult<isize> {
    let value = value.ceil();
    if value.is_nan() {
        return Err(PyValueError::new_err("arange: cannot compute length"));
    }
    if !(isize::MIN as f64..=isize::MAX as f64).contains(&value) {
        return Err(PyOverflowError::new_err(
            "arange: overflow while computing length",
        ));
    }
    Ok(value as isize)
}

/// The number of elements and the second one (`_calc_length`).
fn range_length<'py>(
    start: &Obj<'py>,
    stop: &Obj<'py>,
    step: &Obj<'py>,
    complex: bool,
) -> PyResult<(isize, Option<Obj<'py>>)> {
    let difference = match stop.sub(start) {
        Err(_) if stop.is_instance_of::<PyTuple>() => {
            return Err(PyTypeError::new_err(
                "arange: scalar arguments expected instead of a tuple.",
            ));
        }
        difference => difference?,
    };
    let is_nonzero = difference.rich_compare(0, CompareOp::Ne)?.is_truthy()?;
    let quotient = difference.div(step)?;
    let is_zero = quotient.rich_compare(0, CompareOp::Eq)?.is_truthy()?;
    let length = match quotient.cast::<PyComplex>() {
        Ok(quotient) if complex => ceil_length(quotient.real())?.min(ceil_length(quotient.imag())?),
        _ => {
            let value: f64 = quotient.extract()?;
            if is_zero && is_nonzero {
                // The quotient is too small for a float.
                if value.is_sign_negative() { 0 } else { 1 }
            } else {
                ceil_length(value)?
            }
        }
    };
    let next = if length > 0 {
        Some(start.add(step)?)
    } else {
        None
    };
    Ok((length, next))
}

/// Continues a range from its first two elements.
trait Fill: Copy {
    fn nth(start: Self, second: Self, i: usize) -> Self;
}

macro_rules! fill_int {
    ($($T:ty)*) => {$(
        impl Fill for $T {
            #[inline(always)]
            fn nth(start: $T, second: $T, i: usize) -> $T {
                start.wrapping_add((i as $T).wrapping_mul(second.wrapping_sub(start)))
            }
        }
    )*};
}
fill_int!(i8 u8 i16 u16 i32 u32 i64 u64);

macro_rules! fill_float {
    ($($T:ty)*) => {$(
        impl Fill for $T {
            #[inline(always)]
            fn nth(start: $T, second: $T, i: usize) -> $T {
                start + i as $T * (second - start)
            }
        }
    )*};
}
fill_float!(f32 f64);

impl Fill for f16 {
    #[inline(always)]
    fn nth(start: f16, second: f16, i: usize) -> f16 {
        f16::from_f32(f32::nth(start.to_f32(), second.to_f32(), i))
    }
}

macro_rules! fill_complex {
    ($($T:ty)*) => {$(
        impl Fill for $T {
            #[inline(always)]
            fn nth(start: $T, second: $T, i: usize) -> $T {
                <$T>::new(Fill::nth(start.re, second.re, i), Fill::nth(start.im, second.im, i))
            }
        }
    )*};
}
fill_complex!(c64 c128);

/// # Safety
/// `data` must point to at least two initialised elements in room for `length`.
unsafe fn fill_numbers(num: TypeNum, data: *mut u8, length: usize) {
    match_numeric!(num, T => {
        let data = data.cast::<T>();
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (start, second) = (*data, *data.add(1));
            for i in 2..length {
                *data.add(i) = T::nth(start, second, i);
            }
        }
    }, _ => unreachable!("not a number"))
}

/// Ranges of objects are filled by repeated addition.
fn fill_objects(array: &Arr<'_>) -> PyResult<()> {
    let py = array.py();
    let (data, dtype) = (array.data(), array.dtype());
    let size = array.itemsize();
    // SAFETY: all elements are references or null.
    unsafe {
        let start = super::element::getitem(py, dtype, data)?;
        let delta = super::element::getitem(py, dtype, data.add(size))?.sub(&start)?;
        let mut value = start.add(&delta)?;
        for i in 2..array.size() {
            value = value.add(&delta)?;
            super::element::setitem(dtype, &value, data.add(i * size))?;
        }
    }
    Ok(())
}

/// `np.arange` for datetimes and timedeltas (`datetime_arange`)
fn datetime_range<'py>(
    start: &Obj<'py>,
    stop: Option<&Obj<'py>>,
    step: Option<&Obj<'py>>,
    descr: Option<Descr<'py>>,
) -> PyResult<Arr<'py>> {
    let py = start.py();
    let wanted = descr.as_ref().map(|descr| {
        let kind = match descr.dtype().num() {
            TypeNum::Datetime => TimeKind::Datetime,
            _ => TimeKind::Timedelta,
        };
        let meta = descr.dtype().datetime_meta().expect("a datetime dtype");
        TimeType {
            kind,
            meta: datetime::to_kernel(meta),
        }
    });
    // How the objects are looked at depends on what they become.
    let none = py.None().into_bound(py);
    let (stop, step) = (stop.unwrap_or(&none), step.unwrap_or(&none));
    let is_datetime = match &wanted {
        Some(wanted) => wanted.kind == TimeKind::Datetime,
        None => is_time(start, TimeKind::Datetime)? || is_time(stop, TimeKind::Datetime)?,
    };
    let kind = if is_datetime {
        TimeKind::Datetime
    } else {
        TimeKind::Timedelta
    };
    let kind_of = |obj: &Obj<'py>| {
        is_time(obj, TimeKind::Timedelta)
            .map(|relative| if relative { TimeKind::Timedelta } else { kind })
    };
    let step_kind = if is_time(step, TimeKind::Datetime)? {
        TimeKind::Datetime
    } else {
        TimeKind::Timedelta
    };
    let found = datetime::with_time_object(start, kind_of(start)?, |start| {
        datetime::with_time_object(stop, kind_of(stop)?, |stop| {
            datetime::with_time_object(step, step_kind, |step| {
                let mut env = PythonEnvironment::new(py);
                let found = datetime_arange(
                    Some(start),
                    Some(stop),
                    Some(step),
                    wanted.as_ref(),
                    &mut env,
                );
                env.finish(found)
            })
        })
    })?;
    let dtype = match descr {
        Some(descr)
            if descr
                .dtype()
                .datetime_meta()
                .is_some_and(|meta| meta.unit != DatetimeUnit::Generic) =>
        {
            descr.dtype().clone()
        }
        _ => {
            let meta = datetime::from_kernel(found.dtype.meta);
            match found.dtype.kind {
                TimeKind::Datetime => DType::datetime64(meta),
                TimeKind::Timedelta => DType::timedelta64(meta),
            }
        }
    };
    let array = allocate(
        py,
        &dtype,
        &[found.length as isize],
        Layout::C,
        Options::default(),
    )?;
    if found.length > 0 {
        // SAFETY: a new contiguous array of 64 bit integers.
        let values = unsafe {
            std::slice::from_raw_parts_mut(array.data().cast::<i64>(), found.length as usize)
        };
        found.fill(values);
        if !dtype.is_native() {
            // SAFETY: a new array.
            unsafe { swap_in_place(&array.raw())? };
        }
    }
    Ok(array)
}

/// `np.frombuffer(buffer, dtype=float, count=-1, offset=0, *, like=None)`
pub fn frombuffer<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([buffer], [dtype, count, offset, like]) = args.parse_c(
        "frombuffer",
        ["buffer"],
        ["|dtype", "|count", "|offset", "$like"],
    )?;
    let descr = optional_descr(dtype)?;
    let count = count.map_or(Ok(-1), |count| count.extract::<isize>())?;
    let offset = offset.map_or(Ok(0), |offset| offset.extract::<isize>())?;
    honour_like!("frombuffer", like, args);
    let descr = descr.unwrap_or_else(|| PyDescr::builtin(py, TypeNum::Double));
    let dtype = descr.dtype();
    if dtype.has_refs() {
        return Err(PyValueError::new_err(
            "cannot create an OBJECT array from memory buffer",
        ));
    }
    if dtype.is_unsized() {
        return Err(PyValueError::new_err("itemsize cannot be zero in type"));
    }
    let chunk = memory_of(buffer)?;
    let length = chunk.len as isize;
    if offset < 0 || offset > length {
        return Err(PyValueError::new_err(format!(
            "offset must be non-negative and no greater than buffer length ({length})"
        )));
    }
    let (available, itemsize) = (length - offset, dtype.itemsize() as isize);
    let count = if count < 0 {
        if itemsize == 0 {
            return Err(PyValueError::new_err(
                "cannot determine count if itemsize is 0",
            ));
        }
        if available % itemsize != 0 {
            return Err(PyValueError::new_err(
                "buffer size must be a multiple of element size",
            ));
        }
        available / itemsize
    } else {
        if count
            .checked_mul(itemsize)
            .is_none_or(|size| available < size)
        {
            return Err(PyValueError::new_err(
                "buffer is smaller than requested size",
            ));
        }
        count
    };
    let memory = Memory {
        data: chunk.data.wrapping_offset(offset),
        strides: None,
        flags: if chunk.writeable {
            ArrayFlags::WRITEABLE
        } else {
            ArrayFlags::NONE
        },
        base: Some(chunk.base),
        subtype: None,
        finalize: None,
    };
    // SAFETY: the size has been checked, and the base keeps the buffer alive.
    unsafe { view_memory(&descr, &[count], memory).map(Bound::into_any) }
}

/// `np.fromiter(iter, dtype, count=-1, *, like=None)`
pub fn fromiter<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([iter, dtype], [count, like]) =
        args.parse_c("fromiter", ["iter", "dtype"], ["|count", "$like"])?;
    let descr =
        optional_descr(Some(dtype))?.unwrap_or_else(|| PyDescr::builtin(py, TypeNum::Double));
    let count = count.map_or(Ok(-1), |count| count.extract::<isize>())?;
    honour_like!("fromiter", like, args);
    from_iterator(iter, descr.dtype(), count).map(Bound::into_any)
}

/// `PyArray_FromIter`
fn from_iterator<'py>(obj: &Obj<'py>, dtype: &DType, count: isize) -> PyResult<Arr<'py>> {
    let py = obj.py();
    let mut iter = obj.try_iter()?;
    if dtype.is_unsized() {
        return Err(PyValueError::new_err(
            "Must specify length when using variable-size data-type.",
        ));
    }
    let mut room = if count < 0 {
        // SAFETY: a live object.
        let hint = unsafe { ffi::PyObject_LengthHint(obj.as_ptr(), 0) };
        if hint < 0 {
            return Err(PyErr::fetch(py));
        }
        hint
    } else {
        count
    };
    let array = allocate(py, dtype, &[room], Layout::C, Options::default())?;
    let mut shape = Dims::from_slice(array.dims());
    let itemsize = dtype.itemsize();
    // Elements of a subarray dtype are whole subarrays.
    let element = if dtype.has_subarray() {
        dtype.clone()
    } else {
        array.dtype().clone()
    };
    let mut i = 0;
    while i < count || count == -1 {
        let Some(value) = iter.next().transpose()? else {
            break;
        };
        if i >= room && itemsize != 0 {
            // Grows by half, with some more for small arrays.
            room = (i >> 1) + if i < 4 { 4 } else { 2 } + i;
            shape[0] = room;
            resize_memory(&array, &shape, false)?;
        }
        // SAFETY: there is room for more than `i` elements.
        unsafe { coercion::pack(&element, &value, array.data().add(i as usize * itemsize))? };
        i += 1;
    }
    if i < count {
        return Err(PyValueError::new_err(format!(
            "iterator too short: Expected {count} but iterator had only {i} items."
        )));
    }
    shape[0] = i;
    resize_memory(&array, &shape, false)?;
    Ok(array)
}
