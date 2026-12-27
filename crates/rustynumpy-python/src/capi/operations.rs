//! Item selection, reductions, and products. The ndarray methods already
//! implement subtype handling, coercion and writes through out= in Rust.

use super::*;
use crate::array::ctors;
use crate::support::convert;
use crate::{index::select, products};
use rustynumpy_core::dtype::ByteOrderChange;
use rustynumpy_core::flags::{SearchSide, SortFlags};

pub(super) fn install(a: &mut [Ptr]) {
    slots!(a,
        56=>common, 124=>take, 125=>put, 126=>put_mask, 128=>choose, 129=>sort, 130=>argsort,
        131=>search, 132=>extreme::<true>, 133=>extreme::<false>,
        139=>reduce::<139>,140=>reduce::<140>,141=>reduce::<141>,142=>typed::<142>,
        143=>trace,144=>diagonal,145=>clip,146=>conjugate,147=>nonzero,148=>stddev,
        149=>typed::<149>,150=>typed::<150>,151=>typed::<151>,152=>typed::<152>,
        153=>reduce::<153>,154=>reduce::<154>,155=>compress,
        169=>inner,170=>dot,172=>correlate::<false>,
        180=>byteorder,185=>where_,188=>sort_kind,189=>lexsort,190=>round,
        198=>clipmode,199=>output,205=>searchside,206=>check_axis,212=>correlate::<true>,
        270=>count_nonzero,272=>min_scalar_type,276=>einsum,279=>clipmodes,280=>dot_out,
        296=>partition,297=>argpartition,298=>select_kind,
    );
}

fn mode(code: c_int) -> PyResult<&'static str> {
    match code {
        0 => Ok("clip"),
        1 => Ok("wrap"),
        2 => Ok("raise"),
        _ => Err(PyValueError::new_err("invalid clip mode")),
    }
}

fn sort_name(code: c_int) -> PyResult<&'static str> {
    match code {
        0 => Ok("quicksort"),
        1 => Ok("heapsort"),
        2 => Ok("stable"),
        _ => Err(PyValueError::new_err("invalid sort kind")),
    }
}

fn axis(n: c_int) -> Option<c_int> {
    (n != c_int::MIN).then_some(n)
}

fn output_dtype(py: Python<'_>, id: c_int) -> PyResult<Option<Descr<'_>>> {
    if id == 25 {
        return Ok(None);
    }
    Ok(Some(PyDescr::builtin(py, num(id)?)))
}

unsafe extern "C" fn common(obj: Object, n: *mut c_int) -> *mut Object {
    boundary(null_mut(), |py| {
        unsafe {
            n.write(0);
        }
        let (_, _, items) = select::choices_of(&object(py, obj)?)?;
        let mut contiguous = Vec::with_capacity(items.len());
        for item in items {
            contiguous.push(ctors::from_array(&item, None, ArrayFlags::CARRAY.into())?);
        }
        // SAFETY: the returned pointer is released with PyDataMem_FREE.
        unsafe {
            let ptr = libc::malloc(contiguous.len() * size_of::<Object>()).cast::<Object>();
            if ptr.is_null() {
                return Err(pyo3::exceptions::PyMemoryError::new_err(()));
            }
            n.write(contiguous.len() as i32);
            for (i, item) in contiguous.into_iter().enumerate() {
                ptr.add(i).write(item.into_ptr());
            }
            Ok(ptr)
        }
    })
}

unsafe extern "C" fn take(
    a: Object,
    indices: Object,
    ax: c_int,
    out: Object,
    clip: c_int,
) -> Object {
    boundary(null_mut(), |py| {
        let result = array(py, a)?.call_method1(
            "take",
            (
                object(py, indices)?,
                axis(ax),
                optional(py, out),
                mode(clip)?,
            ),
        )?;
        // PyArray_TakeFrom returns an array, even for a scalar index.
        Ok(ctors::as_any_array(&result)?.into_ptr())
    })
}

unsafe extern "C" fn put(a: Object, values: Object, indices: Object, clip: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, a)?
            .call_method1(
                "put",
                (object(py, indices)?, object(py, values)?, mode(clip)?),
            )?
            .into_ptr())
    })
}

unsafe extern "C" fn put_mask(a: Object, values: Object, mask: Object) -> Object {
    boundary(null_mut(), |py| {
        let args = [object(py, a)?, object(py, mask)?, object(py, values)?];
        Ok(select::putmask(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}

unsafe extern "C" fn choose(a: Object, choices: Object, out: Object, clip: c_int) -> Object {
    boundary(null_mut(), |py| {
        let result = array(py, a)?.call_method1(
            "choose",
            (object(py, choices)?, optional(py, out), mode(clip)?),
        )?;
        Ok(ctors::as_any_array(&result)?.into_ptr())
    })
}

unsafe extern "C" fn sort(a: Object, ax: c_int, kind: c_int) -> c_int {
    boundary(-1, |py| {
        array(py, a)?.call_method1("sort", (ax, sort_name(kind)?))?;
        Ok(0)
    })
}
unsafe extern "C" fn argsort(a: Object, ax: c_int, kind: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, a)?
            .call_method1("argsort", (axis(ax), sort_name(kind)?))?
            .into_ptr())
    })
}
unsafe extern "C" fn search(a: Object, keys: Object, side: c_int, sorter: Object) -> Object {
    boundary(null_mut(), |py| {
        let side = match side {
            0 => "left",
            1 => "right",
            _ => return Err(PyValueError::new_err("invalid side")),
        };
        let result = array(py, a)?.call_method1(
            "searchsorted",
            (object(py, keys)?, side, optional(py, sorter)),
        )?;
        Ok(ctors::as_any_array(&result)?.into_ptr())
    })
}
unsafe extern "C" fn extreme<const MAX: bool>(a: Object, ax: c_int, out: Object) -> Object {
    boundary(null_mut(), |py| {
        let result = array(py, a)?.call_method1(
            if MAX { "argmax" } else { "argmin" },
            (axis(ax), optional(py, out)),
        )?;
        Ok(ctors::as_any_array(&result)?.into_ptr())
    })
}

unsafe extern "C" fn reduce<const SLOT: usize>(a: Object, ax: c_int, out: Object) -> Object {
    boundary(null_mut(), |py| {
        let a = array(py, a)?;
        let out = optional(py, out);
        let result = match SLOT {
            139 => a.call_method1("max", (axis(ax), out))?,
            140 => a.call_method1("min", (axis(ax), out))?,
            141 => imported!(py, "", "ptp")?.call1((a, axis(ax), out))?,
            153 => a.call_method1("all", (axis(ax), out))?,
            154 => a.call_method1("any", (axis(ax), out))?,
            _ => unreachable!(),
        };
        Ok(result.into_ptr())
    })
}
unsafe extern "C" fn typed<const SLOT: usize>(
    a: Object,
    ax: c_int,
    id: c_int,
    out: Object,
) -> Object {
    boundary(null_mut(), |py| {
        let name = match SLOT {
            142 => "mean",
            149 => "sum",
            150 => "cumsum",
            151 => "prod",
            152 => "cumprod",
            _ => unreachable!(),
        };
        Ok(array(py, a)?
            .call_method1(name, (axis(ax), output_dtype(py, id)?, optional(py, out)))?
            .into_ptr())
    })
}

unsafe extern "C" fn stddev(
    a: Object,
    ax: c_int,
    id: c_int,
    out: Object,
    variance: c_int,
) -> Object {
    boundary(null_mut(), |py| {
        let name = if variance == 0 { "std" } else { "var" };
        Ok(array(py, a)?
            .call_method1(name, (axis(ax), output_dtype(py, id)?, optional(py, out)))?
            .into_ptr())
    })
}

unsafe extern "C" fn trace(
    a: Object,
    offset: c_int,
    ax1: c_int,
    ax2: c_int,
    id: c_int,
    out: Object,
) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, a)?
            .call_method1(
                "trace",
                (offset, ax1, ax2, output_dtype(py, id)?, optional(py, out)),
            )?
            .into_ptr())
    })
}
unsafe extern "C" fn diagonal(a: Object, offset: c_int, ax1: c_int, ax2: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, a)?
            .call_method1("diagonal", (offset, ax1, ax2))?
            .into_ptr())
    })
}
unsafe extern "C" fn clip(a: Object, lo: Object, hi: Object, out: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, a)?
            .call_method1(
                "clip",
                (optional(py, lo), optional(py, hi), optional(py, out)),
            )?
            .into_ptr())
    })
}
unsafe extern "C" fn conjugate(a: Object, out: Object) -> Object {
    boundary(null_mut(), |py| {
        let a = array(py, a)?;
        let result = if out.is_null() {
            a.call_method0("conjugate")?
        } else {
            a.call_method1("conjugate", (object(py, out)?,))?
        };
        Ok(result.into_ptr())
    })
}
unsafe extern "C" fn nonzero(a: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, a)?.call_method0("nonzero")?.into_ptr())
    })
}
unsafe extern "C" fn compress(a: Object, cond: Object, ax: c_int, out: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, a)?
            .call_method1("compress", (object(py, cond)?, axis(ax), optional(py, out)))?
            .into_ptr())
    })
}
unsafe extern "C" fn inner(a: Object, b: Object) -> Object {
    boundary(null_mut(), |py| {
        let args = [object(py, a)?, object(py, b)?];
        Ok(products::inner(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn dot(a: Object, b: Object) -> Object {
    // SAFETY: PyArray_MatrixProduct is the version without an output.
    unsafe { dot_out(a, b, null_mut()) }
}
unsafe extern "C" fn dot_out(a: Object, b: Object, out: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(
            products::matrix_product(&object(py, a)?, &object(py, b)?, optional(py, out).as_ref())?
                .into_ptr(),
        )
    })
}
unsafe extern "C" fn correlate<const NEW: bool>(a: Object, b: Object, mode: c_int) -> Object {
    boundary(null_mut(), |py| {
        let args = [
            object(py, a)?,
            object(py, b)?,
            mode.into_pyobject(py)?.into_any(),
        ];
        let f = if NEW {
            products::correlate2
        } else {
            products::correlate
        };
        Ok(f(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn where_(cond: Object, x: Object, y: Object) -> Object {
    boundary(null_mut(), |py| {
        let mut args = vec![object(py, cond)?];
        if !x.is_null() || !y.is_null() {
            if x.is_null() || y.is_null() {
                return Err(PyValueError::new_err(
                    "either both or neither of x and y should be given",
                ));
            }
            args.extend([object(py, x)?, object(py, y)?]);
        }
        Ok(select::where_(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn lexsort(keys: Object, ax: c_int) -> Object {
    boundary(null_mut(), |py| {
        let args = [object(py, keys)?, ax.into_pyobject(py)?.into_any()];
        Ok(select::lexsort(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn round(a: Object, digits: c_int, out: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, a)?
            .call_method1("round", (digits, optional(py, out)))?
            .into_ptr())
    })
}
unsafe extern "C" fn count_nonzero(a: Object) -> isize {
    boundary(-1, |py| {
        let args = [object(py, a)?];
        select::count_nonzero(py, &Args::from_slice(py, &args))?.extract()
    })
}
unsafe extern "C" fn min_scalar_type(a: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(imported!(py, "", "min_scalar_type")?
            .call1((object(py, a)?,))?
            .into_ptr())
    })
}
unsafe extern "C" fn partition(a: Object, kth: Object, ax: c_int, kind: c_int) -> c_int {
    boundary(-1, |py| {
        if kind != 0 {
            return Err(PyValueError::new_err("invalid selection kind"));
        }
        array(py, a)?.call_method1("partition", (object(py, kth)?, ax))?;
        Ok(0)
    })
}
unsafe extern "C" fn argpartition(a: Object, kth: Object, ax: c_int, kind: c_int) -> Object {
    boundary(null_mut(), |py| {
        if kind != 0 {
            return Err(PyValueError::new_err("invalid selection kind"));
        }
        Ok(array(py, a)?
            .call_method1("argpartition", (object(py, kth)?, axis(ax)))?
            .into_ptr())
    })
}

unsafe extern "C" fn einsum(
    subs: *const c_char,
    n: isize,
    operands: *const Object,
    dt: Object,
    layout: c_int,
    rule: c_int,
    out: Object,
) -> Object {
    boundary(null_mut(), |py| {
        if !(1..=63).contains(&n) {
            return Err(PyValueError::new_err("invalid number of operands"));
        }
        let mut inputs = vec![PyString::new(py, &text(subs)?).into_any()];
        // SAFETY: n valid borrowed array pointers.
        for &p in unsafe { slice(operands, n as usize) } {
            inputs.push(object(py, p)?);
        }
        let order = match order(layout)? {
            Order::C => "C",
            Order::F => "F",
            Order::Any => "A",
            Order::Keep => "K",
        };
        let casting = match casting(rule)? {
            Casting::No => "no",
            Casting::Equiv => "equiv",
            Casting::Safe => "safe",
            Casting::SameKind => "same_kind",
            Casting::Unsafe => "unsafe",
            Casting::SameValue => "same_value",
        };
        let mut names = vec![
            intern!(py, "order").clone().into_any(),
            intern!(py, "casting").clone().into_any(),
        ];
        let mut values = vec![
            PyString::new(py, order).into_any(),
            PyString::new(py, casting).into_any(),
        ];
        for (name, p) in [("dtype", dt), ("out", out)] {
            if !p.is_null() {
                names.push(PyString::new(py, name).into_any());
                values.push(object(py, p)?);
            }
        }
        let result = crate::einsum::c_einsum(
            py,
            &Args {
                py,
                positional: &inputs,
                names: &names,
                values: &values,
            },
        )?;
        Ok(ctors::as_any_array(&result)?.into_ptr())
    })
}

unsafe extern "C" fn check_axis(a: Object, ax: *mut c_int, flags: c_int) -> Object {
    boundary(null_mut(), |py| {
        let mut a = array(py, a)?;
        // SAFETY: a valid input/output axis number.
        let mut index = unsafe { *ax };
        if index == c_int::MIN || a.ndim() == 0 {
            if a.ndim() != 1 {
                a = crate::array::shape::raveled(&a, Order::C)?;
                if index == c_int::MIN {
                    index = a.ndim() as i32 - 1;
                }
            } else {
                index = 0;
            }
        }
        if flags != 0 {
            a = ctors::check_from_any(
                &a,
                &ctors::Wanted::ANYTHING,
                0,
                64,
                super::arrays::requirements(flags),
            )?;
        }
        let index = convert::normalize_axis(index as isize, a.ndim())?;
        unsafe {
            ax.write(index as i32);
        }
        Ok(a.into_ptr())
    })
}

unsafe extern "C" fn output(obj: Object, out: *mut Object) -> c_int {
    boundary(0, |py| {
        // SAFETY: output is borrowed and is NULL on conversion failure.
        unsafe {
            out.write(null_mut());
        }
        if let Some(value) = optional(py, obj)
            && !value.is_none()
        {
            if !value.is_instance_of::<PyArray>() {
                return Err(PyTypeError::new_err("output must be an array"));
            }
            unsafe {
                out.write(obj);
            }
        }
        Ok(1)
    })
}

unsafe extern "C" fn byteorder(obj: Object, out: *mut c_char) -> c_int {
    boundary(0, |py| {
        let code = match convert::byteorder_arg(&object(py, obj)?)? {
            ByteOrderChange::Swap => b'S',
            ByteOrderChange::Little => b'<',
            ByteOrderChange::Big => b'>',
            ByteOrderChange::Native => b'=',
            ByteOrderChange::Ignore => b'|',
        };
        unsafe {
            out.write(code as c_char);
        }
        Ok(1)
    })
}

unsafe extern "C" fn sort_kind(obj: Object, out: *mut c_int) -> c_int {
    boundary(0, |py| {
        if let Some(kind) = convert::sortkind_arg(Some(&object(py, obj)?))? {
            let value = match kind {
                SortFlags::HEAP => 1,
                SortFlags::STABLE => 2,
                _ => 0,
            };
            unsafe {
                out.write(value);
            }
        }
        Ok(1)
    })
}
unsafe extern "C" fn select_kind(obj: Object, out: *mut c_int) -> c_int {
    boundary(0, |py| {
        convert::check_selectkind(Some(&object(py, obj)?))?;
        unsafe {
            out.write(0);
        }
        Ok(1)
    })
}
unsafe extern "C" fn searchside(obj: Object, out: *mut c_int) -> c_int {
    boundary(0, |py| {
        let value = convert::searchside_arg(Some(&object(py, obj)?), SearchSide::Left)?;
        unsafe {
            out.write(value as c_int);
        }
        Ok(1)
    })
}
unsafe extern "C" fn clipmode(obj: Object, out: *mut c_int) -> c_int {
    boundary(0, |py| {
        let value = convert::clipmode_arg(optional(py, obj).as_ref())?;
        unsafe {
            out.write(value as c_int);
        }
        Ok(1)
    })
}
unsafe extern "C" fn clipmodes(obj: Object, out: *mut c_int, n: c_int) -> c_int {
    boundary(0, |py| {
        let values = convert::clipmode_sequence_arg(optional(py, obj).as_ref(), n.max(0) as usize)?;
        // SAFETY: the caller supplies n writable clip modes.
        for (i, value) in values.into_iter().enumerate() {
            unsafe {
                out.add(i).write(value as c_int);
            }
        }
        Ok(1)
    })
}
