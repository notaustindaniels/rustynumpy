//! Dtype classes and scalar kinds, array layout utilities and diagnostics.

use super::*;
use crate::array::{element, storage};
use rustynumpy_core::dtype::{can_cast_type_numbers, common_class, promote_classes};

pub(super) fn install(a: &mut [Ptr]) {
    slots!(a,44=>set_string,47=>constant::<0>,48=>constant::<1>,52=>safe_type_numbers,
        105=>check_strides,106=>byteorder,113=>scalar_kind,114=>coerce_scalar,116=>can_cast_scalar,
        283=>sort_strides,284=>remove_axes,285=>debug,287=>update_if_copy,300=>exact,
        361=>default_descr,363=>common,364=>promote);
}

unsafe extern "C" fn constant<const VALUE: i32>(obj: Object) -> Ptr {
    boundary(null_mut(), |py| {
        let a = array(py, obj)?;
        let dt = a.dtype().clone();
        if dt.any_fields().is_some() && dt.has_refs() {
            return Err(PyTypeError::new_err("Not supported for this data-type."));
        }
        let value = VALUE.into_pyobject(py)?.into_any();
        // SAFETY: a zero-initialized item with enough room for the dtype.
        // The two small integers are immortal in supported Python versions.
        unsafe {
            let ptr = crate::array::memory::raw::calloc(1, dt.itemsize().max(1));
            if ptr.is_null() {
                return Err(pyo3::exceptions::PyMemoryError::new_err(()));
            }
            if dt.num() == TypeNum::Object {
                ptr.cast::<Object>().write(value.as_ptr());
            } else if let Err(err) = element::setitem(&dt, &value, ptr.cast()) {
                crate::array::memory::raw::free(ptr);
                return Err(err);
            }
            Ok(ptr)
        }
    })
}

unsafe extern "C" fn check_strides(
    item: c_int,
    nd: c_int,
    bytes: isize,
    offset: isize,
    dims: *const isize,
    strides: *const isize,
) -> u8 {
    if !(0..=64).contains(&nd) || item < 0 {
        return 0;
    }
    // SAFETY: two sequences of nd entries; no GIL needed.
    let (dims, strides) = unsafe { (slice(dims, nd as usize), slice(strides, nd as usize)) };
    let bytes = if bytes == 0 {
        dims.iter()
            .copied()
            .fold(item as isize, isize::wrapping_mul)
    } else {
        bytes
    };
    rustynumpy_core::shape::strides_fit(
        dims,
        strides,
        item as usize,
        offset.wrapping_neg()..bytes.wrapping_sub(offset),
    )
    .into()
}

unsafe extern "C" fn byteorder(obj: Object, code: c_char) -> Object {
    boundary(null_mut(), |py| {
        let d = descr(py, obj)?;
        if !d.dtype().num().is_legacy() {
            return Err(PyTypeError::new_err(
                "Cannot use DescrNewByteOrder for this new style DTypes.",
            ));
        }
        let [byte] = code.to_ne_bytes();
        let change = crate::support::convert::byteorder_arg(&PyString::new(
            py,
            &char::from(byte).to_string(),
        ))?;
        Ok(PyDescr::from_dtype(py, &d.dtype().new_byteorder(change)).into_ptr())
    })
}

extern "C" fn safe_type_numbers(from: c_int, to: c_int) -> c_int {
    if from == to {
        return 1;
    }
    match (TypeNum::from_number(from), TypeNum::from_number(to)) {
        (Some(src), Some(dst)) => can_cast_type_numbers(src, dst).into(),
        _ => 0,
    }
}

fn kind(id: c_int) -> c_int {
    // NPY_SCALARKIND uses two separate signedness ranks.
    match id {
        0 => 0,
        2 | 4 | 6 | 8 | 10 => 1,
        1 | 3 | 5 | 7 | 9 => 2,
        11..=13 | 23 => 3,
        14..=16 => 4,
        17..=22 => 5,
        _ => -1,
    }
}

unsafe extern "C" fn scalar_kind(id: c_int, arr: *const *mut array::ArrayObject) -> c_int {
    if let Some(funcs) = legacy::registered(id as usize) {
        return boundary(-1, |_py| {
            // SAFETY: registered tables live as long as the type. The
            // optional callback receives an array (not a data pointer).
            unsafe {
                let hook = (*funcs).scalarkind;
                if hook.is_null() {
                    return Ok(-1);
                }
                let f: unsafe extern "C" fn(Ptr) -> c_int = std::mem::transmute(hook);
                Ok(f(if arr.is_null() {
                    null_mut()
                } else {
                    (*arr).cast()
                }))
            }
        });
    }
    let rank = kind(id);
    if rank != 2 {
        return rank;
    }
    // SAFETY: the optional array contains at least one element of the given type.
    unsafe {
        if arr.is_null() || (*arr).is_null() {
            return 1;
        }
        let dt = (*(*arr)).descr.cast::<descr::DescrObject>();
        let little = match (*dt).byteorder {
            b'<' => true,
            b'>' => false,
            _ => cfg!(target_endian = "little"),
        };
        let n = (*dt).elsize.max(1) as usize;
        let sign = *(*(*arr)).data.add(if little { n - 1 } else { 0 });
        if sign & 0x80 != 0 { 2 } else { 1 }
    }
}

unsafe extern "C" fn coerce_scalar(from: c_int, to: c_int, rank: c_int) -> c_int {
    if rank == -1 || rank == 5 && kind(to) != -1 {
        return safe_type_numbers(from, to);
    }
    if !(0..6).contains(&rank) {
        return 0;
    }
    if kind(to) != -1 {
        if kind(to) >= rank {
            return 1;
        }
        if legacy::registered(from as usize).is_none() {
            return 0;
        }
    }
    boundary(0, |py| {
        let descr = PyDescr::builtin(py, num(from)?);
        // SAFETY: RegisterCanCast publishes six optional NPY_NOTYPE-
        // terminated lists. Registration and reads occur under the GIL.
        unsafe {
            let funcs = elements::get_funcs(descr.as_descr_ptr());
            let lists = (*funcs).cancastscalarkindto.cast::<*const c_int>();
            if lists.is_null() {
                return Ok(0);
            }
            let mut ids = *lists.add(rank as usize);
            if !ids.is_null() {
                while *ids != 25 {
                    if *ids == to {
                        return Ok(1);
                    }
                    ids = ids.add(1);
                }
            }
            Ok(0)
        }
    })
}

unsafe extern "C" fn can_cast_scalar(
    from: *mut ffi::PyTypeObject,
    to: *mut ffi::PyTypeObject,
) -> u8 {
    boundary(0, |_py| {
        Ok(
            match (scalar::exact_typenum(from), scalar::exact_typenum(to)) {
                (Some(src), Some(dst)) => can_cast_type_numbers(src, dst).into(),
                _ => 0,
            },
        )
    })
}

unsafe extern "C" fn exact(obj: Object) -> c_int {
    boundary(0, |py| {
        if obj.is_null() {
            return Err(PyValueError::new_err(
                "obj is NULL in PyArray_CheckAnyScalarExact",
            ));
        }
        Ok(scalar::exact_typenum(object(py, obj)?.get_type_ptr())
            .is_some()
            .into())
    })
}

#[repr(C)]
struct Stride {
    perm: isize,
    stride: isize,
}

unsafe extern "C" fn sort_strides(nd: c_int, strides: *const isize, out: *mut Stride) {
    // SAFETY: nd readable strides and nd writable stride records.
    unsafe {
        let s = slice(strides, nd.max(0) as usize);
        for (i, axis) in rustynumpy_core::alloc::sorted_stride_perm(s)
            .into_iter()
            .enumerate()
        {
            out.add(i).write(Stride {
                perm: axis as isize,
                stride: s[axis],
            });
        }
    }
}

unsafe extern "C" fn remove_axes(obj: Object, flags: *const u8) {
    boundary((), |py| {
        let a = array(py, obj)?;
        let mut raw = a.raw().detached();
        // SAFETY: one flag per input dimension. The caller is responsible
        // for dropping only axes whose removal preserves its ownership.
        let keep = unsafe { slice(flags, a.ndim()) }.iter().map(|&v| v == 0);
        let select = |dims: &[isize]| {
            dims.iter()
                .zip(keep.clone())
                .filter_map(|(&n, yes)| yes.then_some(n))
                .collect::<Dims>()
        };
        raw.shape = select(&raw.shape);
        raw.strides = select(&raw.strides);
        raw.update_flags();
        let axes = storage::Axes::new(&raw.shape, &raw.strides)?;
        // SAFETY: the new layout is a subset of the original array. Keep
        // previous axis storage alive for outstanding Rust readers.
        unsafe {
            let old = axes.exchange(a.as_array_ptr());
            let mask = ArrayFlags::C_CONTIGUOUS | ArrayFlags::F_CONTIGUOUS;
            (*a.as_array_ptr()).flags = (a.flags().without(mask) | (raw.flags & mask)).0;
            storage::release_part(old);
        }
        Ok(())
    })
}

unsafe extern "C" fn debug(obj: Object) {
    boundary((), |py| {
        use std::io::Write;
        const LINE: &str = "-------------------------------------------------------";
        const FLAGS: [(ArrayFlags, &str); 6] = [
            (ArrayFlags::C_CONTIGUOUS, "NPY_C_CONTIGUOUS"),
            (ArrayFlags::F_CONTIGUOUS, "NPY_F_CONTIGUOUS"),
            (ArrayFlags::OWNDATA, "NPY_OWNDATA"),
            (ArrayFlags::ALIGNED, "NPY_ALIGNED"),
            (ArrayFlags::WRITEABLE, "NPY_WRITEABLE"),
            (ArrayFlags::WRITEBACKIFCOPY, "NPY_WRITEBACKIFCOPY"),
        ];
        let mut stdout = std::io::stdout().lock();
        // A strided view can own another view through its base. Traverse
        // iteratively, with a guard against cycles made by a foreign caller.
        let mut current = optional(py, obj);
        let mut seen = std::collections::HashSet::new();
        loop {
            let addr = current.as_ref().map_or(null_mut(), Bound::as_ptr);
            let _ = writeln!(stdout, "{LINE}\n Dump of NumPy ndarray at address {addr:p}");
            let Some(o) = current else {
                let _ = writeln!(stdout, " It's NULL!");
                break;
            };
            seen.insert(addr);
            let a = o.cast::<PyArray>()?;
            let base = a.base().cloned();
            let _ = write!(stdout, " ndim   : {}\n shape  :", a.ndim());
            for n in a.dims() {
                let _ = write!(stdout, " {n}");
            }
            let _ = write!(
                stdout,
                "\n dtype  : {:?}\n data   : {:p}\n strides:",
                a.dtype(),
                a.data()
            );
            for step in a.strides() {
                let _ = write!(stdout, " {step}");
            }
            let ptr = base.as_ref().map_or(null_mut(), Bound::as_ptr);
            if ptr.is_null() && cfg!(target_os = "linux") {
                let _ = write!(stdout, "\n base   : (nil)");
            } else {
                let _ = write!(stdout, "\n base   : {ptr:p}");
            }
            let _ = write!(stdout, "\n flags :");
            for (flag, name) in FLAGS {
                if a.flags().contains(flag) {
                    let _ = write!(stdout, " {name}");
                }
            }
            let _ = writeln!(stdout);
            if seen.contains(&ptr) || !base.as_ref().is_some_and(|b| b.is_instance_of::<PyArray>())
            {
                break;
            }
            let _ = writeln!(
                stdout,
                "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\nDump of array's BASE:"
            );
            current = base;
        }
        let _ = writeln!(stdout, "{LINE}");
        for _ in 1..seen.len() {
            let _ = writeln!(stdout, ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n{LINE}");
        }
        let _ = stdout.flush();
        Ok(())
    })
}

pub(super) fn class(py: Python<'_>, ptr: Object) -> PyResult<DTypeClass> {
    descr::class_of_object(&object(py, ptr)?)
        .ok_or_else(|| PyTypeError::new_err("expected a concrete DType class"))
}

unsafe extern "C" fn default_descr(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        let c = class(py, obj)?;
        if let Some(result) = modern::default_descr(py, obj) {
            return Ok(result?.into_ptr());
        }
        // SAFETY: a validated dtype class. An existing singleton takes
        // precedence over the default size used for new array creation.
        let ptr = unsafe { (*obj.cast::<descr::DTypeMetaObject>()).singleton };
        if ptr.is_null() {
            Ok(PyDescr::from_dtype(py, &c.default_dtype()).into_ptr())
        } else {
            Ok(object(py, ptr.cast())?.into_ptr())
        }
    })
}

unsafe extern "C" fn common(a: Object, b: Object) -> Object {
    boundary(null_mut(), |py| {
        let result = common_class(class(py, a)?, class(py, b)?).or_raise()?;
        Ok(descr::class_object(py, result).into_ptr())
    })
}
unsafe extern "C" fn promote(n: isize, ptr: *const Object) -> Object {
    boundary(null_mut(), |py| {
        if n <= 0 {
            return Err(PyTypeError::new_err(
                "at least one array or dtype is required",
            ));
        }
        // SAFETY: n borrowed dtype classes.
        let classes = unsafe { slice(ptr, n as usize) }
            .iter()
            .map(|&p| class(py, p))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(descr::class_object(py, promote_classes(&classes).or_raise()?).into_ptr())
    })
}

// These two retired NumPy operations still have callable ABI entries. NumPy
// deliberately raises the following exceptions for every invocation.
unsafe extern "C" fn set_string(_obj: Object, _repr: c_int) {
    boundary((), |_py| {
        Err(PyValueError::new_err(
            "PyArray_SetStringFunction was removed",
        ))
    })
}

unsafe extern "C" fn update_if_copy(_obj: Object, _base: Object) -> c_int {
    boundary(-1, |_py| {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "PyArray_SetUpdateIfCopyBase is disabled, use PyArray_SetWritebackIfCopyBase instead, and be sure to call PyArray_ResolveWritebackIfCopy before the array is deallocated, i.e. before the last call to Py_DECREF. If cleaning up from an error, PyArray_DiscardWritebackIfCopy may be called instead to throw away the scratch buffer.",
        ))
    })
}
