//! Cython exports from random/_common.pxd and random/_bounded_integers.pxd.
//!
//! Cython imports these capsules by name AND signature. Only the owner of
//! a callback knows its state type. Keep that pointer opaque except for
//! functions explicitly taking a bitgen_t, and hold the supplied lock
//! around draws, including while the interpreter lock is released.

use super::{
    OrRaiseRandom, bitgens,
    draw::{self, Param},
    dtype_of, integers, np,
    state::{Source, State},
};
use crate::capi::{boundary, object, optional};
use crate::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::types::PyInt;
use rustynumpy_core::random_kernels::{
    CBitGen,
    constraints::{self, Constraint},
};
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;

type Object = *mut ffi::PyObject;
type Pointer = *mut c_void;
type Flag = c_int;

// Variable exports are addresses, not their values. They have the lifetime
// of the extension. Cython accesses them while attached to the interpreter.
static mut MAXSIZE: u64 = isize::MAX as u64;
static mut LAM: f64 = constraints::POISSON_LAM_MAX;
static mut LEGACY_LAM: f64 = constraints::LEGACY_POISSON_LAM_MAX;

#[cfg(feature = "as-numpy")]
macro_rules! constraint_name {
    () => {
        "__pyx_t_5numpy_6random_7_common_constraint_type"
    };
}
#[cfg(not(feature = "as-numpy"))]
macro_rules! constraint_name {
    () => {
        "__pyx_t_10rustynumpy_6random_7_common_constraint_type"
    };
}

macro_rules! export {
    ($dict:expr, $name:expr, $pointer:expr, $($sig:expr),+ $(,)?) => {{
        let signature = concat!($($sig,)+ "\0");
        let pointer = $pointer as Pointer;
        // SAFETY: static string and a function or variable of the named
        // C type. Neither points into the module dictionary itself.
        let capsule = unsafe {
            Bound::from_owned_ptr_or_err($dict.py(), ffi::PyCapsule_New(
                pointer, signature.as_ptr().cast(), None
            ))?
        };
        $dict.set_item($name, capsule)?;
    }};
}

pub(super) fn common(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let d = PyDict::new(module.py());
    export!(d, "LEGACY_POISSON_LAM_MAX", &raw mut LEGACY_LAM, "double");
    export!(d, "POISSON_LAM_MAX", &raw mut LAM, "double");
    export!(d, "MAXSIZE", &raw mut MAXSIZE, "uint64_t");
    export!(
        d,
        "int_to_array",
        int_to_array,
        "PyArrayObject *(PyObject *, PyObject *, PyObject *, PyObject *)"
    );
    export!(
        d,
        "validate_output_shape",
        validate_shape,
        "PyObject *(PyObject *, PyArrayObject *)"
    );
    export!(
        d,
        "wrap_int",
        wrap_int,
        "PyObject *(PyObject *, PyObject *)"
    );
    export!(d, "prepare_cffi", prepare::<true>, "PyObject *(bitgen_t *)");
    export!(
        d,
        "prepare_ctypes",
        prepare::<false>,
        "PyObject *(bitgen_t *)"
    );
    export!(
        d,
        "random_raw",
        raw,
        "PyObject *(bitgen_t *, PyObject *, PyObject *, PyObject *)"
    );
    export!(
        d,
        "benchmark",
        bench,
        "PyObject *(bitgen_t *, PyObject *, Py_ssize_t, PyObject *)"
    );
    for (name, func) in [
        ("double_fill", fill::<0> as Pointer),
        ("float_fill", fill::<1> as Pointer),
        ("float_fill_from_double", fill::<2> as Pointer),
    ] {
        export!(
            d,
            name,
            func,
            "PyObject *(void *, bitgen_t *, PyObject *, PyObject *, PyObject *)"
        );
    }
    export!(
        d,
        "cont_f",
        cont_f,
        "PyObject *(void *, bitgen_t *, PyObject *, PyObject *, PyObject *, PyObject *, ",
        constraint_name!(),
        ", PyObject *)"
    );
    macro_rules! array_param {
        () => {
            concat!(", PyArrayObject *, PyObject *, ", constraint_name!())
        };
    }
    macro_rules! param {
        () => {
            concat!(", PyObject *, PyObject *, ", constraint_name!())
        };
    }
    for (name, func) in [
        ("cont_broadcast_3", broadcast::<false> as Pointer),
        ("discrete_broadcast_iii", broadcast::<true> as Pointer),
    ] {
        export!(
            d,
            name,
            func,
            "PyObject *(void *, void *, PyObject *, PyObject *",
            array_param!(),
            array_param!(),
            array_param!(),
            ")"
        );
    }
    export!(
        d,
        "cont",
        cont,
        "PyObject *(void *, void *, PyObject *, PyObject *, int",
        param!(),
        param!(),
        param!(),
        ", PyObject *)"
    );
    export!(
        d,
        "disc",
        disc,
        "PyObject *(void *, void *, PyObject *, PyObject *, int, int",
        param!(),
        param!(),
        param!(),
        ")"
    );
    export!(d, "kahan_sum", kahan, "double (double *, npy_intp)");
    export!(
        d,
        "check_array_constraint",
        check_array,
        "int (PyArrayObject *, PyObject *, ",
        constraint_name!(),
        ")"
    );
    for name in ["__pyx_fuse_0check_constraint", "check_constraint[double]"] {
        export!(
            d,
            name,
            check_double,
            "int (double, PyObject *, ",
            constraint_name!(),
            ")"
        );
    }
    for name in ["__pyx_fuse_1check_constraint", "check_constraint[int64_t]"] {
        export!(
            d,
            name,
            check_int,
            "int (int64_t, PyObject *, ",
            constraint_name!(),
            ")"
        );
    }
    module.setattr("__pyx_capi__", d)
}

pub(super) fn bounded(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let d = PyDict::new(module.py());
    for (name, func) in [
        ("bool", rand::<bool> as Pointer),
        ("int8", rand::<i8> as Pointer),
        ("int16", rand::<i16> as Pointer),
        ("int32", rand::<i32> as Pointer),
        ("int64", rand::<i64> as Pointer),
        ("uint8", rand::<u8> as Pointer),
        ("uint16", rand::<u16> as Pointer),
        ("uint32", rand::<u32> as Pointer),
        ("uint64", rand::<u64> as Pointer),
    ] {
        export!(
            d,
            format!("_rand_{name}"),
            func,
            "PyObject *(PyObject *, PyObject *, PyObject *, int, int, bitgen_t *, PyObject *)"
        );
    }
    module.setattr("__pyx_capi__", d)
}

fn constraint(kind: Flag) -> PyResult<Constraint> {
    use Constraint::*;
    Ok(match kind {
        0 => None,
        1 => NonNegative,
        2 => Positive,
        3 => PositiveNotNan,
        4 => Bounded01,
        5 => BoundedGt01,
        6 => BoundedLt01,
        7 => Gt1,
        8 => Gte1,
        9 => Poisson,
        10 => LegacyPoisson,
        11 => LegacyNonNegativeInboundsLong,
        _ => return Err(PyValueError::new_err("Unknown random constraint")),
    })
}

unsafe extern "C" fn kahan(data: *const f64, length: isize) -> f64 {
    if length <= 0 {
        return 0.0;
    }
    // SAFETY: kahan_sum takes a length-element C array of doubles.
    constraints::kahan_sum(unsafe { std::slice::from_raw_parts(data, length as usize) })
}

fn label(py: Python<'_>, name: Object) -> PyResult<String> {
    optional(py, name).map_or_else(|| Ok(String::new()), |o| Ok(o.str()?.to_string()))
}

unsafe extern "C" fn check_double(x: f64, name: Object, kind: Flag) -> c_int {
    boundary(-1, |py| {
        constraint(kind)?.check(&label(py, name)?, x).or_raise()?;
        Ok(0)
    })
}
unsafe extern "C" fn check_int(x: i64, name: Object, kind: Flag) -> c_int {
    // SAFETY: identical borrowed object and constraint, converted value.
    unsafe { check_double(x as f64, name, kind) }
}
unsafe extern "C" fn check_array(x: Object, name: Object, kind: Flag) -> c_int {
    boundary(-1, |py| {
        let x = object(py, x)?;
        let name = label(py, name)?;
        let param = Param::new(&x, &name, constraint(kind)?);
        param.check_array(&param.to_array(py)?)?;
        Ok(0)
    })
}
unsafe extern "C" fn wrap_int(x: Object, bits: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(bitgens::wrap_int(&object(py, x)?, object(py, bits)?.extract()?)?.into_ptr())
    })
}
unsafe extern "C" fn int_to_array(
    value: Object,
    name: Object,
    bits: Object,
    width: Object,
) -> Object {
    boundary(null_mut(), |py| {
        let bits = object(py, bits)?.extract::<u32>()?;
        let width = object(py, width)?.extract::<u32>()?;
        let dtype = match width {
            32 => dtype_of::<u32>(),
            64 => dtype_of::<u64>(),
            _ => return Err(PyValueError::new_err("Unknown uint_size")),
        };
        let n = (bits / width) as isize;
        let value = np(py)?.call_method1("asarray", (object(py, value)?,))?;
        if value.cast::<PyArray>()?.ndim() != 0 {
            let out = value.call_method1("astype", (PyDescr::from_dtype(py, &dtype),))?;
            if out.cast::<PyArray>()?.dims() != [n] {
                return Err(PyValueError::new_err(format!(
                    "{} must have {n} elements when using array form",
                    label(py, name)?
                )));
            }
            return Ok(out.into_ptr());
        }
        let value = py.get_type::<PyInt>().call1((value,))?;
        if value.lt(0)? || value.call_method0("bit_length")?.gt(bits)? {
            return Err(PyValueError::new_err(format!(
                "{} must be positive and less than 2**{bits}.",
                label(py, name)?
            )));
        }
        let out = PyArray::empty(py, &[n], &dtype, Order::C)?;
        let mut value = value;
        for i in 0..n {
            out.set_item(i, bitgens::wrap_int(&value, width)?)?;
            value = value.rshift(width)?;
        }
        Ok(out.into_ptr())
    })
}

unsafe extern "C" fn validate_shape(iter_shape: Object, output: Object) -> Object {
    boundary(null_mut(), |py| {
        let shape = object(py, iter_shape)?;
        let output = object(py, output)?;
        let dims = PyTuple::new(py, output.cast::<PyArray>()?.dims())?;
        if !shape.eq(&dims)? {
            return Err(PyValueError::new_err(format!(
                "Output size {} is not compatible with broadcast dimensions of inputs {}.",
                dims.str()?,
                shape.str()?
            )));
        }
        Ok(py.None().into_ptr())
    })
}

fn generator(ptr: Pointer) -> PyResult<CBitGen> {
    if !ptr.is_null() {
        // SAFETY: the Cython caller owns this bitgen_t during the entire operation.
        if let Some(g) = unsafe { CBitGen::from_ptr(ptr) } {
            return Ok(g);
        }
    }
    Err(PyValueError::new_err("Invalid bit generator"))
}
unsafe extern "C" fn prepare<const CFFI: bool>(ptr: Pointer) -> Object {
    boundary(null_mut(), |py| {
        let addresses = bitgens::raw_addresses(generator(ptr)?, ptr);
        let convert = if CFFI {
            bitgens::prepare_cffi
        } else {
            bitgens::prepare_ctypes
        };
        Ok(convert(py, addresses)?.into_ptr())
    })
}
unsafe extern "C" fn raw(ptr: Pointer, lock: Object, size: Object, output: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(bitgens::raw(
            generator(ptr)?,
            &object(py, lock)?,
            optional(py, size).as_ref(),
            optional(py, output).as_ref(),
        )?
        .into_ptr())
    })
}
unsafe extern "C" fn bench(ptr: Pointer, lock: Object, count: isize, method: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(bitgens::bench(
            generator(ptr)?,
            &object(py, lock)?,
            count,
            optional(py, method).as_ref(),
        )?
        .into_ptr())
    })
}

/// The callback owns the opaque state passed to cont/disc. The bounded
/// integer routines instead take a standard bit generator.
struct Borrowed<T>(State, T);
impl<T: Copy> Source for Borrowed<T> {
    type Rng = T;
    fn state(&self) -> &State {
        &self.0
    }
    fn begin(&self) -> PyResult<T> {
        Ok(self.1)
    }
}

unsafe extern "C" fn rand<T: rustynumpy_core::Element>(
    low: Object,
    high: Object,
    size: Object,
    masked: Flag,
    closed: Flag,
    state: Pointer,
    lock: Object,
) -> Object {
    boundary(null_mut(), |py| {
        let source = Borrowed(State::borrowed(object(py, lock)?), generator(state)?);
        Ok(integers::integers(
            &source,
            &dtype_of::<T>(),
            &object(py, low)?,
            &object(py, high)?,
            optional(py, size).as_ref(),
            integers::Method {
                use_masked: masked != 0,
                closed: closed != 0,
            },
        )?
        .into_ptr())
    })
}

unsafe extern "C" fn fill<const KIND: u8>(
    f: Pointer,
    state: Pointer,
    size: Object,
    lock: Object,
    out: Object,
) -> Object {
    boundary(null_mut(), |py| {
        let source = Borrowed(State::borrowed(object(py, lock)?), state);
        let size = optional(py, size);
        let out = optional(py, out);
        let (size, out) = (size.as_ref(), out.as_ref());
        if f.is_null() {
            return Err(PyValueError::new_err("Missing fill function"));
        }
        // SAFETY: Cython selects the callback prototype by the capsule
        // imported. draw::fill supplies contiguous storage of the right type
        // and takes the lock before exposing state to the callback.
        let result = unsafe {
            match KIND {
                0 => {
                    let fill: unsafe extern "C" fn(Pointer, isize, *mut f64) =
                        std::mem::transmute(f);
                    draw::fill(py, &source, size, out, |s, a: &mut [f64]| {
                        fill(*s, a.len() as isize, a.as_mut_ptr())
                    })
                }
                1 => {
                    let fill: unsafe extern "C" fn(Pointer, isize, *mut f32) =
                        std::mem::transmute(f);
                    draw::fill(py, &source, size, out, |s, a: &mut [f32]| {
                        fill(*s, a.len() as isize, a.as_mut_ptr())
                    })
                }
                _ => {
                    let next: unsafe extern "C" fn(Pointer) -> f64 = std::mem::transmute(f);
                    draw::fill(py, &source, size, out, |s, a: &mut [f32]| {
                        for v in a {
                            *v = next(*s) as f32;
                        }
                    })
                }
            }
        }?;
        Ok(result.into_ptr())
    })
}

type Argument = (Object, Object, Flag);

#[derive(Clone, Copy)]
enum Signature {
    Continuous(c_int),
    Single,
    Discrete(c_int, c_int),
}

// A Cython distribution has zero to three arguments. The selectors in
// _common.pxd specify both their C types and the callback's return type.
fn distribution(
    f: Pointer,
    state: Pointer,
    size: Object,
    lock: Object,
    signature: Signature,
    arguments: [Argument; 3],
    out: Object,
) -> Object {
    boundary(null_mut(), |py| {
        if f.is_null() {
            return Err(PyValueError::new_err("Missing distribution function"));
        }
        let source = Borrowed(State::borrowed(object(py, lock)?), state);
        let size = optional(py, size);
        let out = optional(py, out);
        let (size, out) = (size.as_ref(), out.as_ref());

        // Unused entries can be NULL; in particular do not coerce them to
        // arrays or call their __str__ methods.
        let count = match signature {
            Signature::Continuous(n) => n,
            Signature::Single => 1,
            Signature::Discrete(n, m) => n.saturating_add(m),
        };
        let mut args = Vec::new();
        for &(value, name, flag) in arguments.iter().take(count as usize) {
            args.push((object(py, value)?, label(py, name)?, constraint(flag)?));
        }
        macro_rules! apply {
            ($ret:ty; $($index:literal => $constructor:ident $arg:ty, $as:ident);* $(;)?) => {{
                let params = [$({
                    let (value, name, check) = &args[$index];
                    Param::$constructor(value, name, *check)
                }),*];
                // SAFETY: the signature below is selected by the caller's
                // argument counts. draw holds the lock, broadcasts the inputs
                // and converts each one to the corresponding scalar type.
                let callback: unsafe extern "C" fn(Pointer, $($arg),*) -> $ret =
                    unsafe { std::mem::transmute(f) };
                draw::draw(py, &source, size, out, params, |s, _values| {
                    // SAFETY: parameters have the checked types above.
                    unsafe { callback(*s, $(_values[$index].$as() as $arg),*) }
                })
            }};
        }

        use Signature::*;
        let result = match signature {
            Continuous(0) => apply!(f64;),
            Continuous(1) => apply!(f64; 0 => new f64, f),
            Continuous(2) => apply!(f64; 0 => new f64, f; 1 => new f64, f),
            Continuous(3) => apply!(f64; 0 => new f64, f; 1 => new f64, f; 2 => new f64, f),
            Single => apply!(f32; 0 => float f32, f),
            Discrete(0, 0) => apply!(i64;),
            Discrete(1, 0) => apply!(i64; 0 => new f64, f),
            Discrete(2, 0) => apply!(i64; 0 => new f64, f; 1 => new f64, f),
            Discrete(0, 1) => apply!(i64; 0 => int64 i64, i),
            Discrete(1, 1) => apply!(i64; 0 => new f64, f; 1 => int64 u64, i),
            Discrete(0, 3) => apply!(i64; 0 => int64 i64, i; 1 => int64 i64, i; 2 => int64 i64, i),
            _ => Err(PyValueError::new_err("Invalid random callback signature")),
        }?;
        Ok(result.into_ptr())
    })
}

unsafe extern "C" fn cont(
    f: Pointer,
    state: Pointer,
    size: Object,
    lock: Object,
    count: c_int,
    a: Object,
    an: Object,
    ac: Flag,
    b: Object,
    bn: Object,
    bc: Flag,
    c: Object,
    cn: Object,
    cc: Flag,
    out: Object,
) -> Object {
    distribution(
        f,
        state,
        size,
        lock,
        Signature::Continuous(count),
        [(a, an, ac), (b, bn, bc), (c, cn, cc)],
        out,
    )
}

unsafe extern "C" fn disc(
    f: Pointer,
    state: Pointer,
    size: Object,
    lock: Object,
    doubles: c_int,
    ints: c_int,
    a: Object,
    an: Object,
    ac: Flag,
    b: Object,
    bn: Object,
    bc: Flag,
    c: Object,
    cn: Object,
    cc: Flag,
) -> Object {
    distribution(
        f,
        state,
        size,
        lock,
        Signature::Discrete(doubles, ints),
        [(a, an, ac), (b, bn, bc), (c, cn, cc)],
        null_mut(),
    )
}

unsafe extern "C" fn cont_f(
    f: Pointer,
    state: Pointer,
    size: Object,
    lock: Object,
    a: Object,
    name: Object,
    constraint: Flag,
    out: Object,
) -> Object {
    let unused = (null_mut(), null_mut(), 0);
    distribution(
        f,
        state,
        size,
        lock,
        Signature::Single,
        [(a, name, constraint), unused, unused],
        out,
    )
}

unsafe extern "C" fn broadcast<const INTEGER: bool>(
    f: Pointer,
    state: Pointer,
    size: Object,
    lock: Object,
    a: Object,
    an: Object,
    ac: Flag,
    b: Object,
    bn: Object,
    bc: Flag,
    c: Object,
    cn: Object,
    cc: Flag,
) -> Object {
    let signature = if INTEGER {
        Signature::Discrete(0, 3)
    } else {
        Signature::Continuous(3)
    };
    distribution(
        f,
        state,
        size,
        lock,
        signature,
        [(a, an, ac), (b, bn, bc), (c, cn, cc)],
        null_mut(),
    )
}
