//! `numpy._core._umath_tests` (`_umath_tests.c.src`): ufuncs with core dimensions, broken
//! ones, and functions that look into ufuncs or change them.

use crate::index::compiled::add_docstring;
use crate::prelude::*;
use crate::support::convert::parsed_int;
use crate::support::type_name_of;
use crate::ufunc::{self, PyUfunc, UfuncMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use rustynumpy_core::loops;
use rustynumpy_core::ufunc::{
    ArrayMethod, CoreSignature, Identity, LoopCtx, LoopFlags, LoopFn, Ufunc,
};
use std::ffi::CStr;
use std::num::Wrapping;
use std::ops::{Add, Mul, Sub};
use std::sync::{Arc, OnceLock};

static COPIES: OnceLock<loops::Copies> = OnceLock::new();

pub fn umath_tests(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let features = crate::cpu_features::from_env(py)?;
    COPIES.get_or_init(|| dispatch_copies(&features));
    let m = PyModule::new(py, full_name!("._core._umath_tests"))?;
    m.setattr("__version__", "0.1")?;
    add_functions(&m)?;
    add_ufuncs(&m)?;
    Ok(m)
}

fn add_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m => {
        "test_signature" => test_signature,
        "test_dispatch" => test_dispatch,
        "replace_loop" => replace_loop,
        "restore_loop" => restore_loop,
    })?;
    let docs = [
        (
            "test_signature",
            "Test signature parsing of ufunc. \nArguments: nin nout signature \n\
             If fails, it returns NULL. Otherwise it returns a tuple of ufunc internals. \n",
        ),
        (
            "replace_loop",
            "Replace the float64 loop of a ufunc with one that outputs 42.0.\n\
             Returns a capsule holding the old loop for restore_loop().\n",
        ),
        (
            "restore_loop",
            "Restore a ufunc loop previously replaced by replace_loop().\n\
             Arguments: ufunc, capsule\n",
        ),
    ];
    for (name, doc) in docs {
        let args = [m.getattr(name)?, PyString::new(m.py(), doc).into_any()];
        add_docstring(m.py(), &Args::from_slice(m.py(), &args))?;
    }
    Ok(())
}

fn add_ufuncs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    /// The type `intp`, `l` in the lists of loops.
    type Int = Wrapping<isize>;
    const INT: TypeNum = TypeNum::INTP;
    const FLOAT: TypeNum = TypeNum::Float;
    const DOUBLE: TypeNum = TypeNum::Double;

    let kernel = LoopFn::Kernel;
    let broken = [(DOUBLE, LoopFn::Strided(always_error))];
    let inner = [
        (INT, kernel(inner1d::<Int>)),
        (DOUBLE, kernel(inner1d::<f64>)),
    ];
    let weighted = [
        (INT, kernel(innerwt::<Int>)),
        (DOUBLE, kernel(innerwt::<f64>)),
    ];
    let product = [
        (INT, kernel(matrix_multiply::<Int>)),
        (FLOAT, kernel(matrix_multiply::<f32>)),
        (DOUBLE, kernel(matrix_multiply::<f64>)),
    ];
    let distances = [
        (FLOAT, kernel(euclidean_pdist::<f32>)),
        (DOUBLE, kernel(euclidean_pdist::<f64>)),
    ];
    let sums = [
        (INT, kernel(cumsum::<Int>)),
        (DOUBLE, kernel(cumsum::<f64>)),
    ];
    let cross = [
        (INT, kernel(cross1d::<Int>)),
        (DOUBLE, kernel(cross1d::<f64>)),
    ];
    let convolution = [(DOUBLE, kernel(conv1d_full))];

    let add = |name: &str, ufunc: Ufunc, doc: Option<&'static str>| {
        m.setattr(name, ufunc::with_doc(m.py(), Arc::new(ufunc), doc)?)
    };
    let define = |name, nin, signature, loops: &[(TypeNum, LoopFn)], doc| {
        // SAFETY: each loop is for the type next to it, and for these core dimensions.
        let ufunc = unsafe { with_loops(name, nin, signature, loops)? };
        add(name, ufunc, Some(doc))
    };
    define(
        "always_error",
        2,
        None,
        &broken,
        "simply, broken, ufunc that sets an error (but releases the GIL).",
    )?;
    define(
        "always_error_unary",
        1,
        None,
        &broken,
        "simply, broken, ufunc that sets an error (but releases the GIL).",
    )?;
    define(
        "always_error_gufunc",
        2,
        Some("(i),()->()"),
        &broken,
        "simply, broken, gufunc that sets an error (but releases the GIL).",
    )?;
    define(
        "inner1d",
        2,
        Some("(i),(i)->()"),
        &inner,
        "inner on the last dimension and broadcast on the rest \n     \"(i),(i)->()\" \n",
    )?;
    define(
        "innerwt",
        3,
        Some("(i),(i),(i)->()"),
        &weighted,
        "inner1d with a weight argument \n     \"(i),(i),(i)->()\" \n",
    )?;
    define(
        "matrix_multiply",
        2,
        Some("(m,n),(n,p)->(m,p)"),
        &product,
        "matrix multiplication on last two dimensions \n     \"(m,n),(n,p)->(m,p)\" \n",
    )?;
    define(
        "matmul",
        2,
        Some("(m?,n),(n,p?)->(m?,p?)"),
        &product,
        "matmul on last two dimensions, with some being optional\n     \
         \"(m?,n),(n,p?)->(m?,p?)\" \n",
    )?;
    define(
        "cumsum",
        1,
        Some("(i)->(i)"),
        &sums,
        "Cumulative sum of the input (n)->(n)\n",
    )?;
    define(
        "cross1d",
        2,
        Some("(3),(3)->(3)"),
        &cross,
        "cross product on the last dimension and broadcast on the rest \n     \
         \"(3),(3)->(3)\" \n",
    )?;

    // SAFETY: as before, also for the others. The two functions check the sizes of outputs.
    let mut pdist = unsafe { with_loops("euclidean_pdist", 1, Some("(n,d)->(p)"), &distances)? };
    pdist.process_core_dims = Some(check_pairs);
    let doc = "pairwise euclidean distance on last two dimensions \n     \"(n,d)->(p)\" \n";
    add("euclidean_pdist", pdist, Some(doc))?;

    let mut conv = unsafe { with_loops("conv1d_full", 2, Some("(m),(n)->(p)"), &convolution)? };
    conv.process_core_dims = Some(size_of_convolution);
    let doc = "convolution of x and y ('full' mode)";
    add("conv1d_full", conv, Some(doc))?;

    let undocumented = unsafe { with_loops("inner1d_no_doc", 2, Some("(i),(i)->()"), &inner)? };
    add("inner1d_no_doc", undocumented, None)?;

    let dotted = Ufunc::new("_pickleable_module_global.ufunc", 0, 0).or_raise()?;
    let doc = "A dotted name for pickle testing, does nothing.";
    add("_pickleable_module_global_ufunc", dotted, Some(doc))?;

    // A ufunc with a loop of its own for `ufunc.at`. Each of the two loops writes something
    // else to the fourth element, which tells them apart.
    let mut indexed = Ufunc::new("indexed_negative", 1, 1).or_raise()?;
    indexed.identity = Identity::Zero;
    let method = ArrayMethod {
        indexed: Some(kernel(negative_at)),
        ..ArrayMethod::simple(
            "negative_indexed_loop",
            1,
            &[TypeNum::INT32; 2],
            kernel(negative),
            LoopFlags::NO_FP_ERRORS,
        )
    };
    // SAFETY: the loops are for `i32`.
    unsafe { indexed.add_method(method) };
    add("indexed_negative", indexed, None)
}

/// A ufunc with one output, whose loops are for operands that are all of the same type.
///
/// # Safety
/// The loops must be sound for any aligned elements of their type.
unsafe fn with_loops(
    name: &'static str,
    nin: usize,
    signature: Option<&str>,
    loops: &[(TypeNum, LoopFn)],
) -> PyResult<Ufunc> {
    let mut ufunc = Ufunc::new(name, nin, 1).or_raise()?;
    if let Some(signature) = signature {
        ufunc = ufunc.with_signature(signature).or_raise()?;
    }
    for &(num, func) in loops {
        let types: SmallVec<[TypeNum; 4]> = SmallVec::from_elem(num, ufunc.nargs());
        // SAFETY: forwarded from the caller.
        unsafe { ufunc.add_loop(&types, func, None) };
    }
    Ok(ufunc)
}

// The loops are as simple as NumPy's. What they are for is to be called with all kinds of
// sizes and strides.

/// What the loops compute with. Integers wrap around.
trait Number: Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {}

impl Number for Wrapping<isize> {}
impl Number for f32 {}
impl Number for f64 {}

trait Real: Number {
    fn root(self) -> Self;
}

impl Real for f32 {
    fn root(self) -> f32 {
        self.sqrt()
    }
}

impl Real for f64 {
    fn root(self) -> f64 {
        self.sqrt()
    }
}

/// Reads element `i` of a dimension.
///
/// # Safety
/// The element must exist, be aligned and initialised.
#[inline(always)]
unsafe fn get<T: Copy>(start: *mut u8, step: isize, i: isize) -> T {
    // SAFETY: guaranteed by the caller.
    unsafe { start.offset(i * step).cast::<T>().read() }
}

/// Writes element `i` of a dimension.
///
/// # Safety
/// The element must exist, be aligned and writable.
#[inline(always)]
unsafe fn set<T: Copy>(start: *mut u8, step: isize, i: isize, value: T) {
    // SAFETY: guaranteed by the caller.
    unsafe { start.offset(i * step).cast::<T>().write(value) }
}

/// Calls a function with the operands of every step of the outer loop.
#[inline(always)]
fn for_each<const N: usize>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    mut f: impl FnMut([*mut u8; N]),
) {
    for n in 0..dims[0] {
        f(std::array::from_fn(|i| {
            args[i].wrapping_offset(n * steps[i])
        }));
    }
}

/// Raises an exception, whatever the operands are.
unsafe fn always_error(
    _: &LoopCtx<'_>,
    _: &[*mut u8],
    _: &[isize],
    _: &[isize],
) -> rustynumpy_core::Result<()> {
    Err(Error::runtime("How unexpected :)!"))
}

/// `out = sum_i a[i] * b[i]`
unsafe fn inner1d<T: Number>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for_each(args, dims, steps, |[a, b, out]| {
        let mut sum = T::default();
        for i in 0..dims[1] {
            // SAFETY: loops are called with operands of the sizes in `dims`.
            sum = sum + unsafe { get::<T>(a, steps[3], i) * get(b, steps[4], i) };
        }
        // SAFETY: as above.
        unsafe { set(out, 0, 0, sum) };
    });
}

/// `out = sum_i a[i] * b[i] * w[i]`
unsafe fn innerwt<T: Number>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for_each(args, dims, steps, |[a, b, w, out]| {
        let mut sum = T::default();
        for i in 0..dims[1] {
            // SAFETY: loops are called with operands of the sizes in `dims`.
            let (a, b, w): (T, T, T) = unsafe {
                (
                    get(a, steps[4], i),
                    get(b, steps[5], i),
                    get(w, steps[6], i),
                )
            };
            sum = sum + a * b * w;
        }
        // SAFETY: as above.
        unsafe { set(out, 0, 0, sum) };
    });
}

/// `out[m, p] = sum_n a[m, n] * b[n, p]`
unsafe fn matrix_multiply<T: Number>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (rows, inner, columns) = (dims[1], dims[2], dims[3]);
    for_each(args, dims, steps, |[a, b, out]| {
        for m in 0..rows {
            let a = a.wrapping_offset(m * steps[3]);
            let out = out.wrapping_offset(m * steps[7]);
            if inner == 0 {
                for p in 0..columns {
                    // SAFETY: loops are called with operands of the sizes in `dims`.
                    unsafe { set(out, steps[8], p, T::default()) };
                }
            }
            for n in 0..inner {
                // SAFETY: as above.
                let factor: T = unsafe { get(a, steps[4], n) };
                let b = b.wrapping_offset(n * steps[5]);
                for p in 0..columns {
                    // The sums are kept in the output, as in NumPy. One can see that if the
                    // output is one of the inputs.
                    // SAFETY: as above.
                    unsafe {
                        if n == 0 {
                            set(out, steps[8], p, T::default());
                        }
                        let product = factor * get(b, steps[6], p);
                        set(out, steps[8], p, get::<T>(out, steps[8], p) + product);
                    }
                }
            }
        }
    });
}

/// The cross product of two vectors.
unsafe fn cross1d<T: Number>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for_each(args, dims, steps, |[a, b, out]| {
        // SAFETY: loops are called with operands of the sizes in the signature.
        unsafe {
            let a: [T; 3] = [0, 1, 2].map(|i| get(a, steps[3], i));
            let b: [T; 3] = [0, 1, 2].map(|i| get(b, steps[4], i));
            set(out, steps[5], 0, a[1] * b[2] - a[2] * b[1]);
            set(out, steps[5], 1, a[2] * b[0] - a[0] * b[2]);
            set(out, steps[5], 2, a[0] * b[1] - a[1] * b[0]);
        }
    });
}

/// The euclidean distances between all pairs of rows: first those between row 0 and the rows
/// after it, then those between row 1 and the rows after it, and so on.
unsafe fn euclidean_pdist<T: Real>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (rows, columns) = (dims[1], dims[2]);
    for_each(args, dims, steps, |[array, out]| {
        let row = |i: isize| array.wrapping_offset(i * steps[2]);
        let mut pair = 0;
        for i in 0..rows {
            for j in i + 1..rows {
                let mut sum = T::default();
                for d in 0..columns {
                    // SAFETY: loops are called with operands of the sizes in `dims`.
                    let (a, b): (T, T) =
                        unsafe { (get(row(i), steps[3], d), get(row(j), steps[3], d)) };
                    let delta = a - b;
                    sum = sum + delta * delta;
                }
                // SAFETY: `check_pairs` made sure that there is an element for every pair.
                unsafe { set(out, steps[4], pair, sum.root()) };
                pair += 1;
            }
        }
    });
}

/// Makes sure that the output of `euclidean_pdist` has an element for every pair of rows.
/// NumPy only asserts this, and writes beyond the end otherwise.
fn check_pairs(_: &Ufunc, dims: &mut [isize]) -> rustynumpy_core::Result<()> {
    let (rows, pairs) = (dims[0], dims[2]);
    let required = rows.checked_mul(rows - 1).map(|twice| twice / 2);
    // That there is no output at all is reported by the ufunc.
    if pairs == -1 || Some(pairs) == required {
        return Ok(());
    }
    Err(Error::value(format!(
        "euclidean_pdist: the core dimension p of the out parameter does not equal \
         n * (n - 1) / 2, where n is the number of points; got n={rows} and p={pairs}."
    )))
}

/// `out[i] = sum(a[:i + 1])`
unsafe fn cumsum<T: Number>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for_each(args, dims, steps, |[a, out]| {
        let mut sum = T::default();
        for i in 0..dims[1] {
            // SAFETY: loops are called with operands of the sizes in `dims`.
            unsafe {
                sum = sum + get(a, steps[2], i);
                set(out, steps[3], i, sum);
            }
        }
    });
}

/// `-a`, except for the fourth element.
unsafe fn negative(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for i in 0..dims[0] {
        // SAFETY: loops are called with operands of the sizes in `dims`.
        unsafe {
            let value: i32 = get(args[0], steps[0], i);
            let value = if i == 3 { -100 } else { value.wrapping_neg() };
            set(args[1], steps[1], i, value);
        }
    }
}

/// `a[index] = -a[index]`, except for the fourth index.
unsafe fn negative_at(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let len = dims[1];
    for i in 0..dims[0] {
        // SAFETY: called with this many indices, which were checked. Negative ones count from
        // the end.
        unsafe {
            let index: isize = get(args[1], steps[1], i);
            let index = if index < 0 { index + len } else { index };
            let value: i32 = get(args[0], steps[0], index);
            let value = if i == 3 { -200 } else { value.wrapping_neg() };
            set(args[0], steps[0], index, value);
        }
    }
}

/// `np.convolve(x, y)`, computed the slow way.
unsafe fn conv1d_full(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (m, n, p) = (dims[1], dims[2], dims[3]);
    for_each(args, dims, steps, |[x, y, out]| {
        for k in 0..p {
            let mut sum = 0.0;
            for i in (k - n + 1).max(0)..m.min(k + 1) {
                // SAFETY: loops are called with operands of the sizes in `dims`.
                sum += unsafe { get::<f64>(x, steps[3], i) * get::<f64>(y, steps[4], k - i) };
            }
            // SAFETY: as above.
            unsafe { set(out, steps[5], k, sum) };
        }
    });
}

/// Checks the size of the output of `conv1d_full`, or finds it out if there is no output yet
/// (`conv1d_full_process_core_dims`).
fn size_of_convolution(_: &Ufunc, dims: &mut [isize]) -> rustynumpy_core::Result<()> {
    let (m, n, p) = (dims[0], dims[1], dims[2]);
    if m == 0 && n == 0 {
        return Err(Error::value(
            "conv1d_full: both inputs have core dimension 0; the function requires that at \
             least one input has positive size.",
        ));
    }
    // Sizes add up to more than fits if the arrays are empty in other dimensions.
    let required = m.saturating_add(n) - 1;
    if p == -1 {
        dims[2] = required;
    } else if p != required {
        return Err(Error::value(format!(
            "conv1d_full: the core dimension p of the out parameter does not equal m + n - 1, \
             where m and n are the core dimensions of the inputs x and y; got m={m} and n={n} \
             so p must be {required}, but got p={p}."
        )));
    }
    Ok(())
}

/// Writes 42.0 to every element of the output.
unsafe fn constant_42(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for i in 0..dims[0] {
        // SAFETY: loops are called with operands of the sizes in `dims`.
        unsafe { set(args[1], steps[1], i, 42.0_f64) };
    }
}

/// An argument that has to be a ufunc.
fn ufunc_arg<'a, 'py>(obj: &'a Obj<'py>) -> PyResult<&'a Bound<'py, PyUfunc>> {
    obj.cast().map_err(|_| {
        let given = match obj.is_none() {
            true => "None".to_owned(),
            false => type_name_of(obj),
        };
        PyTypeError::new_err(format!(
            "argument 1 must be {}, not {given}",
            full_name!(".ufunc")
        ))
    })
}

/// `test_signature(nin, nout, signature)`: what `PyUFuncObject` would have in its fields
/// `core_enabled`, `core_num_dims`, `core_dim_ixs`, `core_dim_flags` and `core_dim_sizes`.
fn test_signature<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    /// The size is not part of the signature.
    const SIZE_INFERRED: u32 = 2;
    /// Operands may lack the dimension.
    const CAN_IGNORE: u32 = 4;

    args.no_keywords("test_signature")?;
    let [nin, nout, signature] = args.exactly::<3>("")?;
    let (nin, nout) = (parsed_int(nin)?, parsed_int(nout)?);
    let bytes = if let Ok(bytes) = signature.cast::<PyBytes>() {
        bytes.clone()
    } else if let Ok(text) = signature.cast::<PyString>() {
        text.encode_utf8()?
    } else {
        return Err(PyValueError::new_err("signature should be a string"));
    };
    let (Ok(nin), Ok(nout)) = (usize::try_from(nin), usize::try_from(nout)) else {
        return Err(PyValueError::new_err(
            "the number of inputs and outputs cannot be negative",
        ));
    };
    // The parser of ufuncs gets a C string.
    let text = bytes.as_bytes().split(|&byte| byte == 0).next();
    let text = String::from_utf8_lossy(text.unwrap_or_default());
    // This one checks the number of operands.
    Ufunc::new("no name", nin, nout).or_raise()?;
    let signature = CoreSignature::parse(&text, nin, nout).or_raise()?;

    let counts = signature.operands.iter().map(|dims| dims.len());
    let indices = signature.operands.iter().flatten().copied();
    let flags = signature.dims.iter().map(|dim| {
        let inferred = if dim.fixed.is_none() {
            SIZE_INFERRED
        } else {
            0
        };
        let optional = if dim.optional { CAN_IGNORE } else { 0 };
        inferred | optional
    });
    let sizes = signature.dims.iter().map(|dim| dim.fixed.unwrap_or(-1));
    let result = (
        i32::from(!signature.dims.is_empty()),
        PyTuple::new(py, counts.collect::<Vec<_>>())?,
        PyTuple::new(py, indices.collect::<Vec<_>>())?,
        PyTuple::new(py, flags.collect::<Vec<_>>())?,
        PyTuple::new(py, sizes.collect::<Vec<_>>())?,
    );
    Ok(result.into_pyobject(py)?.into_any())
}

// NumPy compiles this test with a different set of targets from
// _simd. Pick its copy at module import, separately from the engine.
fn dispatch_copies(features: &crate::cpu_features::Features) -> loops::Copies {
    #[cfg(target_arch = "aarch64")]
    const NAME: &str = "ASIMDHP";
    #[cfg(target_arch = "x86_64")]
    const NAME: &str = "X86_V3";

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if features.get(NAME) {
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "fp16"))]
        #[cfg_attr(
            target_arch = "x86_64",
            target_feature(enable = "avx2,fma,bmi1,bmi2,lzcnt,popcnt,f16c,movbe")
        )]
        fn target() -> &'static str {
            NAME
        }
        // SAFETY: from_env has checked every required feature on this
        // CPU, including OS support, and applied the user's mask.
        let chosen = Some(unsafe { target() });
        return loops::Copies {
            chosen,
            usable: vec![chosen, None],
        };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = features;
    loops::Copies {
        chosen: None,
        usable: vec![None],
    }
}

/// `test_dispatch()`: which copies of a loop that was compiled for several instruction sets
/// this CPU can run, and which one it gets. NumPy looks for the copies of a function and of a
/// variable, which are the same thing here.
fn test_dispatch<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none(full_name!("._core._umath_tests.test_dispatch"))?;
    let copies = COPIES.get().expect("initialized by umath_tests");
    let name = |what: &str, target: Option<&str>| match target {
        Some(target) => format!("{what}_{target}"),
        None => what.to_owned(),
    };
    let dict = PyDict::new(py);
    for what in ["func", "var"] {
        dict.set_item(what, name(what, copies.chosen))?;
    }
    // These two do without the copy for the baseline.
    for (key, what) in [("func_xb", "func"), ("var_xb", "var")] {
        match copies.chosen {
            Some(_) => dict.set_item(key, name(what, copies.chosen))?,
            None => dict.set_item(key, "nobase")?,
        }
    }
    let all = copies.usable.iter().map(|&target| name("func", target));
    dict.set_item("all", all.collect::<Vec<_>>())?;
    Ok(dict.into_any())
}

const FLOAT64_LOOP: [TypeNum; 2] = [TypeNum::Double; 2];

const OLD_LOOP: &CStr = c"oldfunc";

/// What the capsules of `replace_loop` hold.
struct OldLoop {
    func: LoopFn,
    /// The core dimensions that the loop expects.
    signature: Option<CoreSignature>,
}

unsafe extern "C" fn free_old_loop(capsule: *mut ffi::PyObject) {
    // SAFETY: only capsules made by `replace_loop` have this destructor.
    unsafe {
        let old = ffi::PyCapsule_GetPointer(capsule, OLD_LOOP.as_ptr()).cast::<OldLoop>();
        if !old.is_null() {
            drop(Box::from_raw(old));
        }
    }
}

/// `replace_loop(ufunc)`: makes the loop for float64 give 42.0, and returns the old one.
fn replace_loop<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("replace_loop")?;
    let [ufunc] = args.exactly::<1>("")?;
    let ufunc = ufunc_arg(ufunc)?.ufunc();
    if (ufunc.nin, ufunc.nout) != (1, 1) {
        return Err(PyValueError::new_err(
            "replace_loop only supports unary ufuncs",
        ));
    }
    let new = LoopFn::Kernel(constant_42);
    // SAFETY: the new loop is for `f64`.
    let Some(func) = (unsafe { ufunc.replace_loop(&FLOAT64_LOOP, new) }) else {
        return Err(PyRuntimeError::new_err("failed to find a float64 loop"));
    };
    let old = Box::into_raw(Box::new(OldLoop {
        func,
        signature: ufunc.signature.clone(),
    }));
    // SAFETY: the capsule takes over the new object, unless it could not be made.
    unsafe {
        let capsule = ffi::PyCapsule_New(old.cast(), OLD_LOOP.as_ptr(), Some(free_old_loop));
        if capsule.is_null() {
            drop(Box::from_raw(old));
        }
        Bound::from_owned_ptr_or_err(py, capsule)
    }
}

/// `restore_loop(ufunc, capsule)`: undoes what `replace_loop` did.
fn restore_loop<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("restore_loop")?;
    let [ufunc, capsule] = args.exactly::<2>("")?;
    let ufunc = ufunc_arg(ufunc)?.ufunc();
    // SAFETY: a live object. Only capsules made by `replace_loop` have this name.
    let old = unsafe {
        let old = ffi::PyCapsule_GetPointer(capsule.as_ptr(), OLD_LOOP.as_ptr());
        match old.cast::<OldLoop>().as_ref() {
            Some(old) => old,
            None => return Err(PyErr::fetch(py)),
        }
    };
    if ufunc.signature != old.signature {
        return Err(PyValueError::new_err(
            "the loop belongs to a ufunc with other core dimensions",
        ));
    }
    // As in NumPy, nothing happens if the ufunc has no such loop.
    // SAFETY: the loop was used for these types before, and its core dimensions fit.
    unsafe { ufunc.replace_loop(&FLOAT64_LOOP, old.func) };
    Ok(py.None().into_bound(py))
}
