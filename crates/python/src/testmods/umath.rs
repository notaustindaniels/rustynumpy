//! `numpy._core._umath_tests`, `_struct_ufunc_tests` and `_operand_flag_tests`: ufuncs for tests of
//! what ufuncs can do (`_core/src/umath/_umath_tests.c.src`, `_umath_tests.dispatch.c`,
//! `_struct_ufunc_tests.c`, `_operand_flag_tests.c`).

use std::ffi::c_void;
use std::sync::{Arc, LazyLock};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString, PyTuple};
use rustynumpy_core::bail;
use rustynumpy_core::dtype::{DType, DTypeClass, FieldSpec, TypeNum};
use rustynumpy_core::element::Element;
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::resolve::StructLoop;
use rustynumpy_core::ufunc::{
    CoreSignature, Identity, LoopCtx, LoopData, LoopDef, LoopFlags, LoopFn, UFunc,
};

use crate::module::cpu;
use crate::parse_tuple;
use crate::runtime::args::{number, required, typed};
use crate::runtime::{Method, Object, OrRaise};
use crate::ufunc;

// ---------------------------------------------------------------------------------------------
// kernels

/// Numbers, whose integers wrap around.
trait Number: Element + Default {
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn times(self, other: Self) -> Self;
}
macro_rules! number {
    ($t:ty, $add:expr, $sub:expr, $mul:expr) => {
        impl Number for $t {
            fn plus(self, other: $t) -> $t {
                $add(self, other)
            }
            fn minus(self, other: $t) -> $t {
                $sub(self, other)
            }
            fn times(self, other: $t) -> $t {
                $mul(self, other)
            }
        }
    };
}
number!(i64, i64::wrapping_add, i64::wrapping_sub, i64::wrapping_mul);
number!(f32, std::ops::Add::add, std::ops::Sub::sub, std::ops::Mul::mul);
number!(f64, std::ops::Add::add, std::ops::Sub::sub, std::ops::Mul::mul);

/// One operand of the outer loop: reads and writes elements by their core indices.
#[derive(Clone, Copy)]
pub(super) struct Core<'a> {
    at: *mut u8,
    steps: &'a [isize],
}

impl Core<'_> {
    pub fn place(&self, index: &[usize]) -> *mut u8 {
        let offset: isize = index.iter().zip(self.steps).map(|(i, s)| *i as isize * s).sum();
        self.at.wrapping_offset(offset)
    }
    /// # Safety
    /// The index has to be inside of the core dimensions, of elements that a kernel was given.
    pub unsafe fn get<T: Element>(&self, index: &[usize]) -> T {
        // SAFETY: up to the caller.
        unsafe { T::read(self.place(index)) }
    }
    /// # Safety
    /// As for [`Core::get`].
    pub unsafe fn set<T: Element>(&self, index: &[usize], value: T) {
        // SAFETY: up to the caller.
        unsafe { T::write(self.place(index), value) }
    }
}

/// Call `f` for every step of the outer loop. `ndims`: the number of core dimensions of each operand.
pub(super) fn outer<const N: usize>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    ndims: [usize; N],
    mut f: impl FnMut([Core; N]) -> Result<()>,
) -> Result<()> {
    for i in 0..dims[0] as isize {
        let mut at = N;
        f(std::array::from_fn(|k| {
            let own = &steps[at..at + ndims[k]];
            at += ndims[k];
            Core { at: args[k].wrapping_offset(i * steps[k]), steps: own }
        }))?;
    }
    Ok(())
}

/// Kernels with the signature of [`LoopFn`]. Their bodies stay inside of the core dimensions, whose
/// elements the caller of a kernel vouches for.
macro_rules! kernels {
    ($($(#[$doc:meta])* fn $name:ident $(<$T:ident: $bound:path>)? ($args:ident, $dims:ident, $steps:ident) $body:block)*) => {$(
        $(#[$doc])*
        unsafe fn $name $(<$T: $bound>)? (
            _: &LoopCtx,
            $args: &[*mut u8],
            $dims: &[usize],
            $steps: &[isize],
        ) -> Result<()> {
            // SAFETY: see above.
            unsafe { $body }
        }
    )*};
}

kernels! {
    fn inner1d<T: Number>(args, dims, steps) {
        outer(args, dims, steps, [1, 1, 0], |[a, b, o]| {
            let term = |i: usize| a.get::<T>(&[i]).times(b.get(&[i]));
            o.set(&[], (0..dims[1]).fold(T::default(), |s, i| s.plus(term(i))));
            Ok(())
        })
    }

    fn innerwt<T: Number>(args, dims, steps) {
        outer(args, dims, steps, [1, 1, 1, 0], |[a, b, w, o]| {
            let term = |i: usize| a.get::<T>(&[i]).times(b.get(&[i])).times(w.get(&[i]));
            o.set(&[], (0..dims[1]).fold(T::default(), |s, i| s.plus(term(i))));
            Ok(())
        })
    }

    fn matrix_multiply<T: Number>(args, dims, steps) {
        let (m, n, p) = (dims[1], dims[2], dims[3]);
        outer(args, dims, steps, [2, 2, 2], |[a, b, o]| {
            for i in 0..m {
                if n == 0 {
                    (0..p).for_each(|k| o.set(&[i, k], T::default()));
                }
                // If the result is one of the operands, the order of reading and writing shows.
                for j in 0..n {
                    let x: T = a.get(&[i, j]);
                    for k in 0..p {
                        if j == 0 {
                            o.set(&[i, k], T::default());
                        }
                        o.set(&[i, k], o.get::<T>(&[i, k]).plus(x.times(b.get(&[j, k]))));
                    }
                }
            }
            Ok(())
        })
    }

    fn cross1d<T: Number>(args, dims, steps) {
        outer(args, dims, steps, [1, 1, 1], |[a, b, o]| {
            // The result can be one of the operands.
            let vector = |operand: Core| [0, 1, 2].map(|i| operand.get::<T>(&[i]));
            let (a, b) = (vector(a), vector(b));
            for i in 0..3 {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                o.set(&[i], a[j].times(b[k]).minus(a[k].times(b[j])));
            }
            Ok(())
        })
    }

    fn cumsum<T: Number>(args, dims, steps) {
        outer(args, dims, steps, [1, 1], |[a, o]| {
            let mut sum = T::default();
            for i in 0..dims[1] {
                sum = sum.plus(a.get(&[i]));
                o.set(&[i], sum);
            }
            Ok(())
        })
    }

    fn euclidean_pdist<T: roots::Root>(args, dims, steps) {
        let (n, d, p) = (dims[1], dims[2], dims[3]);
        // NumPy writes to memory it does not own then.
        if p != n * n.saturating_sub(1) / 2 {
            bail!(Value, "euclidean_pdist: the output needs an element for each pair of points");
        }
        outer(args, dims, steps, [2, 1], |[a, o]| {
            let mut at = 0;
            for i in 0..n {
                for j in i + 1..n {
                    let mut sum = T::default();
                    for k in 0..d {
                        let difference = a.get::<T>(&[i, k]).minus(a.get(&[j, k]));
                        sum = sum.plus(difference.times(difference));
                    }
                    o.set(&[at], sum.root());
                    at += 1;
                }
            }
            Ok(())
        })
    }

    fn conv1d_full(args, dims, steps) {
        let (m, n, p) = (dims[1], dims[2], dims[3]);
        outer(args, dims, steps, [1, 1, 1], |[x, y, o]| {
            for k in 0..p {
                let range = (k + 1).saturating_sub(n)..m.min(k + 1);
                let term = |i: usize| x.get::<f64>(&[i]) * y.get::<f64>(&[k - i]);
                o.set(&[k], range.fold(0.0, |s, i| s + term(i)));
            }
            Ok(())
        })
    }

    /// Changes the sign, but the fourth element shows which loop it was.
    fn negative(args, dims, steps) {
        let mut i = 0;
        outer(args, dims, steps, [0, 0], |[a, o]| {
            o.set(&[], if i == 3 { -100 } else { a.get::<i32>(&[]).wrapping_neg() });
            i += 1;
            Ok(())
        })
    }

    fn constant42(args, dims, steps) {
        outer(args, dims, steps, [0, 0], |[_, o]| {
            o.set(&[], 42.0f64);
            Ok(())
        })
    }

    fn add_triplet(args, dims, steps) {
        outer(args, dims, steps, [0, 0, 0], |[a, b, o]| {
            for field in 0..3 {
                let at = |operand: Core| operand.place(&[]).wrapping_add(8 * field);
                u64::write(at(o), u64::read(at(a)).wrapping_add(u64::read(at(b))));
            }
            Ok(())
        })
    }

    /// The first operand is the result.
    fn inplace_add(args, dims, steps) {
        outer(args, dims, steps, [0, 0], |[a, b]| {
            a.set(&[], a.get::<i64>(&[]).wrapping_add(b.get(&[])));
            Ok(())
        })
    }
}

unsafe fn always_error(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
    bail!(Runtime, "How unexpected :)!")
}

/// The square root of the two types of [`euclidean_pdist`].
mod roots {
    pub trait Root: super::Number {
        fn root(self) -> Self;
    }
    impl Root for f32 {
        fn root(self) -> f32 {
            self.sqrt()
        }
    }
    impl Root for f64 {
        fn root(self) -> f64 {
            self.sqrt()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// ufuncs

/// A ufunc whose loops are given like in `ufunc.types`, without the arrow.
fn build(
    name: &str,
    nin: usize,
    nout: usize,
    signature: Option<&str>,
    rows: &[(&str, LoopFn)],
) -> UFunc {
    let class = |c| TypeNum::from_char(c).map(DTypeClass::from);
    let rows = rows
        .iter()
        .map(|(types, kernel)| LoopDef::new(types.chars().filter_map(class), *kernel))
        .collect();
    match UFunc::new(name, nin, nout, Identity::None, signature, rows) {
        Ok(ufunc) => ufunc,
        Err(error) => unreachable!("the definition of {name}: {error}"),
    }
}

macro_rules! ufuncs {
    ($($constant:ident = $name:literal, $nin:literal, $nout:literal, $signature:expr,
       [$(($types:literal, $kernel:expr)),*];)*) => {$(
        pub static $constant: LazyLock<UFunc> =
            LazyLock::new(|| build($name, $nin, $nout, $signature, &[$(($types, $kernel)),*]));
    )*};
}

ufuncs! {
    ALWAYS_ERROR = "always_error", 2, 1, None, [("ddd", always_error)];
    ALWAYS_ERROR_UNARY = "always_error_unary", 1, 1, None, [("dd", always_error)];
    ALWAYS_ERROR_GUFUNC = "always_error_gufunc", 2, 1, Some("(i),()->()"), [("ddd", always_error)];
    INNER1D = "inner1d", 2, 1, Some("(i),(i)->()"),
        [("lll", inner1d::<i64>), ("ddd", inner1d::<f64>)];
    INNER1D_NO_DOC = "inner1d_no_doc", 2, 1, Some("(i),(i)->()"),
        [("lll", inner1d::<i64>), ("ddd", inner1d::<f64>)];
    INNERWT = "innerwt", 3, 1, Some("(i),(i),(i)->()"),
        [("llll", innerwt::<i64>), ("dddd", innerwt::<f64>)];
    MATRIX_MULTIPLY = "matrix_multiply", 2, 1, Some("(m,n),(n,p)->(m,p)"),
        [("lll", matrix_multiply::<i64>), ("fff", matrix_multiply::<f32>),
         ("ddd", matrix_multiply::<f64>)];
    MATMUL = "matmul", 2, 1, Some("(m?,n),(n,p?)->(m?,p?)"),
        [("lll", matrix_multiply::<i64>), ("fff", matrix_multiply::<f32>),
         ("ddd", matrix_multiply::<f64>)];
    EUCLIDEAN_PDIST = "euclidean_pdist", 1, 1, Some("(n,d)->(p)"),
        [("ff", euclidean_pdist::<f32>), ("dd", euclidean_pdist::<f64>)];
    CUMSUM = "cumsum", 1, 1, Some("(i)->(i)"), [("ll", cumsum::<i64>), ("dd", cumsum::<f64>)];
    CROSS1D = "cross1d", 2, 1, Some("(3),(3)->(3)"),
        [("lll", cross1d::<i64>), ("ddd", cross1d::<f64>)];
    PICKLEABLE = "_pickleable_module_global.ufunc", 0, 0, None, [];
}

/// The fourth element becomes another number, to show that this loop was used.
unsafe fn negative_indexed(base: *mut u8, offsets: &[isize], _: *const u8, _: isize) {
    for (i, &offset) in offsets.iter().enumerate() {
        let element = base.wrapping_offset(offset).cast::<i32>();
        // SAFETY: the caller passes offsets of aligned elements.
        unsafe { *element = if i == 3 { -200 } else { (*element).wrapping_neg() } };
    }
}

/// Finds its loop only by exact match, and has a kernel of its own for `ufunc.at`.
pub static INDEXED_NEGATIVE: LazyLock<UFunc> = LazyLock::new(|| {
    let ufunc = UFunc::new("indexed_negative", 1, 1, Identity::Zero, None, Vec::new());
    let int32 = DTypeClass::from(TypeNum::Int);
    let def = LoopDef::new([int32, int32], negative).indexed(negative_indexed);
    let def = def.flags(LoopFlags::NO_FPE);
    match ufunc.and_then(|ufunc| ufunc.add_loop(def).map(|()| ufunc)) {
        Ok(ufunc) => ufunc,
        Err(error) => unreachable!("the definition of indexed_negative: {error}"),
    }
});

/// `conv1d_full(x, y)`: the size of the result is `m + n - 1`.
pub static CONV1D_FULL: LazyLock<UFunc> = LazyLock::new(|| {
    build("conv1d_full", 2, 1, Some("(m),(n)->(p)"), &[("ddd", conv1d_full)])
        .with_core_dims(conv1d_full_dims)
});

fn conv1d_full_dims(_: &UFunc, sizes: &mut [Option<usize>]) -> Result<()> {
    let (m, n) = (sizes[0].unwrap_or(0), sizes[1].unwrap_or(0));
    if m == 0 && n == 0 {
        bail!(
            Value,
            "conv1d_full: both inputs have core dimension 0; the function requires that at least \
             one input has positive size."
        );
    }
    let wanted = m + n - 1;
    let p = *sizes[2].get_or_insert(wanted);
    if p != wanted {
        bail!(
            Value,
            "conv1d_full: the core dimension p of the out parameter does not equal m + n - 1, \
             where m and n are the core dimensions of the inputs x and y; got m={m} and n={n} so p \
             must be {wanted}, but got p={p}."
        );
    }
    Ok(())
}

/// `_operand_flag_tests.inplace_add(a, b)`: `a += b`, without an output.
pub static INPLACE_ADD: LazyLock<UFunc> = LazyLock::new(|| {
    build("inplace_add", 2, 0, None, &[("ll", inplace_add)]).with_in_place_input(0)
});

/// `_struct_ufunc_tests.add_triplet(a, b)`: adds structures of three `uint64`.
pub static ADD_TRIPLET: LazyLock<UFunc> = LazyLock::new(|| {
    match triplet_ufunc().and_then(|ufunc| register_triplet(&ufunc).map(|()| ufunc)) {
        Ok(ufunc) => ufunc,
        Err(error) => unreachable!("the definition of add_triplet: {error}"),
    }
});

fn triplet_ufunc() -> Result<UFunc> {
    UFunc::new("add_triplet", 2, 1, Identity::None, None, Vec::new())
}

fn register_triplet(ufunc: &UFunc) -> Result<()> {
    let field = |name| FieldSpec::new(name, DType::U64);
    let dtype = DType::from_list(&["f0", "f1", "f2"].map(field), false)?;
    let void = DTypeClass::from(TypeNum::Void);
    let dtypes = StructLoop {
        dtypes: smallvec::smallvec![dtype.clone(), dtype.clone(), dtype],
        data: LoopData::None,
    };
    let def = LoopDef::new([void; 3], add_triplet).data(LoopData::Dyn(Arc::new(dtypes)));
    ufunc.register_loop(void, def)
}

// ---------------------------------------------------------------------------------------------
// functions

/// `register_fail()`: registers a loop for structures twice.
pub const REGISTER_FAIL: Method = Method::no_args(c"register_fail", |slf| {
    let ufunc = triplet_ufunc().or_raise()?;
    register_triplet(&ufunc).or_raise()?;
    register_triplet(&ufunc).or_raise()?;
    Ok(slf.py().None().into_bound(slf.py()))
});

/// `test_signature(nin, nout, signature)`: what the parser makes of the signature of a gufunc.
pub const TEST_SIGNATURE: Method = Method::varargs(c"test_signature", |slf, args| {
    const CAN_IGNORE: u32 = 4;
    const SIZE_INFERRED: u32 = 2;
    let py = slf.py();
    parse_tuple!(args, c"iiO", nin: number(0i32), nout: number(0i32), signature: required());
    let text = if let Ok(bytes) = signature.cast::<PyBytes>() {
        String::from_utf8_lossy(bytes.as_bytes()).into_owned()
    } else if let Ok(text) = signature.cast::<PyString>() {
        text.to_str()?.to_owned()
    } else {
        return Err(PyValueError::new_err("signature should be a string"));
    };
    // The text ends with a zero in C.
    let text = text.split('\0').next().unwrap_or_default();
    let nargs = nin.max(0) as usize + nout.max(0) as usize;
    // Checks the numbers.
    UFunc::new("no name", nin.max(0) as usize, nout.max(0) as usize, Identity::None, None, vec![])
        .or_raise()?;
    let parsed = CoreSignature::parse(text, nin.max(0) as usize, nout.max(0) as usize).or_raise()?;
    debug_assert_eq!(parsed.operands.len(), nargs);
    let counts = PyTuple::new(py, parsed.operands.iter().map(Vec::len))?;
    let indices = PyTuple::new(py, parsed.operands.concat())?;
    let flags = PyTuple::new(
        py,
        parsed.dims.iter().map(|dim| {
            let ignore = if dim.optional { CAN_IGNORE } else { 0 };
            ignore | if dim.size.is_none() { SIZE_INFERRED } else { 0 }
        }),
    )?;
    let sizes = parsed.dims.iter().map(|dim| dim.size.map_or(-1, |size| size as isize));
    let sizes = PyTuple::new(py, sizes)?;
    let enabled = i32::from(!parsed.is_scalar());
    Ok((enabled, counts, indices, flags, sizes).into_pyobject(py)?.into_any())
})
.doc(
    c"Test signature parsing of ufunc. \nArguments: nin nout signature \nIf fails, it returns NULL. \
      Otherwise it returns a tuple of ufunc internals. \n",
);

/// The targets that `_umath_tests.dispatch.c` is compiled for in NumPy's wheels, best first.
const TARGETS: &[&str] = if cfg!(target_arch = "x86_64") { &["X86_V3"] } else { &[] };

/// `test_dispatch()`: which of the targets of a dispatched function is used.
pub const TEST_DISPATCH: Method = Method::no_args(c"test_dispatch", |slf| {
    let py = slf.py();
    let enabled: Vec<&str> = TARGETS.iter().copied().filter(|t| cpu::target_enabled(t)).collect();
    let named = |name: &str| match enabled.first() {
        Some(target) => format!("{name}_{target}"),
        None => name.to_owned(),
    };
    // Without the baseline.
    let above = |name: &str| if enabled.is_empty() { "nobase".to_owned() } else { named(name) };
    let result = PyDict::new(py);
    result.set_item("func", named("func"))?;
    result.set_item("var", named("var"))?;
    result.set_item("func_xb", above("func"))?;
    result.set_item("var_xb", above("var"))?;
    let mut all: Vec<String> = enabled.iter().map(|target| format!("func_{target}")).collect();
    all.push("func".to_owned());
    result.set_item("all", all)?;
    Ok(result.into_any())
});

const DOUBLE_LOOP: [DTypeClass; 2] = [DTypeClass::Concrete(TypeNum::Double); 2];

fn ufunc_argument<'a>(object: &'a Object<'_>) -> PyResult<&'a UFunc> {
    ufunc::core_of(object).ok_or_else(|| PyRuntimeError::new_err("a ufunc without a core"))
}

/// `replace_loop(ufunc)`: calls with `float64` give 42 from now on.
pub const REPLACE_LOOP: Method = Method::varargs(c"replace_loop", |slf, args| {
    let py = slf.py();
    let ty = ufunc::UFUNC.get(py)?;
    parse_tuple!(args, c"O!", object: typed(&ty));
    let Some(object) = object else { unreachable!("a required argument") };
    let ufunc = ufunc_argument(&object)?;
    if (ufunc.nin(), ufunc.nout()) != (1, 1) {
        return Err(PyValueError::new_err("replace_loop only supports unary ufuncs"));
    }
    let Some(old) = ufunc.replace_loop(&DOUBLE_LOOP, constant42) else {
        return Err(PyRuntimeError::new_err("failed to find a float64 loop"));
    };
    // SAFETY: the address of a function, and a name that lives forever.
    unsafe {
        let capsule = ffi::PyCapsule_New(old as *mut c_void, c"oldfunc".as_ptr(), None);
        Bound::from_owned_ptr_or_err(py, capsule)
    }
})
.doc(
    c"Replace the float64 loop of a ufunc with one that outputs 42.0.\nReturns a capsule holding \
      the old loop for restore_loop().\n",
);

/// `restore_loop(ufunc, capsule)`: undoes [`REPLACE_LOOP`].
pub const RESTORE_LOOP: Method = Method::varargs(c"restore_loop", |slf, args| {
    let py = slf.py();
    let ty = ufunc::UFUNC.get(py)?;
    parse_tuple!(args, c"O!O", object: typed(&ty), capsule: required());
    let Some(object) = object else { unreachable!("a required argument") };
    // SAFETY: Python checks that it is a capsule with this name, and only `replace_loop` makes
    // those.
    let old = unsafe {
        let old = ffi::PyCapsule_GetPointer(capsule.as_ptr(), c"oldfunc".as_ptr());
        if old.is_null() {
            return Err(PyErr::fetch(py));
        }
        std::mem::transmute::<*mut c_void, LoopFn>(old)
    };
    ufunc_argument(&object)?.replace_loop(&DOUBLE_LOOP, old);
    Ok(py.None().into_bound(py))
})
.doc(c"Restore a ufunc loop previously replaced by replace_loop().\nArguments: ufunc, capsule\n");
