//! `numpy._core._rational_tests` (`_rational_tests.c`): fractions as an example of dtypes that
//! are defined in an extension.
//!
//! There are two dtypes for the same elements. `rational` is made the old way, from a few
//! functions, and `rational2` is a class that decides about promotion itself.

mod number;
mod scalar;

use crate::descr::user::{Hooks, create_class, is_python_scalar};
use crate::descr::{self, DTypeMetaObject};
use crate::prelude::*;
use crate::support::{StaticType, type_name_of};
use crate::ufunc;
use number::{Faults, Rational, gcd, lcm};
use pyo3::exceptions::PyTypeError;
use pyo3::sync::PyOnceLock;
use rustynumpy_core::Result;
use rustynumpy_core::dtype::user::{
    CastFn, ElementFns, Layout, LegacyCast, LegacyClass, UserClass, add_cast, register,
};
use rustynumpy_core::dtype::{ByteOrder, DTypeClass, ItemFlags};
use rustynumpy_core::ufunc::{Identity, LoopCtx, LoopData, LoopFn, Ufunc, registry};
use std::any::Any;
use std::cmp::Ordering;
use std::sync::Arc;

static RATIONAL_CLASS: StaticType<DTypeMetaObject> = StaticType::new();
static RATIONAL2_CLASS: StaticType<DTypeMetaObject> = StaticType::new();

pub fn rational_tests(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    static TYPES: PyOnceLock<[TypeNum; 2]> = PyOnceLock::new();
    let [rational, _] = *TYPES.get_or_try_init(py, || define_types(py))?;
    let m = PyModule::new(py, full_name!("._core._rational_tests"))?;
    m.setattr("rational", scalar::RATIONAL.bind(py))?;
    m.setattr("rational2", scalar::RATIONAL2.bind(py))?;
    m.setattr("Rational2DType", RATIONAL2_CLASS.bind(py))?;
    add_ufuncs(&m, rational)?;
    Ok(m)
}

/// Creates the scalar types and dtypes, and teaches casts and ufuncs to use them.
fn define_types(py: Python<'_>) -> PyResult<[TypeNum; 2]> {
    scalar::ready(py)?;
    let layout = || Layout {
        byteorder: ByteOrder::Native,
        flags: ItemFlags::NEEDS_PYAPI | ItemFlags::USE_GETITEM | ItemFlags::USE_SETITEM,
        ..Layout::of::<Rational>()
    };
    let hooks = |class, scalar_type| Hooks {
        class,
        scalar_type: Some(scalar_type),
        getitem,
        setitem,
        knows: is_python_scalar,
    };
    let old = LegacyClass::new("rational", b'V', b'r', FUNCTIONS)
        .with_host(Arc::new(hooks(&RATIONAL_CLASS, &scalar::RATIONAL)));
    let new = Rational2(hooks(&RATIONAL2_CLASS, &scalar::RATIONAL2));
    // SAFETY: all functions make do with any bits, and access nothing but the elements they are
    // given. The names are literals.
    unsafe {
        let old = register(old, layout()).or_raise()?;
        create_class(py, old, qualified!(".dtype[rational]"), |_| {})?;
        let new = register(new, layout()).or_raise()?;
        create_class(
            py,
            new,
            qualified!("._core._rational_tests.Rational2DType"),
            |t| {
                // Inherited for now, so that the class gets no `__new__` of its own.
                t.tp_new = None;
                t.tp_repr = Some(slot!(unary PyDescr, descr::methods::repr));
            },
        )?;
        (*RATIONAL2_CLASS.as_ptr()).tp_new = (*RATIONAL_CLASS.as_ptr()).tp_new;
        for (num, ty) in [(old, &scalar::RATIONAL), (new, &scalar::RATIONAL2)] {
            // `np.dtype` looks for this attribute of a type.
            let (ty, descr) = (ty.as_ptr(), PyDescr::builtin(py, num));
            if ffi::PyDict_SetItemString((*ty).tp_dict, c"dtype".as_ptr(), descr.as_ptr()) < 0 {
                return Err(PyErr::fetch(py));
            }
            ffi::PyType_Modified(ty);
            add_casts(num).or_raise()?;
            add_loops(num)?;
        }
        Ok([old, new])
    }
}

/// `Rational2DType`
struct Rational2(Hooks);

impl UserClass for Rational2 {
    fn name(&self) -> &str {
        full_name!("._core._rational_tests.Rational2DType")
    }

    fn char(&self) -> u8 {
        b'R'
    }

    fn is_legacy(&self) -> bool {
        true
    }

    fn common_dtype(&self, own: TypeNum, other: DTypeClass) -> Option<DTypeClass> {
        let DTypeClass::Num(num) = other else {
            return None;
        };
        (num == own || num.is_bool() || num.is_integer()).then_some(DTypeClass::Num(own))
    }

    fn describe(&self, _: &DType) -> String {
        "rational2".into()
    }

    fn functions(&self) -> &ElementFns {
        &FUNCTIONS
    }

    fn host(&self) -> Option<&(dyn Any + Send + Sync)> {
        Some(&self.0)
    }
}

/// Elements of both dtypes become `rational` objects.
unsafe fn getitem<'py>(py: Python<'py>, _: &DType, data: *const u8) -> PyResult<Obj<'py>> {
    // SAFETY: guaranteed by the caller.
    scalar::create(py, unsafe { data.cast::<Rational>().read_unaligned() })
}

unsafe fn setitem(_: &DType, obj: &Obj<'_>, data: *mut u8) -> PyResult<()> {
    let value = match scalar::value(obj) {
        Some(value) => value,
        None => {
            let n = scalar::as_long_long(obj)?;
            if !obj.eq(n)? {
                return Err(PyTypeError::new_err(format!(
                    "expected rational, got {}",
                    type_name_of(obj)
                )));
            }
            let mut faults = Faults::default();
            let value = Rational::integer(n, &mut faults);
            faults.check().or_raise()?;
            value
        }
    };
    // SAFETY: guaranteed by the caller.
    unsafe { data.cast::<Rational>().write_unaligned(value) };
    Ok(())
}

// --- Functions for elements ---

const FUNCTIONS: ElementFns = ElementFns {
    compare: Some(compare),
    nonzero: Some(nonzero),
    argmax: Some(argmax),
    argmin: Some(argmin),
    dot: Some(dot),
    fill: Some(fill),
    swap: Some(swap),
};

/// # Safety
/// There must be `n` aligned elements.
unsafe fn elements<'a>(data: *const u8, n: usize) -> &'a [Rational] {
    // SAFETY: guaranteed by the caller. The type allows any bits.
    unsafe { std::slice::from_raw_parts(data.cast(), n) }
}

/// # Safety
/// See [`elements`].
unsafe fn compare(a: *const u8, b: *const u8) -> Ordering {
    // SAFETY: guaranteed by the caller.
    let (a, b) = unsafe { (elements(a, 1)[0], elements(b, 1)[0]) };
    if a.is_below(b) {
        Ordering::Less
    } else if a == b {
        Ordering::Equal
    } else {
        Ordering::Greater
    }
}

/// The first element that comes before all others.
fn first(items: &[Rational], comes_before: fn(Rational, Rational) -> bool) -> usize {
    (1..items.len()).fold(0, |best, i| {
        if comes_before(items[i], items[best]) {
            i
        } else {
            best
        }
    })
}

/// # Safety
/// See [`elements`].
unsafe fn argmax(data: *const u8, n: usize) -> usize {
    // SAFETY: guaranteed by the caller.
    first(unsafe { elements(data, n) }, |a, b| b.is_below(a))
}

/// # Safety
/// See [`elements`].
unsafe fn argmin(data: *const u8, n: usize) -> usize {
    // SAFETY: guaranteed by the caller.
    first(unsafe { elements(data, n) }, Rational::is_below)
}

/// # Safety
/// There must be an element, which need not be aligned.
unsafe fn nonzero(item: *const u8) -> bool {
    // SAFETY: guaranteed by the caller.
    !unsafe { item.cast::<Rational>().read_unaligned() }.is_zero()
}

/// # Safety
/// As for [`nonzero`], but the element has to be writable.
unsafe fn swap(item: *mut u8) {
    let parts = item.cast::<[i32; 2]>();
    // SAFETY: guaranteed by the caller.
    unsafe { parts.write_unaligned(parts.read_unaligned().map(i32::swap_bytes)) };
}

/// # Safety
/// See [`FillFn`](rustynumpy_core::dtype::user::FillFn).
unsafe fn fill(data: *mut u8, n: usize) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    let items = unsafe { std::slice::from_raw_parts_mut(data.cast::<Rational>(), n) };
    let faults = &mut Faults::default();
    let mut value = items[1];
    let step = value.subtract(items[0], faults);
    for item in &mut items[2..] {
        value = value.add(step, faults);
        *item = value;
    }
    faults.check()
}

/// # Safety
/// See [`DotFn`](rustynumpy_core::loops::DotFn).
unsafe fn dot(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) -> Result<()> {
    let faults = &mut Faults::default();
    // SAFETY: guaranteed by the caller.
    unsafe { dot_into(a, sa, b, sb, out, n, faults) };
    faults.check()
}

/// # Safety
/// See [`dot`].
unsafe fn dot_into(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
    faults: &mut Faults,
) {
    let mut sum = Rational::default();
    for i in 0..n as isize {
        // SAFETY: guaranteed by the caller.
        let (a, b) = unsafe {
            let a = a.offset(i * sa).cast::<Rational>().read();
            (a, b.offset(i * sb).cast::<Rational>().read())
        };
        sum = sum.add(a.multiply(b, faults), faults);
    }
    // SAFETY: as above.
    unsafe { out.cast::<Rational>().write(sum) };
}

// --- Casts ---

trait Convert<T>: Copy {
    fn convert(self, faults: &mut Faults) -> T;
}

macro_rules! convert_integers {
    ($($int:ty),*) => {$(
        impl Convert<Rational> for $int {
            fn convert(self, faults: &mut Faults) -> Rational {
                Rational::integer(self.into(), faults)
            }
        }

        impl Convert<$int> for Rational {
            fn convert(self, faults: &mut Faults) -> $int {
                let value = self.to_integer(faults);
                if <$int>::try_from(value).is_err() {
                    faults.overflow();
                }
                value as $int
            }
        }
    )*};
}
convert_integers!(i8, i16, i32, i64);

impl Convert<f32> for Rational {
    fn convert(self, _: &mut Faults) -> f32 {
        self.to_float() as f32
    }
}

impl Convert<f64> for Rational {
    fn convert(self, _: &mut Faults) -> f64 {
        self.to_float()
    }
}

/// Bools in arrays can be any byte.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Bool(u8);

impl Convert<Rational> for Bool {
    fn convert(self, faults: &mut Faults) -> Rational {
        Rational::integer(self.0.into(), faults)
    }
}

impl Convert<Bool> for Rational {
    fn convert(self, _: &mut Faults) -> Bool {
        Bool(u8::from(!self.is_zero()))
    }
}

/// # Safety
/// See [`CastFn`].
unsafe fn cast<A: Convert<B>, B>(from: *const u8, to: *mut u8, n: usize) -> Result<()> {
    let (from, to) = (from.cast::<A>(), to.cast::<B>());
    let faults = &mut Faults::default();
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe { to.add(i).write(from.add(i).read().convert(faults)) };
    }
    faults.check()
}

fn add_casts(num: TypeNum) -> Result<()> {
    // SAFETY: all functions are for the types that they are registered with, whose elements can
    // have any bits.
    let add = |from: TypeNum, to: TypeNum, func: CastFn, is_safe| unsafe {
        add_cast(from, to, LegacyCast::new(from, to, func, is_safe))
    };
    add(TypeNum::Byte, num, cast::<i8, Rational>, true)?;
    add(TypeNum::Short, num, cast::<i16, Rational>, true)?;
    add(TypeNum::INT32, num, cast::<i32, Rational>, true)?;
    add(TypeNum::INT64, num, cast::<i64, Rational>, true)?;
    add(TypeNum::Bool, num, cast::<Bool, Rational>, true)?;
    add(num, TypeNum::Byte, cast::<Rational, i8>, false)?;
    add(num, TypeNum::Short, cast::<Rational, i16>, false)?;
    add(num, TypeNum::INT32, cast::<Rational, i32>, false)?;
    add(num, TypeNum::INT64, cast::<Rational, i64>, false)?;
    add(num, TypeNum::Bool, cast::<Rational, Bool>, false)?;
    add(num, TypeNum::Float, cast::<Rational, f32>, false)?;
    add(num, TypeNum::Double, cast::<Rational, f64>, true)
}

// --- Ufuncs ---

type Unary<T> = fn(Rational, &mut Faults) -> T;
type Binary<A, T> = fn(A, A, &mut Faults) -> T;

/// The function that a loop was registered with.
fn function<F: Copy + 'static>(ctx: &LoopCtx<'_>) -> F {
    let data = ctx.data.and_then(|data| data.downcast_ref::<F>());
    *data.expect("loops are registered together with their functions")
}

/// The loop for an [`Unary`] function.
///
/// # Safety
/// See [`StridedLoop`](rustynumpy_core::ufunc::StridedLoop).
unsafe fn unary_loop<T: 'static>(
    ctx: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    let f = function::<Unary<T>>(ctx);
    let faults = &mut Faults::default();
    for i in 0..dims[0] {
        let [x, out] = [0, 1].map(|k| args[k].wrapping_offset(i * steps[k]));
        // SAFETY: guaranteed by the caller.
        unsafe {
            out.cast::<T>()
                .write(f(x.cast::<Rational>().read(), faults))
        };
    }
    faults.check()
}

/// The loop for a [`Binary`] function.
///
/// # Safety
/// See [`StridedLoop`](rustynumpy_core::ufunc::StridedLoop).
unsafe fn binary_loop<A: 'static, T: 'static>(
    ctx: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    let f = function::<Binary<A, T>>(ctx);
    let faults = &mut Faults::default();
    for i in 0..dims[0] {
        let [x, y, out] = [0, 1, 2].map(|k| args[k].wrapping_offset(i * steps[k]));
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (x, y) = (x.cast::<A>().read(), y.cast::<A>().read());
            out.cast::<T>().write(f(x, y, faults));
        }
    }
    faults.check()
}

fn unary<T: 'static>(f: Unary<T>) -> (LoopFn, Option<LoopData>) {
    (LoopFn::Strided(unary_loop::<T>), Some(Arc::new(f)))
}

fn binary<A: 'static, T: 'static>(f: Binary<A, T>) -> (LoopFn, Option<LoopData>) {
    (LoopFn::Strided(binary_loop::<A, T>), Some(Arc::new(f)))
}

/// Adds loops for one of the two types to the ufuncs of arithmetic.
fn add_loops(num: TypeNum) -> PyResult<()> {
    let add = |name: &str, types: &[TypeNum], (func, data)| {
        let ufunc = registry::get(name).expect("a builtin ufunc");
        // SAFETY: all functions below are for elements of these types.
        unsafe { ufunc.register_loop(num, types, func, data).or_raise() }
    };
    let arithmetic: [(&str, Binary<Rational, Rational>); 8] = [
        ("add", Rational::add),
        ("subtract", Rational::subtract),
        ("multiply", Rational::multiply),
        ("divide", Rational::divide),
        ("remainder", Rational::remainder),
        ("floor_divide", Rational::floor_divide),
        ("minimum", |x, y, _| if x.is_below(y) { x } else { y }),
        ("maximum", |x, y, _| if x.is_below(y) { y } else { x }),
    ];
    for (name, f) in arithmetic {
        add(name, &[num; 3], binary(f))?;
    }
    let comparisons: [(&str, Binary<Rational, bool>); 6] = [
        ("equal", |x, y, _| x == y),
        ("not_equal", |x, y, _| x != y),
        ("less", |x, y, _| x.is_below(y)),
        ("greater", |x, y, _| y.is_below(x)),
        ("less_equal", |x, y, _| !y.is_below(x)),
        ("greater_equal", |x, y, _| !x.is_below(y)),
    ];
    for (name, f) in comparisons {
        add(name, &[num, num, TypeNum::Bool], binary(f))?;
    }
    let functions: [(&str, Unary<Rational>); 9] = [
        ("negative", Rational::negative),
        ("absolute", Rational::absolute),
        ("floor", Rational::floor),
        ("ceil", Rational::ceil),
        ("trunc", Rational::trunc),
        ("rint", Rational::rint),
        ("square", Rational::square),
        ("reciprocal", Rational::reciprocal),
        ("sign", |x, _| x.sign()),
    ];
    for (name, f) in functions {
        add(name, &[num; 2], unary(f))?;
    }
    Ok(())
}

/// The ufuncs of the module itself.
fn add_ufuncs(m: &Bound<'_, PyModule>, rational: TypeNum) -> PyResult<()> {
    const INT: TypeNum = TypeNum::INT64;
    let add = |ufunc: Ufunc, doc| {
        let name = ufunc.name.clone();
        m.setattr(&*name, ufunc::with_doc(m.py(), Arc::new(ufunc), Some(doc))?)
    };
    let define = |name, types: &[TypeNum], (func, data), doc| {
        let ufunc = Ufunc::new(name, types.len() - 1, 1).or_raise()?;
        // SAFETY: all functions below are for elements of these types.
        unsafe {
            ufunc
                .register_loop(rational, types, func, data)
                .or_raise()?
        };
        add(ufunc, doc)
    };

    let product = Ufunc::new("matrix_multiply", 2, 1).or_raise()?;
    let product = product.with_signature("(m,n),(n,p)->(m,p)").or_raise()?;
    let func = LoopFn::Strided(matrix_multiply);
    // SAFETY: the loop is for elements of this type.
    unsafe {
        product
            .register_loop(rational, &[rational; 3], func, None)
            .or_raise()?
    };
    add(
        product,
        "return result of multiplying two matrices of rationals",
    )?;

    define(
        "test_add",
        &[INT, INT, rational],
        binary::<i64, Rational>(|x, y, faults| {
            let (x, y) = (Rational::integer(x, faults), Rational::integer(y, faults));
            x.add(y, faults)
        }),
        "add two matrices of int64 and return rational matrix",
    )?;

    let sum = Ufunc::new("test_add_rationals", 2, 1).or_raise()?;
    let dtype = DType::from(rational);
    let (func, data) = binary(Rational::add);
    // SAFETY: the loop is for elements of this type.
    unsafe {
        let dtypes = [dtype.clone(), dtype.clone(), dtype];
        sum.add_structured_loop(&dtypes, func, data).or_raise()?;
    }
    add(
        sum,
        "add two matrices of rationals and return rational matrix",
    )?;

    let numerator = unary::<i64>(|x, _| x.n.into());
    let denominator = unary::<i64>(|x, _| x.d());
    define(
        "numerator",
        &[rational, INT],
        numerator,
        "rational number numerator",
    )?;
    define(
        "denominator",
        &[rational, INT],
        denominator,
        "rational number denominator",
    )?;

    let divisors: [(_, Binary<i64, i64>, _); 2] = [
        ("gcd", gcd, "greatest common denominator of two integers"),
        ("lcm", lcm, "least common multiple of two integers"),
    ];
    for (name, f, doc) in divisors {
        let mut ufunc = Ufunc::new(name, 2, 1).or_raise()?;
        ufunc.identity = Identity::One;
        let (func, data) = binary(f);
        // SAFETY: the loop is for functions of `i64`.
        unsafe { ufunc.add_loop(&[INT; 3], func, data) };
        add(ufunc, doc)?;
    }
    Ok(())
}

/// The loop of `matrix_multiply`.
///
/// # Safety
/// See [`StridedLoop`](rustynumpy_core::ufunc::StridedLoop).
unsafe fn matrix_multiply(
    _: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    let ([count, m, n, p], [_, _, _, a_m, a_n, b_n, b_p, out_m, out_p]) = (dims, steps) else {
        unreachable!("the signature has three dimensions and six strides");
    };
    let faults = &mut Faults::default();
    for i in 0..*count {
        let [a, b, out] = [0, 1, 2].map(|k| args[k].wrapping_offset(i * steps[k]));
        for row in 0..*m {
            for column in 0..*p {
                let a = a.wrapping_offset(row * a_m);
                let b = b.wrapping_offset(column * b_p);
                let out = out.wrapping_offset(row * out_m + column * out_p);
                // SAFETY: guaranteed by the caller.
                unsafe { dot_into(a, *a_n, b, *b_n, out, *n as usize, faults) };
            }
        }
    }
    faults.check()
}
