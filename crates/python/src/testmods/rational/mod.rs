//! `numpy._core._rational_tests` (`_core/src/umath/_rational_tests.c`): fractions as two dtypes
//! that do not belong to NumPy, with their casts, the loops they add to NumPy's ufuncs, and ufuncs
//! of their own.
//!
//! [`number`] has the arithmetic, [`scalar`] the types of the elements in Python, [`dtype`] the
//! dtypes. This file has the loops.

pub mod dtype;
pub mod number;
pub mod scalar;

use std::sync::LazyLock;

use pyo3::prelude::*;
use rustynumpy_core::dtype::{DTypeClass, DotKernels, TypeNum};
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{Identity, LoopCtx, LoopDef, LoopFlags, LoopFn, UFunc, table};

use super::umath::outer;
use crate::runtime::OrRaise;
use dtype::{FRACTIONS, FRACTIONS2, read, write};
use number::{Faults, Rational};

/// What the module does before it gets its contents: the dtypes and NumPy's ufuncs for them.
pub fn setup(py: Python<'_>) -> PyResult<()> {
    dtype::setup(py)?;
    for class in [FRACTIONS.class(), FRACTIONS2.class()] {
        add_loops(class).or_raise()?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// kernels

/// Kernels with the signature of [`LoopFn`]: `|x, y, faults| value` for each element. They go on
/// after an error, like those of NumPy, and report the first one.
macro_rules! kernels {
    ($($name:ident($($arg:ident: $read:expr),+ ; $faults:ident) => $write:ident($value:expr);)*) => {$(
        unsafe fn $name(
            _: &LoopCtx,
            args: &[*mut u8],
            dims: &[usize],
            steps: &[isize],
        ) -> Result<()> {
            let mut faults = Faults::default();
            let $faults = &mut faults;
            for i in 0..dims[0] as isize {
                let mut at = args.iter().zip(steps).map(|(p, step)| p.wrapping_offset(i * step));
                let mut next = || at.next().expect("one address for each operand");
                // SAFETY: the caller of a kernel has operands of the dtypes it was registered for.
                unsafe {
                    $(let $arg = $read(next());)+
                    $write(next(), $value);
                }
            }
            faults.check()
        }
    )*};
}

unsafe fn whole(p: *const u8) -> i64 {
    // SAFETY: up to the caller.
    unsafe { p.cast::<i64>().read_unaligned() }
}
unsafe fn write_whole(p: *mut u8, value: i64) {
    // SAFETY: up to the caller.
    unsafe { p.cast::<i64>().write_unaligned(value) }
}
unsafe fn write_truth(p: *mut u8, value: bool) {
    // SAFETY: up to the caller.
    unsafe { p.write(value.into()) }
}

kernels! {
    add(x: read, y: read; faults) => write(x.add(y, faults));
    subtract(x: read, y: read; faults) => write(x.sub(y, faults));
    multiply(x: read, y: read; faults) => write(x.mul(y, faults));
    divide(x: read, y: read; faults) => write(x.div(y, faults));
    remainder(x: read, y: read; faults) => write(x.rem(y, faults));
    floor_divide(x: read, y: read; faults) => write(x.floor_div(y, faults));
    minimum(x: read, y: read; _f) => write(if x < y { x } else { y });
    maximum(x: read, y: read; _f) => write(if x < y { y } else { x });

    equal(x: read, y: read; _f) => write_truth(x == y);
    not_equal(x: read, y: read; _f) => write_truth(x != y);
    less(x: read, y: read; _f) => write_truth(x < y);
    greater(x: read, y: read; _f) => write_truth(x > y);
    less_equal(x: read, y: read; _f) => write_truth(x <= y);
    greater_equal(x: read, y: read; _f) => write_truth(x >= y);

    negative(x: read; faults) => write(x.neg(faults));
    absolute(x: read; _f) => write(x.abs());
    floor(x: read; faults) => write(Rational::from_int(x.floor(faults), faults));
    ceil(x: read; faults) => write(Rational::from_int(x.ceil(faults), faults));
    trunc(x: read; faults) => write(Rational::from_int(x.trunc(faults).into(), faults));
    rint(x: read; faults) => write(Rational::from_int(x.rint(faults), faults));
    square(x: read; faults) => write(x.mul(x, faults));
    reciprocal(x: read; faults) => write(x.reciprocal(faults));
    sign(x: read; faults) => write(Rational::from_int(x.sign(), faults));

    numerator(x: read; _f) => write_whole(x.n.into());
    denominator(x: read; _f) => write_whole(x.denominator().into());
    gcd(x: whole, y: whole; _f) => write_whole(number::gcd(x, y));
    lcm(x: whole, y: whole; _f) => write_whole(number::lcm(x, y));
    test_add(x: whole, y: whole; faults) => write({
        let x = Rational::from_int(x, faults);
        x.add(Rational::from_int(y, faults), faults)
    });
}

/// `(m,n),(n,p)->(m,p)`
unsafe fn matrix_multiply(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (m, n, p) = (dims[1], dims[2], dims[3]);
    let mut faults = Faults::default();
    outer(args, dims, steps, [2, 2, 2], |[a, b, o]| {
        for (i, k) in (0..m).flat_map(|i| (0..p).map(move |k| (i, k))) {
            let mut sum = Rational::default();
            for j in 0..n {
                // SAFETY: indices inside of the core dimensions.
                let (x, y) = unsafe { (read(a.place(&[i, j])), read(b.place(&[j, k]))) };
                sum = sum.add(x.mul(y, &mut faults), &mut faults);
            }
            // SAFETY: as above.
            unsafe { write(o.place(&[i, k]), sum) };
        }
        Ok(())
    })?;
    faults.check()
}

/// `(n),(n)->()`
unsafe fn dot(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let mut faults = Faults::default();
    outer(args, dims, steps, [1, 1, 0], |[a, b, o]| {
        let mut sum = Rational::default();
        for i in 0..dims[1] {
            // SAFETY: indices inside of the core dimension.
            let (x, y) = unsafe { (read(a.place(&[i])), read(b.place(&[i]))) };
            sum = sum.add(x.mul(y, &mut faults), &mut faults);
        }
        // SAFETY: the output has one element here.
        unsafe { write(o.place(&[]), sum) };
        Ok(())
    })?;
    faults.check()
}

/// The loops behind `np.dot`.
pub(super) const DOT: DotKernels = DotKernels { dot, matrix: matrix_multiply };

// ---------------------------------------------------------------------------------------------
// ufuncs

/// Whole numbers have no floating point errors.
fn loop_def(types: impl IntoIterator<Item = DTypeClass>, kernel: LoopFn) -> LoopDef {
    LoopDef::new(types, kernel).flags(LoopFlags::NO_FPE)
}

/// Add the loops for one of the two dtypes to NumPy's ufuncs
/// (`register_rational_casts_and_ufuncs`).
fn add_loops(class: DTypeClass) -> Result<()> {
    type Table = [(&'static LazyLock<UFunc>, LoopFn)];
    const BINARY: &Table = &[
        (&table::ADD, add),
        (&table::SUBTRACT, subtract),
        (&table::MULTIPLY, multiply),
        // `np.divide` and `np.true_divide` are the same ufunc.
        (&table::DIVIDE, divide),
        (&table::REMAINDER, remainder),
        (&table::FLOOR_DIVIDE, floor_divide),
        (&table::MINIMUM, minimum),
        (&table::MAXIMUM, maximum),
    ];
    const COMPARISONS: &Table = &[
        (&table::EQUAL, equal),
        (&table::NOT_EQUAL, not_equal),
        (&table::LESS, less),
        (&table::GREATER, greater),
        (&table::LESS_EQUAL, less_equal),
        (&table::GREATER_EQUAL, greater_equal),
    ];
    const UNARY: &Table = &[
        (&table::NEGATIVE, negative),
        (&table::ABSOLUTE, absolute),
        (&table::FLOOR, floor),
        (&table::CEIL, ceil),
        (&table::TRUNC, trunc),
        (&table::RINT, rint),
        (&table::SQUARE, square),
        (&table::RECIPROCAL, reciprocal),
        (&table::SIGN, sign),
    ];
    for (ufunc, kernel) in BINARY {
        ufunc.register_loop(class, loop_def([class; 3], *kernel))?;
    }
    for (ufunc, kernel) in COMPARISONS {
        ufunc.register_loop(class, loop_def([class, class, TypeNum::Bool.into()], *kernel))?;
    }
    for (ufunc, kernel) in UNARY {
        ufunc.register_loop(class, loop_def([class; 2], *kernel))?;
    }
    Ok(())
}

/// A ufunc with one loop for `rational`. Operands are given by `'r'` and `'l'`.
fn build(name: &str, types: &str, signature: Option<&str>, kernel: LoopFn) -> UFunc {
    let class = FRACTIONS.class();
    let types = types.chars().map(|c| if c == 'r' { class } else { TypeNum::Long.into() });
    let ufunc = UFunc::new(name, types.clone().count() - 1, 1, Identity::None, signature, vec![]);
    let register =
        |ufunc: UFunc| ufunc.register_loop(class, loop_def(types, kernel)).map(|()| ufunc);
    match ufunc.and_then(register) {
        Ok(ufunc) => ufunc,
        Err(error) => unreachable!("the definition of {name}: {error}"),
    }
}

/// `matrix_multiply(a, b)`
pub static MATRIX_MULTIPLY: LazyLock<UFunc> =
    LazyLock::new(|| build("matrix_multiply", "rrr", Some("(m,n),(n,p)->(m,p)"), matrix_multiply));
/// `test_add(a, b)`: fractions from integers.
pub static TEST_ADD: LazyLock<UFunc> = LazyLock::new(|| build("test_add", "llr", None, test_add));
/// `test_add_rationals(a, b)`
pub static TEST_ADD_RATIONALS: LazyLock<UFunc> =
    LazyLock::new(|| build("test_add_rationals", "rrr", None, add));
/// `numerator(x)`
pub static NUMERATOR: LazyLock<UFunc> = LazyLock::new(|| build("numerator", "rl", None, numerator));
/// `denominator(x)`
pub static DENOMINATOR: LazyLock<UFunc> =
    LazyLock::new(|| build("denominator", "rl", None, denominator));
/// `gcd(a, b)` of integers
pub static GCD: LazyLock<UFunc> = LazyLock::new(|| of_integers("gcd", gcd));
/// `lcm(a, b)` of integers
pub static LCM: LazyLock<UFunc> = LazyLock::new(|| of_integers("lcm", lcm));

fn of_integers(name: &str, kernel: LoopFn) -> UFunc {
    let rows = vec![loop_def([TypeNum::Long.into(); 3], kernel)];
    match UFunc::new(name, 2, 1, Identity::One, None, rows) {
        Ok(ufunc) => ufunc,
        Err(error) => unreachable!("the definition of {name}: {error}"),
    }
}
