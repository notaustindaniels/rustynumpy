//! Powers, shifts, bitwise operations, gcd and lcm, against `tools/golden/gen_arith_ext.py`.

mod kernels;

use std::sync::LazyLock;

use rustynumpy_core::args::{Axis, Casting, Order};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate::{self, ErrMode};
use rustynumpy_core::ufunc::{AccumulateOpts, Initial, ReduceOpts, UFunc, UFuncOpts, table};
use rustynumpy_core::umath as np;
use rustynumpy_testkit::elements::Tol;
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

fn ufunc(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|u| u.name() == name).expect("a ufunc of the table")
}

/// Error of the C library we have to expect in powers: none if it is the one NumPy used. glibc
/// picks a version of its functions by the CPU, and those without FMA differ in the last bit.
fn libm_ulps() -> u64 {
    static ULPS: LazyLock<u64> = LazyLock::new(|| {
        #[cfg(all(target_arch = "x86_64", target_env = "gnu", not(miri)))]
        {
            unsafe extern "C" {
                safe fn gnu_get_libc_version() -> *const std::ffi::c_char;
            }
            // SAFETY: the function returns a static string.
            let version = unsafe { std::ffi::CStr::from_ptr(gnu_get_libc_version()) };
            if version.to_bytes() == b"2.39" && is_x86_feature_detected!("fma") {
                return 0;
            }
        }
        4
    });
    *ULPS
}

fn tolerance(case: &Case) -> Tol {
    match case.op().split(' ').next().unwrap() {
        "power" | "float_power" | "**" | "**=" if libm_ulps() > 0 => Tol::Ulp(libm_ulps()),
        _ => Tol::Exact,
    }
}

/// Op names are `<ufunc>`, `<ufunc> small buffer` or `<ufunc> <buffer size> <errstate>`.
fn call(case: &Case) -> Result<Value> {
    let words: Vec<&str> = case.op().split(' ').collect();
    let ufunc = ufunc(words[0]);
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    let mut opts = UFuncOpts {
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: case.kwarg_or("order", Order::K, Arg::order),
        mask: case.opt_kwarg("where").map(Arg::array),
        ..Default::default()
    };
    if let Some(out) = case.opt_kwarg("out") {
        opts.out.push(out.opt_array());
    }
    if let Some(dtype) = case.opt_kwarg("dtype") {
        opts.signature = ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()))?;
    }
    let mut state = errstate::current()?;
    match words[1..] {
        [] => {}
        ["small", "buffer"] => state.bufsize = 16,
        [bufsize, mode] => {
            state.bufsize = bufsize.parse().unwrap();
            state = state.with_mode(
                errstate::ALL,
                match mode {
                    "warn" => ErrMode::Warn,
                    "raise" => ErrMode::Raise,
                    "ignore" => ErrMode::Ignore,
                    other => return unknown(other),
                },
            );
        }
        _ => return unknown(case.op()),
    }
    let out = errstate::with(state, || ufunc.call_with(&inputs, &opts))?;
    Ok(out.into_iter().next().expect("one output").into())
}

#[test]
fn calls() {
    golden!("arith_ext").layout().tolerance(tolerance).run(call);
}

fn power_operator(case: &Case) -> Result<Value> {
    let (a, exponent) = (case.arg(0).array(), case.arg(1).operand());
    match case.op().split(' ').next().unwrap() {
        "**" => a.pow(exponent).map(Value::from),
        "**=" => a.pow_assign(exponent).map(Value::from),
        other => panic!("no method {other}"),
    }
}

fn operator(case: &Case) -> Result<Value> {
    if case.op() == "!" {
        return Ok((!case.arg(0).array()).into());
    } else if case.op().starts_with('*') {
        return power_operator(case);
    }
    /// `a op b` with every kind of operand that Rust's operators have.
    macro_rules! apply {
        ($op:tt) => {
            match (case.arg(0).value(), case.arg(1).value()) {
                (Value::Bool(a), _) => a $op case.arg(1).array(),
                (Value::Int(_), _) => case.arg(0).i64() $op &case.arg(1).array(),
                (_, Value::Int(_)) => &case.arg(0).array() $op case.arg(1).i64(),
                _ => &case.arg(0).array() $op case.arg(1).array(),
            }
        };
    }
    macro_rules! assign {
        ($op:tt) => {{
            let mut a: NdArray = case.arg(0).array();
            a $op case.arg(1).operand();
            return Ok(().into());
        }};
    }
    let out = match case.op() {
        "<<" => apply!(<<),
        ">>" => apply!(>>),
        "&" => apply!(&),
        "|" => apply!(|),
        "^" => apply!(^),
        "<<=" => assign!(<<=),
        ">>=" => assign!(>>=),
        "&=" => assign!(&=),
        "|=" => assign!(|=),
        "^=" => assign!(^=),
        other => return unknown(other),
    };
    Ok(out.into())
}

#[test]
fn operators() {
    golden!("arith_ext_operators").layout().tolerance(tolerance).run(operator);
}

/// Calls and operators from `tools/golden/gen_arith_ext_random.py`.
#[test]
fn random() {
    golden!("arith_ext_random").layout().tolerance(tolerance).run(|case| {
        if case.op().starts_with(char::is_alphabetic) { call(case) } else { operator(case) }
    });
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("arith_ext_objects").layout().run(call);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("arith_ext_times").layout().run(call);
}

/// `reduce`, `accumulate` and `reduceat`, from `tools/golden/gen_arith_ext_reductions.py`.
#[test]
fn reductions() {
    golden!("arith_ext_reductions").layout().tolerance(tolerance).run(|case| {
        let words: Vec<&str> = case.op().split(' ').collect();
        let (name, method) = words[0].split_once('.').expect("ufunc.method");
        let mut state = errstate::current()?;
        if words.len() > 1 {
            state.bufsize = 16;
        }
        let ufunc = ufunc(name);
        let a = case.arg(0).array();
        let axis = case.kwarg_or("axis", Axis::One(0), Arg::axis);
        let dtype = case.opt_kwarg("dtype").map(|d| TypeArg::Instance(d.dtype()));
        let out = case.opt_kwarg("out").map(Arg::array);
        let result = errstate::with(state, || match method {
            "reduce" => {
                let initial = match case.opt_kwarg("initial") {
                    None => Initial::Default,
                    Some(arg) if matches!(arg.value(), Value::None) => Initial::None,
                    Some(arg) => arg.operand().into(),
                };
                let opts = ReduceOpts {
                    axis,
                    dtype,
                    out,
                    keepdims: case.kwarg_or("keepdims", false, Arg::bool),
                    initial,
                    where_: case.opt_kwarg("where").map(Arg::array),
                    ..Default::default()
                };
                ufunc.reduce_with(&a, &opts)
            }
            _ => {
                let opts = AccumulateOpts { axis, dtype, out, ..Default::default() };
                match method {
                    "accumulate" => ufunc.accumulate_with(&a, &opts),
                    "reduceat" => ufunc.reduceat_with(&a, &case.arg(1).array(), &opts),
                    other => panic!("no method {other}"),
                }
            }
        });
        result.map(Value::from)
    });
}

/// The exponents for which `**` calls `square` and `reciprocal`.
#[test]
fn square_and_reciprocal_by_operator() {
    golden!("arith_ext_short_cuts").layout().filter("square").run(power_operator);
    golden!("arith_ext_short_cuts").layout().filter("reciprocal").run(power_operator);
}

/// The exponent for which `**` calls `sqrt`.
#[test]
fn square_root_by_operator() {
    golden!("arith_ext_short_cuts").layout().filter("sqrt").run(power_operator);
}

#[test]
#[should_panic(expected = "ufunc 'left_shift' not supported for the input types")]
fn operators_panic_with_the_message_of_numpy() {
    let _ = NdArray::from_elem(1.5f64) << 2;
}

#[test]
#[should_panic(expected = "Cannot cast ufunc 'bitwise_or' output from dtype('int64') to \
                           dtype('uint8') with casting rule 'same_kind'")]
fn assigning_operators_do_not_change_the_kind() {
    let mut a = NdArray::from_elem(1u8);
    a |= NdArray::from_elem(1i64);
}

#[test]
fn functions_have_their_aliases() {
    let a = NdArray::from_elem(-3i8);
    assert_eq!(np::bitwise_count(&a).unwrap().item::<u8>().unwrap(), 2);
    assert_eq!(np::bitwise_not(&a).unwrap().item::<i8>().unwrap(), 2);
    assert_eq!(np::pow(&a, 3).unwrap().item::<i8>().unwrap(), -27);
}

/// Small enough for Miri: whole blocks and the rest of a power, in place, strided, and with
/// an exponent for each element.
#[test]
fn powers_in_blocks() {
    let numbers: Vec<i32> = (0..150).map(|i| i * 77_777 - 5_000_000).collect();
    let want: Vec<i32> = numbers.iter().map(|x| x.wrapping_pow(11)).collect();
    let a = NdArray::from_vec(numbers.clone());
    assert_eq!(np::power(&a, 11).unwrap().to_vec::<i32>().unwrap(), want);
    assert_eq!(
        np::power(&a, np::bitwise_or(&a, -1).unwrap()).unwrap_err().to_string(),
        "Integers to negative integer powers are not allowed."
    );
    let elevens = NdArray::from_vec(vec![11i32; 150]);
    assert_eq!(np::power(&a, &elevens).unwrap().to_vec::<i32>().unwrap(), want);
    a.pow_assign(11).unwrap();
    assert_eq!(a.to_vec::<i32>().unwrap(), want);
    let b = NdArray::from_vec(numbers).reshape((75, 2)).unwrap().t();
    let columns: Vec<i32> = (0..150).map(|i| want[i % 75 * 2 + i / 75]).collect();
    assert_eq!(b.pow(11).unwrap().to_vec::<i32>().unwrap(), columns);
}
