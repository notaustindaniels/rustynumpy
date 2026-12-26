//! Division, remainder, sign, absolute value and other arithmetic on numbers, against
//! `tools/golden/gen_arith.py`, `gen_arith_levels.py` and `gen_arith_random.py`.

use rustynumpy_core::NdArray;
use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::loops::kernel::{CpuLevel, cpu_level};
use rustynumpy_core::ufunc::{UFunc, UFuncOpts, table};
use rustynumpy_testkit::{Arg, Case, Replay, Value, golden};

#[path = "arith/kernels.rs"]
mod kernels;
#[path = "arith/speed.rs"]
mod speed;

fn ufunc(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|u| u.name() == name).expect("a ufunc of the table")
}

fn call(case: &Case) -> Result<Value> {
    let ufunc = ufunc(case.op());
    let mut opts = UFuncOpts {
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: case.kwarg_or("order", Order::K, Arg::order),
        mask: case.opt_kwarg("where").map(Arg::array),
        ..Default::default()
    };
    if let Some(out) = case.opt_kwarg("out") {
        opts.out = match out.is_array() {
            true => [Some(out.array())].into_iter().collect(),
            false => out.items().into_iter().map(Arg::opt_array).collect(),
        };
    }
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    if let Some(dtype) = case.opt_kwarg("dtype") {
        opts.signature = ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()))?;
    }
    let mut out = ufunc.call_with(&inputs, &opts)?;
    Ok(match out.len() {
        1 => out.pop().unwrap().into(),
        _ => Value::Tuple(out.into_iter().map(Value::from).collect()),
    })
}

#[test]
fn calls() {
    golden!("arith_calls").layout().run(call);
}

/// Expected values for this CPU: `<prefix>_base`, `<prefix>_v3` or `<prefix>_v4`. Rounding of
/// complex products depends on the CPU and the memory layout.
fn for_this_cpu(prefix: &str) -> Replay<'static> {
    let level = match cpu_level() {
        CpuLevel::V4 => "v4",
        CpuLevel::V3 => "v3",
        _ => "base",
    };
    Replay::new(env!("CARGO_MANIFEST_DIR"), &format!("{prefix}_{level}")).layout()
}

#[test]
fn complex_numbers_at_this_cpu_level() {
    for_this_cpu("arith").run(call);
}

/// With a warning for every floating point error.
#[test]
fn random_calls() {
    let state = ErrState::default().with_mode(errstate::ALL, ErrMode::Warn);
    for_this_cpu("arith_random").run(|case| errstate::with(state.clone(), || call(case)));
}

/// Calls that go through copies, buffers and reversed axes, small enough for Miri. The numbers
/// are small integers, so that rounding plays no role.
#[test]
fn reversed_and_overlapping_operands() {
    type C = num_complex::Complex32;
    const PART: isize = size_of::<C>() as isize;
    let numbers = |n: usize| (0..n).map(|i| C::new(i as f32, 1.0)).collect::<Vec<_>>();
    let square = |z: C| C::new(z.re * z.re - 1.0, 2.0 * z.re);
    let run = |a: &NdArray, out: Option<&NdArray>| {
        let opts =
            UFuncOpts { out: out.cloned().map(Some).into_iter().collect(), ..Default::default() };
        ufunc("square").call_with(&[a.into()], &opts).unwrap().pop().unwrap()
    };
    let view = |a: &NdArray, first: isize, shape: &[usize], strides: &[isize]| {
        let strides = strides.iter().map(|s| s * PART).collect();
        a.view_layout(first * PART, shape.iter().copied().collect(), strides).unwrap()
    };

    // Short axes that run in opposite directions.
    let a = NdArray::from_vec(numbers(12));
    let out = run(&view(&a, 2, &[4, 3], &[3, -1]), None);
    let expected: Vec<C> =
        (0..12).map(|i| square(C::new((i / 3 * 3 + 2 - i % 3) as f32, 1.0))).collect();
    assert_eq!(out.to_vec::<C>().unwrap(), expected);

    // The output overlaps with the input, and both are reversed.
    let a = NdArray::from_vec(numbers(12));
    run(&view(&a, 10, &[10], &[-1]), Some(&view(&a, 9, &[10], &[-1])));
    let mut expected = numbers(12);
    (0..10).for_each(|i| expected[i] = square(C::new(i as f32 + 1.0, 1.0)));
    assert_eq!(a.to_vec::<C>().unwrap(), expected);

    // One number in place.
    let a = NdArray::from_vec(vec![C::new(3.0, 1.0)]);
    run(&a, Some(&a));
    assert_eq!(a.to_vec::<C>().unwrap(), [C::new(8.0, 6.0)]);
}
