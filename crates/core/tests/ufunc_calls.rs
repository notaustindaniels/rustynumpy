//! Elementwise calls of ufuncs, against `tools/golden/gen_ufunc_{calls,objects,random,fused}.py`.

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create::zeros;
use rustynumpy_core::dtype::{DType, DTypeClass, TypeArg, TypeNum};
use rustynumpy_core::error::{ErrorKind, Result};
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::loops::kernel::{CpuLevel, cpu_level};
use rustynumpy_core::ufunc::{
    DTypeArg, DTypeSignature, LoopCtx, LoopDef, ResolveOpts, UFunc, UFuncOpts, table,
};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

/// `signature=` in any of its forms, or `dtype=`.
fn signature(ufunc: &UFunc, case: &Case) -> Result<DTypeSignature> {
    if let Some(dtype) = case.opt_kwarg("dtype") {
        return ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()));
    }
    let Some(arg) = case.opt_kwarg("signature") else { return Ok(DTypeSignature::new()) };
    if let Value::Str(text) = arg.value() {
        let text: String = text.iter().map(|c| char::from_u32(*c).unwrap()).collect();
        return ufunc.signature_from_str(&text);
    }
    let items: Vec<Option<TypeArg>> =
        arg.items().into_iter().map(|a| a.opt_dtype().map(TypeArg::Instance)).collect();
    ufunc.signature_from_tuple(&items)
}

fn options(ufunc: &UFunc, case: &Case) -> Result<UFuncOpts> {
    // All arguments have to be read, even if the signature turns out to be wrong.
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
    opts.signature = signature(ufunc, case)?;
    Ok(opts)
}

fn call(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    let mut out = ufunc.call_with(&inputs, &options(ufunc, case)?)?;
    Ok(match out.len() {
        1 => out.pop().unwrap().into(),
        _ => Value::Tuple(out.into_iter().map(Value::from).collect()),
    })
}

fn small_buffer(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let state = ErrState { bufsize: 16, ..errstate::current()? };
    errstate::with(state, || call(ufunc, case))
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("ufunc_objects").run(|case| match case.op().split_once(' ') {
        Some(("resolve", op)) => resolve(ufunc(op), case),
        Some((op, _)) => small_buffer(ufunc(op), case),
        None => call(ufunc(case.op()), case),
    });
}

#[test]
fn overlapping_operands() {
    golden!("ufunc_overlap").layout().run(|case| call(ufunc(case.op()), case));
}

fn ufunc(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|u| u.name() == name).expect("a ufunc of the table")
}

/// A type or dtype in the tuple given to `resolve_dtypes`.
fn dtype_arg(arg: Arg) -> DTypeArg {
    match arg.value() {
        Value::None => DTypeArg::Missing,
        Value::DType(d) => DTypeArg::Dtype(d),
        Value::Type { name, .. } => DTypeArg::Number(match &name[..] {
            "int" => DTypeClass::PyInt,
            "float" => DTypeClass::PyFloat,
            _ => DTypeClass::PyComplex,
        }),
        other => panic!("not a dtype but {}", other.type_name()),
    }
}

fn resolve(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let args: Vec<DTypeArg> = case.arg(0).items().into_iter().map(dtype_arg).collect();
    let casting = case.kwarg_or("casting", Casting::SameKind, Arg::casting);
    let reduction = case.kwarg_or("reduction", false, Arg::bool);
    let opts = ResolveOpts { signature: signature(ufunc, case)?, casting, reduction };
    let dtypes = ufunc.resolve_dtypes(&args, &opts)?;
    Ok(Value::Tuple(dtypes.into_iter().map(Value::from).collect()))
}

#[test]
fn resolved_dtypes() {
    golden!("ufunc_resolve").run(|case| {
        if case.op() == "types" {
            let types = ufunc(&case.arg(0).str()).types();
            return Ok(Value::List(types.into_iter().map(Value::from).collect()));
        }
        resolve(ufunc(case.op()), case)
    });
}

#[test]
fn random_resolved_dtypes() {
    golden!("ufunc_resolve_random").run(|case| resolve(ufunc(case.op()), case));
}

#[test]
fn calls() {
    golden!("ufunc_calls").layout().run(|case| match case.op() {
        "add" => call(&table::ADD, case),
        "subtract" => call(&table::SUBTRACT, case),
        "multiply" => call(&table::MULTIPLY, case),
        "add small buffer" => small_buffer(&table::ADD, case),
        "multiply small buffer" => small_buffer(&table::MULTIPLY, case),
        other => unknown(other),
    });
}

/// The type resolver may settle on dtypes of other classes than those that led to the loop.
/// The kernel has to be the one for the dtypes.
fn settled(part: &str) {
    golden!("ufunc_settled").layout().filter(part).run(|case| {
        let (_, name) = case.op().split_once(' ').unwrap();
        call(ufunc(name), case)
    });
}

#[test]
#[ignore = "late: needs W-datetime"]
fn settled_on_other_numbers() {
    settled("numbers");
}

#[test]
#[ignore = "late: needs W-datetime"]
fn settled_without_a_loop() {
    settled("strings");
}

/// Asking for the dtypes is no error, but preparing the kernel is.
#[test]
#[ignore = "late: needs W-datetime"]
fn no_loop_to_prepare() {
    let equal = &table::EQUAL;
    let operands = [DType::bytes(5).into(), DType::bytes(5).into(), DTypeArg::Missing];
    let opts = ResolveOpts {
        signature: equal.signature_from_str("MM->?").unwrap(),
        casting: Casting::Unsafe,
        reduction: false,
    };
    let mut found = equal.resolve_loop(&operands, &opts).unwrap();
    assert_eq!(found.dtypes(), [DType::bytes(5), DType::bytes(5), DType::BOOL]);
    let e = found.get_strided_loop(equal, None).unwrap_err();
    let wanted = "ufunc 'equal' did not contain a loop with signature matching types \
                  (dtype('S5'), dtype('S5')) -> dtype('bool')";
    assert_eq!(e.message(), wanted);
}

/// The type resolver may also settle on dtypes without a loop. That is an error if there are
/// elements to run it on, but not before the shapes have been looked at.
///
/// The results are those of `np.greater(a, b, signature="MM->?", casting="unsafe")` for
/// strings. Here a loop for structures leads to the type resolver.
#[test]
fn no_kernel_for_the_settled_dtypes() {
    unsafe fn wrong(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
        panic!("not the kernel for these dtypes")
    }
    let greater = &table::GREATER;
    let types = [TypeNum::Void, TypeNum::Void, TypeNum::Bool].map(DTypeClass::from);
    greater.register_loop(TypeNum::Void.into(), LoopDef::new(types, wrong)).unwrap();
    let strings = |shape: &[usize]| zeros(shape, DType::bytes(5)).unwrap();
    let call = |a: NdArray, b: NdArray, out: Option<NdArray>, mask: Option<NdArray>| {
        let opts = UFuncOpts {
            signature: greater.signature_from_str("VV->?").unwrap(),
            casting: Casting::Unsafe,
            out: out.into_iter().map(Some).collect(),
            mask,
            ..UFuncOpts::default()
        };
        greater.call_with(&[a.into(), b.into()], &opts).map(|out| out[0].clone())
    };
    let shapes = |a: &[usize], b: &[usize]| call(strings(a), strings(b), None, None);
    let missing = |result: Result<NdArray>| {
        let e = result.unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UFuncNoLoop);
        assert_eq!(
            e.message(),
            "ufunc 'greater' did not contain a loop with signature matching types \
             (dtype('S5'), dtype('S5')) -> dtype('bool')"
        );
    };
    missing(shapes(&[5], &[5]));
    missing(shapes(&[], &[]));
    missing(shapes(&[2, 3], &[3]));
    missing(call(strings(&[5]), strings(&[5]), None, Some(zeros(5, DType::BOOL).unwrap())));
    missing(call(strings(&[3]), strings(&[3]), Some(zeros(3, DType::F32).unwrap()), None));

    let e = shapes(&[2], &[3]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Value);
    assert_eq!(e.message(), "operands could not be broadcast together with shapes (2,) (3,) ");

    for (a, b, shape) in [(&[0][..], &[0][..], &[0][..]), (&[0, 1], &[3], &[0, 3])] {
        let out = shapes(a, b).unwrap();
        assert_eq!((out.shape(), out.dtype()), (shape, &DType::BOOL));
    }
    for t in [DType::BOOL, DType::F32] {
        let out = call(strings(&[0]), strings(&[0]), Some(zeros(0, t.clone()).unwrap()), None);
        assert_eq!(out.unwrap().dtype(), &t);
    }
}

/// Op names are `<ufunc> <buffer size> <errstate>`.
#[test]
fn random_calls() {
    golden!("ufunc_random").layout().run(|case| {
        let words: Vec<&str> = case.op().split(' ').collect();
        let mode = match words[2] {
            "warn" => ErrMode::Warn,
            "raise" => ErrMode::Raise,
            _ => ErrMode::Ignore,
        };
        let state = ErrState { bufsize: words[1].parse().unwrap(), ..errstate::current()? };
        let state = state.with_mode(errstate::ALL, mode);
        let ufunc = ufunc(words[0]);
        let plain = ["where", "casting", "order", "dtype", "signature"];
        let plain = !plain.iter().any(|name| case.has_kwarg(name));
        errstate::with(state, || {
            // The ways to call without options have a path of their own.
            if !plain {
                return call(ufunc, case);
            }
            let inputs = || [case.arg(0).operand(), case.arg(1).operand()];
            match case.opt_kwarg("out") {
                Some(out) => {
                    let out = out.array();
                    ufunc.call_into(inputs(), &out)?;
                    Ok(out.into())
                }
                None => Ok(ufunc.call(inputs())?.into()),
            }
        })
    });
}

/// The bits of complex products depend on the CPU.
#[test]
fn fused_products() {
    if cpu_level() < CpuLevel::V3 {
        return;
    }
    golden!("ufunc_fused").layout().run(|case| match case.op() {
        "buffer 16" => small_buffer(&table::MULTIPLY, case),
        _ => call(&table::MULTIPLY, case),
    });
}
