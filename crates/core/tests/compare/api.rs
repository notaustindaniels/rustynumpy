//! Python integers, the operators and `clip`.

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::compare::{Bound, ClipBounds, ClipOpts, clip_with};
use rustynumpy_core::dtype::{DType, TypeArg};
use rustynumpy_core::error::Result;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use super::reductions::{accumulate, reduce};
use super::{call, ufunc};

fn operator(name: &str) -> Option<CmpOp> {
    Some(match name {
        "==" => CmpOp::Eq,
        "!=" => CmpOp::Ne,
        "<" => CmpOp::Lt,
        "<=" => CmpOp::Le,
        ">" => CmpOp::Gt,
        ">=" => CmpOp::Ge,
        _ => return None,
    })
}

fn bound(arg: Option<Arg>) -> Bound {
    match arg {
        None => Bound::Missing,
        Some(arg) if arg.is_none() => Bound::None,
        Some(arg) => Bound::Value(arg.operand()),
    }
}

fn clip_options(case: &Case) -> ClipOpts {
    ClipOpts {
        out: case.opt_kwarg("out").and_then(Arg::opt_array),
        where_: case.opt_kwarg("where").map(Arg::array),
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: case.kwarg_or("order", Order::K, Arg::order),
        dtype: case.opt_kwarg("dtype").map(|d| TypeArg::Instance(d.dtype())),
        ..Default::default()
    }
}

/// `np.clip(a, ...)`
fn clip(case: &Case) -> Result<Value> {
    let either = |i: usize, name: &str| bound(case.opt_arg(i).or(case.opt_kwarg(name)));
    let bounds = ClipBounds {
        a_min: either(1, "a_min"),
        a_max: either(2, "a_max"),
        min: bound(case.opt_kwarg("min")),
        max: bound(case.opt_kwarg("max")),
        ..Default::default()
    };
    let a = case.arg(0);
    let numbers = matches!(a.value(), Value::List(_));
    let a: Operand = if numbers { a.array_like().into() } else { a.operand() };
    Ok(clip_with(a, &bounds, &clip_options(case))?.into())
}

/// `a.clip(...)`
fn clip_method(case: &Case) -> Result<Value> {
    let either = |i: usize, name: &str| match (case.opt_arg(i), case.opt_kwarg(name)) {
        (Some(_), Some(_)) => None,
        (positional, named) => Some(bound(positional.or(named))),
    };
    let (min, max) = (either(1, "min"), either(2, "max"));
    let opts = clip_options(case);
    match (min, max) {
        (Some(min), Some(max)) => Ok(case.arg(0).array().clip_with(min, max, &opts)?.into()),
        // Rust has no way to give an argument twice.
        _ => unreachable!("the generator leaves these calls out"),
    }
}

pub fn replay(name: &str, case: &Case) -> Result<Value> {
    if let Some(op) = operator(name) {
        return Ok(case.arg(0).array().rich_compare(&case.arg(1).operand(), op)?.into());
    }
    match (name, ufunc(name)) {
        ("clip", _) => clip(case),
        ("a.clip", _) => clip_method(case),
        (_, Some(ufunc)) => call(ufunc, case),
        _ => unknown(case.op()),
    }
}

#[test]
fn numbers_operators_and_clip() {
    golden!("compare_api").layout().run(|case| replay(case.op(), case));
}

fn late(part: &str) {
    let name = |case: &Case| case.op().split_once(' ').expect("a prefix").1.to_owned();
    golden!("compare_late").layout().filter(part).run(|case| replay(&name(case), case));
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    late("object ");
}

#[test]
#[ignore = "late: needs W-strings"]
fn strings() {
    late("string ");
}

#[test]
#[ignore = "late: needs W-datetime"]
fn datetimes() {
    late("datetime ");
}

#[test]
fn clip_without_bounds() {
    late("positive ");
}

/// The conversions that make calls from Rust convenient.
#[test]
fn rust_interface() {
    use rustynumpy_core::array::NdArray;
    use rustynumpy_core::compare::clip;
    use rustynumpy_core::ufunc::table;
    let a = NdArray::from_vec(vec![1i32, 5, 9]);
    assert_eq!(clip(&a, 2, 6).unwrap().to_vec::<i32>().unwrap(), [2, 5, 6]);
    assert_eq!(a.clip(Bound::None, 6).unwrap().to_vec::<i32>().unwrap(), [1, 5, 6]);
    let six = WeakScalar::Int(6.into());
    assert_eq!(a.clip(six, Bound::Missing).unwrap().to_vec::<i32>().unwrap(), [6, 6, 9]);
    assert_eq!(a.lt(5).unwrap().to_vec::<bool>().unwrap(), [true, false, false]);
    let signature = table::CLIP.signature_from_str("fff->f").unwrap();
    let mut opts = ClipOpts { signature, casting: Casting::Unsafe, ..Default::default() };
    assert_eq!(a.clip_with(2, 6, &opts).unwrap().to_vec::<f32>().unwrap(), [2.0, 5.0, 6.0]);
    let text = a.clip_with(2, Bound::None, &opts).unwrap_err().to_string();
    assert!(
        text.contains("a type-tuple must be specified of length 3 for ufunc 'maximum'"),
        "{text}"
    );
    opts.dtype = Some(TypeArg::Instance(DType::F32));
    let text = a.clip_with(2, 6, &opts).unwrap_err().to_string();
    assert!(text.contains("cannot specify both 'signature' and 'dtype'"), "{text}");
    // `None` stands for `NotImplemented`.
    let void = NdArray::zeros(3, "V2").unwrap();
    assert!(a.try_rich_compare(&(&void).into(), CmpOp::Eq).unwrap().is_none());
    let text = a.eq(&void).unwrap_err().to_string();
    assert!(text.contains("Cannot compare structured or void to non-void arrays."), "{text}");
}

/// Without golden files, for Miri: all kinds of loops on a few unaligned and reversed
/// elements.
#[test]
fn a_few_elements() {
    use rustynumpy_core::array::NdArray;
    use rustynumpy_core::ufunc::{UFunc, table};
    let bytes = NdArray::from_vec((0..67u8).map(|i| i / 7).collect::<Vec<u8>>());
    for dtype in ["?", "i1", "u2", ">i4", "i8", "u8", "f2", "f4", "f8", "c8", "c16", "V3", "u1,f4"]
    {
        let dtype = DType::from_text(dtype, false).unwrap();
        let z = dtype.itemsize();
        let bytes =
            if z == 1 { bytes.gt(3).unwrap().view_dtype("u1").unwrap() } else { bytes.clone() };
        let part = |x: &NdArray, start: usize, n: usize, step: isize| {
            let (n, step) = ([n].into_iter().collect(), [step].into_iter().collect());
            x.view_layout(start as isize, n, step).unwrap()
        };
        let x = part(&bytes, 1, 3 * z, 1).view_dtype(&dtype).unwrap();
        let reversed = part(&x, 2 * z, 3, -(z as isize));
        assert_eq!(x.eq(&x).unwrap().to_vec::<bool>().unwrap(), [true; 3], "{dtype:?}");
        assert!(reversed.ne(&x).unwrap().to_vec::<bool>().unwrap()[1..2] == [false]);
        if dtype.kind() == 'V' {
            continue;
        }
        let call = |ufunc: &UFunc| ufunc.call([(&x).into(), (&reversed).into()]).unwrap();
        let (min, max) = (call(&table::MINIMUM), call(&table::MAXIMUM));
        assert_eq!(min.le(&max).unwrap().to_vec::<bool>().unwrap(), [true; 3], "{dtype:?}");
        let clipped = x.clip(&min, &max).unwrap();
        assert_eq!(clipped.eq(&x).unwrap().to_vec::<bool>().unwrap(), [true; 3], "{dtype:?}");
        call(&table::LOGICAL_AND);
        for ufunc in [&table::MAXIMUM, &table::FMIN, &table::LOGICAL_AND, &table::LOGICAL_OR] {
            let results = [&x, &reversed].map(|x| reduce(ufunc, x).unwrap());
            assert!(results[0].eq(&results[1]).unwrap().to_vec::<bool>().unwrap()[0], "{dtype:?}");
        }
        let _ = x.lt(300);
        if z > 1 && dtype.is_native() {
            for x in [&x, &reversed] {
                let highest = accumulate(&table::FMAX, x).unwrap();
                assert_eq!(highest.ge(x).unwrap().to_vec::<bool>().unwrap(), [true; 3]);
            }
        }
    }
    // Subarrays, a broadcast operand, and an output that is one of the inputs.
    let dtype = DType::from_text("(2,3)u2,V5,(0,)i4", false).unwrap();
    let x = NdArray::zeros((2, 3), &dtype).unwrap();
    let (first, turned) = (
        x.view_layout(0, [3].into_iter().collect(), [17].into_iter().collect()).unwrap(),
        x.copy().unwrap(),
    );
    assert_eq!(turned.eq(&first).unwrap().to_vec::<bool>().unwrap(), [true; 6]);
    let v = NdArray::from_vec(vec![3.0f32, -1.0, f32::NAN, 9.0, 0.5]);
    let opts = ClipOpts { out: Some(v.clone()), ..Default::default() };
    v.clip_with(0, &v, &opts).unwrap();
    assert_eq!(v.to_vec::<f32>().unwrap()[..2], [3.0, -1.0]);
}
