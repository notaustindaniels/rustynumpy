//! Runs the recorded calls.

use std::io::{Cursor, Seek, SeekFrom};

use num_bigint::BigInt;
use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::raw::*;
use rustynumpy_core::{DType, Result, c128};
use rustynumpy_testkit::{Arg, Case, Outcome, Value, unknown};

/// The argument as an array or as the list or number that it is.
fn value(arg: Arg) -> Nested {
    if arg.is_array() {
        Nested::Array(arg.array())
    } else if let Value::List(items) = arg.value()
        && let Some(texts) = items.iter().map(text).collect::<Option<Vec<_>>>()
        && !texts.is_empty()
    {
        texts.into_nested()
    } else if let Some(v) = big(&arg.value()) {
        v
    } else if arg.is_numpy_scalar() {
        Nested::Scalars(arg.array_like())
    } else {
        Nested::Values(arg.array_like())
    }
}

/// Integers of which at least one is too large for every dtype, alone or in a list.
fn big(v: &Value) -> Option<Nested> {
    let int = |v: &Value| match v {
        Value::Int(i) => Some(i.clone()),
        _ => None,
    };
    let is_big = |i: &BigInt| i64::try_from(i).is_err() && u64::try_from(i).is_err();
    if let Value::List(items) = v {
        let items: Vec<BigInt> = items.iter().map(int).collect::<Option<_>>()?;
        let nested = || items.iter().map(|i| PyInt::from(i.clone()).into_nested()).collect();
        return items.iter().any(is_big).then(|| Nested::List(nested()));
    }
    int(v).filter(is_big).map(|i| PyInt::from(i).into_nested())
}

fn text(v: &Value) -> Option<String> {
    match v {
        Value::Str(s) => s.iter().map(|&c| char::from_u32(c)).collect(),
        _ => None,
    }
}

fn axis(case: &Case) -> Option<isize> {
    case.kwarg_or("axis", None, Arg::opt_isize)
}

fn bincount_of(case: &Case) -> Result<Outcome> {
    let weights = case.opt_arg(1).or(case.opt_kwarg("weights")).and_then(Arg::opt_array);
    let minlength = case.kwarg_or("minlength", 0, Arg::isize);
    let opts = BincountOpts { weights, minlength, ..Default::default() };
    Ok(bincount_with(value(case.arg(0)), &opts)?.into())
}

fn interpolate(case: &Case) -> Result<Outcome> {
    let end = |i, name| case.opt_arg(i).or(case.opt_kwarg(name)).and_then(|v| v.opt(Arg::c128));
    let (left, right): (Option<c128>, Option<c128>) = (end(3, "left"), end(4, "right"));
    let (x, xp, fp) = (value(case.arg(0)), value(case.arg(1)), value(case.arg(2)));
    if case.op() == "interp_complex" {
        return Ok(interp_complex(x, xp, fp, left, right)?.into());
    }
    let period = case.kwarg_or("period", None, Arg::opt_f64);
    let opts = InterpOpts { left, right, period, ..Default::default() };
    Ok(interp_with(x, xp, fp, &opts)?.into())
}

fn dtype(arg: Option<Arg>) -> Option<DType> {
    arg.map(Arg::dtype)
}

pub fn answer(case: &Case) -> Result<Outcome> {
    let count = || case.kwarg_or("count", -1, Arg::isize);
    let sep = || case.kwarg_or("sep", String::new(), Arg::str);
    Ok(match case.op().split(" (").next().unwrap() {
        "packbits" => {
            let a = value(case.arg(0));
            let bitorder = case.kwarg_or("bitorder", "big".into(), Arg::str).parse()?;
            let opts = PackbitsOpts { axis: axis(case), bitorder, ..Default::default() };
            packbits_with(a, &opts)?.into()
        }
        "unpackbits" => {
            let a = value(case.arg(0));
            let bitorder = case.kwarg_or("bitorder", "big".into(), Arg::str);
            let bitorder = BitOrder::parse_for_unpackbits(&bitorder)?;
            let count = case.kwarg_or("count", None, Arg::opt_isize);
            let opts = UnpackbitsOpts { axis: axis(case), count, bitorder, ..Default::default() };
            unpackbits_with(a, &opts)?.into()
        }
        "bincount" => bincount_of(case)?,
        "digitize" => {
            let right = case.opt_arg(2).or(case.opt_kwarg("right")).is_some_and(Arg::bool);
            digitize(value(case.arg(0)), value(case.arg(1)), right)?.into()
        }
        "monotonicity" => Value::int(monotonicity(value(case.arg(0)))?),
        "base_repr" => {
            let base = case.opt_arg(1).or(case.opt_kwarg("base")).map_or(2, Arg::i64);
            let padding = case.kwarg_or("padding", 0, Arg::i64);
            let opts = BaseReprOpts { base, padding, ..Default::default() };
            base_repr_with(PyInt::from(case.arg(0).bigint()), &opts)?.into()
        }
        "binary_repr" => {
            let width = case.opt_arg(1).or(case.opt_kwarg("width")).and_then(|w| w.opt(Arg::i64));
            binary_repr(PyInt::from(case.arg(0).bigint()), width)?.into()
        }
        "interp" | "interp_complex" => interpolate(case)?,
        "frombuffer" => {
            let opts = FrombufferOpts {
                dtype: dtype(case.opt_arg(1)),
                count: count(),
                offset: case.kwarg_or("offset", 0, Arg::isize),
                ..Default::default()
            };
            if case.arg(0).is_array() {
                frombuffer_with(case.arg(0).array(), &opts)?.into()
            } else {
                // Python's `bytes` cannot be written to.
                let bytes: std::sync::Arc<[u8]> = case.arg(0).bytes().into();
                frombuffer_with(bytes, &opts)?.into()
            }
        }
        "fromstring" => {
            let text = match case.arg(0).value() {
                Value::Bytes(b) => b,
                _ => case.arg(0).str().into_bytes(),
            };
            let opts = FromstringOpts {
                dtype: dtype(case.opt_arg(1)),
                count: count(),
                sep: sep(),
                ..Default::default()
            };
            fromstring_with(text, &opts)?.into()
        }
        "fromfile" => {
            let mut file = Cursor::new(case.arg(0).bytes());
            file.seek(SeekFrom::Start(case.opt_arg(1).map_or(0, Arg::u64))).unwrap();
            let opts = FromfileOpts {
                dtype: dtype(case.opt_kwarg("dtype")),
                count: count(),
                sep: sep(),
                offset: case.kwarg_or("offset", 0, Arg::i64),
                ..Default::default()
            };
            let a = fromfile_from(&mut file, &opts)?;
            (a, Value::int(file.position())).into()
        }
        "tofile" => {
            let text =
                |i, name| case.opt_arg(i).or(case.opt_kwarg(name)).map_or(String::new(), Arg::str);
            let (sep, format) = (text(1, "sep"), text(2, "format"));
            let opts = TofileOpts { sep, format, ..Default::default() };
            let mut file = Vec::new();
            case.arg(0).array().tofile_to(&mut file, &opts)?;
            Value::Bytes(file)
        }
        op => return unknown(op),
    })
}
