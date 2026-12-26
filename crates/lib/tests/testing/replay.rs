//! Calls of the checks with the arguments of recorded cases.

use rustynumpy_core::create::asarray;
use rustynumpy_core::object::{CmpOp, ObjectRef};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{Error, ErrorKind, NdArray, Operand, Result, bail};
use rustynumpy_lib::testing::*;
use rustynumpy_testkit::{Arg, Case, Value, unknown};

pub fn item(value: Value) -> Item {
    let text = |v: Vec<u32>| v.into_iter().map(|c| char::from_u32(c).unwrap()).collect();
    match value {
        Value::None => Item::None,
        Value::Bool(v) => Item::Bool(v),
        Value::Int(v) => Item::Int(PyInt::from(v)),
        Value::Float(v) => Item::Float(v),
        Value::Complex(v) => Item::Complex(v),
        Value::Str(v) => Item::Str(text(v)),
        Value::Bytes(v) => Item::Bytes(v),
        Value::Array(v) => Item::Array(v),
        Value::NpScalar(v) => v.to_scalar().unwrap().into(),
        Value::Tuple(v) => Item::Tuple(v.into_iter().map(item).collect()),
        Value::List(v) => Item::List(v.into_iter().map(item).collect()),
        Value::Dict(v) => Item::dict(v.into_iter().map(|(k, v)| (item(k), item(v)))),
        Value::DType(v) => Item::DType(v),
        other => panic!("a {} is no item", other.type_name()),
    }
}

/// An argument that `np.asanyarray` converts.
fn array(arg: Arg) -> NdArray {
    fn is_simple(value: &Value) -> bool {
        match value {
            Value::None => false,
            Value::Int(v) => i64::try_from(v).is_ok() || u64::try_from(v).is_ok(),
            Value::List(v) | Value::Tuple(v) => v.iter().all(is_simple),
            _ => true,
        }
    }
    match arg.value() {
        Value::None => asarray(ObjectRef::NONE).unwrap(),
        Value::Int(v) if !is_simple(&Value::Int(v.clone())) => asarray(PyInt::from(v)).unwrap(),
        _ => arg.array_like(),
    }
}

fn operand(arg: Arg) -> Operand {
    match arg.value() {
        Value::Bool(v) => v.into(),
        _ => arg.operand(),
    }
}

fn text(case: &Case, name: &str) -> String {
    case.kwarg_or(name, String::new(), Arg::str)
}
fn flag(case: &Case, name: &str, default: bool) -> bool {
    case.kwarg_or(name, default, Arg::bool)
}
fn names(case: &Case) -> Option<Vec<String>> {
    let names = |arg: Arg| arg.items().into_iter().map(Arg::str).collect();
    case.opt_kwarg("names").map(names)
}
fn precision(case: &Case, default: isize) -> Option<isize> {
    case.kwarg_or("precision", Some(default), Arg::opt_isize)
}

fn equal_opts(case: &Case) -> EqualOpts {
    EqualOpts {
        err_msg: text(case, "err_msg"),
        verbose: flag(case, "verbose", true),
        strict: flag(case, "strict", false),
        ..Default::default()
    }
}

/// The comparisons of the generator.
fn compare(name: &str) -> impl FnMut(&NdArray, &NdArray) -> Result<NdArray> {
    move |x, y| {
        let compare = |op| x.rich_compare(&y.into(), op);
        match name {
            "equal" => compare(CmpOp::Eq),
            "less" => compare(CmpOp::Lt),
            "greater_equal" => compare(CmpOp::Ge),
            "all" => compare(CmpOp::Eq)?.all(None),
            "value" => bail!(Value, "not this value"),
            "empty" => bail!(Value, ""),
            "linalg" => bail!(LinAlg, "singular"),
            "type" => bail!(Type, "not this type"),
            "index" => bail!(Index, "not this index"),
            _ => panic!("unknown comparison {name}"),
        }
    }
}

pub fn replay(case: &Case) -> Result<Value> {
    let items = || (item(case.arg(0).value()), item(case.arg(1).value()));
    let arrays = || (array(case.arg(0)), array(case.arg(1)));
    let result: Result<()> = match case.op() {
        "assert_" => check_(case.arg(0).bool(), case.arg(1).str()),
        "build_err_msg" => {
            let default = BuildErrMsgOpts::default();
            let opts = BuildErrMsgOpts {
                header: case.kwarg_or("header", default.header, Arg::str),
                verbose: flag(case, "verbose", true),
                names: names(case).unwrap_or(default.names),
                precision: precision(case, 8),
                ..Default::default()
            };
            let items = case.arg(0).items().into_iter().map(|arg| item(arg.value()));
            return Ok(build_err_msg_with(items, &case.arg(1).str(), &opts)?.into());
        }
        "print_assert_equal" => check_print_equal(
            &case.arg(0).str(),
            item(case.arg(1).value()),
            item(case.arg(2).value()),
        ),
        "assert_equal" => {
            let (x, y) = items();
            check_equal_with(x, y, &equal_opts(case))
        }
        "assert_almost_equal" => {
            let (x, y) = items();
            let opts = AlmostEqualOpts {
                decimal: case.kwarg_or("decimal", 7, Arg::i32),
                err_msg: text(case, "err_msg"),
                verbose: flag(case, "verbose", true),
                ..Default::default()
            };
            check_almost_equal_with(x, y, &opts)
        }
        "assert_approx_equal" => {
            let (x, y) = items();
            let opts = ApproxEqualOpts {
                significant: case.kwarg_or("significant", 7, Arg::i32),
                err_msg: text(case, "err_msg"),
                verbose: flag(case, "verbose", true),
                ..Default::default()
            };
            check_approx_equal_with(x, y, &opts)
        }
        "assert_string_equal" => {
            let (x, y) = items();
            check_string_equal(x, y)
        }
        "assert_array_equal" => {
            let (x, y) = arrays();
            check_array_equal_with(x, y, &equal_opts(case))
        }
        "assert_array_less" => {
            let (x, y) = arrays();
            check_array_less_with(x, y, &equal_opts(case))
        }
        "assert_array_almost_equal" => {
            let (x, y) = arrays();
            let opts = ArrayAlmostEqualOpts {
                decimal: case.kwarg_or("decimal", 6, Arg::i32),
                err_msg: text(case, "err_msg"),
                verbose: flag(case, "verbose", true),
                ..Default::default()
            };
            check_array_almost_equal_with(x, y, &opts)
        }
        "assert_allclose" => {
            let (x, y) = arrays();
            let default = AllcloseOpts::default();
            let opts = AllcloseOpts {
                rtol: case.kwarg_or("rtol", default.rtol, operand),
                atol: case.kwarg_or("atol", default.atol, operand),
                equal_nan: flag(case, "equal_nan", true),
                err_msg: text(case, "err_msg"),
                verbose: flag(case, "verbose", true),
                strict: flag(case, "strict", false),
                ..Default::default()
            };
            check_allclose_with(x, y, &opts)
        }
        "assert_array_compare" => {
            let (x, y) = (array(case.arg(1)), array(case.arg(2)));
            let default = ArrayCompareOpts::default();
            let names = names(case).map(|names| names.try_into().unwrap());
            let opts = ArrayCompareOpts {
                err_msg: text(case, "err_msg"),
                verbose: flag(case, "verbose", true),
                header: text(case, "header"),
                precision: precision(case, 6),
                equal_nan: flag(case, "equal_nan", true),
                equal_inf: flag(case, "equal_inf", true),
                strict: flag(case, "strict", false),
                names: names.unwrap_or(default.names),
                ..Default::default()
            };
            check_array_compare_with(compare(&case.arg(0).str()), x, y, &opts)
        }
        "assert_array_almost_equal_nulp" => {
            let (x, y) = arrays();
            check_array_almost_equal_nulp(x, y, operand(case.arg(2)))
        }
        "assert_array_max_ulp" => {
            let (x, y) = arrays();
            let opts = ArrayMaxUlpOpts {
                maxulp: case.kwarg_or("maxulp", 1.into(), operand),
                dtype: case.opt_kwarg("dtype").and_then(Arg::opt_dtype),
                ..Default::default()
            };
            return Ok(check_array_max_ulp_with(x, y, &opts)?.into());
        }
        "nulp_diff" => {
            let (x, y) = arrays();
            let dtype = case.opt_kwarg("dtype").and_then(Arg::opt_dtype);
            return Ok(nulp_diff_dtype(x, y, dtype)?.into());
        }
        op => return unknown(op),
    };
    let without_cause = |e: Error| {
        // A failed check is one of three exceptions; all others come from the comparison.
        assert!(
            e.kind() != ErrorKind::Assertion || !e.message().is_empty() || case.op() == "assert_"
        );
        e
    };
    result.map(Value::from).map_err(without_cause)
}
