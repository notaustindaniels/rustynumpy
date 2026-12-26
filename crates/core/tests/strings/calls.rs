//! Calls of the functions of both modules with recorded arguments.

use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_core::strings::fixed::{
    CodecOpts, ExpandtabsOpts, PadOpts, RangeOpts, ReplaceOpts, StrSlice, StringArg, StripOpts,
};
use rustynumpy_core::strings::{chararray as char, fixed};
use rustynumpy_core::{NdArray, Result, Scalar, create};
use rustynumpy_testkit::{Arg, Case, Value, unknown};

/// Argument `i`, which may also be given by name. `None` stands for a missing one.
pub fn argument<'a>(case: &'a Case, i: usize, name: &str) -> Option<Arg<'a>> {
    let arg = case.opt_arg(i).or_else(|| case.opt_kwarg(name))?;
    if arg.is_none() { None } else { Some(arg) }
}

/// An argument as the functions take it.
pub fn string_arg(arg: Arg) -> StringArg {
    match arg.value() {
        Value::Str(s) => scalar_text(Scalar::Str(s)),
        Value::Bytes(b) => scalar_text(Scalar::Bytes(b)),
        Value::Array(a) | Value::NpScalar(a) => a.into(),
        list @ Value::List(_) => StringArg::plain(create::asarray(nested(list)).unwrap()),
        _ => arg.operand().into(),
    }
}

fn scalar_text(text: Scalar) -> StringArg {
    let text = match text {
        Scalar::Str(s) if s.is_empty() => Scalar::Str(vec![0]),
        Scalar::Bytes(b) if b.is_empty() => Scalar::Bytes(vec![0]),
        text => text,
    };
    StringArg::plain(NdArray::from_scalar(&text))
}

/// A list as `create::array` takes it.
pub fn nested(value: Value) -> create::Nested {
    use create::{IntoArray, Nested};
    match value {
        Value::List(items) => Nested::List(items.into_iter().map(nested).collect()),
        Value::Str(s) => Nested::Values(NdArray::from_scalar(&Scalar::Str(s))),
        Value::Bytes(b) => Nested::Values(NdArray::from_scalar(&Scalar::Bytes(b))),
        Value::Array(a) => a.into_nested(),
        Value::NpScalar(a) => Nested::Scalars(a),
        Value::Bool(v) => v.into_nested(),
        Value::Int(v) => rustynumpy_core::pyint::PyInt::from(v).into_nested(),
        Value::Float(v) => WeakScalar::Float(v).into_nested(),
        Value::Complex(v) => WeakScalar::Complex(v).into_nested(),
        other => panic!("unexpected item {}", other.type_name()),
    }
}

fn text(case: &Case, i: usize, name: &str) -> StringArg {
    string_arg(argument(case, i, name).unwrap_or_else(|| panic!("argument {name} is missing")))
}

fn opt_text(case: &Case, i: usize, name: &str) -> Option<StringArg> {
    argument(case, i, name).map(string_arg)
}

fn number(case: &Case, i: usize, name: &str) -> Operand {
    opt_number(case, i, name).unwrap_or_else(|| panic!("argument {name} is missing"))
}

fn opt_number(case: &Case, i: usize, name: &str) -> Option<Operand> {
    argument(case, i, name).map(|arg| match arg.value() {
        Value::Str(_) | Value::Bytes(_) => arg.array_like().into(),
        list @ Value::List(_) => create::asarray(nested(list)).unwrap().into(),
        _ => arg.operand(),
    })
}

fn range(case: &Case) -> RangeOpts {
    let start = opt_number(case, 2, "start").unwrap_or(0.into());
    RangeOpts { start, end: opt_number(case, 3, "end"), ..Default::default() }
}

fn strip(case: &Case) -> StripOpts {
    StripOpts { chars: opt_text(case, 1, "chars"), ..Default::default() }
}

fn pad(case: &Case) -> PadOpts {
    let default = PadOpts::default();
    let fillchar = opt_text(case, 2, "fillchar").unwrap_or(default.fillchar.clone());
    PadOpts { fillchar, ..default }
}

fn codec(case: &Case) -> CodecOpts {
    CodecOpts {
        encoding: opt_text(case, 1, "encoding"),
        errors: opt_text(case, 2, "errors"),
        ..Default::default()
    }
}

/// The functions that both modules have.
macro_rules! common {
    ($module:ident, $case:ident) => {{
        let case = $case;
        let a = text(case, 0, "a");
        let array = match case.op() {
            "isalpha" => $module::isalpha(a),
            "isalnum" => $module::isalnum(a),
            "isdigit" => $module::isdigit(a),
            "isspace" => $module::isspace(a),
            "islower" => $module::islower(a),
            "isupper" => $module::isupper(a),
            "istitle" => $module::istitle(a),
            "isdecimal" => $module::isdecimal(a),
            "isnumeric" => $module::isnumeric(a),
            "str_len" => $module::str_len(a),
            "upper" => $module::upper(a),
            "lower" => $module::lower(a),
            "swapcase" => $module::swapcase(a),
            "capitalize" => $module::capitalize(a),
            "title" => $module::title(a),
            "find" => $module::find_with(a, text(case, 1, "sub"), &range(case)),
            "rfind" => $module::rfind_with(a, text(case, 1, "sub"), &range(case)),
            "index" => $module::index_with(a, text(case, 1, "sub"), &range(case)),
            "rindex" => $module::rindex_with(a, text(case, 1, "sub"), &range(case)),
            "count" => $module::count_with(a, text(case, 1, "sub"), &range(case)),
            "startswith" => $module::startswith_with(a, text(case, 1, "prefix"), &range(case)),
            "endswith" => $module::endswith_with(a, text(case, 1, "suffix"), &range(case)),
            "lstrip" => $module::lstrip_with(a, &strip(case)),
            "rstrip" => $module::rstrip_with(a, &strip(case)),
            "strip" => $module::strip_with(a, &strip(case)),
            "center" => $module::center_with(a, number(case, 1, "width"), &pad(case)),
            "ljust" => $module::ljust_with(a, number(case, 1, "width"), &pad(case)),
            "rjust" => $module::rjust_with(a, number(case, 1, "width"), &pad(case)),
            "zfill" => $module::zfill(a, number(case, 1, "width")),
            "expandtabs" => {
                let tabsize = opt_number(case, 1, "tabsize").unwrap_or(8.into());
                $module::expandtabs_with(a, &ExpandtabsOpts { tabsize, ..Default::default() })
            }
            "multiply" => $module::multiply(a, number(case, 1, "i")),
            "replace" => {
                let count = opt_number(case, 3, "count").unwrap_or((-1).into());
                let opts = ReplaceOpts { count, ..Default::default() };
                $module::replace_with(a, text(case, 1, "old"), text(case, 2, "new"), &opts)
            }
            "add" => $module::add(a, text(case, 1, "x2")),
            "equal" => $module::equal(a, text(case, 1, "x2")),
            "not_equal" => $module::not_equal(a, text(case, 1, "x2")),
            "less" => $module::less(a, text(case, 1, "x2")),
            "less_equal" => $module::less_equal(a, text(case, 1, "x2")),
            "greater" => $module::greater(a, text(case, 1, "x2")),
            "greater_equal" => $module::greater_equal(a, text(case, 1, "x2")),
            "mod" => $module::mod_(a, text(case, 1, "values")),
            "encode" => $module::encode_with(a, &codec(case)),
            "decode" => $module::decode_with(a, &codec(case)),
            other => return unknown(other),
        };
        array.map(Value::from)
    }};
}

/// Functions of `numpy.strings`
pub fn strings(case: &Case) -> Result<Value> {
    let a = || text(case, 0, "a");
    match case.op() {
        "partition" => fixed::partition(a(), text(case, 1, "sep")).map(Value::from),
        "rpartition" => fixed::rpartition(a(), text(case, 1, "sep")).map(Value::from),
        "slice" => {
            let mut bounds = StrSlice {
                start: opt_number(case, 1, "start"),
                stop: opt_number(case, 2, "stop"),
                step: opt_number(case, 3, "step"),
                ..Default::default()
            };
            // `slice(a, n)` stops at `n`, as Python's `slice` does.
            if case.num_args() == 2 && case.kwarg_names().is_empty() {
                std::mem::swap(&mut bounds.start, &mut bounds.stop);
            }
            fixed::slice(a(), bounds).map(Value::from)
        }
        _ => common!(fixed, case),
    }
}

/// Functions of `numpy.char`
pub fn chars(case: &Case) -> Result<Value> {
    let a = || text(case, 0, "a");
    match case.op() {
        "partition" => char::partition(a(), text(case, 1, "sep")).map(Value::from),
        "rpartition" => char::rpartition(a(), text(case, 1, "sep")).map(Value::from),
        "join" => char::join(text(case, 0, "sep"), text(case, 1, "seq")).map(Value::from),
        "compare_chararrays" => {
            let (b, cmp) = (text(case, 1, "a2"), case.arg(2).str());
            char::compare_chararrays(a(), b, &cmp, case.arg(3).bool()).map(Value::from)
        }
        name @ ("split" | "rsplit") => {
            let given = |i, name| argument(case, i, name).map(string_arg);
            let (sep, maxsplit) = (given(1, "sep"), given(2, "maxsplit"));
            let opts = char::SplitOpts { sep, maxsplit, ..Default::default() };
            let f = if name == "split" { char::split_with } else { char::rsplit_with };
            f(a(), &opts).map(Value::from)
        }
        "splitlines" => {
            let keepends = argument(case, 1, "keepends").map(string_arg);
            let opts = char::SplitlinesOpts { keepends, ..Default::default() };
            char::splitlines_with(a(), &opts).map(Value::from)
        }
        _ => common!(char, case),
    }
}
