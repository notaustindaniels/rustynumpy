//! `numpy.char`: its functions and the class `chararray`.

use rustynumpy_core::Result;
use rustynumpy_core::args::Order;
use rustynumpy_core::strings::chararray::{
    self as char, CharArray, CharArrayOpts, CharBuffer, CharOpts, CharSource,
};
use rustynumpy_core::strings::fixed::{PadOpts, ReplaceOpts, StringArg, StripOpts};
use rustynumpy_testkit::{Arg, Case, Value, golden};

use crate::calls::{self, nested, string_arg};

#[test]
fn functions_and_class() {
    golden!("strings_char").layout().run(call);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn array_of_times() {
    golden!("strings_char_times").layout().run(call);
}

#[test]
#[ignore = "late: needs F-object"]
fn array_of_huge_integers() {
    golden!("strings_char_objects").layout().run(call);
}

pub fn call(case: &Case) -> Result<Value> {
    let out = match case.op() {
        "new" => new(case)?,
        "array" => char::array_with(source(case.arg(0)), &options(case))?,
        "asarray" => char::asarray_with(source(case.arg(0)), &options(case))?,
        "method" => return method(case),
        "item" => {
            let a = CharArray::from_array(case.arg(0).array())?;
            let index: Vec<isize> = case.args().into_iter().skip(1).map(Arg::isize).collect();
            // `a[i]`, which has another message for wrong indices.
            a.basic_view(&index.iter().map(|&i| i.into()).collect::<Vec<_>>())?;
            return a.item(&index).map(Value::from);
        }
        "view" => CharArray::from_array(case.arg(0).array())?,
        _ => return calls::chars(case),
    };
    Ok(out.into_array().into())
}

fn source(arg: Arg) -> CharSource {
    match arg.value() {
        Value::Str(s) => CharSource::Str(s),
        Value::Bytes(b) => CharSource::Bytes(b),
        value => nested(value).into(),
    }
}

fn options(case: &Case) -> CharOpts {
    CharOpts {
        itemsize: case.opt_kwarg("itemsize").map(Arg::isize),
        unicode: case.opt_kwarg("unicode").map(Arg::bool),
        order: case.opt_kwarg("order").map(Arg::order),
        ..Default::default()
    }
}

fn new(case: &Case) -> Result<CharArray> {
    let buffer = match case.arg(3).value() {
        Value::None => None,
        Value::Str(_) => Some(CharBuffer::Fill(case.arg(3).str())),
        _ => Some(CharBuffer::Memory(case.arg(3).array())),
    };
    let opts = CharArrayOpts {
        itemsize: case.arg(1).isize(),
        unicode: case.arg(2).bool(),
        buffer,
        offset: case.arg(4).isize(),
        strides: case.arg(5).opt(Arg::isizes).map(|s| s[..].into()),
        order: if case.arg(6).str() == "F" { Order::F } else { Order::C },
        ..Default::default()
    };
    CharArray::with(case.arg(0).shape(), &opts)
}

fn method(case: &Case) -> Result<Value> {
    let a = CharArray::from_array(case.arg(1).array())?;
    let text = |i: usize| -> StringArg { string_arg(case.arg(i)) };
    let chars = || StripOpts { chars: case.opt_arg(2).map(string_arg), ..Default::default() };
    let pad = || {
        let default = PadOpts::default();
        let fillchar = case.opt_arg(3).map_or(default.fillchar.clone(), string_arg);
        PadOpts { fillchar, ..default }
    };
    let array = match &case.arg(0).str()[..] {
        "isalnum" => a.isalnum()?,
        "isalpha" => a.isalpha()?,
        "isdigit" => a.isdigit()?,
        "islower" => a.islower()?,
        "isspace" => a.isspace()?,
        "istitle" => a.istitle()?,
        "isupper" => a.isupper()?,
        "isnumeric" => a.isnumeric()?,
        "isdecimal" => a.isdecimal()?,
        "count" => a.count(text(2))?,
        "endswith" => a.endswith(text(2))?,
        "startswith" => a.startswith(text(2))?,
        "find" => a.find(text(2))?,
        "rfind" => a.rfind(text(2))?,
        "index" => a.index(text(2))?,
        "join" => a.join(text(2))?,
        "encode" => a.encode()?,
        "decode" => a.decode()?,
        "__eq__" => a.equal(text(2))?,
        "__ne__" => a.not_equal(text(2))?,
        "__lt__" => a.less(text(2))?,
        "__le__" => a.less_equal(text(2))?,
        "__gt__" => a.greater(text(2))?,
        "__ge__" => a.greater_equal(text(2))?,
        name => return char_method(case, name, a, text, chars(), pad()),
    };
    Ok(array.into())
}

fn char_method(
    case: &Case,
    name: &str,
    a: CharArray,
    text: impl Fn(usize) -> StringArg,
    chars: StripOpts,
    pad: PadOpts,
) -> Result<Value> {
    let number = || case.arg(2).operand();
    let out = match name {
        "capitalize" => a.capitalize(),
        "expandtabs" => a.expandtabs(),
        "lower" => a.lower(),
        "upper" => a.upper(),
        "swapcase" => a.swapcase(),
        "title" => a.title(),
        "lstrip" => a.lstrip_with(&chars),
        "rstrip" => a.rstrip_with(&chars),
        "strip" => a.strip_with(&chars),
        "center" => a.center_with(number(), &pad),
        "ljust" => a.ljust_with(number(), &pad),
        "rjust" => a.rjust_with(number(), &pad),
        "zfill" => a.zfill(number()),
        "partition" => a.partition(text(2)),
        "rpartition" => a.rpartition(text(2)),
        "replace" => {
            let count = case.opt_arg(4).map_or((-1).into(), Arg::operand);
            let opts = ReplaceOpts { count, ..Default::default() };
            a.replace_with(text(2), text(3), &opts)
        }
        "__add__" => &a + text(2),
        "__radd__" => a.radd(text(2)),
        "__mul__" | "__rmul__" => a * number(),
        "__mod__" => a % text(2),
        other => panic!("unknown method {other}"),
    };
    Ok(out?.into_array().into())
}
