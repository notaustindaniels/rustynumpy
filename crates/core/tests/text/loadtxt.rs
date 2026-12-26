//! `loadtxt` and `load_from_filelike`.

use rustynumpy_core::Result;
use rustynumpy_core::io::text::{
    Converters, LoadtxtOpts, ReadOpts, TextData, control_character, load_from_filelike,
    loadtxt_from, loadtxt_source, loadtxt_with,
};
use rustynumpy_testkit::{Arg, Case, Outcome, Value, golden, unknown};

use super::common::{Source, causes, converter, data};
use super::genfromtxt;

/// The name of a converter, or pairs of columns and names.
fn converters(arg: Arg) -> Converters {
    match arg.value() {
        Value::None => Converters::None,
        Value::Str(_) => Converters::All(converter(&arg.str())),
        _ => {
            let column = |pair: Arg| {
                let mut pair = pair.items().into_iter();
                (pair.next().unwrap().isize(), converter(&pair.next().unwrap().str()))
            };
            Converters::Columns(arg.items().into_iter().map(column).collect())
        }
    }
}

fn options(case: &Case) -> LoadtxtOpts {
    let default = LoadtxtOpts::default();
    LoadtxtOpts {
        dtype: case.kwarg_or("dtype", default.dtype, Arg::dtype),
        comments: case.kwarg_or("comments", default.comments, |arg| match arg.value() {
            Value::None => None,
            Value::Str(_) => Some(vec![arg.str()]),
            _ => Some(arg.items().into_iter().map(Arg::str).collect()),
        }),
        delimiter: case.kwarg_or("delimiter", None, Arg::opt_str),
        converters: case.kwarg_or("converters", Converters::None, converters),
        skiprows: case.kwarg_or("skiprows", 0, Arg::isize),
        usecols: case.kwarg_or("usecols", None, |arg| match arg.value() {
            Value::None => None,
            Value::Int(_) => Some(vec![arg.isize()]),
            _ => Some(arg.isizes()),
        }),
        unpack: case.kwarg_or("unpack", false, Arg::bool),
        ndmin: case.kwarg_or("ndmin", 0, Arg::isize),
        encoding: case.kwarg_or("encoding", None, Arg::opt_str),
        max_rows: case.kwarg_or("max_rows", None, Arg::opt_isize),
        quotechar: case.kwarg_or("quotechar", None, Arg::opt_str),
        ..Default::default()
    }
}

pub fn load(source: Source, opts: &LoadtxtOpts) -> Result<TextData> {
    source.read(
        |path| loadtxt_with(path, opts),
        |bytes| loadtxt_from(bytes, opts),
        |source| loadtxt_source(source, opts),
    )
}

fn reader(case: &Case) -> Result<Outcome> {
    let default = ReadOpts::default();
    let source = Source::new(case.arg(0));
    let (dtype, filelike) = (case.kwarg("dtype").dtype(), case.kwarg("filelike").bool());
    let character = |name: &str, default: Option<char>| match case.opt_kwarg(name) {
        None => Ok(default),
        Some(arg) => arg.opt_str().as_deref().map(control_character).transpose(),
    };
    let opts = ReadOpts {
        delimiter: character("delimiter", default.delimiter)?,
        comment: character("comment", default.comment)?,
        quote: character("quote", default.quote)?,
        imaginary_unit: character("imaginary_unit", default.imaginary_unit)?,
        usecols: case.kwarg_or("usecols", None, |arg| arg.opt(Arg::isizes)),
        skiplines: case.kwarg_or("skiplines", 0, Arg::isize),
        max_rows: case.kwarg_or("max_rows", -1, Arg::isize),
        converters: case.kwarg_or("converters", Converters::None, converters),
        dtype,
        encoding: case.kwarg_or("encoding", None, Arg::opt_str),
        filelike,
        byte_converters: case.kwarg_or("byte_converters", false, Arg::bool),
        c_byte_converters: case.kwarg_or("c_byte_converters", false, Arg::bool),
        ..default
    };
    let array = source.read(
        |_| panic!("the parser reads no paths"),
        |_| panic!("the parser reads no bytes"),
        |source| load_from_filelike(source, &opts),
    )?;
    Ok(array.into())
}

pub fn call(case: &Case) -> Result<Outcome> {
    match case.op() {
        "loadtxt" | "object_loadtxt" | "datetime_loadtxt" => {
            Ok(data(load(Source::new(case.arg(0)), &options(case))?))
        }
        "chunked" => {
            let opts = LoadtxtOpts { chunk_size: case.arg(1).isize(), ..options(case) };
            Ok(data(load(Source::new(case.arg(0)), &opts)?))
        }
        "cause" => Ok(match load(Source::new(case.arg(0)), &options(case)) {
            Ok(_) => Value::List(Vec::new()),
            Err(e) => causes(&e),
        }),
        "reader" => reader(case),
        "genfromtxt" => genfromtxt::call(case),
        other => unknown(other),
    }
}

#[test]
fn loadtxt() {
    golden!("text_loadtxt").run(call);
}

#[test]
fn random_texts() {
    golden!("text_reader").run(call);
}
