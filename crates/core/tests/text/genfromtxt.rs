//! `genfromtxt`.

use rustynumpy_core::io::text::{
    Column, Converter, Delimiter, FillingValues, Formats, GenfromtxtOpts, MissingValues, Names,
    UseColumns, genfromtxt_from, genfromtxt_source, genfromtxt_with,
};
use rustynumpy_core::{Result, c128};
use rustynumpy_testkit::{Arg, Case, Outcome, Value, golden};

use super::common::{Source, converter, data, nested};

fn column(arg: &Arg) -> Column {
    match arg.value() {
        Value::Str(_) => Column::Name(text(arg.value())),
        Value::Int(v) => Column::Index(v.try_into().unwrap()),
        other => panic!("no column: {}", other.type_name()),
    }
}

/// `str(value)`
fn text(value: Value) -> String {
    match value {
        Value::Str(s) => s.into_iter().map(|c| char::from_u32(c).unwrap()).collect(),
        Value::Int(v) => v.to_string(),
        Value::Complex(v) if v == c128::new(0.0, -999.0) => "(-0-999j)".to_owned(),
        other => panic!("no text: {}", other.type_name()),
    }
}

/// The entries of a list of pairs, which stands for a dictionary.
fn pairs<'a>(arg: &Arg<'a>) -> Option<Vec<[Arg<'a>; 2]>> {
    let Value::List(items) = arg.value() else { return None };
    let Some(Value::Tuple(_)) = items.first() else { return None };
    let pair = |item: Arg<'a>| <[Arg; 2]>::try_from(item.items()).ok().unwrap();
    Some(arg.clone().items().into_iter().map(pair).collect())
}

fn missing_values(arg: Arg) -> MissingValues {
    if let Some(pairs) = pairs(&arg) {
        let entry = |[key, texts]: [Arg; 2]| {
            let texts = match texts.value() {
                Value::List(items) => items.into_iter().map(text).collect(),
                value => vec![text(value)],
            };
            ((!key.is_none()).then(|| column(&key)), texts)
        };
        return MissingValues::Map(pairs.into_iter().map(entry).collect());
    }
    match arg.value() {
        Value::Str(_) => MissingValues::Text(arg.str()),
        Value::List(items) => MissingValues::List(items.into_iter().map(text).collect()),
        other => MissingValues::Other(text(other)),
    }
}

fn filling_values(arg: Arg) -> FillingValues {
    if let Some(pairs) = pairs(&arg) {
        let entry = |[key, value]: [Arg; 2]| (column(&key), nested(value.value()));
        return FillingValues::Map(pairs.into_iter().map(entry).collect());
    }
    match arg.value() {
        Value::None => FillingValues::None,
        Value::List(items) | Value::Tuple(items) => {
            FillingValues::List(items.into_iter().map(nested).collect())
        }
        value => FillingValues::All(nested(value)),
    }
}

pub fn delimiter(arg: Arg) -> Delimiter {
    match arg.value() {
        Value::None => Delimiter::Whitespace,
        Value::Str(_) => Delimiter::Text(arg.str()),
        Value::Int(_) => Delimiter::Width(arg.isize()),
        _ => Delimiter::Widths(arg.isizes()),
    }
}

pub fn formats(arg: Arg) -> Formats {
    match arg.value() {
        Value::List(_) => Formats::List(arg.items().into_iter().map(Arg::dtype).collect()),
        _ => Formats::DType(arg.dtype()),
    }
}

pub fn strings(arg: Arg) -> Vec<String> {
    arg.items().into_iter().map(Arg::str).collect()
}

fn options(case: &Case) -> Result<GenfromtxtOpts> {
    let default = GenfromtxtOpts::default();
    Ok(GenfromtxtOpts {
        dtype: case.kwarg_or("dtype", default.dtype, |arg| arg.opt(formats)),
        comments: case.kwarg_or("comments", default.comments, Arg::opt_str),
        delimiter: case.kwarg_or("delimiter", default.delimiter, delimiter),
        skip_header: case.kwarg_or("skip_header", 0, Arg::isize),
        skip_footer: case.kwarg_or("skip_footer", 0, Arg::isize),
        converters: case.kwarg_or("converters", Vec::new(), |arg| {
            let entry = |pair: Arg| {
                let [key, name] = <[Arg; 2]>::try_from(pair.items()).ok().unwrap();
                let name = name.str();
                // `genfromtxt` treats this one in a special way.
                let converter = if name == "bytes" { Converter::BYTES } else { converter(&name) };
                (column(&key), converter)
            };
            arg.items().into_iter().map(entry).collect()
        }),
        missing_values: case.kwarg_or("missing_values", MissingValues::None, missing_values),
        filling_values: case.kwarg_or("filling_values", FillingValues::None, filling_values),
        usecols: case.kwarg_or("usecols", None, |arg| match arg.value() {
            Value::None => None,
            Value::Str(_) => Some(UseColumns::Text(arg.str())),
            Value::Int(_) => Some(UseColumns::List(vec![column(&arg)])),
            _ => Some(UseColumns::List(arg.items().iter().map(column).collect())),
        }),
        names: case.kwarg_or("names", Names::None, |arg| match arg.value() {
            Value::None => Names::None,
            Value::Bool(v) => v.into(),
            Value::Str(_) => Names::Text(arg.str()),
            _ => Names::List(strings(arg)),
        }),
        excludelist: case.kwarg_or("excludelist", Vec::new(), strings),
        deletechars: case.kwarg_or("deletechars", None, Arg::opt_str),
        replace_space: case.kwarg_or("replace_space", default.replace_space, Arg::str),
        autostrip: case.kwarg_or("autostrip", false, Arg::bool),
        case_sensitive: case.opt_kwarg("case_sensitive").map_or(
            Ok(default.case_sensitive),
            |arg| match arg.value() {
                Value::Bool(v) => Ok(v.into()),
                _ => arg.str().parse(),
            },
        )?,
        defaultfmt: case.kwarg_or("defaultfmt", default.defaultfmt, Arg::str),
        unpack: case.kwarg_or("unpack", false, Arg::bool),
        usemask: case.kwarg_or("usemask", false, Arg::bool),
        loose: case.kwarg_or("loose", true, Arg::bool),
        invalid_raise: case.kwarg_or("invalid_raise", true, Arg::bool),
        max_rows: case.kwarg_or("max_rows", None, Arg::opt_isize),
        encoding: case.kwarg_or("encoding", None, Arg::opt_str),
        ndmin: case.kwarg_or("ndmin", 0, Arg::isize),
        ..Default::default()
    })
}

pub fn call(case: &Case) -> Result<Outcome> {
    let source = Source::new(case.arg(0));
    let opts = options(case)?;
    let out = source.read(
        |path| genfromtxt_with(path, &opts),
        |bytes| genfromtxt_from(bytes, &opts),
        |source| genfromtxt_source(source, &opts),
    )?;
    Ok(Value::Tuple(vec![data(out.data), out.mask.map_or(Value::None, data)]))
}

#[test]
fn genfromtxt() {
    golden!("text_genfromtxt").run(call);
}
