//! The functions of `tools/golden/printing_calls.py`.

use rustynumpy_core::dtype::ScalarType;
use rustynumpy_core::printing::*;
use rustynumpy_core::{Error, NdArray, Result, Scalar};
use rustynumpy_testkit::{Arg, Case, Value};

fn text(s: impl AsRef<str>) -> Value {
    Value::str(s.as_ref())
}

fn formatter(name: &str) -> FormatFn {
    use std::sync::Arc;
    match name {
        "angle" => Arc::new(|x| Ok(format!("<{}>", scalar_str(x)?))),
        "repr" => Arc::new(scalar_repr),
        "lines" => Arc::new(|x| scalar_str(x).map(|x| format!("{x}\n--\n{x}{x}"))),
        "dots" => Arc::new(|_| Ok("...".to_owned())),
        "empty" => Arc::new(|_| Ok(String::new())),
        "return" => Arc::new(|x| Ok(format!("{}\r\nb\x0bc\n", scalar_str(x)?))),
        "wide" => Arc::new(|x| Ok(format!("日本 {}\u{3000}", scalar_str(x)?))),
        "fail" => Arc::new(|x| Err(Error::value(format!("cannot print {}", scalar_str(x)?)))),
        other => panic!("unknown formatter {other}"),
    }
}

fn formatters(arg: Arg) -> Option<Formatters> {
    arg.opt(|arg| {
        let mut all = Formatters::new();
        for (key, f) in arg.entries() {
            if let Some(key) = FormatterKey::from_name(&key) {
                all = all.with_shared(key, formatter(&f.str()));
            }
        }
        all
    })
}

fn parse<T: std::str::FromStr<Err = Error>>(arg: Arg) -> Result<Option<T>> {
    arg.opt_str().map(|s| s.parse()).transpose()
}

fn legacy(arg: Arg) -> Result<Option<Legacy>> {
    match arg.value() {
        Value::Bool(false) => Ok(Some(Legacy::Off)),
        _ => parse(arg),
    }
}

fn print_opts(arg: Arg) -> Result<PrintOpts> {
    let mut o = PrintOpts::default();
    for (name, v) in arg.entries() {
        match &name[..] {
            "precision" => o.precision = v.opt_isize(),
            "threshold" => o.threshold = v.opt_f64(),
            "edgeitems" => o.edgeitems = v.opt_isize(),
            "linewidth" => o.linewidth = v.opt_isize(),
            "suppress" => o.suppress = v.opt(|v| v.bool()),
            "nanstr" => o.nanstr = v.opt_str(),
            "infstr" => o.infstr = v.opt_str(),
            "formatter" => o.formatter = formatters(v),
            "sign" => o.sign = parse(v)?,
            "floatmode" => o.floatmode = parse(v)?,
            "legacy" => o.legacy = legacy(v)?,
            _ => panic!("unknown print option {name}"),
        }
    }
    Ok(o)
}

/// Keyword arguments other than `scope`.
fn keywords<'a>(case: &'a Case) -> Vec<(&'a str, Arg<'a>)> {
    let names = case.kwarg_names().into_iter().filter(|name| !["scope", "record"].contains(name));
    names.map(|name| (name, case.kwarg(name))).collect()
}

fn array2string_opts(case: &Case) -> Result<Array2StringOpts> {
    let mut o = Array2StringOpts::default();
    for (name, v) in keywords(case) {
        match name {
            "max_line_width" => o.max_line_width = v.opt_isize(),
            "precision" => o.precision = v.opt_isize(),
            "suppress_small" => o.suppress_small = v.opt(|v| v.bool()),
            "separator" => o.separator = v.str(),
            "prefix" => o.prefix = v.str(),
            "formatter" => o.formatter = formatters(v),
            "threshold" => o.threshold = v.opt_f64(),
            "edgeitems" => o.edgeitems = v.opt_isize(),
            "sign" => o.sign = parse(v)?,
            "floatmode" => o.floatmode = parse(v)?,
            "suffix" => o.suffix = v.str(),
            "legacy" => o.legacy = legacy(v)?,
            _ => panic!("unknown argument {name}"),
        }
    }
    Ok(o)
}

fn positional_opts(case: &Case) -> Result<FormatFloatPositionalOpts> {
    let mut o = FormatFloatPositionalOpts::default();
    for (name, v) in keywords(case) {
        match name {
            "precision" => o.precision = v.opt_isize(),
            "unique" => o.unique = v.bool(),
            "fractional" => o.fractional = v.bool(),
            "trim" => o.trim = v.str().parse()?,
            "sign" => o.sign = v.bool(),
            "pad_left" => o.pad_left = v.opt_isize(),
            "pad_right" => o.pad_right = v.opt_isize(),
            "min_digits" => o.min_digits = v.opt_isize(),
            _ => panic!("unknown argument {name}"),
        }
    }
    Ok(o)
}

fn scientific_opts(case: &Case) -> Result<FormatFloatScientificOpts> {
    let mut o = FormatFloatScientificOpts::default();
    for (name, v) in keywords(case) {
        match name {
            "precision" => o.precision = v.opt_isize(),
            "unique" => o.unique = v.bool(),
            "trim" => o.trim = v.str().parse()?,
            "sign" => o.sign = v.bool(),
            "pad_left" => o.pad_left = v.opt_isize(),
            "exp_digits" => o.exp_digits = v.opt_isize(),
            "min_digits" => o.min_digits = v.opt_isize(),
            _ => panic!("unknown argument {name}"),
        }
    }
    Ok(o)
}

/// Text of every element.
fn texts(a: &NdArray, f: impl Fn(&Scalar) -> Result<String>) -> Result<Value> {
    let all: Result<Vec<Value>> =
        (0..a.size() as isize).map(|i| Ok(text(f(&a.item_at(&[i])?)?))).collect();
    Ok(Value::List(all?))
}

fn number(v: isize) -> Value {
    Value::Int(v.into())
}

fn options_dict(o: PrintOptions, formatter: Vec<&str>) -> Value {
    let entries = vec![
        ("precision", number(o.precision)),
        ("threshold", Value::Float(o.threshold)),
        ("edgeitems", number(o.edgeitems)),
        ("linewidth", number(o.linewidth)),
        ("suppress", Value::Bool(o.suppress)),
        ("nanstr", text(&o.nanstr)),
        ("infstr", text(&o.infstr)),
        ("sign", text(o.sign.as_str())),
        ("floatmode", text(o.floatmode.as_str())),
        ("legacy", o.legacy.as_str().map_or(Value::Bool(false), text)),
        (
            "formatter",
            match o.formatter {
                None => Value::None,
                Some(_) => Value::List(formatter.into_iter().map(text).collect()),
            },
        ),
    ];
    Value::Dict(entries.into_iter().map(|(k, v)| (text(k), v)).collect())
}

fn get_options(case: &Case) -> Result<Value> {
    printoptions(&PrintOpts::default(), |_| {
        let mut keys = Vec::new();
        for update in case.args() {
            let update = print_opts(update)?;
            set_printoptions(&update)?;
            let names = ["all", "bool", "complex_kind", "float", "float_kind", "int", "int_kind"];
            keys = names
                .into_iter()
                .filter(|name| {
                    let key = FormatterKey::from_name(name).unwrap();
                    update.formatter.as_ref().is_some_and(|f| f.get(key).is_some())
                })
                .collect();
        }
        Ok(options_dict(get_printoptions()?, keys))
    })?
}

fn call(case: &Case) -> Result<Value> {
    let array = || {
        let a = case.arg(0).array();
        if !case.kwarg_or("record", false, |v| v.bool()) {
            return a;
        }
        let record = a.dtype().with_scalar_type(Some(ScalarType::Record));
        a.view_dtype(record).expect("only the type of the scalars changes")
    };
    Ok(match case.op() {
        "array2string" => text(array2string_with(&array(), &array2string_opts(case)?)?),
        "array_repr" => {
            let o = array2string_opts(case)?;
            let o = ArrayReprOpts {
                max_line_width: o.max_line_width,
                precision: o.precision,
                suppress_small: o.suppress_small,
                ..Default::default()
            };
            text(array_repr_with(&array(), &o)?)
        }
        "array_str" => {
            let o = array2string_opts(case)?;
            let o = ArrayStrOpts {
                max_line_width: o.max_line_width,
                precision: o.precision,
                suppress_small: o.suppress_small,
                ..Default::default()
            };
            text(array_str_with(&array(), &o)?)
        }
        "scalars" => {
            Value::Tuple(vec![texts(&array(), scalar_str)?, texts(&array(), scalar_repr)?])
        }
        "format_all" => texts(&array(), |x| scalar_format(x, &case.arg(1).str()))?,
        "format_array" => text(array_format(&array(), &case.arg(1).str())?),
        "dtype_text" => {
            let d = case.arg(0).dtype();
            Value::List(vec![
                text(d.to_string()),
                text(format!("{d:?}")),
                text(dtype_short_repr(&d)),
                Value::Bool(dtype_is_implied(&d)?),
            ])
        }
        "to_text" => Value::Array(array().astype(case.arg(1).dtype())?),
        "positional" => {
            let o = positional_opts(case)?;
            texts(&array(), |x| format_float_positional_with(x.clone(), &o))?
        }
        "scientific" => {
            let o = scientific_opts(case)?;
            texts(&array(), |x| format_float_scientific_with(x.clone(), &o))?
        }
        other => panic!("unknown operation {other}"),
    })
}

pub fn answer(case: &Case) -> Result<Value> {
    if case.op() == "get_options" {
        return get_options(case);
    }
    // The scope can fail before the arguments are used.
    case.args().iter().for_each(|arg| drop(arg.value()));
    match case.opt_kwarg("scope") {
        Some(scope) => printoptions(&print_opts(scope)?, |_| call(case))?,
        None => call(case),
    }
}
