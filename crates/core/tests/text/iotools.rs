//! The helpers of `_iotools.py`, and `fromregex`.

use rustynumpy_core::dtype::info::ScalarClass;
use rustynumpy_core::io::text::{
    ConverterStart, FieldText, Found, LineSplitter, MapperEntry, Matches, NameValidator,
    StringConverter, StringConverterOpts, UpdateOpts, easy_dtype, flatten_dtype, fromregex,
    fromregex_from, fromregex_source, has_nested_fields,
};
use rustynumpy_core::{DType, Error, Result};
use rustynumpy_testkit::adapt::error_name;
use rustynumpy_testkit::{Arg, Case, Outcome, Value, golden, unknown};

use super::common::{Source, converter, nested, python};
use super::genfromtxt::{delimiter, formats, strings};

fn validator(case: &Case) -> Result<NameValidator> {
    let default = NameValidator::default();
    let case_sensitive = match case.opt_kwarg("case_sensitive") {
        None => default.case_sensitive,
        Some(arg) => match arg.value() {
            Value::Bool(v) => v.into(),
            _ => arg.str().parse()?,
        },
    };
    Ok(NameValidator {
        excludelist: case.kwarg_or("excludelist", default.excludelist, strings),
        deletechars: case.kwarg_or("deletechars", None, Arg::opt_str),
        case_sensitive,
        replace_space: case.kwarg_or("replace_space", default.replace_space, Arg::str),
    })
}

fn names(arg: Arg) -> Option<Vec<String>> {
    match arg.value() {
        Value::None => None,
        Value::Str(_) => Some(arg.str().split(',').map(str::to_owned).collect()),
        _ => Some(strings(arg)),
    }
}

fn tuple(names: Vec<String>) -> Value {
    Value::Tuple(names.into_iter().map(Value::from).collect())
}

/// `StringConverter(..)` from its positional arguments.
fn start(arg: Arg) -> Result<StringConverter> {
    let args = arg.items();
    let start = args.first().map_or(ConverterStart::Detect, |arg| match arg.value() {
        Value::None => ConverterStart::Detect,
        // These are types, which have a dtype.
        Value::Str(_) => match arg.clone().str().as_str() {
            "int" => DType::I64.into(),
            "float" => DType::F64.into(),
            "complex" => DType::C128.into(),
            "str" => "U".parse::<DType>().unwrap().into(),
            "bytes" => "S".parse::<DType>().unwrap().into(),
            name => converter(name).into(),
        },
        _ => arg.clone().dtype().into(),
    });
    let is_given = |i: usize| args.get(i).filter(|arg| !arg.is_none());
    let opts = StringConverterOpts {
        default: is_given(1).map(|arg| nested(arg.value())),
        missing_values: is_given(2).map_or(Vec::new(), |arg| strings(arg.clone())),
        locked: args.get(3).is_some_and(|arg| arg.clone().bool()),
        ..Default::default()
    };
    StringConverter::with(start, &opts)
}

fn class_name(class: &ScalarClass) -> String {
    match class {
        ScalarClass::Of(dtype) if dtype.num() == rustynumpy_core::dtype::TypeNum::DateTime => {
            dtype.to_string()
        }
        ScalarClass::Of(dtype) => dtype.scalar_name().to_owned(),
        ScalarClass::Abstract(class) => class.name().to_owned(),
    }
}

fn state(c: &StringConverter) -> Value {
    let mut missing: Vec<Vec<char>> =
        c.missing_values().iter().map(|s| s.chars().collect()).collect();
    missing.sort();
    let missing = missing.into_iter().map(|s| Value::from(s.into_iter().collect::<String>()));
    Value::Tuple(vec![
        Value::from(c.status() as i64),
        Value::Bool(c.is_locked()),
        python(c.default_value()),
        Value::from(class_name(c.class())),
        Value::List(missing.collect()),
    ])
}

fn outcome(result: Result<Value>) -> Value {
    let pair = |name: &str, value| Value::Tuple(vec![Value::str(name), value]);
    match result {
        Ok(value) => pair("ok", value),
        Err(e) => pair(error_name(&e), Value::str(&e.message())),
    }
}

fn update_opts(args: &[Arg]) -> UpdateOpts {
    let default = UpdateOpts::default();
    let arg = |i: usize| args.get(i).cloned();
    UpdateOpts {
        default: arg(0).filter(|a| !a.is_none()).map(|a| nested(a.value())),
        testing_value: arg(1).and_then(Arg::opt_str),
        missing_values: arg(2).map_or(default.missing_values.clone(), |a| a.opt(strings)),
        locked: arg(3).is_some_and(Arg::bool),
        ..default
    }
}

/// `script` of the generator.
fn script(first: Arg, steps: Arg) -> Value {
    let mut c = match start(first) {
        Ok(c) => c,
        Err(e) => {
            let _ = steps.value();
            let error = vec![Value::str(error_name(&e)), Value::str(&e.message())];
            return Value::List(vec![Value::Tuple(error)]);
        }
    };
    let mut out = vec![state(&c)];
    for step in steps.items() {
        let args = step.items();
        let result = match args[0].clone().str().as_str() {
            "call" => c.call(&args[1].clone().str()).map(python),
            "loose" => c.call_loose(&args[1].clone().str()).map(python),
            "upgrade" => c.upgrade(&args[1].clone().str()).map(python),
            "iterupgrade" => c.iterupgrade(&strings(args[1].clone())).map(|()| Value::None),
            "update" => c
                .update(converter(&args[1].clone().str()), &update_opts(&args[2..]))
                .map(|()| Value::None),
            other => panic!("unknown step {other}"),
        };
        out.push(outcome(result));
        out.push(state(&c));
    }
    Value::List(out)
}

fn found(value: Value) -> Found {
    match value {
        Value::Str(s) => Found::Str(s),
        Value::Bytes(s) => Found::Bytes(s),
        other => panic!("not text: {}", other.type_name()),
    }
}

fn matches(value: Value) -> Matches {
    let Value::List(items) = value else { panic!("not a list") };
    if !matches!(items.first(), Some(Value::Tuple(_))) {
        return Matches::Single(items.into_iter().map(found).collect());
    }
    let groups = |item| match item {
        Value::Tuple(groups) => groups.into_iter().map(found).collect(),
        _ => panic!("not a tuple"),
    };
    Matches::Groups(items.into_iter().map(groups).collect())
}

fn call(case: &Case) -> Result<Outcome> {
    match case.op() {
        "split" => {
            let comments = case.arg(2).opt_str();
            let (delimiter, autostrip) = (delimiter(case.arg(1)), case.arg(3).bool());
            let split = LineSplitter::new(delimiter, comments.as_deref(), autostrip);
            let parts = split.split(&case.arg(0).str())?;
            Ok(Value::List(parts.into_iter().map(Value::from).collect()))
        }
        "validate" => {
            let names = strings(case.arg(0));
            let defaultfmt = case.arg_or(1, "f%i".to_owned(), Arg::str);
            let nbfields = case.arg_or(2, None, Arg::opt_usize);
            Ok(tuple(validator(case)?.validate(&names, &defaultfmt, nbfields)?))
        }
        "easy_dtype" => {
            let names = names(case.arg(1));
            let formats = formats(case.arg(0));
            let dtype =
                easy_dtype(&formats, names.as_deref(), &case.arg(2).str(), &validator(case)?)?;
            Ok(dtype.into())
        }
        "flatten_dtype" => Ok(Value::from(flatten_dtype(&case.arg(0).dtype(), case.arg(1).bool()))),
        "has_nested_fields" => Ok(has_nested_fields(&case.arg(0).dtype()).into()),
        "converter" => Ok(script(case.arg(0), case.arg(1))),
        "upgraded" => {
            let old = StringConverter::mapper();
            for entry in case.arg(0).items() {
                let [name, default] = <[Arg; 2]>::try_from(entry.items()).ok().unwrap();
                let default = nested(default.value());
                let entry = MapperEntry::from_default(converter(&name.str()), default)?;
                StringConverter::upgrade_mapper([entry]);
            }
            let out = script(case.arg(1), case.arg(2));
            StringConverter::set_mapper(old.to_vec());
            Ok(out)
        }
        "fromregex" => {
            let dtype = case.arg(1).dtype();
            let encoding = case.kwarg_or("encoding", None, Arg::opt_str);
            let (seen, all) = (case.arg(2).value(), case.arg(3).value());
            let regex = |text: FieldText| {
                match (&seen, text) {
                    (Value::Str(seen), FieldText::Str(text)) => assert_eq!(seen, text),
                    (Value::Bytes(seen), FieldText::Bytes(text)) => assert_eq!(seen, text),
                    _ => return Err(Error::type_("another type of text")),
                }
                Ok(matches(all.clone()))
            };
            let array = Source::new(case.arg(0)).read(
                |path| fromregex(path, &regex, &dtype, encoding.as_deref()),
                |bytes| fromregex_from(bytes, &regex, &dtype),
                |source| fromregex_source(source, &regex, &dtype),
            )?;
            Ok(array.into())
        }
        other => unknown(other),
    }
}

#[test]
fn iotools() {
    golden!("text_iotools").run(call);
}
