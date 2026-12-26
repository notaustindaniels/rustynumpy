//! The dtypes ufuncs choose, against `tools/golden/gen_type_resolvers.py`. Loops registered
//! at run time are in `user_type_resolvers.rs`.

mod cases;

use cases::{Case, Casts, dtype, replay};
use rustynumpy_core as lib;
use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::{DType, DTypeClass, TypeArg};
use rustynumpy_core::error::{Detail, Error};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::ufunc::{
    DTypeArg, LoopCtx, LoopDef, ResolveArgs, ResolveOpts, TypeQuery, UFunc, table,
};
use rustynumpy_testkit::raw::{Checker, records};

/// Code `r`, which only the tables of user dtypes have.
fn rational() -> DType {
    unreachable!()
}

fn builtin(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|u| u.name() == name).unwrap()
}

/// Ask the resolver of the ufunc, as NumPy's `ufunc->type_resolver` was asked.
fn type_resolvers(part: Casts) {
    let mut c = Checker::new(format!("type resolvers, casts: {part:?}"));
    replay("type_resolvers", builtin, |case: &Case| {
        if case.casts() != part {
            return;
        }
        let signature: Vec<Option<DTypeClass>> =
            case.signature.iter().map(|s| s.map(|s| dtype(s).class())).collect();
        let query = TypeQuery {
            casting: case.casting,
            operands: &case.dtypes(),
            weak: &case.weak(),
            signature: &signature,
        };
        case.check(&mut c, case.ufunc.type_resolver()(case.ufunc, &query));
    });
    c.finish();
}

#[test]
fn type_resolvers_with_numbers() {
    type_resolvers(Casts::Numbers);
}

#[test]
fn type_resolvers_with_strings_and_structures() {
    type_resolvers(Casts::Strings);
}

#[test]
fn type_resolvers_with_objects() {
    type_resolvers(Casts::Objects);
}

#[test]
fn type_resolvers_with_datetimes() {
    type_resolvers(Casts::DateTimes);
}

#[test]
#[ignore = "late: needs F-object"]
fn type_resolvers_with_datetimes_and_objects() {
    type_resolvers(Casts::DateTimesAndObjects);
}

unsafe fn no_kernel(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<(), Error> {
    unreachable!("dtypes are resolved without running the loop")
}

/// The dtypes of the loops NumPy found, given only their classes. This leaves out how
/// the classes are found, and loops that are not among the old style rows.
fn loop_resolvers(part: Casts) {
    let mut c = Checker::new(format!("resolvers of loops, casts: {part:?}"));
    replay("resolve_dtypes", builtin, |case: &Case| {
        if case.reduction || case.expected.starts_with('!') || case.casts() != part {
            return;
        }
        let types: Vec<DTypeClass> = case.expected.split(' ').map(|t| dtype(t).class()).collect();
        if !case.ufunc.types().contains(&row_text(&types, case.ufunc.nin())) {
            return;
        }
        let def = LoopDef::new(types.iter().copied(), no_kernel);
        let zero = WeakScalar::Float(0.);
        let weak = case.weak();
        let scalars: Vec<_> = weak.iter().map(|&w| w.then_some(&zero)).collect();
        let same = |(d, class): (&Option<DType>, &DTypeClass)| {
            let d = d.as_ref()?;
            Some(if d.class() == *class { d.clone() } else { class.default_dtype() })
        };
        let given: Vec<Option<DType>> = case.dtypes().iter().zip(&types).map(same).collect();
        // Numbers take part as what they became for the loop.
        let pick = |(i, d): (usize, Option<DType>)| if weak[i] { given[i].clone() } else { d };
        let original: Vec<_> = case.dtypes().into_iter().enumerate().map(pick).collect();
        let args = ResolveArgs {
            ufunc: case.ufunc,
            def: &def,
            casting: case.casting,
            given: &given,
            scalars: &scalars,
            original: &original,
            weak: &[],
        };
        case.check(&mut c, (def.resolve)(&args).map(|r| r.dtypes));
    });
    c.finish();
}

fn row_text(types: &[DTypeClass], nin: usize) -> String {
    let text =
        |t: &[DTypeClass]| -> String { t.iter().map(|c| c.type_num().unwrap().char()).collect() };
    format!("{}->{}", text(&types[..nin]), text(&types[nin..]))
}

#[test]
fn loop_resolvers_with_numbers() {
    loop_resolvers(Casts::Numbers);
}

#[test]
fn loop_resolvers_with_strings_and_structures() {
    loop_resolvers(Casts::Strings);
}

#[test]
fn loop_resolvers_with_objects() {
    loop_resolvers(Casts::Objects);
}

#[test]
fn loop_resolvers_with_datetimes() {
    loop_resolvers(Casts::DateTimes);
}

#[test]
#[ignore = "late: needs F-object"]
fn loop_resolvers_with_datetimes_and_objects() {
    loop_resolvers(Casts::DateTimesAndObjects);
}

/// What the exceptions carry besides their text (`_core/_exceptions.py`).
#[test]
fn error_details() {
    let mut c = Checker::new("error details");
    for r in records(env!("CARGO_MANIFEST_DIR"), "ufunc_error_details") {
        let texts = |key: &str| -> Vec<Option<DType>> {
            let list = r[key].as_array().into_iter().flatten();
            list.map(|t| t.as_str().filter(|&t| t != "-").map(dtype)).collect()
        };
        let signature: Vec<_> = texts("s").iter().map(|d| d.as_ref().map(DType::class)).collect();
        let query = TypeQuery {
            casting: r["c"].as_str().unwrap().parse().unwrap(),
            operands: &texts("ops"),
            weak: &[],
            signature: &signature,
        };
        let ufunc = builtin(r["u"].as_str().unwrap());
        let Err(e) = ufunc.type_resolver()(ufunc, &query) else {
            c.check(false, || format!("no error: {r}"));
            continue;
        };
        c.check(r["kind"] == e.kind().python_name(), || format!("{e:?}: {r}"));
        let same = match e.detail() {
            Detail::UFuncTypes { ufunc: name, dtypes } => {
                let instance = |t: &Option<TypeArg>| match t {
                    Some(TypeArg::Instance(d)) => Some(d.clone()),
                    None => None,
                    Some(TypeArg::Class(class)) => panic!("{class}: a dtype was expected"),
                };
                r["cast"].is_null()
                    && ufunc.name() == name
                    && dtypes.iter().map(instance).collect::<Vec<_>>() == texts("dtypes")
            }
            Detail::UFuncCast { ufunc: name, casting, from, to, index } => {
                let cast = &r["cast"];
                ufunc.name() == name
                    && cast[0].as_str().map(dtype).as_ref() == Some(from)
                    && cast[1].as_str().map(dtype).as_ref() == Some(to)
                    && cast[2].as_str() == Some(casting.to_string().as_str())
                    && cast[3].as_u64() == Some(*index as u64)
            }
            _ => false,
        };
        c.check(same, || format!("{:?}: {r}", e.message()));
    }
    c.finish();
}

/// Mistakes of the caller that no Python code can make.
#[test]
fn signature_of_wrong_length() {
    let add = builtin("add");
    let query = TypeQuery {
        casting: Casting::Safe,
        operands: &[Some(DType::F64), Some(DType::F64), None],
        weak: &[],
        signature: &[Some(DType::F64.class()); 2],
    };
    let e = add.type_resolver()(add, &query).unwrap_err();
    assert_eq!(e.message(), "a type-tuple must be specified of length 3 for ufunc 'add'");
}

/// Only `astype` knows this rule. NumPy looks at it before anything else.
#[test]
fn same_value_is_no_casting_rule() {
    let opts = ResolveOpts { casting: Casting::SameValue, ..ResolveOpts::default() };
    let e = table::ADD.resolve_dtypes(&[], &opts).unwrap_err();
    let wanted = "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' (got \
                  'same_value')";
    assert_eq!(e.message(), wanted);
}

/// Whose loops does a case ask for?
#[derive(Clone, Copy, PartialEq, Debug)]
enum Loops {
    /// Old style rows for numbers.
    Rows,
    /// Comparisons with a plain integer of any size.
    PlainIntegers,
    RealImag,
    /// None for structures, but the search for one asks about casts.
    Structures,
    Strings,
    Objects,
    DateTimes,
    DateTimesAndObjects,
}

fn loops(case: &Case) -> Loops {
    let name = case.ufunc.name();
    let comparison =
        ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"].contains(&name);
    let found = !case.expected.starts_with('!');
    let texts = case.names.iter().chain(case.signature.iter().flatten());
    let is_string = |t: &&str| t.trim_start_matches('>').starts_with(['S', 'U']);
    // The ufuncs that are only for strings have no old style rows.
    let strings = case.ufunc.types().is_empty() || texts.copied().any(|t| is_string(&t));
    // Two plain integers are compared as objects.
    let inputs = &case.names[..case.ufunc.nin()];
    let others = inputs.iter().any(|t| t.trim_start_matches('>').starts_with(['O', 'm', 'M']));
    let plain_integer = comparison && found && case.names.contains(&"int") && !others;
    // An object as it is still has to be cast to its own dtype, also where the output fails later.
    let object = case.names.contains(&"O") && (found || case.expected.contains("OutputCasting"));
    let is_time = |t: &&str| t.trim_start_matches('>').starts_with(['m', 'M']);
    let times = case.names.iter().any(is_time);
    match case.kinds() {
        _ if matches!(name, "real" | "imag") && !object => Loops::RealImag,
        _ if strings && (times || case.signature.iter().flatten().any(is_time)) => Loops::DateTimes,
        _ if strings && (case.names.contains(&"O") || case.expected.contains('O')) => {
            Loops::Objects
        }
        _ if strings => Loops::Strings,
        // The result may still have to be cast to the dtype of the output.
        _ if plain_integer && times => Loops::DateTimes,
        _ if plain_integer && (object || case.expected.contains('O')) => Loops::Objects,
        _ if plain_integer && case.expected.contains(['m', 'M']) => Loops::DateTimes,
        _ if plain_integer => Loops::PlainIntegers,
        Casts::Numbers => Loops::Rows,
        Casts::Strings => Loops::Structures,
        Casts::Objects => Loops::Objects,
        Casts::DateTimes => Loops::DateTimes,
        Casts::DateTimesAndObjects => Loops::DateTimesAndObjects,
    }
}

/// The whole way, from operands to loop (`ufunc.resolve_dtypes`).
fn resolve_dtypes(part: Loops) {
    let mut c = Checker::new(format!("resolve_dtypes, loops: {part:?}"));
    let mut check = |case: &Case| {
        if loops(case) != part {
            return;
        }
        let arg = |(name, op): (&&str, &Option<(DType, bool)>)| match (*name, op) {
            ("int", _) => DTypeArg::Number(DTypeClass::PyInt),
            ("float", _) => DTypeArg::Number(DTypeClass::PyFloat),
            ("complex", _) => DTypeArg::Number(DTypeClass::PyComplex),
            (_, Some((dtype, _))) => dtype.clone().into(),
            (_, None) => DTypeArg::Missing,
        };
        let dtypes: Vec<DTypeArg> = case.names.iter().zip(&case.ops).map(arg).collect();
        let signature = case.signature.iter().map(|s| s.map(|s| TypeArg::Class(dtype(s).class())));
        let opts = ResolveOpts {
            signature: signature.collect(),
            casting: case.casting,
            reduction: case.reduction,
        };
        case.check(&mut c, case.ufunc.resolve_dtypes(&dtypes, &opts));
    };
    replay("resolve_dtypes", builtin, &mut check);
    replay("random_resolve_dtypes", builtin, &mut check);
    c.finish();
}

#[test]
fn resolve_dtypes_with_numbers() {
    resolve_dtypes(Loops::Rows);
}

#[test]
fn resolve_dtypes_with_plain_integers() {
    resolve_dtypes(Loops::PlainIntegers);
}

#[test]
fn resolve_dtypes_of_real_and_imag() {
    resolve_dtypes(Loops::RealImag);
}

#[test]
fn resolve_dtypes_with_structures() {
    resolve_dtypes(Loops::Structures);
}

#[test]
fn resolve_dtypes_with_strings() {
    resolve_dtypes(Loops::Strings);
}

#[test]
fn resolve_dtypes_with_objects() {
    resolve_dtypes(Loops::Objects);
}

#[test]
fn resolve_dtypes_with_datetimes() {
    resolve_dtypes(Loops::DateTimes);
}

#[test]
#[ignore = "late: needs F-object"]
fn resolve_dtypes_with_datetimes_and_objects() {
    resolve_dtypes(Loops::DateTimesAndObjects);
}

/// The dtype of an operand that the signature overrules still matters to the old rules, and
/// so does that of an output, whatever was asked before.
#[test]
fn earlier_calls_have_no_influence() {
    let ask = |ops: [&str; 2], fixed: [Option<&str>; 3], casting| {
        let mut dtypes: Vec<DTypeArg> = ops.iter().map(|t| dtype(t).into()).collect();
        dtypes.push(DTypeArg::Missing);
        let signature = fixed.iter().map(|s| s.map(|s| TypeArg::Class(dtype(s).class())));
        let opts = ResolveOpts { signature: signature.collect(), casting, reduction: false };
        table::ADD.resolve_dtypes(&dtypes, &opts).map(|d| d.to_vec())
    };
    for _ in 0..2 {
        let double = [None, Some("d"), None];
        let found = ask(["f", "d"], double, Casting::Unsafe).unwrap();
        assert_eq!(found, vec![DType::F64; 3]);
        let e = ask(["f", "m[s]"], double, Casting::Unsafe).unwrap_err();
        let wanted = "ufunc 'add' cannot use operands with types dtype('float32') and \
                      dtype('<m8[s]')";
        assert_eq!(e.message(), wanted);
    }
    let unsupported = "ufunc 'remainder' not supported for the input types, and the inputs could \
                       not be safely coerced to any supported types according to the casting \
                       rule ''safe''";
    for _ in 0..2 {
        let mut dtypes = vec![dtype("F").into(), dtype("l").into(), DTypeArg::Missing];
        let opts = ResolveOpts { casting: Casting::Unsafe, ..ResolveOpts::default() };
        let e = table::REMAINDER.resolve_dtypes(&dtypes, &opts).unwrap_err();
        assert_eq!(e.message(), unsupported);
        dtypes[2] = dtype("O").into();
        let _ = table::REMAINDER.resolve_dtypes(&dtypes, &opts);
    }
    // Casts of structures depend on the fields, not only on the class.
    let ask = |text: &str, casting| {
        let signature = [None, Some(TypeArg::Class(dtype("e").class()))];
        let opts =
            ResolveOpts { signature: signature.into_iter().collect(), casting, reduction: false };
        table::POSITIVE.resolve_dtypes(&[dtype(text).into(), DTypeArg::Missing], &opts)
    };
    for _ in 0..2 {
        assert_eq!(ask("V8", Casting::Unsafe).unwrap()[..], [dtype("e"), dtype("e")]);
        let e = ask("{f0:i@0,f1:d@4}12", Casting::Safe).unwrap_err();
        let wanted = "Cannot cast ufunc 'positive' input from dtype([('f0', '<i4'), ('f1', \
                      '<f8')]) to dtype('float16') with casting rule 'unsafe'";
        assert_eq!(e.message(), wanted);
    }
}
