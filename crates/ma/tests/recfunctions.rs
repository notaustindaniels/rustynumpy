//! Functions on structured arrays.

mod records;

use rustynumpy_core::dtype::FieldSpec;
use rustynumpy_core::{Axis, NdArray, Result, bail};
use rustynumpy_lib::rec::RecArray;
use rustynumpy_ma::MaArg;
use rustynumpy_ma::recfunctions::*;
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use records::{describe, structured, value};

fn result(a: impl Into<StructuredArray>) -> Result<Value> {
    describe(&a.into(), false)
}

/// The arrays of a list. What is not a description is a plain array.
fn arrays(arg: &Arg) -> Vec<StructuredArray> {
    let v = arg.value();
    let (Value::List(items) | Value::Tuple(items)) = &v else { panic!("a list of arrays") };
    items.iter().map(structured).collect()
}

fn strings(arg: &Arg) -> Vec<String> {
    match arg.value() {
        Value::Str(_) => vec![arg.clone().str()],
        _ => arg.clone().items().into_iter().map(Arg::str).collect(),
    }
}

/// `[(name, value)]`, which NumPy has as a dictionary.
fn pairs<T>(arg: Arg, get: impl Fn(Arg) -> T) -> Vec<(String, T)> {
    let pair = |pair: Arg| {
        let mut items = pair.items().into_iter();
        (items.next().unwrap().str(), get(items.next().unwrap()))
    };
    arg.items().into_iter().map(pair).collect()
}

fn defaults(arg: Option<Arg>) -> Vec<(String, MaArg)> {
    arg.filter(|v| !v.is_none()).map_or_else(Vec::new, |v| pairs(v, |v| value(&v.value())))
}

fn names_value(names: &[FieldName]) -> Value {
    let entry = |name: &FieldName| match name {
        FieldName::Name(name) => Value::str(name),
        FieldName::Nested(name, inner) => Value::Tuple(vec![Value::str(name), names_value(inner)]),
    };
    Value::Tuple(names.iter().map(entry).collect())
}

fn texts(names: Vec<String>) -> Vec<Value> {
    names.iter().map(|name| Value::str(name)).collect()
}

fn along(name: &str, a: &StructuredArray, axis: isize) -> Result<StructuredArray> {
    let axes = Axis::from(axis);
    let (a, records) = (a.data(), matches!(a, StructuredArray::Records(_)));
    let out: NdArray = match name {
        "mean" => a.mean(axes)?,
        "sum" => a.sum(axes)?,
        "max" => a.max(axes)?,
        "cumsum" => a.cumsum(axes)?,
        "sort" => rustynumpy_core::sorting::sort(a, axes)?,
        name => bail!(Value, "no function {name}"),
    };
    Ok(if records { RecArray::from_ndarray(out).into() } else { out.into() })
}

fn unstructured(a: impl Into<StructuredArray>, case: &Case) -> Result<StructuredArray> {
    let opts = StructuredToUnstructuredOpts {
        dtype: case.opt_kwarg("dtype").map(Arg::dtype),
        copy: case.kwarg_or("copy", false, Arg::bool),
        casting: case.kwarg_or("casting", rustynumpy_core::Casting::Unsafe, Arg::casting),
        ..Default::default()
    };
    structured_to_unstructured_with(a, &opts)
}

fn run(case: &Case) -> Result<Value> {
    let flag = |name: &str, default: bool| case.kwarg_or(name, default, Arg::bool);
    let a = || structured(&case.arg(0).value());
    let b = || structured(&case.arg(1).value());
    let repack = || RepackFieldsOpts {
        align: flag("align", false),
        recurse: flag("recurse", false),
        ..Default::default()
    };
    let drop = || DropFieldsOpts {
        usemask: flag("usemask", true),
        asrecarray: flag("asrecarray", false),
        ..Default::default()
    };
    let fill_value = || match case.opt_kwarg("fill_value") {
        None => MergeArraysOpts::default().fill_value,
        Some(v) => v.opt(|v| value(&v.value())),
    };
    match case.op() {
        "get_names" => get_names(&case.arg(0).dtype()).map(|names| names_value(&names)),
        "get_names_flat" => {
            get_names_flat(&case.arg(0).dtype()).map(|names| Value::Tuple(texts(names)))
        }
        "flatten_descr" => {
            let fields = flatten_descr(&case.arg(0).dtype())?;
            let entry = |(name, dtype): (String, _)| {
                Value::from((Value::str(&name), { Value::DType(dtype) }))
            };
            Ok(Value::Tuple(fields.into_iter().map(entry).collect()))
        }
        "get_fieldstructure" => {
            let last = case.opt_arg(1).map(Arg::str);
            let given = case.opt_arg(2).map_or_else(Vec::new, |v| {
                v.entries().into_iter().map(|(name, path)| (name, strings(&path))).collect()
            });
            let found = get_fieldstructure_with(&case.arg(0).dtype(), last.as_deref(), given)?;
            let entry = |(name, path): (String, _)| (Value::str(&name), Value::List(texts(path)));
            Ok(Value::Dict(found.into_iter().map(entry).collect()))
        }
        "repack_dtype" => {
            let opts = repack();
            case.arg(0).dtype().repack_fields(opts.align, opts.recurse).map(Value::DType)
        }
        "repack_fields" => result(repack_fields_with(a(), &repack())?),
        "repack_view" => repack_fields(case.arg(0).array()).map(|a| Value::Array(a.into_data())),
        "recursive_fill_fields" => result(recursive_fill_fields(a(), b())?),
        "drop_fields" => result(drop_fields_with(a(), &strings(&case.arg(1)), &drop())?),
        "rec_drop_fields" => result(rec_drop_fields(a(), &strings(&case.arg(1)))?),
        "rename_fields" => result(rename_fields(a(), &pairs(case.arg(1), |v| v.str()))?),
        op @ ("append_fields" | "rec_append_fields") => {
            let names = strings(&case.arg(1));
            let data = match case.arg(1).value() {
                Value::Str(_) => vec![structured(&case.arg(2).value())],
                _ => arrays(&case.arg(2)),
            };
            let dtypes = case
                .opt_kwarg("dtypes")
                .map(|v| v.items().into_iter().map(Arg::dtype).collect::<Vec<_>>());
            if op == "rec_append_fields" {
                return result(rec_append_fields_with(a(), &names, &data, dtypes)?);
            }
            let opts = AppendFieldsOpts {
                dtypes,
                fill_value: fill_value(),
                usemask: flag("usemask", true),
                asrecarray: flag("asrecarray", false),
                ..Default::default()
            };
            result(append_fields_with(a(), &names, &data, &opts)?)
        }
        "assign_fields_by_name" => {
            let opts = AssignFieldsByNameOpts {
                zero_unassigned: flag("zero_unassigned", true),
                ..Default::default()
            };
            result(assign_fields_by_name_with(a(), b(), &opts)?)
        }
        "require_fields" => result(require_fields(a(), case.arg(1).dtype())?),
        op @ ("merge_arrays" | "merge_one") => {
            let opts = MergeArraysOpts {
                fill_value: fill_value(),
                flatten: flag("flatten", false),
                usemask: flag("usemask", false),
                asrecarray: flag("asrecarray", false),
                ..Default::default()
            };
            match op {
                "merge_one" => result(merge_arrays_with(&[a()], &opts)?),
                _ => result(merge_arrays_with(&arrays(&case.arg(0)), &opts)?),
            }
        }
        "stack_arrays" => {
            let opts = StackArraysOpts {
                defaults: defaults(case.opt_arg(1)),
                usemask: flag("usemask", true),
                asrecarray: flag("asrecarray", false),
                autoconvert: flag("autoconvert", false),
                ..Default::default()
            };
            result(stack_arrays_with(&arrays(&case.arg(0)), &opts)?)
        }
        "stack_one" => result(stack_arrays(&[a()])?),
        "find_duplicates" => {
            let return_index = flag("return_index", false);
            let opts = FindDuplicatesOpts {
                key: case.opt_kwarg("key").and_then(Arg::opt_str),
                ignoremask: flag("ignoremask", true),
                return_index,
                ..Default::default()
            };
            let found = find_duplicates_with(a(), &opts)?;
            assert_eq!(found.index.is_some(), return_index);
            let duplicates = result(found.duplicates)?;
            Ok(match found.index {
                Some(index) => Value::Tuple(vec![duplicates, Value::Array(index)]),
                None => duplicates,
            })
        }
        op @ ("join_by" | "rec_join") => {
            let default = JoinByOpts::default();
            let (key, r1) = (strings(&case.arg(0)), b());
            let r2 = structured(&case.arg(2).value());
            let opts = JoinByOpts {
                jointype: case.kwarg_or("jointype", Ok(default.jointype), |v| v.str().parse())?,
                r1postfix: case.kwarg_or("r1postfix", default.r1postfix, Arg::str),
                r2postfix: case.kwarg_or("r2postfix", default.r2postfix, Arg::str),
                defaults: defaults(case.opt_arg(3).or_else(|| case.opt_kwarg("defaults"))),
                usemask: flag("usemask", true),
                asrecarray: flag("asrecarray", false),
                ..Default::default()
            };
            match op {
                "join_by" => result(join_by_with(&key, r1, r2, &opts)?),
                _ => result(rec_join_with(&key, r1, r2, &opts)?),
            }
        }
        "structured_to_unstructured" => {
            unstructured(case.arg(0).array(), case).map(|a| Value::Array(a.into_data()))
        }
        "structured_to_unstructured_of" => result(unstructured(a(), case)?),
        "unstructured_to_structured" => {
            let opts = UnstructuredToStructuredOpts {
                dtype: case.opt_arg(1).map(Arg::dtype),
                names: case.opt_kwarg("names").and_then(|v| v.opt(|v| strings(&v))),
                align: flag("align", false),
                copy: flag("copy", false),
                casting: case.kwarg_or("casting", rustynumpy_core::Casting::Unsafe, Arg::casting),
                ..Default::default()
            };
            unstructured_to_structured_with(&case.arg(0).array(), &opts).map(Value::Array)
        }
        "apply_along_fields" => {
            let name = case.arg(0).str();
            result(apply_along_fields(|a, axis| along(&name, a, axis), b())?)
        }
        op => unknown(op),
    }
}

/// The memory of the results of these functions matters.
fn shares(case: &Case) -> bool {
    case.op().ends_with("structured") && case.op() != "repack_view"
}

#[test]
fn structured_arrays() {
    golden!("recfunctions").layout_if(shares).run(run);
}

#[test]
fn random() {
    golden!("recfunctions_random").layout_if(shares).run(run);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn casts_of_times() {
    golden!("recfunctions_time_casts").layout_if(|_| true).run(run);
}

#[test]
#[ignore = "late: needs M-core-a2"]
fn objects() {
    golden!("recfunctions_objects").run(run);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn strings_of_any_length() {
    golden!("recfunctions_strings").run(run);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("recfunctions_times").run(run);
}

#[test]
fn memory_is_shared() {
    let fields = [FieldSpec::new("x", rustynumpy_core::DType::I32), {
        FieldSpec::new("y", rustynumpy_core::DType::I32)
    }];
    let dtype = rustynumpy_core::DType::from_list(&fields, false).unwrap();
    let a = rustynumpy_core::create::zeros([2], dtype.clone()).unwrap();
    let flat = structured_to_unstructured(&a).unwrap().into_data();
    flat.fill(3).unwrap();
    assert_eq!(a.to_string(), "[(3, 3) (3, 3)]");
    let opts = UnstructuredToStructuredOpts { dtype: Some(dtype), ..Default::default() };
    let back = unstructured_to_structured_with(&flat, &opts).unwrap();
    back.fill(4).unwrap();
    assert_eq!(a.to_string(), "[(4, 4) (4, 4)]");
}
