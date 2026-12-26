//! Which loops calls and reductions would use (`ufunc.resolve_dtypes`).

use super::*;
use crate::ufunc::resolve::{OperandSpec, resolve_dtypes};

fn operand(text: &str) -> OperandSpec {
    match text {
        "-" => OperandSpec::Open,
        "int" => OperandSpec::Scalar(DTypeClass::PyInt),
        "float" => OperandSpec::Scalar(DTypeClass::PyFloat),
        "complex" => OperandSpec::Scalar(DTypeClass::PyComplex),
        text => OperandSpec::DType(dt(text)),
    }
}

fn class(text: &str) -> Option<DTypeClass> {
    match text {
        "-" => None,
        // In the table, a `long` has 64 bits.
        "l" => Some(DTypeClass::Num(TypeNum::INT64)),
        "L" => Some(DTypeClass::Num(TypeNum::UINT64)),
        text => Some(DTypeClass::Num(dt(text).num())),
    }
}

/// Unlike the type string this tells all types apart.
fn text(dtype: &DType) -> String {
    match dtype.num() {
        TypeNum::LongLong if LONG_IS_64 => "q".to_string(),
        TypeNum::ULongLong if LONG_IS_64 => "Q".to_string(),
        TypeNum::VString => "T".to_string(),
        _ => dtype.typestr(),
    }
}

fn resolve(name: &str, operands: &str, signature: &str, casting: Casting, kind: &str) -> String {
    let given: Vec<OperandSpec> = operands.split(',').map(operand).collect();
    let signature: Vec<Option<DTypeClass>> = signature.split(',').map(class).collect();
    match resolve_dtypes(find(name), &given, &signature, casting, kind == "reduce") {
        Ok(resolved) => {
            let dtypes: Vec<String> = resolved.dtypes().iter().map(text).collect();
            dtypes.join(" ")
        }
        Err(error) => describe(&error).replace('\n', "\\n"),
    }
}

/// `resolution.py` has written the table with the results of NumPy.
#[test]
fn random_calls() {
    let mut wrong = Vec::new();
    for line in include_str!("resolution.txt").lines() {
        let fields: Vec<&str> = line.split(';').collect();
        let [name, operands, signature, casting, kind, expected] = fields[..] else {
            panic!("strange line: {line}");
        };
        let mut expected = expected.to_owned();
        if !LONG_IS_64 && !expected.contains("Error") {
            expected = expected.replace('q', "<i8").replace('Q', "<u8");
        }
        let casting = match casting {
            "no" => Casting::No,
            "equiv" => Casting::Equiv,
            "safe" => Casting::Safe,
            "same_kind" => Casting::SameKind,
            _ => Casting::Unsafe,
        };
        let result = resolve(name, operands, signature, casting, kind);
        if result != expected && !(says_no_loop(name, &expected) && says_no_loop(name, &result)) {
            wrong.push(format!("{line}\n  gives {result}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn arguments_are_checked() {
    let resolve =
        |name: &str, given: &[OperandSpec], signature: &[Option<DTypeClass>], is_reduction| {
            let result = resolve_dtypes(
                find(name),
                given,
                signature,
                Casting::SameKind,
                is_reduction,
            );
            describe(&result.err().unwrap())
        };
    let (open, double) = (OperandSpec::Open, OperandSpec::DType(dt("f8")));
    let class = Some(DTypeClass::Num(TypeNum::Double));
    assert_eq!(
        resolve("add", &[double.clone(), double.clone()], &[], false),
        "TypeError: resolve_dtypes: The dtypes must be a tuple of `ufunc.nargs` length."
    );
    assert_eq!(
        resolve(
            "add",
            &[double.clone(), open.clone(), open.clone()],
            &[],
            false
        ),
        "TypeError: All input dtypes must be provided (except the first one in \
         reductions)"
    );
    assert_eq!(
        resolve(
            "add",
            &[open.clone(), open.clone(), open.clone()],
            &[],
            true
        ),
        "TypeError: All input dtypes must be provided (except the first one in \
         reductions)"
    );
    assert_eq!(
        resolve("sin", &[double.clone(), open.clone()], &[], true),
        "ValueError: ufunc is not compatible with reduction operations."
    );
    assert_eq!(
        resolve(
            "add",
            &[open.clone(), double.clone(), double.clone()],
            &[],
            true
        ),
        "TypeError: Output dtype must not be passed for reductions, pass the first \
         input instead."
    );
    assert_eq!(
        resolve(
            "add",
            &[open.clone(), double.clone(), open.clone()],
            &[None, None, class],
            true
        ),
        "ValueError: Reduction signature must end with None, instead pass the first \
         DType in the signature."
    );
}

/// A type resolver may choose dtypes without knowing about the signature. Whether
/// there is a loop for them turns out later.
#[test]
fn some_loops_do_not_exist() {
    let date = OperandSpec::DType(dt("M8[s]"));
    let signature = [Some(DTypeClass::Num(TypeNum::Timedelta)), None];
    let given = [date, OperandSpec::Open];
    let casting = Casting::SameKind;
    let resolved = resolve_dtypes(find("positive"), &given, &signature, casting, false).unwrap();
    assert_eq!(resolved.dtypes(), [dt("M8[s]"), dt("M8[s]")]);
    let error = resolved.bind(&[Some(8), Some(8)]).err().unwrap();
    assert_eq!(
        describe(&error),
        "UFuncTypeError: ufunc 'positive' did not contain a loop with signature \
         matching types dtype('<M8[s]') -> dtype('<M8[s]')"
    );
    let date = array("M8[s]", &[2], &[0.0; 2]);
    let args = CallArgs {
        inputs: &[(&date).into()],
        signature: &signature,
        ..CallArgs::new(&[])
    };
    assert_eq!(
        describe(&call_with("positive", args).err().unwrap()),
        describe(&error)
    );
}
