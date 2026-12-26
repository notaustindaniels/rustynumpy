//! What `signature=` and `dtype=` of a ufunc mean, against
//! `tools/golden/gen_ufunc_signatures.py`.

use rustynumpy_core::dtype::{
    ByteOrder, DType, DTypeClass, DateTimeMeta, DateTimeUnit, Field, TypeArg, TypeNum,
    VStringParams,
};
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::ufunc::{Classes, DTypeSignature, Identity, ResolveOpts, UFunc, table};
use rustynumpy_testkit::raw::{Checker, Value, records};

fn dtype(text: &str) -> DType {
    let seconds = DateTimeMeta::new(DateTimeUnit::S, 1);
    match text {
        ">f4" => DType::F32.with_byteorder(ByteOrder::Swapped),
        ">f8" => DType::F64.with_byteorder(ByteOrder::Swapped),
        ">i8" => DType::I64.with_byteorder(ByteOrder::Swapped),
        ">M8" => DType::datetime(DateTimeMeta::GENERIC).with_byteorder(ByteOrder::Swapped),
        "f4" => DType::F32,
        "i8" => DType::I64,
        "u1" => DType::U8,
        "S5" => DType::bytes(5),
        "U3" => DType::str_(3),
        "V8" => DType::void(8),
        "M8" => DType::datetime(DateTimeMeta::GENERIC),
        "m8" => DType::timedelta(DateTimeMeta::GENERIC),
        "M8[s]" => DType::datetime(seconds),
        "m8[s]" => DType::timedelta(seconds),
        "T" => DType::vstring(VStringParams::default()),
        "i4,f8" => {
            let field =
                |name: &str, dtype, offset| Field { name: name.into(), title: None, dtype, offset };
            let fields = vec![field("f0", DType::I32, 0), field("f1", DType::F64, 4)];
            // SAFETY: the fields are next to each other and hold no objects.
            unsafe { DType::struct_unchecked(fields, 12, 1, false) }
        }
        _ => TypeNum::from_char(text.parse().unwrap()).unwrap().into(),
    }
}

fn arg(v: &Value) -> Option<TypeArg> {
    v.as_str().filter(|&t| t != "-").map(|t| TypeArg::Instance(dtype(t)))
}

fn error_text(e: &Error) -> String {
    format!("!{}: {}", e.kind().python_name(), e.message())
}

/// The classes of a signature, or what a call says about it.
fn classes(ufunc: &UFunc, signature: Result<DTypeSignature>) -> Result<Classes> {
    let signature = signature?;
    let classes = signature.iter().map(|s| s.as_ref().map(TypeArg::class)).collect();
    // Without operands the call comes no further than this.
    let e = ufunc
        .resolve_dtypes(&[], &ResolveOpts { signature, ..ResolveOpts::default() })
        .expect_err("a call without operands");
    match e.message().starts_with("resolve_dtypes: The dtypes must be a tuple") {
        true => Ok(classes),
        false => Err(e),
    }
}

#[test]
fn signatures() {
    let mut c = Checker::new("ufunc signatures");
    for r in records(env!("CARGO_MANIFEST_DIR"), "ufunc_signatures") {
        let name = r["u"].as_str().unwrap();
        let ufunc: &UFunc = table::ALL.iter().find(|u| u.name() == name).unwrap();
        let signature = if let Some(items) = r["tuple"].as_array() {
            ufunc.signature_from_tuple(&items.iter().map(arg).collect::<Vec<_>>())
        } else if let Some(text) = r["text"].as_str() {
            ufunc.signature_from_str(text)
        } else if let Some(i) = r["abstract"].as_u64() {
            let mut signature = vec![None; ufunc.nargs()];
            signature[i as usize] = Some(TypeArg::Class(DTypeClass::PyInt));
            ufunc.signature_from_tuple(&signature)
        } else {
            ufunc.signature_from_dtype(arg(&r["dtype"]).unwrap())
        };
        let got = classes(ufunc, signature);
        let same = match (&got, &r["r"]) {
            (Err(e), Value::String(expected)) => error_text(e) == *expected,
            (Ok(classes), Value::Array(expected)) => {
                let class = |v: &Value| match v.as_str().unwrap() {
                    "-" => None,
                    text => Some(dtype(text).class()),
                };
                classes[..] == expected.iter().map(class).collect::<Vec<_>>()
            }
            _ => false,
        };
        c.check(same, || format!("{r}\n    got {:?}", got.as_ref().map_err(error_text)));
    }
    c.finish();
}

#[test]
fn one_operand_and_no_outputs() {
    let sink = UFunc::new("sink", 1, 0, Identity::None, None, vec![]).unwrap();
    let float = TypeArg::Instance(DType::F64);
    let e = sink.signature_from_dtype(float.clone()).unwrap_err();
    assert_eq!(error_text(&e), "!TypeError: Cannot provide `dtype` when a ufunc has no outputs");
    // The only case in which one code or one class is enough.
    let one = [Some(DTypeClass::from(TypeNum::Double))];
    let found = |u: &UFunc, text| {
        let signature = u.signature_from_str(text).unwrap();
        signature.iter().map(|s| s.as_ref().map(TypeArg::class)).collect::<Vec<_>>()
    };
    assert_eq!(found(&sink, "d"), one);
    assert_eq!(found(&sink, "d->"), one);
    assert_eq!(sink.signature_from_tuple(&[Some(float)]).unwrap().len(), 1);
    assert!(sink.signature_from_tuple(&[None]).unwrap()[0].is_none());
    let source = UFunc::new("source", 0, 1, Identity::None, None, vec![]).unwrap();
    assert_eq!(found(&source, "->d"), one);
    assert_eq!(found(&source, "d"), one);
}
