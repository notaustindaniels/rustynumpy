//! The other ways to make and look at dtypes: fields, sentinels, metadata, dtypes from outside
//! of the crate, the array interface. Mined from `test_dtype.py`, `test_multiarray.py` and
//! `test_numerictypes.py`; values recorded from NumPy.

use std::any::Any;
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, LazyLock};

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::cast::{CastInfo, CastLoop, CastOpts};
use rustynumpy_core::create::zeros;
use rustynumpy_core::dtype::pep3118::{self, Placement};
use rustynumpy_core::dtype::{
    ByteOrder, DType, DTypeClass, DateTimeMeta, DateTimeUnit, Descr, DescrField, Field, FieldSpec,
    NaKind, NaObject, ScalarType, StructBuilder, Title, TupleArg, TypeArg, TypeNum, UserClass,
    UserDType, UserParams, VStringParams, can_cast, parse_type_string, promote_types,
};
use rustynumpy_core::dtype_ops::DTypeOps;
use rustynumpy_core::object::value::Constant;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{ErrorKind, Result, bail};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{Checker, Value as Json, json};

use crate::build::{assert_error, build, error_json, list, property, text};

fn records(kind: &str) -> Vec<Json> {
    let records: Vec<Json> =
        golden_records!("dtype_other").into_iter().filter(|r| r["kind"] == kind).collect();
    assert!(!records.is_empty(), "no records of kind {kind}");
    records
}

/// The `repr` of a dtype or `{"error": ..}`, as the generator writes outcomes.
fn outcome(d: Result<DType>) -> Json {
    match d {
        Ok(d) => json!(format!("{d:?}")),
        Err(e) => json!({ "error": error_json(&e) }),
    }
}

#[test]
fn fields_by_name_and_index() {
    let mut c = Checker::new("dtype[key]");
    for r in records("access") {
        let d = build(&r["spec"], false).unwrap();
        let field = match r["key"].as_i64() {
            Some(i) => d.get_field_at(i as isize),
            None => d.get_field(text(&r["key"])),
        };
        let got = outcome(field.map(|f| f.dtype.clone()));
        c.check(got == r["result"], || format!("{}[{}]: {got}", r["spec"], r["key"]));
    }
    c.finish();
}

#[test]
fn packed_ctypes_structures() {
    let mut c = Checker::new("ctypes structures");
    for r in records("ctypes") {
        let fields: Vec<FieldSpec> = list(&r["fields"])
            .iter()
            .map(|f| {
                let spec = FieldSpec::new(text(&f[0]), text(&f[1]).parse().unwrap());
                match f[2].as_u64() {
                    Some(n) => spec.shaped(&[n as usize]),
                    None => spec,
                }
            })
            .collect();
        let number = |key: &str| r[key].as_u64().unwrap() as usize;
        let got = outcome(DType::from_packed_ctypes(&fields, number("pack"), number("itemsize")));
        c.check(got == r["repr"], || format!("{r}: {got}"));
    }
    c.finish();
}

fn string_dtype(na: &Json, coerce: bool) -> DType {
    let sentinel = |object: Constant, kind: NaKind, name: &str| {
        Some(Arc::new(NaObject { object: Arc::new(object), kind, name: name.into() }))
    };
    let na = match (text(&na[0]), na[1].as_str()) {
        ("absent", _) => None,
        ("nan", _) => sentinel(Constant::Float(f64::NAN), NaKind::Nan, "nan"),
        (_, Some(s)) => sentinel(Constant::Str(s.into()), NaKind::Str(s.into()), s),
        _ => sentinel(Constant::None, NaKind::Other, "None"),
    };
    DType::vstring(VStringParams { na, no_coerce: !coerce })
}

#[test]
fn string_dtypes_with_sentinels() {
    let mut c = Checker::new("StringDType");
    let state = RandomState::new();
    let mut all: Vec<DType> = Vec::new();
    for r in records("string") {
        let d = string_dtype(&r["na"], r["coerce"] == true);
        for key in ["repr", "str", "typestr", "name", "descr"] {
            let got = property(&d, key);
            c.check(got == r[key], || format!("{key}: {got} instead of {}", r[key]));
        }
        all.push(d.clone());
        for (other, equal) in all.iter().zip(list(&r["equal"])) {
            c.check(json!(*other == d) == *equal, || format!("{other:?} == {d:?}: not {equal}"));
            c.check(*other != d || state.hash_one(other) == state.hash_one(&d), || {
                format!("hash of {d:?}")
            });
        }
    }
    c.finish();
}

#[test]
fn legacy_print_mode() {
    let mut c = Checker::new("legacy repr");
    for r in records("legacy") {
        let d = build(&r["spec"], false).unwrap();
        c.check(json!(d.legacy_repr()) == r["repr"], || format!("{r}: {}", d.legacy_repr()));
        c.check(json!(d.legacy_str()) == r["str"], || format!("{r}: {}", d.legacy_str()));
    }
    c.finish();
}

#[test]
fn some_type_strings_mean_classes() {
    let mut c = Checker::new("classes");
    for r in records("class") {
        let got = parse_type_string(text(&r["text"])).unwrap();
        let is_class = matches!(got, TypeArg::Class(_));
        c.check(json!(is_class) == r["is_class"], || format!("{r}"));
    }
    c.finish();
    assert_error(parse_type_string("nope"), ErrorKind::Type, "data type 'nope' not understood");
}

fn descr_fields(fields: &Json) -> Vec<DescrField> {
    let field = |f: &Json| {
        let mut descr = match &f[2] {
            Json::String(s) => Descr::Type(s.clone(), None),
            fields => Descr::Fields(descr_fields(fields)),
        };
        if let Some(shape) = f.get(3) {
            let shape = list(shape).iter().map(|n| n.as_u64().unwrap() as usize).collect();
            descr = Descr::SubArray(Box::new(descr), shape);
        }
        let title = f[1].as_str().map(|t| Title::Str(t.into()));
        DescrField { title, ..DescrField::new(text(&f[0]), descr) }
    };
    list(fields).iter().map(field).collect()
}

#[test]
fn dtypes_of_the_array_interface() {
    let mut c = Checker::new("array interface");
    for r in records("interface") {
        let descr = (!r["descr"].is_null()).then(|| descr_fields(&r["descr"]));
        let got = outcome(DType::from_interface(text(&r["typestr"]), descr.as_deref()));
        c.check(got == r["result"], || format!("{r}: {got}"));
    }
    c.finish();
}

#[test]
fn metadata_is_only_in_descr() {
    let mut c = Checker::new("metadata");
    let plain = DType::I32.with_metadata(Some(Arc::new(Constant::Int(PyInt::from(5i64)))));
    for r in records("metadata") {
        let fields = |specs: &[FieldSpec]| DType::from_list(specs, false).unwrap();
        let x = FieldSpec::new("x", plain.clone());
        let d = match text(&r["name"]) {
            "plain" => plain.clone(),
            "field" => fields(&[x, FieldSpec::new("y", DType::F32)]),
            "subarray" => fields(&[x.shaped(&[2])]),
            _ => fields(&[FieldSpec::new("x", DType::I32)])
                .with_metadata(Some(Arc::new(Constant::Int(PyInt::from(5i64))))),
        };
        let bare = r["repr"].as_str().unwrap();
        c.check(format!("{d:?}") == bare, || format!("{d:?} is not {bare}"));
        let descr = text(&property(&d, "descr")).replace(", 5)", ", {'a': 1})");
        c.check(r["descr"] == *descr, || format!("{descr} is not {}", r["descr"]));
        let without = d.with_metadata(None);
        c.check(r["equal"] == (d == without), || format!("{r}"));
    }
    c.finish();
}

/// `numpy._core._rational_tests.rational` and `_ScaledFloatTestDType`, as far as names go.
struct Named {
    class: &'static str,
    legacy: bool,
}

impl UserDType for Named {
    fn class_name(&self) -> &str {
        self.class
    }
    fn name(&self, _: &DType) -> String {
        if self.legacy { "rational".into() } else { "_ScaledFloatTestDType64".into() }
    }
    fn repr(&self, _: &DType) -> Option<String> {
        (!self.legacy).then(|| "_ScaledFloatTestDType(scaling=1.0)".into())
    }
    fn kind(&self) -> char {
        if self.legacy { 'V' } else { '\0' }
    }
    fn char(&self) -> char {
        if self.legacy { 'r' } else { '\0' }
    }
    fn itemsize(&self) -> usize {
        8
    }
    fn alignment(&self) -> usize {
        if self.legacy { 4 } else { 8 }
    }
    fn is_legacy(&self) -> bool {
        self.legacy
    }
    fn cast_info(&self, _: &DType, _: DTypeClass, _: Option<&DType>) -> Result<Option<CastInfo>> {
        Ok(None)
    }
    fn cast_loop(&self, _: &DType, _: &DType, _: CastOpts) -> Result<CastLoop> {
        bail!(Type, "no casts")
    }
    fn promote(&self, _: &DType, _: &DType) -> Result<Option<DType>> {
        Ok(None)
    }
    fn ops(&self) -> &DTypeOps {
        static OPS: LazyLock<DTypeOps> = LazyLock::new(DTypeOps::default);
        &OPS
    }
}

#[test]
fn dtypes_from_outside() {
    static RATIONAL: Named = Named { class: "numpy._core._rational_tests.rational", legacy: true };
    static SFLOAT: Named = Named { class: "numpy._ScaledFloatTestDType", legacy: false };
    // The number of the first legacy dtype, 256, is recorded.
    let rational = UserClass::register(&RATIONAL).unwrap().dtype(None);
    let sfloat = UserClass::register(&SFLOAT).unwrap().dtype(None);
    let mut c = Checker::new("user dtypes");
    for r in records("user") {
        let d = if r["name"] == "rational" { &rational } else { &sfloat };
        for (key, expected) in r["itself"].as_object().unwrap() {
            if key == "type" && expected.is_null() {
                continue;
            }
            let got = property(d, key);
            c.check(got == *expected, || format!("{key} of {d:?}: {got} instead of {expected}"));
        }
        let pair = "i4,i4".parse().unwrap();
        let mut check = |key: &str, got: Json| {
            c.check(got == r[key], || format!("{key} of {d:?}: {got} instead of {}", r[key]));
        };
        check("field", outcome(DType::from_list(&[FieldSpec::new("a", d.clone())], false)));
        check("subarray", outcome(DType::subarray(d.clone(), &[3])));
        check(
            "swapped",
            match d.newbyteorder("S") {
                Ok(d) => json!(d.typestr()),
                Err(e) => json!({ "error": error_json(&e) }),
            },
        );
        check(
            "buffer",
            match pep3118::format_of(d, Placement::Scalar) {
                Ok(format) => json!(format),
                Err(e) => json!({ "error": error_json(&e) }),
            },
        );
        // NumPy lets fields be put on `rational`; here such unions are for void only.
        assert!(d.with_view(&pair).is_err());
    }
    c.finish();
    assert_eq!(rational, rational.clone());
    assert_ne!(rational, sfloat);
    assert_ne!(rational, "V8".parse().unwrap());
    assert_eq!((rational.byteorder_char(), sfloat.byteorder_char()), ('=', '|'));

    static CLASS: Named = Named { class: "mod.Parametric", legacy: false };
    let class = UserClass::register(&CLASS).unwrap();
    let params: UserParams = Arc::new(2.5f64);
    let d = class.dtype(Some(params));
    assert_eq!((d.class(), d.type_number()), (DTypeClass::User(class), -1));
    assert_error(
        d.newbyteorder("S"),
        ErrorKind::Type,
        "Cannot use DescrNewByteOrder for this new style DTypes.",
    );
}

// --- without records: facts that do not depend on NumPy's data --------------------------------

#[test]
fn builders() {
    let i4 = DType::I32;
    let a = FieldSpec::new("a", DType::I8);
    let b = FieldSpec::new("b", i4.clone()).titled("t").shaped(&[2]);
    let d = DType::from_list(&[a.clone(), b.clone()], true).unwrap();
    assert_eq!(format!("{d:?}"), "dtype([('a', 'i1'), (('t', 'b'), '<i4', (2,))], align=True)");
    assert_eq!((d.itemsize(), d.alignment(), d.len(), d.is_empty()), (12, 4, 2, false));
    assert_eq!(d.names().unwrap().collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(d.get_field("t").unwrap().name, "b");

    let placed = DType::from_dict(&[a.clone().at(5), b.clone().at(8)], Some(20), false).unwrap();
    assert_eq!(
        format!("{placed:?}"),
        "dtype({'names': ['a', 'b'], 'formats': ['i1', ('<i4', (2,))], 'offsets': [5, 8], \
         'titles': [None, 't'], 'itemsize': 20})"
    );
    // Out of order by offset, and an entry for the title, as in `dtype.fields`.
    let title = FieldSpec { name: "t".into(), ..b.clone().at(4) };
    let fields = [b.clone().at(4), a.clone().at(0), title];
    assert_eq!(DType::from_field_dict(&fields, true).unwrap(), d);

    // Error messages of `test_bad_param`.
    let pair = |second: DType, offset| {
        [FieldSpec::new("f0", i4.clone()).at(0), FieldSpec::new("f1", second).at(offset)]
    };
    assert_error(
        DType::from_dict(&pair(DType::I8, 4), Some(4), false),
        ErrorKind::Value,
        "NumPy dtype descriptor requires 5 bytes, cannot override to smaller itemsize of 4",
    );
    assert_error(
        DType::from_dict(&pair(DType::I8, 4), Some(9), true),
        ErrorKind::Value,
        "NumPy dtype descriptor requires alignment of 4 bytes, which is not divisible into the \
         specified itemsize 9",
    );
    assert_error(
        DType::from_dict(&pair(DType::F32, 6), None, true),
        ErrorKind::Value,
        "offset 6 for NumPy dtype with fields is not divisible by the field alignment 4 with \
         align=True",
    );
}

#[test]
fn subarrays() {
    let d: DType = "(2,3)f8".parse().unwrap();
    assert_eq!((d.shape(), d.ndim(), d.itemsize()), (&[2, 3][..], 2, 48));
    assert_eq!(d.base(), &DType::F64);
    assert_eq!(DType::F64.shape(), [0usize; 0]);
    let too_many = vec![PyInt::from(1i64); 65];
    assert_error(
        DType::from_tuple(DType::I8, TupleArg::Ints(&too_many)),
        ErrorKind::Value,
        "invalid shape in fixed-type tuple.",
    );
    assert!(DType::subarray(DType::I8, &[1; 65]).is_err());
}

/// `np.dtype(('i4', [('a', '<i2'), ('b', '<i2')]))`: `np.promote_types(d, d)` is `d`.
#[test]
fn numbers_with_fields_stay_numbers() {
    let fields: DType = "i2,i2".parse().unwrap();
    let d = DType::from_tuple(DType::I32, TupleArg::DType(&fields)).unwrap();
    assert!(d.has_fields() && d.num() == TypeNum::Int);
    let same = promote_types(&d, &d).unwrap();
    assert!(same.has_fields() && same.num() == TypeNum::Int);
    let same = d.canonical().unwrap();
    assert!(same.has_fields() && same.num() == TypeNum::Int);
}

#[test]
fn deeply_nested_subarrays_can_be_dropped() {
    // `test_deep_subarray_dtype_dealloc`, with the same small stack.
    let build_and_drop = || {
        let mut d = DType::I32;
        for _ in 0..200_000 {
            d = DType::subarray(d, &[1]).unwrap();
        }
        let held = d.base().clone();
        drop(d);
        drop(held);
    };
    let thread = std::thread::Builder::new().stack_size(1 << 20).spawn(build_and_drop);
    thread.unwrap().join().unwrap();
}

#[test]
fn deeply_nested_subarrays_can_be_used() {
    let work = || {
        let nested =
            |item: DType| (0..100_000).fold(item, |d, _| DType::subarray(d, &[1]).unwrap());
        let (a, b, c) = (nested(DType::I32), nested(DType::I32), nested(DType::F32));
        assert!(a == b && a != c);
        let state = RandomState::new();
        assert_eq!(state.hash_one(&a), state.hash_one(&b));
        assert!(a.is_native() && !a.has_object() && !a.is_refcounted());
        assert!(nested(DType::OBJECT).has_object());
    };
    let thread = std::thread::Builder::new().stack_size(1 << 20).spawn(work);
    thread.unwrap().join().unwrap();
}

#[test]
fn deeply_nested_dtypes_do_not_overflow_the_stack() {
    let work = || {
        let field = |d| Field { name: "a".into(), title: None, dtype: d, offset: 0 };
        let mut d = DType::I32;
        for _ in 0..500 {
            d = DType::structured(vec![field(d)], 4, 1, false).unwrap();
        }
        assert_eq!(d.newbyteorder(">").unwrap().itemsize(), 4);
        assert_eq!(promote_types(&d, &d).unwrap(), d);
        assert!(can_cast(&d, &d, Casting::No).unwrap());
        let e = DType::structured(vec![field(d)], 4, 1, false).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Recursion);

        // Subarrays have no limit, but not everything can be done with them.
        let d = (0..100_000).fold(DType::I32, |d, _| DType::subarray(d, &[1]).unwrap());
        assert_eq!(d.newbyteorder(">").unwrap_err().kind(), ErrorKind::Recursion);
        assert_eq!(promote_types(&d, &d).unwrap_err().kind(), ErrorKind::Recursion);
        assert!(!can_cast(&d, &d, Casting::No).unwrap());
        assert_eq!(
            zeros([2], &d).unwrap_err().to_string(),
            "number of dimensions must be within [0, 64]"
        );
        assert!(DType::structured(vec![field(d)], 4, 1, false).is_err());
    };
    let thread = std::thread::Builder::new().stack_size(8 << 20).spawn(work);
    thread.unwrap().join().unwrap();
}

/// `TestBuiltin.test_dtype`: `<` is remembered, `=` and unions are not.
#[test]
fn byte_order_given_by_its_character() {
    let show = |d: &DType| format!("{d:?} {}", d.byteorder_char());
    let order = |d: &DType, order: &str| d.newbyteorder(order).unwrap();
    let d = DType::I64;
    assert_eq!(show(&order(&d, "<")), "dtype('<i8') <");
    assert_eq!(show(&order(&order(&d, "S"), "S")), "dtype('<i8') <");
    assert_eq!(show(&order(&order(&d, "<"), "=")), "dtype('int64') =");
    assert_eq!(show(&order(&DType::BOOL, "<")), "dtype('bool') |");
    assert_eq!(order(&d, "<"), d);
    assert!(order(&d, "<").is_native());
}

#[test]
fn handles_and_their_flags() {
    let d: DType = "i4,f8".parse().unwrap();
    assert!(d.is_unshared() && DType::F64.is_unshared());
    let other = d.clone();
    assert!(!d.is_unshared() && !other.is_unshared());
    let mut flags = d.ext_flags();
    assert!(!flags.holes);
    flags.holes = true;
    let copied = other.with_ext_flags(flags);
    assert!(copied.ext_flags().holes && !d.ext_flags().holes);
    drop(other);
    assert!(d.is_unshared() && copied.is_unshared());
    assert!(d.is_identical(&d.clone()) && d == copied);
}

/// `a.dtype.names = ...` changes the dtype of an array in place.
#[test]
fn arrays_with_renamed_fields() {
    let d: DType = "i4,f8".parse().unwrap();
    let a = NdArray::zeros(2, &d).unwrap();
    let renamed = d.with_names(&["x", "y"]).unwrap();
    let b = a.clone().with_dtype(renamed.clone());
    assert_eq!(b.dtype(), &renamed);
    assert!(b.storage().ptr_eq(a.storage()));
}

#[test]
#[should_panic(expected = "is not")]
fn arrays_keep_the_layout_of_their_fields() {
    let d: DType = "i4,f8".parse().unwrap();
    let a = NdArray::zeros(2, &d).unwrap();
    a.with_dtype("i4,i8".parse().unwrap());
}

/// A view gives a dtype its fields, not its type character.
#[test]
fn void_with_the_size_of_a_character() {
    let one: DType = "V1".parse().unwrap();
    let d = one.with_view(&"c".parse().unwrap()).unwrap();
    assert_eq!((d.char(), d.itemsize()), ('V', 1));
}

#[test]
fn titles_after_changes_of_the_fields() {
    let d = DType::from_list(&[FieldSpec::new("a", DType::I32).titled("T")], false).unwrap();
    let finds = |d: &DType| d.field("T").is_some();
    assert!(finds(&d));
    let renamed = d.with_names(&["b"]).unwrap();
    assert!(!finds(&renamed) && renamed.field("b").is_some());
    let swapped = d.newbyteorder("S").unwrap();
    assert!(!finds(&swapped));
    assert!(finds(&swapped.select_fields(&["a"]).unwrap()));
}

#[test]
fn removed_aliases_are_compared_like_c_strings() {
    assert_error(
        "int0\0x".parse::<DType>(),
        ErrorKind::Type,
        "Alias 'int0\\x00x' was removed in NumPy 2.0. Use a name without a digit at the end.",
    );
}

#[test]
fn fields_of_a_dict_need_offsets() {
    assert_error(
        DType::from_field_dict(&[FieldSpec::new("a", DType::I32)], false),
        ErrorKind::Value,
        "entry not a 2- or 3- tuple",
    );
}

#[test]
fn many_fields_with_objects() {
    let mut fields: Vec<FieldSpec> =
        (0..30_000).map(|i| FieldSpec::new(format!("f{i}"), DType::OBJECT).at(i * 8)).collect();
    // Empty fields overlap with nothing at the borders of others.
    fields.push(FieldSpec::new("empty", "V0".parse::<DType>().unwrap()).at(16));
    assert!(DType::from_dict(&fields, None, false).is_ok());
    fields.push(FieldSpec::new("last", DType::I8).at(29_999 * 8 + 7));
    assert_error(
        DType::from_dict(&fields, None, false),
        ErrorKind::Type,
        "Cannot create a NumPy dtype with overlapping object fields",
    );
}

/// `TestMonsterType` and `test_base_metadata_copied`
#[test]
fn nested_structures_and_their_metadata() {
    let pixel = [FieldSpec::new("r", DType::U8).titled("Red"), FieldSpec::new("b", DType::U8)];
    let build = |inner: DType| {
        let pixel = DType::from_dict(&pixel, None, false).unwrap();
        let fields = [
            FieldSpec::new("yo", DType::I64),
            FieldSpec::new("ye", pixel),
            FieldSpec::new("yi", inner).shaped(&[3, 2]),
        ];
        DType::from_list(&fields, false).unwrap()
    };
    let monster = build(build(DType::I64));
    assert_eq!(monster, build(build(DType::I64)));
    assert_ne!(monster, build(DType::I64));
    let metadata: rustynumpy_core::dtype::Metadata = Arc::new(Constant::Bool(true));
    let d = monster.with_metadata(Some(metadata));
    let view = DType::VOID0.with_view(&d).unwrap();
    assert_eq!(view, monster);
    assert!(view.metadata().is_some());
}

#[test]
fn record_types() {
    let record = DType::VOID0.with_scalar_type(Some(ScalarType::Record));
    assert_eq!((format!("{record:?}"), record.to_string()), ("dtype('V')".into(), "|V0".into()));
    assert_eq!(record.name(), "record");
    let fields: DType = DType::from_list(&[FieldSpec::new("a", DType::U16)], false).unwrap();
    let d = fields.to_record().unwrap();
    assert!(d.is_record());
    assert_eq!(format!("{d:?}"), "dtype((numpy.record, [('a', '<u2')]))");
    assert_eq!(d.to_string(), "(numpy.record, [('a', '<u2')])");
    assert_eq!(d.name(), "record16");
    // The scalar type counts neither for `==` nor for names of other dtypes' fields.
    assert_eq!(d, fields);
    let own = ScalarType::Other {
        class: Arc::new(()) as Arc<dyn Any + Send + Sync>,
        module: "mod".into(),
        name: "Point".into(),
    };
    let d = fields.with_scalar_type(Some(own));
    assert_eq!(format!("{d:?}"), "dtype((mod.Point, [('a', '<u2')]))");
    assert_eq!(d.name(), "Point16");
}

#[test]
fn objects_hidden_by_a_selection() {
    let d: DType = "O,i4".parse().unwrap();
    assert!(d.has_object());
    let view = d.select_fields(&["f1"]).unwrap();
    assert!(view.has_object() && view.ext_flags().hidden_refs);
    let packed = view.ensure_canonical().unwrap();
    assert!(!packed.has_object());
    // `np.dtype([("a", "i4"), ("b", "U2")])[["a"]].flags`
    let texts: DType = "i4,U2".parse().unwrap();
    assert_eq!(texts.select_fields(&["f0"]).unwrap().flags(), 280);
    assert_eq!(packed.itemsize(), 4);
}

#[test]
fn placement_of_arrays() {
    let d =
        DType::from_list(&[FieldSpec::new("a", DType::I8), FieldSpec::new("b", DType::I32)], true);
    let d = d.unwrap();
    let a = NdArray::zeros([3], &d).unwrap();
    // Padding that alignment explains stays out of the format.
    let of_array = pep3118::format_of(&d, Placement::of(&a)).unwrap();
    assert_eq!(of_array, "T{b:a:xxxi:b:}");
    assert_eq!(pep3118::format_of(&d, Placement::Scalar).unwrap(), of_array);
    assert_eq!(pep3118::parse(Some(&of_array)).unwrap(), d);
    assert_eq!(pep3118::parse(None).unwrap(), DType::I8);
}

/// `TestPEP3118Dtype`: layouts that a format describes.
#[test]
fn layouts_of_formats() {
    let check = |spec: &str, wanted: DType| {
        assert_eq!(pep3118::dtype_from_spec(spec).unwrap(), wanted, "{spec}");
    };
    let i = || FieldSpec::new("f0", DType::I32);
    let dict = |fields: &[FieldSpec], size| DType::from_dict(fields, size, false).unwrap();
    let pair = |offset| {
        [FieldSpec::new("f0", DType::I8).at(0), FieldSpec::new("f1", DType::I32).at(offset)]
    };
    for j in 0..8 {
        let s = format!("b{}i", if j == 0 { String::new() } else { format!("{j}x") });
        check(&format!("@{s}"), dict(&pair(4 * (1 + j / 4)), None));
        check(&format!("={s}"), dict(&pair(1 + j), None));
    }
    let padded = |inner, outer| {
        let inner = dict(&[i().at(inner)], None);
        dict(&[FieldSpec::new("f0", inner).shaped(&[3]).at(outer)], None)
    };
    check("x3T{xi}", padded(4, 4));
    check("^x3T{xi}", padded(1, 1));
    for (n, s) in [(1usize, "ix"), (2, "ixx"), (3, "ixxx"), (4, "ixxxx"), (7, "i7x")] {
        check(s, dict(&[i()], Some((4 + n).next_multiple_of(4))));
        check(&format!("^{s}"), dict(&[i()], Some(4 + n)));
    }
    let shaped = |base, n| DType::subarray(base, &[n]).unwrap();
    check("(3)T{ix}", shaped(dict(&[i()], Some(8)), 3));
    let inner = FieldSpec::new("f0", dict(&[i().at(0)], None)).at(0);
    check("@T{^i}xi", dict(&[inner, FieldSpec::new("f1", DType::I32).at(5)], None));
    check("i", DType::I32);
    check("i:f0:", dict(&[i()], None));
    check("ii:f0:", dict(&[FieldSpec::new("f1", DType::I32), i()], None));
    check("c", "c".parse().unwrap());
    assert_eq!(pep3118::dtype_from_spec("c").unwrap().char(), 'S');
}

#[test]
fn string_forms_of_simple_dtypes() {
    // `long double` is `double` here.
    let long = DType::from(TypeNum::LongDouble);
    assert_eq!((format!("{long:?}"), long.name()), ("dtype('float64')".into(), "float64".into()));
    assert_eq!(long, DType::F64);
    let ns = DType::datetime(DateTimeMeta::new(DateTimeUnit::Ns, 25));
    assert_eq!((ns.name(), ns.typestr()), ("datetime64[25ns]".into(), "<M8[25ns]".into()));
    let swapped = DType::F64.with_byteorder(ByteOrder::Swapped);
    assert_eq!((format!("{swapped:?}"), swapped.name()), ("dtype('>f8')".into(), "float64".into()));
}

#[test]
fn field_names_of_a_builder() {
    let title = Title::Str("t".into());
    assert_eq!(StructBuilder::field_name("", None, 3).unwrap(), "f3");
    assert_eq!(StructBuilder::field_name("", Some(&title), 3).unwrap(), "t");
    assert_eq!(StructBuilder::field_name("a", Some(&title), 3).unwrap(), "a");
}
