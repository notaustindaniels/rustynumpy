//! Dtypes defined outside of the crate: `rational` and `rational2` of NumPy's test suite.

use std::sync::OnceLock;

use rustynumpy_core::Casting;
use rustynumpy_core::cast::{CastInfo, CastLevel, CastLoop, CastOpts};
use rustynumpy_core::dtype::info::iinfo;
use rustynumpy_core::dtype::{
    DType, DTypeClass, DateTimeMeta, DateTimeUnit, TypeNum, UserClass, UserDType, can_cast,
    can_cast_dtypes, promote_legacy_user, promote_types, result_type,
};
use rustynumpy_core::dtype_ops::{DTypeOps, dtype_ops};
use rustynumpy_core::error::{Error, ErrorKind, Result};
use rustynumpy_testkit::adapt::error_name;
use rustynumpy_testkit::raw::{Checker, Value};

use super::calls::Arg;
use super::tables::{is_error, table};

struct Rational {
    name: &'static str,
    class_name: &'static str,
    rule: Rule,
    kind: char,
    itemsize: usize,
    ops: DTypeOps,
}

enum Rule {
    /// The one of the old C API.
    Old,
    /// Knows integers.
    Integers,
    /// Knows `complex128`, and fails for everything else.
    Fails,
}

fn is_rational(class: DTypeClass) -> bool {
    matches!(class, DTypeClass::User(_))
}

/// The registered safe casts, and that to object.
fn safe(from: DTypeClass, to: DTypeClass) -> bool {
    use TypeNum::*;
    if is_rational(to) {
        from == to || matches!(from.type_num(), Some(Bool | Byte | Short | Int | Long))
    } else if is_rational(from) {
        matches!(to.type_num(), Some(Double | Object))
    } else {
        can_cast_dtypes(&from.default_dtype(), &to.default_dtype(), Casting::Safe)
    }
}

impl UserDType for Rational {
    fn class_name(&self) -> &str {
        self.class_name
    }
    fn name(&self, _: &DType) -> String {
        self.name.to_owned()
    }
    fn kind(&self) -> char {
        self.kind
    }
    fn char(&self) -> char {
        'r'
    }
    fn itemsize(&self) -> usize {
        self.itemsize
    }
    fn alignment(&self) -> usize {
        4
    }
    fn cast_info(
        &self,
        from: &DType,
        to: DTypeClass,
        given: Option<&DType>,
    ) -> Result<Option<CastInfo>> {
        let level = match from.class() {
            own if own == to => CastLevel::No,
            own if safe(own, to) || to.type_num() == Some(TypeNum::Void) => CastLevel::Safe,
            _ => CastLevel::Unsafe,
        };
        let to = given.cloned().unwrap_or_else(|| to.default_dtype());
        Ok(Some(CastInfo::new(to, level)))
    }
    fn cast_loop(&self, _: &DType, _: &DType, _: CastOpts) -> Result<CastLoop> {
        Err(Error::new(ErrorKind::Type, "this test converts nothing"))
    }
    fn promote(&self, own: &DType, other: &DType) -> Result<Option<DType>> {
        let DTypeClass::User(class) = own.class() else { unreachable!() };
        Ok(match self.rule {
            Rule::Old => promote_legacy_user(class, other.class(), safe).map(|c| c.default_dtype()),
            Rule::Integers => {
                (other.num().is_bool() || other.num().is_integer()).then(|| own.clone())
            }
            Rule::Fails if other.num() == TypeNum::CDouble => Some(other.clone()),
            Rule::Fails => return Err(Error::new(ErrorKind::Type, format!("no {other}"))),
        })
    }
    fn ops(&self) -> &DTypeOps {
        &self.ops
    }
}

fn register(class: Rational) -> UserClass {
    UserClass::register(Box::leak(Box::new(class))).unwrap()
}

fn rational(name: &'static str, class_name: &'static str, rule: Rule) -> Rational {
    let ops = dtype_ops(&DType::VOID0);
    Rational { name, class_name, rule, kind: 'V', itemsize: 8, ops }
}

/// Registered in the order of the tables, `rational` first.
fn classes() -> [UserClass; 2] {
    static CLASSES: OnceLock<[UserClass; 2]> = OnceLock::new();
    *CLASSES.get_or_init(|| {
        [
            register(rational("rational", "numpy.dtype[rational]", Rule::Old)),
            register(rational(
                "rational2",
                "numpy._core._rational_tests.Rational2DType",
                Rule::Integers,
            )),
        ]
    })
}

fn other(key: &str) -> DType {
    let seconds = DateTimeMeta::new(DateTimeUnit::S, 1);
    match key {
        "M" => DType::datetime(seconds),
        "m" => DType::timedelta(seconds),
        _ => TypeNum::from_char(key.chars().next().unwrap()).unwrap().into(),
    }
}

fn number(key: &str) -> Arg {
    match key {
        "int" => 1.into(),
        "float" => 1.0.into(),
        "complex" => rustynumpy_core::element::c128::new(0.0, 1.0).into(),
        _ => panic!("unknown number {key}"),
    }
}

fn name(dtype: &DType) -> &'static str {
    match dtype.class() {
        DTypeClass::User(class) if class == classes()[0] => "rational",
        DTypeClass::User(_) => "rational2",
        DTypeClass::Concrete(TypeNum::Double) => "float64",
        DTypeClass::Concrete(TypeNum::Object) => "object",
        class => panic!("unexpected class {class}"),
    }
}

#[test]
fn rationals() {
    let mut c = Checker::new("promotion of user defined dtypes");
    for (r, class) in table("user").iter().zip(classes()) {
        let user = &class.dtype(None);
        assert_eq!(user.class().to_string(), format!("<class '{}'>", r["class"].as_str().unwrap()));
        let mut check = |table: &str, call: &dyn Fn(&str) -> Result<DType>| {
            for (key, expected) in r[table].as_object().unwrap() {
                let result = call(key);
                let ok = match &result {
                    Ok(d) => expected == name(d),
                    Err(e) => is_error(expected, e),
                };
                c.check(ok, || {
                    let text = result.as_ref().map(name).map_err(|e| (error_name(e), e.message()));
                    format!("{table} {}, {key}: expected {expected}, got {text:?}", r["name"])
                });
            }
        };
        check("promoted", &|key| promote_types(&other(key), user));
        check("swapped", &|key| promote_types(user, &other(key)));
        check("numbers", &|key| result_type([number(key), user.into()]));
        check("three", &|key| {
            let (first, last) = key.split_once(' ').unwrap();
            result_type([Arg::from(other(first)), user.into(), number(last)])
        });
        let casts = |r: &Value| r.as_str().unwrap().to_owned();
        let (from, to) = (casts(&r["from"]), casts(&r["to"]));
        for key in "?bBhHiIlLqQefdgFDGOSUVMmT".chars() {
            let d = other(&key.to_string());
            let results = (
                can_cast(&d, user, Casting::Safe).unwrap(),
                can_cast(user, &d, Casting::Safe).unwrap(),
            );
            let expected = (from.contains(key), to.contains(key));
            c.check(results == expected, || {
                format!("can_cast {} {key}: {results:?}, expected {expected:?}", r["name"])
            });
        }
    }
    c.finish();
}

#[test]
fn two_user_dtypes() {
    let [a, b] = classes().map(|class| class.dtype(None));
    assert_eq!(name(&promote_types(&a, &a).unwrap()), "rational");
    assert!(promote_types(&a, &b).is_err());
}

/// Python numbers try several dtypes. As in NumPy only an error for the last one counts, and for
/// integers not even that.
#[test]
fn errors_of_user_dtypes() {
    let failing = register(rational("failing", "failing", Rule::Fails)).dtype(None);
    let with = |number: Arg| result_type([number, (&failing).into()]);
    assert_eq!(with(number("complex")).unwrap(), DType::C128);
    assert_eq!(with(1.5.into()).unwrap_err().message(), "no float64");
    assert!(with(1.into()).unwrap_err().message().contains("could not be promoted by"));
    assert_eq!(promote_types(&DType::F16, &failing).unwrap_err().message(), "no float16");
}

/// The size of a user dtype can be anything.
#[test]
fn limits_of_user_integers() {
    let make = |kind, itemsize| {
        let class = Rational { kind, itemsize, ..rational("wide", "wide", Rule::Integers) };
        iinfo(register(class).dtype(None))
    };
    let limits = |kind, size| make(kind, size).map(|info| (info.min, info.max)).unwrap();
    assert_eq!(limits('u', 3), (0, 0xff_ffff));
    assert_eq!(limits('i', 15), (-(1 << 119), (1 << 119) - 1));
    for size in [0, 16, usize::MAX] {
        assert_eq!(make('i', size).unwrap_err().kind(), ErrorKind::NotImplemented);
    }
}
