//! Loops registered at run time, against `tools/golden/gen_type_resolvers.py`: those of the
//! user dtype `rational`, and one for structures.

#[path = "type_resolvers/cases.rs"]
#[allow(dead_code)] // the other test uses all of it
mod cases;

use std::ffi::CString;
use std::sync::{Arc, OnceLock};

use cases::{Casts, dtype, replay};
use rustynumpy_core as lib;
use rustynumpy_core::args::Casting;
use rustynumpy_core::cast::{CastInfo, CastLevel, CastLoop, CastOpts};
use rustynumpy_core::dtype::{
    DType, DTypeClass, TypeNum, UserClass, UserDType, promote_legacy_user,
};
use rustynumpy_core::dtype_ops::{DTypeOps, dtype_ops};
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::resolve::{self, StructLoop};
use rustynumpy_core::ufunc::{
    Identity, LoopCtx, LoopData, LoopDef, ResolveArgs, Resolved, TypeQuery, UFunc, UFuncOpts, table,
};
use rustynumpy_core::{c128, create::array, operand::WeakScalar};
use rustynumpy_testkit::raw::Checker;
use smallvec::smallvec;

struct Rational(DTypeOps);

/// The casts registered as safe.
fn safe(from: DTypeClass, to: DTypeClass) -> bool {
    use TypeNum::*;
    match (from.type_num(), to.type_num()) {
        (Some(from), None) => matches!(from, Bool | Byte | Short | Int | Long),
        (None, Some(to)) => to == Double,
        _ => true,
    }
}

/// Is there a cast at all? Only `void` and objects have others than the registered ones.
fn exists(from: DTypeClass, to: DTypeClass) -> bool {
    use TypeNum::*;
    let common = |n| matches!(n, Bool | Byte | Short | Int | Long | Void | Object);
    match (from.type_num(), to.type_num()) {
        (Some(n), None) => common(n),
        (None, Some(n)) => common(n) || matches!(n, Float | Double),
        _ => true,
    }
}

impl UserDType for Rational {
    fn class_name(&self) -> &str {
        "numpy.dtype[rational]"
    }
    fn name(&self, _: &DType) -> String {
        "rational".to_owned()
    }
    fn kind(&self) -> char {
        'V'
    }
    fn char(&self) -> char {
        'r'
    }
    fn itemsize(&self) -> usize {
        8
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
        if !exists(from.class(), to) {
            return Ok(None);
        }
        let level = match from.class() {
            own if own == to => CastLevel::No,
            other if safe(other, to) => CastLevel::Safe,
            _ => CastLevel::Unsafe,
        };
        Ok(Some(CastInfo::new(given.cloned().unwrap_or_else(|| to.default_dtype()), level)))
    }
    fn cast_loop(&self, _: &DType, _: &DType, _: CastOpts) -> Result<CastLoop> {
        unreachable!("nothing is converted")
    }
    fn promote(&self, own: &DType, other: &DType) -> Result<Option<DType>> {
        let DTypeClass::User(class) = own.class() else { unreachable!() };
        Ok(promote_legacy_user(class, other.class(), safe).map(|c| c.default_dtype()))
    }
    fn ops(&self) -> &DTypeOps {
        &self.0
    }
}

/// The class `rational`, code `r`.
fn rational() -> DType {
    static CLASS: OnceLock<UserClass> = OnceLock::new();
    let register =
        || UserClass::register(Box::leak(Box::new(Rational(dtype_ops(&DType::VOID0))))).unwrap();
    CLASS.get_or_init(register).dtype(None)
}

unsafe fn no_kernel(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
    unreachable!("dtypes are resolved without running the loop")
}

/// The ufunc of that name, with the loops NumPy's test modules add.
fn find(name: &str) -> &'static UFunc {
    static OWN: OnceLock<Vec<UFunc>> = OnceLock::new();
    let own = OWN.get_or_init(register);
    own.iter().find(|u| u.name() == name).unwrap_or_else(|| builtin(name))
}

fn builtin(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|u| u.name() == name).unwrap()
}

fn register() -> Vec<UFunc> {
    let class = rational().class();
    let (void, bool, long) = (TypeNum::Void.into(), TypeNum::Bool.into(), TypeNum::Long.into());
    let add = |ufunc: &UFunc, usertype: DTypeClass, types: &[DTypeClass], data: LoopData| {
        let def = LoopDef::new(types.iter().copied(), no_kernel).data(data);
        ufunc.register_loop(usertype, def).unwrap();
    };
    for name in "add subtract multiply divide remainder floor_divide minimum maximum".split(' ') {
        add(builtin(name), class, &[class; 3], LoopData::None);
    }
    for name in "equal not_equal less greater less_equal greater_equal".split(' ') {
        add(builtin(name), class, &[class, class, bool], LoopData::None);
    }
    for name in "negative absolute floor ceil trunc rint square reciprocal sign".split(' ') {
        add(builtin(name), class, &[class; 2], LoopData::None);
    }
    let triplet = dtype("{f0:L@0,f1:L@8,f2:L@16}24");
    let fields = StructLoop { dtypes: smallvec![triplet; 3], data: LoopData::None };
    let new = |name, usertype, types: [DTypeClass; 3], data| {
        let ufunc = UFunc::new(name, 2, 1, Identity::None, None, vec![]).unwrap();
        add(&ufunc, usertype, &types, data);
        ufunc
    };
    vec![
        new("test_add", class, [long, long, class], LoopData::None),
        new("test_add_rationals", class, [class; 3], LoopData::None),
        new("add_triplet", void, [void; 3], LoopData::Dyn(Arc::new(fields))),
    ]
}

fn check(part: Casts) {
    let mut c = Checker::new(format!("loops registered at run time, casts: {part:?}"));
    replay("user_type_resolvers", find, |case| {
        let structures = case.ufunc.name() == "add_triplet";
        let needs = case.casts();
        let needs = if structures { Casts::Strings } else { needs };
        if needs != part {
            return;
        }
        let signature: Vec<_> =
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
fn user_dtypes() {
    check(Casts::Numbers);
}

#[test]
#[ignore = "late: needs F-object"]
fn user_dtypes_and_objects() {
    check(Casts::Objects);
}

#[test]
fn structures() {
    check(Casts::Strings);
}

/// Functions made by `frompyfunc` take and return objects.
#[test]
fn objects_only() {
    let ufunc = UFunc::new("f", 2, 3, Identity::None, None, vec![]).unwrap();
    let query = TypeQuery { casting: Casting::No, operands: &[], weak: &[], signature: &[] };
    let dtypes = resolve::object(&ufunc, &query).unwrap();
    assert_eq!(dtypes[..], [(); 5].map(|_| DType::OBJECT));
}

/// A plain number becomes as long a string as its text is, as in
/// `np.equal(1.5, a, signature='UU->?', casting='unsafe')`.
#[test]
fn numbers_as_strings() {
    fn as_given(args: &ResolveArgs) -> Result<Resolved> {
        let [Some(a), Some(b), None] = args.given else { unreachable!() };
        Ok(Resolved::new([a.clone(), b.clone(), DType::BOOL]))
    }
    /// Is the first string the beginning of the second one?
    unsafe fn starts(
        ctx: &LoopCtx,
        args: &[*mut u8],
        dims: &[usize],
        steps: &[isize],
    ) -> Result<()> {
        let size = ctx.dtypes[0].itemsize();
        for i in 0..dims[0] as isize {
            // SAFETY: the operands have `dims[0]` elements of these dtypes, and the second
            // one is not shorter than the first one.
            unsafe {
                let [a, b, out] = [0, 1, 2].map(|k| args[k].offset(i * steps[k]));
                let same = (0..size).all(|j| *a.add(j) == *b.add(j));
                out.write(same as u8);
            }
        }
        Ok(())
    }
    let ufunc = UFunc::new("starts", 2, 1, Identity::None, None, vec![]).unwrap();
    for num in [TypeNum::String, TypeNum::Unicode] {
        let types: [DTypeClass; 3] = [num.into(), num.into(), TypeNum::Bool.into()];
        ufunc.add_loop(LoopDef::new(types, starts).resolve(as_given)).unwrap();
    }
    let numbers: [(WeakScalar, &str); 7] = [
        (WeakScalar::Int(5.into()), "5"),
        (WeakScalar::Int((-10_i64).into()), "-10"),
        (WeakScalar::Int(u64::MAX.into()), "18446744073709551615"),
        (WeakScalar::Float(1.5), "1.5"),
        (WeakScalar::Float(1e300), "1e+300"),
        (WeakScalar::Float(f64::NAN), "nan"),
        (WeakScalar::Complex(c128::new(1., 2.)), "(1+2j)"),
    ];
    for (number, text) in numbers {
        for signature in ["SS->?", "UU->?"] {
            let opts = UFuncOpts {
                signature: ufunc.signature_from_str(signature).unwrap(),
                casting: Casting::Unsafe,
                ..UFuncOpts::default()
            };
            let mut wrong = text.to_owned();
            wrong.replace_range(text.len() - 1.., "?");
            for (other, expected) in [(text, true), (&wrong, false)] {
                let other = match signature {
                    "SS->?" => array(CString::new(other).unwrap().as_c_str()).unwrap(),
                    _ => array(other).unwrap(),
                };
                let out = ufunc.call_with(&[number.clone().into(), other.into()], &opts).unwrap();
                assert_eq!(out[0].item::<bool>().unwrap(), expected, "{number:?} {signature}");
            }
        }
    }
}
