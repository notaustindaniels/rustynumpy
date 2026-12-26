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
use rustynumpy_core::error::{ErrorKind, Result};
use rustynumpy_core::ufunc::resolve::{self, StructLoop};
use rustynumpy_core::ufunc::{
    DTypeArg, Identity, LoopCtx, LoopData, LoopDef, ResolveArgs, ResolveOpts, Resolved, TypeQuery,
    UFunc, UFuncOpts, table,
};
use rustynumpy_core::{NdArray, c128, create::array, operand::WeakScalar};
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

#[test]
fn structures_for_another_number_of_operands() {
    unsafe fn nothing(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
        Ok(())
    }
    let ufunc = UFunc::new("f", 2, 1, Identity::None, None, vec![]).unwrap();
    for n in [0, 2, 4] {
        let fields = StructLoop { dtypes: smallvec![dtype("V8"); n], data: LoopData::None };
        let def = LoopDef::new([DTypeClass::from(TypeNum::Void); 3], nothing)
            .data(LoopData::Dyn(Arc::new(fields)));
        let e = ufunc.register_loop(TypeNum::Void.into(), def).unwrap_err();
        assert_eq!(e.message(), "DType tuple length does not match ufunc number of operands");
    }
}

/// `PyUFunc_RegisterLoopForDescr` puts the new kernel in before it finds the old structures.
#[test]
fn structures_registered_twice() {
    fn put(args: &[*mut u8], value: u64) -> Result<()> {
        // SAFETY: the only element of the output has 8 bytes.
        unsafe { args[2].cast::<u64>().write_unaligned(value) };
        Ok(())
    }
    unsafe fn one(_: &LoopCtx, args: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
        put(args, 1)
    }
    unsafe fn two(_: &LoopCtx, args: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
        put(args, 2)
    }
    let void = DTypeClass::from(TypeNum::Void);
    let ufunc = UFunc::new("f", 2, 1, Identity::None, None, vec![]).unwrap();
    let add = |func, fields: Option<&str>| {
        let data = fields
            .map(|text| StructLoop { dtypes: smallvec![dtype(text); 3], data: LoopData::None });
        let data = data.map_or(LoopData::None, |data| LoopData::Dyn(Arc::new(data)));
        ufunc.register_loop(void, LoopDef::new([void; 3], func).data(data))
    };
    let a = NdArray::zeros(1, dtype("{x:L@0}8")).unwrap();
    let call = || {
        let out = ufunc.call([(&a).into(), (&a).into()]).unwrap();
        (out.dtype().clone(), out.view_dtype(DType::U64).unwrap().to_vec::<u64>().unwrap())
    };
    add(one, Some("{x:L@0}8")).unwrap();
    assert_eq!(call(), (dtype("{x:L@0}8"), vec![1]));
    let error = add(two, Some("{y:d@0}8")).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Runtime);
    assert_eq!(error.message(), "loop already registered");
    assert_eq!(call(), (dtype("{x:L@0}8"), vec![2]));
    add(one, None).unwrap();
    assert_eq!(call(), (dtype("{x:L@0}8"), vec![1]));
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

/// The type resolver may settle on dtypes of other classes than those of the loop that the
/// signature leads to. The kernel has to be the one for the dtypes.
#[test]
fn kernel_for_the_settled_dtypes() {
    unsafe fn wrong(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
        panic!("not the kernel for these dtypes")
    }
    unsafe fn add(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        for i in 0..dims[0] as isize {
            // SAFETY: the operands have `dims[0]` elements of type `i8`.
            unsafe {
                let [a, b, out] = [0, 1, 2].map(|k| args[k].offset(i * steps[k]).cast::<i8>());
                out.write(*a + *b);
            }
        }
        Ok(())
    }
    let row = |types: [&str; 3], func| LoopDef::new(types.map(|t| dtype(t).class()), func);
    let rows = vec![row(["b"; 3], add), row(["V0"; 3], wrong)];
    let ufunc = UFunc::new("f", 2, 1, Identity::None, None, rows).unwrap();
    let opts = UFuncOpts {
        signature: ufunc.signature_from_str("VV->V").unwrap(),
        casting: Casting::Unsafe,
        ..UFuncOpts::default()
    };
    let numbers = array([1_i8, 2, 3]).unwrap();
    let out = ufunc.call_with(&[numbers.clone().into(), numbers.into()], &opts).unwrap();
    assert_eq!(out[0].to_vec::<i8>().unwrap(), [2, 4, 6]);
}

/// Searches remember what they found, also while other threads search and register loops.
#[test]
fn threads_share_what_they_found() {
    unsafe fn nothing(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
        Ok(())
    }
    let row = |t: &str| LoopDef::new([dtype(t).class(); 2], nothing);
    let ufunc = UFunc::new("f", 1, 1, Identity::None, None, vec![row("h"), row("d")]).unwrap();
    let ask = |t: &str| {
        let operands = [dtype(t).into(), DTypeArg::Missing];
        ufunc.resolve_dtypes(&operands, &ResolveOpts::default()).unwrap()[1].clone()
    };
    std::thread::scope(|s| {
        for _ in 0..3 {
            s.spawn(|| {
                for _ in 0..3 {
                    assert_eq!(ask("b"), dtype("h"));
                    assert_eq!(ask("f"), dtype("d"));
                    let found = ask("i");
                    assert!([dtype("d"), dtype("i")].contains(&found));
                }
            });
        }
        s.spawn(|| ufunc.add_loop(row("i")).unwrap());
    });
    assert_eq!([ask("b"), ask("i"), ask("f")], [dtype("h"), dtype("i"), dtype("d")]);
}

/// `PyUFunc_ReplaceLoopBySignature`: calls see the change although they remember their loops.
#[test]
fn a_replaced_kernel_is_used_until_it_is_restored() {
    unsafe fn constant<const N: i64>(
        _: &LoopCtx,
        args: &[*mut u8],
        dims: &[usize],
        steps: &[isize],
    ) -> Result<()> {
        for i in 0..dims[0] as isize {
            // SAFETY: elements of the output.
            unsafe { args[1].wrapping_offset(i * steps[1]).cast::<f64>().write_unaligned(N as f64) }
        }
        Ok(())
    }
    let [int, double] = [TypeNum::Long, TypeNum::Double].map(DTypeClass::from);
    let rows = vec![
        LoopDef::new([int, double], constant::<1>),
        LoopDef::new([double, double], constant::<2>),
    ];
    let ufunc = UFunc::new("constant", 1, 1, Identity::None, None, rows).unwrap();
    let call = |dtype: DType| {
        let x = lib::NdArray::zeros([3], &dtype).unwrap();
        let result = ufunc.call([x.into()]).unwrap().to_vec::<f64>().unwrap();
        assert!(result.iter().all(|r| *r == result[0]));
        result[0]
    };
    let all = || (call(DType::I64), call(DType::F64), call(DType::F32));
    assert_eq!(all(), (1.0, 2.0, 2.0));

    assert!(ufunc.replace_loop(&[int, int], constant::<5>).is_none());
    let old = ufunc.replace_loop(&[double, double], constant::<42>).unwrap();
    assert_eq!(all(), (1.0, 42.0, 42.0));
    let second = ufunc.replace_loop(&[double, double], constant::<43>).unwrap();
    assert_eq!(all(), (1.0, 43.0, 43.0));
    ufunc.replace_loop(&[double, double], second);
    assert_eq!(all(), (1.0, 42.0, 42.0));
    ufunc.replace_loop(&[double, double], old);
    assert_eq!(all(), (1.0, 2.0, 2.0));
    assert_eq!(ufunc.types(), ["l->d", "d->d"]);
}
