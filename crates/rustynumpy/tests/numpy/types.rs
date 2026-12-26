//! Questions about dtypes.

use np::{BaseRepr, Casting, MinTypeCode, NanToNum};
use rustynumpy as np;

#[test]
fn common_dtypes() {
    let t = test!(common_dtypes);
    t.check(
        "np.promote_types('i4', 'f4')",
        np::promote_types("i4", "f4"),
    );
    t.check(
        "np.promote_types('S3', 'i4')",
        np::promote_types("S3", "i4"),
    );
    t.check(
        "np.promote_types('u8', 'i8')",
        np::promote_types("u8", "i8"),
    );
    t.fails(
        "np.promote_types('M8[s]', 'i8')",
        np::promote_types("M8[s]", "i8"),
    );
    let a = t.given("a = np.ones(3, 'f4')");
    t.check("np.result_type(a, 2)", np::result_type((&a, 2)));
    t.check(
        "np.result_type(a, 1j)",
        np::result_type((&a, np::complex128::new(0.0, 1.0))),
    );
    t.check(
        "np.result_type(a, np.int64)",
        np::result_type((&a, np::int64)),
    );
    t.check("np.result_type('i2', 'u2')", np::result_type(["i2", "u2"]));
    t.check("np.result_type(3, 2.5)", np::result_type((3, 2.5)));
    t.check("np.result_type(3)", np::result_type((3,)));
    t.fails("np.result_type()", np::result_type(Vec::<np::DType>::new()));
}

#[test]
fn casts() {
    let t = test!(casts);
    t.check("np.can_cast('i4', 'f8')", np::can_cast("i4", "f8", ()));
    t.check("np.can_cast('f8', 'i4')", np::can_cast("f8", "i4", ()));
    t.check(
        "np.can_cast('f8', 'f4', 'same_kind')",
        np::can_cast("f8", "f4", Casting::SameKind),
    );
    t.check("np.can_cast('i4', 'S')", np::can_cast("i4", "S", ()));
    t.fails("np.can_cast('i4', 'x')", np::can_cast("i4", "x", ()));
}

#[test]
fn limits() {
    let t = test!(limits);
    let limits = |dtype| {
        let info = np::iinfo(dtype).unwrap();
        (info.min as f64, info.max as f64, info.bits)
    };
    t.check(
        "(lambda i: (float(i.min), float(i.max), i.bits))(np.iinfo('i1'))",
        limits("i1"),
    );
    t.check(
        "(lambda i: (float(i.min), float(i.max), i.bits))(np.iinfo('u8'))",
        limits("u8"),
    );
    t.check(
        "str(np.iinfo('>i4'))",
        np::iinfo(">i4").unwrap().to_string(),
    );
    t.fails("np.iinfo('f8')", np::iinfo("f8"));
    let floats = |dtype| {
        let i = np::finfo(dtype).unwrap();
        let limits = [i.eps, i.epsneg, i.max, i.min, i.tiny];
        let others = [i.smallest_normal, i.smallest_subnormal, i.resolution];
        let exponents = [i.machep, i.negep, i.minexp, i.maxexp];
        let sizes = [i.nexp, i.iexp, i.nmant, i.precision, i.bits as i32];
        (
            np::array(limits.to_vec()),
            np::array(others.to_vec()),
            np::array(exponents),
            np::array(sizes),
        )
    };
    t.check(
        "(lambda i: (np.array([i.eps, i.epsneg, i.max, i.min, i.tiny], 'f8'), \
         np.array([i.smallest_normal, i.smallest_subnormal, i.resolution], 'f8'), \
         np.array([i.machep, i.negep, i.minexp, i.maxexp]), \
         np.array([i.nexp, i.iexp, i.nmant, i.precision, i.bits])))(np.finfo('f2'))",
        floats("f2"),
    );
    t.check(
        "(lambda i: (np.array([i.eps, i.epsneg, i.max, i.min, i.tiny], 'f8'), \
         np.array([i.smallest_normal, i.smallest_subnormal, i.resolution], 'f8'), \
         np.array([i.machep, i.negep, i.minexp, i.maxexp]), \
         np.array([i.nexp, i.iexp, i.nmant, i.precision, i.bits])))(np.finfo('c8'))",
        floats("c8"),
    );
    t.check(
        "(lambda i: (np.array([i.eps, i.epsneg, i.max, i.min, i.tiny], 'f8'), \
         np.array([i.smallest_normal, i.smallest_subnormal, i.resolution], 'f8'), \
         np.array([i.machep, i.negep, i.minexp, i.maxexp]), \
         np.array([i.nexp, i.iexp, i.nmant, i.precision, i.bits])))(np.finfo('f8'))",
        floats("f8"),
    );
    let long = np::finfo("G").unwrap();
    assert_eq!((long.dtype.char(), long.max), ('g', f64::MAX));
    t.fails("np.finfo('i8')", np::finfo("i8"));
}

#[test]
fn names() {
    let t = test!(names);
    t.check(
        "[np.half, np.single, np.double]",
        [np::half, np::single, np::double],
    );
    t.check("[np.csingle, np.cdouble]", [np::csingle, np::cdouble]);
    t.check(
        "[np.byte, np.short, np.intc, np.int_, np.longlong]",
        [np::byte, np::short, np::intc, np::int_, np::longlong],
    );
    t.check(
        "[np.ubyte, np.ushort, np.uintc, np.uint, np.ulonglong]",
        [np::ubyte, np::ushort, np::uintc, np::uint, np::ulonglong],
    );
    let chars = [
        np::longlong,
        np::ulonglong,
        np::intc,
        np::longdouble,
        np::clongdouble,
    ];
    t.check(
        "''.join(np.dtype(x).char for x in [np.longlong, np.ulonglong, np.intc, np.longdouble, \
         np.clongdouble])",
        chars.iter().map(np::DType::char).collect::<String>(),
    );
    // A `long` has 32 bits on Windows.
    let chars = [np::int_, np::long, np::ulong].map(|dtype| dtype.char());
    let (chars, size) = (chars.iter().collect::<String>(), np::long.itemsize());
    let expected = if cfg!(windows) {
        ("qlL", 4)
    } else {
        ("llL", 8)
    };
    assert_eq!((&chars[..], size), expected);
    let x: np::short = 5;
    assert_eq!(np::array(x).dtype(), np::short);
}

#[test]
fn groups() {
    let t = test!(groups);
    let dtypes = [
        "?", "i1", "u2", "q", "f2", "g", "F", "m8[s]", "M8[D]", "S3", "U", "V4", "i2,f8", "T",
        "(2,)i4", ">i4",
    ];
    let groups = [
        np::generic,
        np::number,
        np::integer,
        np::signedinteger,
        np::unsignedinteger,
        np::inexact,
        np::floating,
        np::complexfloating,
        np::flexible,
        np::character,
    ];
    t.given(
        "dtypes = np.array(['?', 'i1', 'u2', 'q', 'f2', 'g', 'F', 'm8[s]', 'M8[D]', 'S3', 'U', \
         'V4', 'i2,f8', 'T', '(2,)i4', '>i4'])",
    );
    t.given(
        "names = np.array(['generic', 'number', 'integer', 'signedinteger', 'unsignedinteger', \
         'inexact', 'floating', 'complexfloating', 'flexible', 'character'])",
    );
    let table = dtypes.map(|dtype| groups.map(|group| np::issubdtype(dtype, group).unwrap()));
    t.check(
        "np.array([[np.issubdtype(np.dtype(str(d)), getattr(np, g)) for g in names] for d in dtypes])",
        np::array(table),
    );
    let table = groups.map(|a| groups.map(|b| np::issubdtype(a, b).unwrap()));
    t.check(
        "np.array([[np.issubdtype(getattr(np, a), getattr(np, b)) for b in names] for a in names])",
        np::array(table),
    );
    let table = dtypes.map(|a| dtypes.map(|b| np::issubdtype(a, b).unwrap()));
    t.check(
        "np.array([[np.issubdtype(np.dtype(str(a)), np.dtype(str(b))) for b in dtypes] for a in dtypes])",
        np::array(table),
    );
    t.check("np.issubdtype('q', 'l')", np::issubdtype("q", "l"));
    t.check(
        "np.issubdtype(np.floating, 'f8')",
        np::issubdtype(np::floating, "f8"),
    );
    t.check(
        "np.issubdtype(np.float64, np.floating)",
        np::issubdtype(np::float64, np::floating),
    );

    let table = dtypes.map(|a| dtypes.map(|b| np::isdtype(a, np::dtype(b).unwrap()).unwrap()));
    t.check(
        "np.array([[np.isdtype(np.dtype(str(a)), np.dtype(str(b))) for b in dtypes] for a in dtypes])",
        np::array(table),
    );
    let kinds = [
        "bool",
        "signed integer",
        "unsigned integer",
        "integral",
        "real floating",
        "complex floating",
        "numeric",
    ];
    t.given(
        "kinds = np.array(['bool', 'signed integer', 'unsigned integer', 'integral', \
         'real floating', 'complex floating', 'numeric'])",
    );
    let table = dtypes.map(|dtype| kinds.map(|kind| np::isdtype(dtype, kind).unwrap()));
    t.check(
        "np.array([[np.isdtype(np.dtype(str(d)), str(k)) for k in kinds] for d in dtypes])",
        np::array(table),
    );
    t.check(
        "np.isdtype(np.int8, ('bool', np.int16, 'integral'))",
        np::isdtype(np::int8, ("bool", np::int16, "integral")),
    );
    t.check(
        "np.isdtype(np.int8, (np.int16, np.int32))",
        np::isdtype(np::int8, [np::int16, np::int32]),
    );
    t.fails("np.isdtype(np.int8, 'foo')", np::isdtype(np::int8, "foo"));
    t.fails(
        "np.isdtype(np.int8, ('integral', 'int8'))",
        np::isdtype(np::int8, ("integral", "int8")),
    );
}

#[test]
fn smallest() {
    let t = test!(smallest);
    t.check("np.min_scalar_type(10)", np::min_scalar_type(10));
    t.check("np.min_scalar_type(-300)", np::min_scalar_type(-300));
    t.check("np.min_scalar_type(2**63)", np::min_scalar_type(1u64 << 63));
    t.check("np.min_scalar_type(3.1)", np::min_scalar_type(3.1));
    t.check("np.min_scalar_type(1e50)", np::min_scalar_type(1e50));
    t.check("np.min_scalar_type(np.inf)", np::min_scalar_type(np::inf));
    t.check(
        "np.min_scalar_type(1e10 + 1j)",
        np::min_scalar_type(np::complex128::new(1e10, 1.0)),
    );
    t.check("np.min_scalar_type('abc')", np::min_scalar_type("abc"));
    t.check("np.min_scalar_type(True)", np::min_scalar_type(true));
    t.check("np.min_scalar_type([1, 2])", np::min_scalar_type([1, 2]));
    t.check(
        "np.min_scalar_type(np.array(5, '>f8'))",
        np::min_scalar_type(np::array(5.0).astype(">f8").unwrap()),
    );

    let zeros = |dtype| np::zeros(2, dtype).unwrap();
    t.check(
        "np.common_type(np.zeros(2, 'e'), np.zeros(2, 'e'))",
        np::common_type([zeros("e"), zeros("e")]),
    );
    t.check(
        "np.common_type(np.zeros(2, 'e'), np.zeros(2, 'i1'))",
        np::common_type([zeros("e"), zeros("i1")]),
    );
    t.check(
        "np.dtype(np.common_type(np.zeros(2, 'g'), np.zeros(2, 'F'))).char",
        np::common_type([zeros("g"), zeros("F")])
            .unwrap()
            .char()
            .to_string(),
    );
    t.check(
        "np.common_type(np.zeros(2, 'e'), np.zeros(2, 'F'))",
        np::common_type([zeros("e"), zeros("F")]),
    );
    t.check(
        "np.common_type(np.zeros(2, 'D'), np.zeros(2, 'f'))",
        np::common_type([zeros("D"), zeros("f")]),
    );
    t.check(
        "np.common_type(np.zeros(2, 'm8[s]'))",
        np::common_type([zeros("m8[s]")]),
    );
    t.check("np.common_type()", np::common_type(Vec::<np::Array>::new()));
    t.fails(
        "np.common_type(np.zeros(2, '?'))",
        np::common_type([zeros("?")]),
    );
    t.fails(
        "np.common_type(np.zeros(2, 'U1'))",
        np::common_type([zeros("U1")]),
    );

    let code = |chars: &str, options: MinTypeCode| {
        np::mintypecode(chars, options).map(|char| char.to_string())
    };
    let options = MinTypeCode::new;
    t.check("np.mintypecode('df')", code("df", options()));
    t.check("np.mintypecode('ffi')", code("ffi", options()));
    t.check("np.mintypecode('dF')", code("dF", options()));
    t.check("np.mintypecode('gF')", code("gF", options()));
    t.check("np.mintypecode('xyz')", code("xyz", options()));
    t.check(
        "np.mintypecode('ihx', 'hil', 'q')",
        code("ihx", options().typeset("hil").default('q')),
    );
    t.check(
        "np.mintypecode('x', 'hil', 'q')",
        code("x", options().typeset("hil").default('q')),
    );
    t.fails(
        "np.mintypecode('x', 'xy')",
        code("x", options().typeset("xy")),
    );

    let ((name, wrong), warnings) = np::warnings::catch(|| (np::typename("S1"), np::typename("x")));
    t.check("np.typename('S1')", name);
    t.fails("np.typename('x')", wrong);
    assert_eq!(warnings.len(), 2);
    assert_eq!(warnings[0].kind.name(), "DeprecationWarning");
}

#[test]
fn real_and_complex() {
    let t = test!(real_and_complex);
    let z = t.given("z = np.array([1 + 2j, 3, 4j])");
    let x = t.given("x = np.array([1.5, 2])");
    t.check("np.real(z)", np::real(&z));
    t.check("np.imag(z)", np::imag(&z));
    t.check("np.real(x)", np::real(&x));
    t.check("np.imag(x)", np::imag(&x));
    t.check("np.imag(np.array(5))", np::imag(5));
    let long = z.astype("G").unwrap();
    t.check(
        "np.imag(z.astype('G')).astype('d')",
        np::imag(&long).unwrap().astype("d"),
    );
    t.check(
        "np.real(z.astype('G')).dtype.char",
        np::real(&long).unwrap().dtype().char().to_string(),
    );
    t.check("z.conj()", z.conj());
    t.check("x.conj()", x.conj());
    t.check("np.array([True]).conj()", np::array([true]).conj());
    t.check("np.iscomplex(z)", np::iscomplex(&z));
    t.check("np.iscomplex(x)", np::iscomplex(&x));
    t.check("np.iscomplex(5)", np::iscomplex(5));
    t.check("np.isreal(z)", np::isreal(&z));
    t.check("np.isreal(x)", np::isreal(&x));
    let text = t.given("text = np.array(['a', ''])");
    t.check("np.isreal(text)", np::isreal(&text));
    t.fails("text.conj()", text.conj());
    let dates = t.given("dates = np.array([1, 2], 'M8[s]')");
    t.check("np.isreal(dates)", np::isreal(&dates));
    t.check("np.iscomplexobj(z)", np::iscomplexobj(&z));
    t.check("np.iscomplexobj(text)", np::iscomplexobj(&text));
    t.check("np.isrealobj(z)", np::isrealobj(&z));
    t.check("np.isrealobj(x)", np::isrealobj(&x));
    t.check("np.isscalar('a')", np::isscalar("a"));
    t.check("np.isscalar([1])", np::isscalar([1]));
    t.check(
        "np.isfortran(np.ones((2, 3), order='F'))",
        np::isfortran(np::ones((3, 2), ()).unwrap().t()),
    );
    t.check("np.isfortran(np.ones(3))", np::isfortran([1.0; 3]));

    let almost = t.given("almost = np.array([2.1 + 4e-14j, 5.2 + 3e-15j])");
    t.check("np.real_if_close(almost)", np::real_if_close(&almost, ()));
    t.check(
        "np.real_if_close(almost, tol=1000)",
        np::real_if_close(&almost, 1000),
    );
    t.check(
        "np.real_if_close(almost, tol=1e-14)",
        np::real_if_close(&almost, 1e-14),
    );
    t.check(
        "np.real_if_close(almost, tol=1e-13)",
        np::real_if_close(&almost, 1e-13),
    );
    t.check(
        "np.real_if_close(almost.astype('F'))",
        np::real_if_close(almost.astype("F").unwrap(), ()),
    );
    t.check("np.real_if_close(x)", np::real_if_close(&x, ()));
}

#[test]
fn special_values() {
    let t = test!(special_values);
    let x = t.given("x = np.array([1, np.nan, np.inf, -np.inf, -0.0])");
    let z =
        t.given("z = np.array([complex(np.inf, np.nan), complex(np.nan, 1), complex(2, -np.inf)])");
    let options = NanToNum::new;
    t.check("np.nan_to_num(x)", np::nan_to_num(&x, ()));
    t.check(
        "np.nan_to_num(x.astype('e'))",
        np::nan_to_num(x.astype("e").unwrap(), ()),
    );
    t.check(
        "np.nan_to_num(x.astype('>f4'))",
        np::nan_to_num(x.astype(">f4").unwrap(), ()),
    );
    // `longdouble` has the size of `float64` here.
    let long = np::nan_to_num(x.astype("g").unwrap(), ()).unwrap();
    assert_eq!(long.dtype().char(), 'g');
    t.check("np.nan_to_num(x)", long.astype("d"));
    t.check("np.nan_to_num(x, nan=7)", np::nan_to_num(&x, 7));
    t.check(
        "np.nan_to_num(x, nan=1.5, posinf=33, neginf=-9.5)",
        np::nan_to_num(&x, options().nan(1.5).posinf(33).neginf(-9.5)),
    );
    t.check(
        "np.nan_to_num(x, nan=[5, 6, 7, 8, 9])",
        np::nan_to_num(&x, [5, 6, 7, 8, 9]),
    );
    t.check(
        "np.nan_to_num(x.astype('f4'), nan=np.float64(0.1))",
        np::nan_to_num(x.astype("f4").unwrap(), np::array(0.1)),
    );
    t.check("np.nan_to_num(z)", np::nan_to_num(&z, ()));
    t.check(
        "np.nan_to_num(z, posinf=1)",
        np::nan_to_num(&z, options().posinf(1)),
    );
    t.check(
        "np.nan_to_num(z.astype('F'))",
        np::nan_to_num(z.astype("F").unwrap(), ()),
    );
    t.check("np.nan_to_num([1, 2])", np::nan_to_num([1, 2], ()));
    t.check("np.nan_to_num(np.nan)", np::nan_to_num(np::nan, ()));
    t.check("np.nan_to_num(np.zeros((0, 2)))", {
        np::nan_to_num(np::zeros((0, 2), ()).unwrap(), ())
    });
    let text = t.given("text = np.array(['a'])");
    t.check("np.nan_to_num(text)", np::nan_to_num(&text, ()));
    t.fails(
        "np.nan_to_num(x, nan=1j)",
        np::nan_to_num(&x, np::complex128::new(0.0, 1.0)),
    );
    t.fails("np.nan_to_num(x, nan=text)", np::nan_to_num(&x, &text));

    t.check("np.isposinf(x)", np::isposinf(&x));
    t.check("np.isneginf(x)", np::isneginf(&x));
    t.check("np.isposinf([1, 2])", np::isposinf([1, 2]));
    t.check("np.isneginf(-np.inf)", np::isneginf(-np::inf));
    t.fails("np.isposinf(z)", np::isposinf(&z));
    t.fails("np.isneginf(z)", np::isneginf(&z));
    t.fails("np.isposinf(text)", np::isposinf(&text));
    let dates = t.given("dates = np.array([1, 2], 'M8[s]')");
    t.fails("np.isposinf(dates)", np::isposinf(&dates));

    let (fixed, warnings) = np::warnings::catch(|| np::fix([2.1, -2.9, 0.5]));
    t.check("np.fix([2.1, -2.9, 0.5])", fixed);
    assert_eq!(
        warnings[0].message,
        "numpy.fix is deprecated. Use numpy.trunc instead, which is faster and follows the Array \
         API standard."
    );
}

#[test]
fn digits() {
    let t = test!(digits);
    let options = BaseRepr::new;
    t.check("np.base_repr(5)", np::base_repr(5, ()));
    t.check("np.base_repr(-5, 3, 4)", {
        np::base_repr(-5, options().base(3).padding(4))
    });
    t.check("np.base_repr(12345678, 36)", np::base_repr(12345678, 36));
    t.check("np.base_repr(0)", np::base_repr(0, ()));
    t.check(
        "np.base_repr(0, padding=3)",
        np::base_repr(0, options().padding(3)),
    );
    t.check("np.base_repr(2**64 - 1, 16)", np::base_repr(u64::MAX, 16));
    t.check("np.base_repr(-2**63, 16)", np::base_repr(i64::MIN, 16));
    t.fails("np.base_repr(5, 37)", np::base_repr(5, 37));
    t.fails("np.base_repr(5, 1)", np::base_repr(5, 1));
    assert!(np::base_repr(5.0, ()).is_err());

    t.check("np.binary_repr(6)", np::binary_repr(6, ()));
    t.check("np.binary_repr(-6)", np::binary_repr(-6, ()));
    t.check("np.binary_repr(0)", np::binary_repr(0, ()));
    t.check("np.binary_repr(0, 0)", np::binary_repr(0, 0));
    t.check("np.binary_repr(0, 5)", np::binary_repr(0, 5));
    t.check("np.binary_repr(6, 5)", np::binary_repr(6, 5));
    t.check("np.binary_repr(-6, 5)", np::binary_repr(-6, 5));
    t.check("np.binary_repr(-1, 1)", np::binary_repr(-1, 1));
    t.check("np.binary_repr(-4, 3)", np::binary_repr(-4, 3));
    t.check("np.binary_repr(-5, 4)", np::binary_repr(-5, 4));
    t.check("np.binary_repr(-128, 8)", np::binary_repr(-128, 8));
    t.check("np.binary_repr(-2**63, 70)", np::binary_repr(i64::MIN, 70));
    t.check(
        "np.binary_repr(np.array(5, 'u1'))",
        np::binary_repr(np::array(5u8), ()),
    );
    t.fails("np.binary_repr(-3, 2)", np::binary_repr(-3, 2));
    t.fails("np.binary_repr(5, 2)", np::binary_repr(5, 2));
    t.fails("np.binary_repr(5, -1)", np::binary_repr(5, -1));
    t.fails("np.binary_repr(2.0)", np::binary_repr(2.0, ()));
    t.fails("np.binary_repr(np.array([5]))", np::binary_repr([5], ()));
}
