//! Questions about dtypes.

use np::Casting;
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
    t.fails("np.finfo('i8')", np::finfo("i8"));
}
