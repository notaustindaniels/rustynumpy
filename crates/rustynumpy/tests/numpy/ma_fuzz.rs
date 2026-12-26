//! Made by a script.
use np::axis;
use np::ma::{self, Sort};
use rustynumpy as np;
#[test]
fn case_0() {
    let t = test!(case_0);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(267459).integers(0, 6, (5,))).astype('u1'), mask=np.random.default_rng(267460).random((5,)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(98418).integers(-3, 6, (5,))).astype('f2'), mask=np.ma.nomask)");
    let _ = &b;
    t.check_close("np.ma.absolute(a)", ma::absolute(&a));
    t.check_close("a.nonzero()", a.nonzero());
    t.check_close(
        "a.count(keepdims=True)",
        a.count(np::Reduce::new().keepdims(true)),
    );
    t.check_close(
        "a.any(keepdims=True)",
        a.any(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.atleast_2d(a)", ma::atleast_2d(&a));
    t.check_close("a.sum(axis=-1)", a.sum(-1));
    t.check_close("a.var(axis=-1)", a.var(-1));
    t.check_close("np.ma.ceil(a)", ma::ceil(&a));
    t.check_close("np.ma.arctan(a)", ma::arctan(&a));
    t.check_close("np.ma.arctanh(a)", ma::arctanh(&a));
    t.check_close("np.ma.ones_like(a)", ma::ones_like(&a, ()));
    t.check_close("np.ma.arccosh(a)", ma::arccosh(&a));
    t.check_close("a - b", ma::subtract(&a, &b));
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.fails("np.ma.bitwise_or(a, b)", ma::bitwise_or(&a, &b));
    t.check_close(
        "np.ma.allclose(a, a, masked_equal=False)",
        ma::allclose(&a, &a, false),
    );
    t.check_close("a * b", ma::multiply(&a, &b));
    t.check_close("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.check_close("np.ma.outer(a, b)", ma::outer(&a, &b));
    t.check_close("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close("a / b", ma::divide(&a, &b));
}
#[test]
fn case_1() {
    let t = test!(case_1);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(709727).integers(0, 6, (0, 3))).astype('u8'), mask=np.random.default_rng(709728).random((0, 3)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(194936).integers(-3, 6, (5,))).astype('f2'), mask=False, fill_value=1)");
    let _ = &b;
    t.check_close("a.std(0)", a.std(0));
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close("a.filled()", a.filled(()));
    t.check_close("-a", ma::negative(&a));
    t.fails(
        "a.max(keepdims=True)",
        a.max(np::Reduce::new().keepdims(true)),
    );
    t.fails(
        "a.argmax(axis=0, keepdims=True)",
        a.argmax(axis(0).keepdims(true)),
    );
    t.fails(
        "a.argmin(axis=0, keepdims=True)",
        a.argmin(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.diagflat(a)", ma::diagflat(&a, ()));
    t.check_close("str(a)", a.to_string());
    t.check_close(
        "np.ma.sort(a, endwith=False)",
        ma::sort(&a, Sort::new().endwith(false)),
    );
    t.check_close("np.ma.conjugate(a)", ma::conjugate(&a));
    t.check_close("a.imag", a.imag());
    t.fails(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.check_close(
        "np.ma.concatenate((a, b), axis=None)",
        ma::concatenate((&a, &b), None),
    );
    t.fails("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.fails("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.fails("np.ma.hypot(a, b)", ma::hypot(&a, &b));
    t.fails("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.check_close("np.ma.allequal(a, a)", ma::allequal(&a, &a, ()));
}
#[test]
fn case_2() {
    let t = test!(case_2);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(546243).integers(-3, 6, ())).astype('i1'), mask=np.ma.nomask)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(737549).integers(0, 2, ())).astype('?'), mask=True)");
    let _ = &b;
    t.check_close(
        "a.min(keepdims=True)",
        a.min(np::Reduce::new().keepdims(true)),
    );
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close(
        "a.any(keepdims=True)",
        a.any(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.arcsin(a)", ma::arcsin(&a));
    t.check_close("a.ptp(axis=-1)", a.ptp(-1));
    t.check_close("np.ma.ones_like(a)", ma::ones_like(&a, ()));
    t.check_close("np.ma.unique(a)", ma::unique(&a));
    t.check_close("a.all()", a.all(()));
    t.check_close(
        "np.ma.argsort(a, axis=-1, kind='stable')",
        ma::argsort(&a, Sort::new().stable(true)),
    );
    t.check_close("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.check_close(
        "a.std(keepdims=True)",
        a.std(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.getmaskarray(a)", ma::getmaskarray(&a));
    t.check_close("a.copy().__iadd__(b)", {
        let mut c = a.clone();
        c += &b;
        c
    });
    t.check_close("np.ma.column_stack((a, b))", ma::column_stack((&a, &b)));
    t.check_close("a << b", &a << &b);
    t.check_close("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close(
        "(lambda c: (c.__setitem__(Ellipsis, b), c)[1])(a.copy())",
        {
            let mut c = a.clone();
            c.set(.., &b).map(|()| c)
        },
    );
    t.check_close("np.ma.add(a, b)", ma::add(&a, &b));
    t.check_close("a.copy().__ifloordiv__(b)", {
        let mut c = a.clone();
        c.floor_divide_assign(&b);
        c
    });
    t.check_close("np.ma.allequal(a, a)", ma::allequal(&a, &a, ()));
    t.check_close("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.check_close("np.ma.allclose(a, b)", ma::allclose(&a, &b, ()));
}
#[test]
fn case_3() {
    let t = test!(case_3);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(446788).integers(-3, 6, (0, 3))).astype('m8[s]'), mask=np.random.default_rng(446789).random((0, 3)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(986724).integers(-3, 6, (0, 3))).astype('m8[s]'), mask=True)");
    let _ = &b;
    t.fails("a.anom()", a.anom(()));
    t.check_close(
        "np.ma.diff(a, axis=0)",
        ma::diff(&a, np::Diff::new().axis(0)),
    );
    t.fails(
        "a.std(keepdims=True)",
        a.std(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.absolute(a)", ma::absolute(&a));
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close("np.ma.ones_like(a)", ma::ones_like(&a, ()));
    t.check_close("np.ma.mask_rowcols(a)", ma::mask_rowcols(&a, ()));
    t.check_close("a[..., -1]", a.get((.., -1)));
    t.fails("a.std()", a.std(()));
    t.check_close("a.astype('U5')", a.astype("U5"));
    t.check_close("np.ma.resize(a, (2, 2))", ma::resize(&a, (2, 2)));
    t.fails("np.ma.ceil(a)", ma::ceil(&a));
    t.check_close("a / b", ma::divide(&a, &b));
    t.check_close(
        "np.ma.maximum.outer(a, b)",
        ma::ufunc::MAXIMUM.outer(&a, &b),
    );
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.check_close("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close("np.ma.union1d(a, b)", ma::union1d(&a, &b));
    t.fails("np.ma.power(a, b)", ma::power(&a, &b));
    t.fails("np.ma.hypot(a, b)", ma::hypot(&a, &b));
    t.check_close("np.ma.filled(a, b)", a.filled(b.data()));
    t.fails("np.ma.bitwise_xor(a, b)", ma::bitwise_xor(&a, &b));
}
#[test]
fn case_4() {
    let t = test!(case_4);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(87277).integers(-3, 6, (5,))).astype('U3'), mask=np.random.default_rng(87278).random((5,)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(114807).integers(-3, 6, (2, 1, 3))).astype('i4'), mask=True)");
    let _ = &b;
    t.fails("np.ma.logical_not(a)", ma::logical_not(&a));
    t.fails(
        "a.min(axis=0, keepdims=True)",
        a.min(axis(0).keepdims(true)),
    );
    t.fails("a.min(0)", a.min(0));
    t.check_close("a.count(0)", a.count(0));
    t.fails("np.ma.fix_invalid(a)", ma::fix_invalid(&a, ()));
    t.fails(
        "a.min(keepdims=True)",
        a.min(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.argmin()", a.argmin(()));
    t.check_close("a.argmax(0)", a.argmax(0));
    t.check_close("a.astype('f4')", a.astype("f4"));
    t.fails(
        "a.var(axis=0, keepdims=True)",
        a.var(axis(0).keepdims(true)),
    );
    t.check_close("str(a)", a.to_string());
    t.check_close("a.real", a.real());
    t.fails("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
    t.fails("np.ma.bitwise_or(a, b)", ma::bitwise_or(&a, &b));
    t.check_close(
        "np.ma.concatenate((a, b), axis=None)",
        ma::concatenate((&a, &b), None),
    );
    t.fails("np.ma.left_shift(a, b)", ma::left_shift(&a, &b));
    t.fails("np.ma.less_equal(a, b)", ma::less_equal(&a, &b));
}
#[test]
fn case_5() {
    let t = test!(case_5);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(635068).integers(-3, 6, (0, 3))).astype('S2'), mask=np.ma.nomask)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(753753).integers(-3, 6, (0, 3))).astype('S2'), mask=np.random.default_rng(753754).random((0, 3)) < 0.5)");
    let _ = &b;
    t.check_close("a.filled(1)", a.filled(1));
    t.check_close("np.ma.masked_all_like(a)", ma::masked_all_like(&a));
    t.check_close("a.any(axis=-1)", a.any(-1));
    t.check_close("a.fill_value", a.fill_value());
    t.fails("np.ma.masked_inside(a, 0, 1)", ma::masked_inside(&a, 0, 1));
    t.check_close("a.repeat(2)", a.repeat(2, ()));
    t.check_close(
        "a.any(axis=0, keepdims=True)",
        a.any(axis(0).keepdims(true)),
    );
    t.fails("np.ma.masked_invalid(a)", ma::masked_invalid(&a));
    t.fails("np.ma.ceil(a)", ma::ceil(&a));
    t.check_close("np.ma.sort(a, axis=0)", ma::sort(&a, 0));
    t.check_close("np.ma.getmaskarray(a)", ma::getmaskarray(&a));
    t.fails(
        "a.var(axis=0, keepdims=True)",
        a.var(axis(0).keepdims(true)),
    );
    t.check_close(
        "np.ma.common_fill_value(a, b)",
        ma::common_fill_value(&a, &b),
    );
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.fails("np.ma.floor_divide(a, b)", ma::floor_divide(&a, &b));
    t.check_close("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.fails("a - b", ma::subtract(&a, &b));
    t.check_close("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.check_close("a == b", a.equal(&b));
    t.check_close("np.ma.greater(a, b)", ma::greater(&a, &b));
}
#[test]
fn case_6() {
    let t = test!(case_6);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(325439).integers(-3, 6, (5,))).astype('U3'), mask=np.random.default_rng(325440).random((5,)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(8892).integers(-3, 6, (5,))).astype('U3'), mask=True)");
    let _ = &b;
    t.check_close("a.any(0)", a.any(0));
    t.check_close("np.ma.compress_nd(a)", ma::compress_nd(&a, ()));
    t.check_close("a.astype('U5')", a.astype("U5"));
    t.fails(
        "a.min(keepdims=True)",
        a.min(np::Reduce::new().keepdims(true)),
    );
    t.fails("np.ma.mask_rowcols(a)", ma::mask_rowcols(&a, ()));
    t.fails("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.fails("np.ma.cos(a)", ma::cos(&a));
    t.fails("a.anom(axis=0)", a.anom(0));
    t.fails("a.ptp(axis=-1)", a.ptp(-1));
    t.fails(
        "a.std(keepdims=True)",
        a.std(np::Reduce::new().keepdims(true)),
    );
    t.fails("a.sum(0)", a.sum(0));
    t.fails(
        "a.ptp(axis=0, keepdims=True)",
        a.ptp(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.setxor1d(a, b)", ma::setxor1d(&a, &b, ()));
    t.check_close("np.ma.hstack((a, b))", ma::hstack((&a, &b)));
    t.check_close("np.ma.setdiff1d(a, b)", ma::setdiff1d(&a, &b, ()));
    t.fails("np.ma.left_shift(a, b)", ma::left_shift(&a, &b));
    t.fails("np.ma.outer(a, b)", ma::outer(&a, &b));
    t.check_close("np.ma.less_equal(a, b)", ma::less_equal(&a, &b));
    t.check_close("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
}
#[test]
fn case_7() {
    let t = test!(case_7);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(641863).integers(0, 2, (1, 4))).astype('?'), mask=np.ma.nomask, fill_value=1)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(820720).integers(0, 6, (4,))).astype('u8'), mask=np.random.default_rng(820721).random((4,)) < 0.5)");
    let _ = &b;
    t.check_close(
        "a.count(keepdims=True)",
        a.count(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.sum()", a.sum(()));
    t.check_close("np.ma.median(a, axis=0)", ma::median(&a, 0));
    t.check_close("np.ma.unique(a)", ma::unique(&a));
    t.check_close(
        "a.std(keepdims=True)",
        a.std(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.masked_values(a, 1)", ma::masked_values(&a, 1, ()));
    t.check_close("a.clip(0, 2)", a.clip(0, 2));
    t.check_close("a.all(0)", a.all(0));
    t.check_close("np.ma.log2(a)", ma::log2(&a));
    t.check_close("np.ma.cosh(a)", ma::cosh(&a));
    t.check_close("np.ma.sqrt(a)", ma::sqrt(&a));
    t.check_close("a.mean()", a.mean(()));
    t.check_close("np.ma.maximum(a, b)", ma::maximum(&a, &b));
    t.check_close(
        "np.ma.common_fill_value(a, b)",
        ma::common_fill_value(&a, &b),
    );
    t.fails("np.ma.convolve(a, b)", ma::convolve(&a, &b, ()));
    t.check_close("a - b", ma::subtract(&a, &b));
    t.check_close("a << b", &a << &b);
    t.check_close("a >= b", a.greater_equal(&b));
    t.check_close("np.ma.isin(a, b)", ma::isin(&a, &b, ()));
    t.check_close("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.check_close("a | b", &a | &b);
}
#[test]
fn case_8() {
    let t = test!(case_8);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(119446).integers(0, 6, (1, 4))).astype('u8'), mask=np.random.default_rng(119447).random((1, 4)) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(608129).integers(-3, 6, (1, 4))).astype('f4'), mask=np.random.default_rng(608130).random((1, 4)) < 0.5, fill_value=1)");
    let _ = &b;
    t.check_close("np.ma.negative(a)", ma::negative(&a));
    t.check_close("np.ma.median(a, axis=0)", ma::median(&a, 0));
    t.check_close(
        "a.mean(axis=0, keepdims=True)",
        a.mean(axis(0).keepdims(true)),
    );
    t.check_close(
        "a.prod(axis=0, keepdims=True)",
        a.prod(axis(0).keepdims(true)),
    );
    t.check_close(
        "a.std(axis=0, keepdims=True)",
        a.std(axis(0).keepdims(true)),
    );
    t.check_close("a.prod()", a.prod(()));
    t.check_close("a[a > 0]", ma::greater(&a, 0).and_then(|c| a.get(&c)));
    t.check_close("np.ma.diagflat(a)", ma::diagflat(&a, ()));
    t.check_close("a.anom(axis=0)", a.anom(0));
    t.check_close("np.ma.sin(a)", ma::sin(&a));
    t.fails("np.ma.vander(a)", ma::vander(&a, ()));
    t.check_close("np.ma.unique(a)", ma::unique(&a));
    t.check_close("a * b", ma::multiply(&a, &b));
    t.check_close("np.ma.intersect1d(a, b)", ma::intersect1d(&a, &b, ()));
    t.check_close("np.ma.greater_equal(a, b)", ma::greater_equal(&a, &b));
    t.check_close("a * b", &a * &b);
    t.check_close("np.ma.filled(a, b)", a.filled(b.data()));
    t.fails("np.ma.convolve(a, b)", ma::convolve(&a, &b, ()));
    t.check_close("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
    t.check_close("np.ma.column_stack((a, b))", ma::column_stack((&a, &b)));
}
#[test]
fn case_9() {
    let t = test!(case_9);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(112963).integers(-3, 6, (2, 1, 3))).astype('S2'), mask=np.random.default_rng(112964).random((2, 1, 3)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(433622).integers(-3, 6, (2, 1, 3))).astype('S2'), mask=np.random.default_rng(433623).random((2, 1, 3)) < 0.2)");
    let _ = &b;
    t.check_close("np.ma.diagflat(a)", ma::diagflat(&a, ()));
    t.fails("np.ma.ediff1d(a)", ma::ediff1d(&a, ()));
    t.fails("a.min(axis=-1)", a.min(-1));
    t.fails("a.prod()", a.prod(()));
    t.check_close("a.repeat(2)", a.repeat(2, ()));
    t.fails(
        "a.min(axis=0, keepdims=True)",
        a.min(axis(0).keepdims(true)),
    );
    t.check_close("a.all(axis=-1)", a.all(-1));
    t.fails("a.min(0)", a.min(0));
    t.fails("a.sum(axis=-1)", a.sum(-1));
    t.check_close("a.ravel()", a.ravel());
    t.fails("a.anom(axis=0)", a.anom(0));
    t.check_close("np.ma.ones_like(a)", ma::ones_like(&a, ()));
    t.fails("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.fails("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.check_close("a != b", a.not_equal(&b));
    t.check_close("np.ma.less(a, b)", ma::less(&a, &b));
    t.check_close("a + b", ma::add(&a, &b));
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.fails("np.ma.divide(a, b)", ma::divide(&a, &b));
    t.fails("np.ma.bitwise_or(a, b)", ma::bitwise_or(&a, &b));
}
#[test]
fn case_10() {
    let t = test!(case_10);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(761773).integers(0, 2, (2, 1, 3))).astype('?'), mask=True)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(957760).integers(-3, 6, (2, 1, 3))).astype('i1'), mask=np.random.default_rng(957761).random((2, 1, 3)) < 0.8)");
    let _ = &b;
    t.check_close(
        "a.sum(keepdims=True)",
        a.sum(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.count()", a.count(()));
    t.check_close("a.any(0)", a.any(0));
    t.check_close("a.take([0, 0])", a.take([0, 0], ()));
    t.check_close("np.ma.ones_like(a)", ma::ones_like(&a, ()));
    t.check_close("a.round(0)", a.round(()));
    t.check_close("a.anom()", a.anom(()));
    t.check_close("a.count(axis=-1)", a.count(-1));
    t.check_close("a.max(axis=-1)", a.max(-1));
    t.fails(
        "a.ptp(keepdims=True)",
        a.ptp(np::Reduce::new().keepdims(true)),
    );
    t.check_close(
        "a.argmax(keepdims=True)",
        a.argmax(np::Reduce::new().keepdims(true)),
    );
    t.fails("a.ptp(0)", a.ptp(0));
    t.check_close("a & b", &a & &b);
    t.check_close("np.ma.greater_equal(a, b)", ma::greater_equal(&a, &b));
    t.check_close("a + b", &a + &b);
    t.check_close("np.ma.hypot(a, b)", ma::hypot(&a, &b));
    t.check_close("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.check_close("np.ma.setxor1d(a, b)", ma::setxor1d(&a, &b, ()));
    t.check_close("a / b", ma::divide(&a, &b));
}
#[test]
fn case_11() {
    let t = test!(case_11);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(43046).integers(-3, 6, (2, 1, 3))).astype('f2'), mask=np.random.default_rng(43047).random((2, 1, 3)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(570661).integers(0, 6, (2, 1, 3))).astype('u8'), mask=True)");
    let _ = &b;
    t.check_close("np.ma.tanh(a)", ma::tanh(&a));
    t.check_close(
        "a.all(axis=0, keepdims=True)",
        a.all(axis(0).keepdims(true)),
    );
    t.check_close("a.any(axis=-1)", a.any(-1));
    t.check_close("np.ma.arctan(a)", ma::arctan(&a));
    t.check_close("np.ma.sort(a, axis=None)", ma::sort(&a, None));
    t.check_close("np.ma.negative(a)", ma::negative(&a));
    t.check_close(
        "a.count(keepdims=True)",
        a.count(np::Reduce::new().keepdims(true)),
    );
    t.fails("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close("np.ma.sin(a)", ma::sin(&a));
    t.check_close("np.ma.minimum_fill_value(a)", ma::minimum_fill_value(&a));
    t.check_close("np.ma.arccosh(a)", ma::arccosh(&a));
    t.check_close("a.argmax()", a.argmax(()));
    t.check_close("a.copy().__iadd__(b)", {
        let mut c = a.clone();
        c += &b;
        c
    });
    t.check_close("np.ma.outer(a, b)", ma::outer(&a, &b));
    t.fails("np.ma.dot(a, b)", ma::dot(&a, &b));
    t.check_close("np.ma.remainder(a, b)", ma::remainder(&a, &b));
    t.check_close("np.ma.less(a, b)", ma::less(&a, &b));
    t.check_close("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.check_close("a < b", a.less(&b));
    t.check_close("np.ma.greater(a, b)", ma::greater(&a, &b));
    t.check_close("np.ma.allequal(a, a)", ma::allequal(&a, &a, ()));
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
}
#[test]
fn case_12() {
    let t = test!(case_12);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(148413).integers(0, 6, ())).astype('u1'), mask=np.random.default_rng(148414).random(()) < 0.5, fill_value=1)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(132434).integers(-3, 6, ())).astype('c8'), mask=np.random.default_rng(132435).random(()) < 0.8)");
    let _ = &b;
    t.check_close("np.ma.conjugate(a)", ma::conjugate(&a));
    t.check_close("a.var(0)", a.var(0));
    t.fails("np.ma.mask_rowcols(a)", ma::mask_rowcols(&a, ()));
    t.check_close("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close(
        "a.ptp(axis=0, keepdims=True)",
        a.ptp(axis(0).keepdims(true)),
    );
    t.check_close("a.max(0)", a.max(0));
    t.check_close("a.argmax(axis=-1)", a.argmax(-1));
    t.check_close("a.compressed()", a.compressed());
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close("a.min(0)", a.min(0));
    t.check_close("np.ma.fabs(a)", ma::fabs(&a));
    t.check_close(
        "a.all(keepdims=True)",
        a.all(np::Reduce::new().keepdims(true)),
    );
    t.fails("np.ma.fmod(a, b)", ma::fmod(&a, &b));
    t.check_close("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.check_close("np.ma.hstack((a, b))", ma::hstack((&a, &b)));
    t.check_close("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close(
        "np.ma.common_fill_value(a, b)",
        ma::common_fill_value(&a, &b),
    );
    t.fails(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
    t.check_close("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.check_close("np.ma.convolve(a, b)", ma::convolve(&a, &b, ()));
    t.check_close("np.ma.column_stack((a, b))", ma::column_stack((&a, &b)));
}
#[test]
fn case_13() {
    let t = test!(case_13);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(876914).integers(0, 2, (4,))).astype('?'), mask=np.random.default_rng(876915).random((4,)) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(598321).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (1,))).astype('c16'), mask=False)");
    let _ = &b;
    t.check_close("np.ma.atleast_2d(a)", ma::atleast_2d(&a));
    t.check_close(
        "a.prod(axis=0, keepdims=True)",
        a.prod(axis(0).keepdims(true)),
    );
    t.check_close("a.mean(0)", a.mean(0));
    t.check_close("a.count(axis=-1)", a.count(-1));
    t.check_close("a.argmin(0)", a.argmin(0));
    t.check_close("np.ma.sort(a, axis=0)", ma::sort(&a, 0));
    t.check_close("np.ma.flatnotmasked_edges(a)", ma::flatnotmasked_edges(&a));
    t.check_close("np.ma.sort(a, axis=None)", ma::sort(&a, None));
    t.check_close("a.max()", a.max(()));
    t.check_close("a[..., -1]", a.get((.., -1)));
    t.check_close("np.ma.tan(a)", ma::tan(&a));
    t.check_close("a.all()", a.all(()));
    t.fails("np.ma.inner(a, b)", ma::inner(&a, &b));
    t.check_close("np.ma.add(a, b)", ma::add(&a, &b));
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.check_close(
        "np.ma.allclose(a, a, masked_equal=False)",
        ma::allclose(&a, &a, false),
    );
    t.check_close("a != b", a.not_equal(&b));
    t.check_close("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.fails("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.check_close("a * b", ma::multiply(&a, &b));
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
}
#[test]
fn case_14() {
    let t = test!(case_14);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(235994).integers(-3, 6, (1,))).astype('f4'), mask=np.random.default_rng(235995).random((1,)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(677815).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], ())).astype('c16'), mask=np.random.default_rng(677816).random(()) < 0.8)");
    let _ = &b;
    t.check_close("a.cumsum(axis=0)", a.cumsum(0));
    t.check_close("a.min(0)", a.min(0));
    t.check_close("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.check_close(
        "a.ptp(axis=0, keepdims=True)",
        a.ptp(axis(0).keepdims(true)),
    );
    t.check_close("a.var()", a.var(()));
    t.check_close("a.argmax(axis=-1)", a.argmax(-1));
    t.check_close("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close("a.cumprod(axis=0)", a.cumprod(0));
    t.check_close(
        "a.min(axis=0, keepdims=True)",
        a.min(axis(0).keepdims(true)),
    );
    t.check_close("a.astype('i8')", a.astype("i8"));
    t.check_close("np.ma.atleast_3d(a)", ma::atleast_3d(&a));
    t.check_close("np.ma.sqrt(a)", ma::sqrt(&a));
    t.check_close("np.ma.logical_or(a, b)", ma::logical_or(&a, &b));
    t.check_close(
        "(lambda c: (c.__setitem__(Ellipsis, b), c)[1])(a.copy())",
        {
            let mut c = a.clone();
            c.set(.., &b).map(|()| c)
        },
    );
    t.check_close("np.ma.allequal(a, a)", ma::allequal(&a, &a, ()));
    t.check_close("np.ma.setxor1d(a, b)", ma::setxor1d(&a, &b, ()));
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.fails("np.ma.remainder(a, b)", ma::remainder(&a, &b));
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.check_close("a - b", ma::subtract(&a, &b));
}
#[test]
fn case_15() {
    let t = test!(case_15);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(519072).integers(-3, 6, (3, 4))).astype('c8'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(765351).integers(0, 6, (4,))).astype('u1'), mask=np.random.default_rng(765352).random((4,)) < 0.8)");
    let _ = &b;
    t.check_close("a.count(0)", a.count(0));
    t.check_close("list(a)", a.rows().map(|r| r.collect::<Vec<_>>()));
    t.check_close("a.sum(0)", a.sum(0));
    t.check_close(
        "a.count(keepdims=True)",
        a.count(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.sqrt(a)", ma::sqrt(&a));
    t.check_close("a.mean(0)", a.mean(0));
    t.check_close("a[a > 0]", ma::greater(&a, 0).and_then(|c| a.get(&c)));
    t.check_close("np.ma.sinh(a)", ma::sinh(&a));
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close("a.all(axis=-1)", a.all(-1));
    t.check_close("np.ma.median(a, axis=0)", ma::median(&a, 0));
    t.check_close("a.compressed()", a.compressed());
    t.check_close("a.copy().__ipow__(b)", {
        let mut c = a.clone();
        c.pow_assign(&b);
        c
    });
    t.check_close("np.ma.maximum(a, b)", ma::maximum(&a, &b));
    t.check_close("a < b", a.less(&b));
    t.check_close("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.check_close("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.check_close("(lambda c: (c.put([0, 1], b), c)[1])(a.copy())", {
        let mut c = a.clone();
        c.put([0, 1], &b, ()).map(|()| c)
    });
    t.check_close("np.ma.inner(a, b)", ma::inner(&a, &b));
    t.check_close("a - b", ma::subtract(&a, &b));
    t.check_close("np.ma.logical_or(a, b)", ma::logical_or(&a, &b));
    t.fails("np.ma.hstack((a, b))", ma::hstack((&a, &b)));
}
#[test]
fn case_16() {
    let t = test!(case_16);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(953466).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (4,))).astype('c8'), mask=np.random.default_rng(953467).random((4,)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(554028).integers(0, 2, (4,))).astype('?'), mask=np.ma.nomask, fill_value=1)");
    let _ = &b;
    t.check_close("list(a)", a.rows().map(|r| r.collect::<Vec<_>>()));
    t.check_close("a[0]", a.get(0));
    t.check_close(
        "a.all(axis=0, keepdims=True)",
        a.all(axis(0).keepdims(true)),
    );
    t.check_close("a.count(axis=-1)", a.count(-1));
    t.check_close(
        "a.ptp(axis=0, keepdims=True)",
        a.ptp(axis(0).keepdims(true)),
    );
    t.check_close("a.max()", a.max(()));
    t.check_close(
        "a.argmin(axis=0, keepdims=True)",
        a.argmin(axis(0).keepdims(true)),
    );
    t.check_close(
        "a.mean(axis=0, keepdims=True)",
        a.mean(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.ones_like(a)", ma::ones_like(&a, ()));
    t.check_close("a.ptp(axis=-1)", a.ptp(-1));
    t.check_close("a.argmin()", a.argmin(()));
    t.check_close("a.var()", a.var(()));
    t.check_close("np.ma.union1d(a, b)", ma::union1d(&a, &b));
    t.check_close("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.check_close("np.ma.maximum(a, b)", ma::maximum(&a, &b));
    t.check_close(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
    t.check_close("a.copy().__iadd__(b)", {
        let mut c = a.clone();
        c += &b;
        c
    });
    t.check_close("np.ma.inner(a, b)", ma::inner(&a, &b));
    t.check_close(
        "np.ma.concatenate((a, b), axis=None)",
        ma::concatenate((&a, &b), None),
    );
    t.check_close("np.ma.logical_or(a, b)", ma::logical_or(&a, &b));
    t.check_close("a + b", ma::add(&a, &b));
}
#[test]
fn case_17() {
    let t = test!(case_17);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(214771).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (4,))).astype('c8'), mask=np.random.default_rng(214772).random((4,)) < 0.2, fill_value=1)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(706649).integers(-3, 6, ())).astype('f8'), mask=False, fill_value=1)");
    let _ = &b;
    t.check_close("a.cumprod(axis=0)", a.cumprod(0));
    t.check_close("np.ma.vander(a)", ma::vander(&a, ()));
    t.check_close("a.var()", a.var(()));
    t.check_close("a.ravel()", a.ravel());
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close("a.anom()", a.anom(()));
    t.check_close("np.ma.fix_invalid(a)", ma::fix_invalid(&a, ()));
    t.check_close(
        "a.var(axis=0, keepdims=True)",
        a.var(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.absolute(a)", ma::absolute(&a));
    t.check_close("a.prod(axis=-1)", a.prod(-1));
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close("a.repeat(2)", a.repeat(2, ()));
    t.check_close("a == b", a.equal(&b));
    t.fails(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
    t.check_close(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.check_close("a ** b", a.pow(&b));
    t.check_close("np.ma.setxor1d(a, b)", ma::setxor1d(&a, &b, ()));
    t.check_close("np.ma.outer(a, b)", ma::outer(&a, &b));
    t.check_close("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
    t.check_close("a.copy().__itruediv__(b)", {
        let mut c = a.clone();
        c /= &b;
        c
    });
    t.check_close("np.ma.isin(a, b)", ma::isin(&a, &b, ()));
}
#[test]
fn case_18() {
    let t = test!(case_18);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(291106).integers(-3, 6, (3, 4))).astype('i4'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(968159).integers(-3, 6, (3, 4))).astype('f8'), mask=True)");
    let _ = &b;
    t.check_close(
        "a.argmax(keepdims=True)",
        a.argmax(np::Reduce::new().keepdims(true)),
    );
    t.check_close(
        "a.min(keepdims=True)",
        a.min(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.repeat(2)", a.repeat(2, ()));
    t.check_close("a.take([0, 0])", a.take([0, 0], ()));
    t.check_close("np.ma.fix_invalid(a)", ma::fix_invalid(&a, ()));
    t.check_close("a.ptp(0)", a.ptp(0));
    t.check_close("np.ma.median(a)", ma::median(&a, ()));
    t.check_close("np.ma.masked_invalid(a)", ma::masked_invalid(&a));
    t.check_close("np.ma.absolute(a)", ma::absolute(&a));
    t.check_close("np.ma.sort(a)", ma::sort(&a, ()));
    t.check_close("np.ma.count_masked(a, 0)", ma::count_masked(&a, 0));
    t.check_close("a.filled(1)", a.filled(1));
    t.check_close(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.check_close("a ** b", a.pow(&b));
    t.check_close("(lambda c: (c.put([0, 1], b), c)[1])(a.copy())", {
        let mut c = a.clone();
        c.put([0, 1], &b, ()).map(|()| c)
    });
    t.check_close("np.ma.union1d(a, b)", ma::union1d(&a, &b));
    t.check_close("np.ma.fmod(a, b)", ma::fmod(&a, &b));
    t.check_close("np.ma.outer(a, b)", ma::outer(&a, &b));
    t.check_close("a * b", &a * &b);
    t.fails("np.ma.bitwise_and(a, b)", ma::bitwise_and(&a, &b));
    t.check_close("np.ma.concatenate((a, b))", ma::concatenate((&a, &b), ()));
}
#[test]
fn case_19() {
    let t = test!(case_19);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(664516).integers(0, 9, ()).astype('i8')).astype('M8[D]'), mask=np.ma.nomask)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(366424).integers(-3, 6, (3, 4))).astype('U3'), mask=np.random.default_rng(366425).random((3, 4)) < 0.8)");
    let _ = &b;
    t.check_close("np.ma.masked_all_like(a)", ma::masked_all_like(&a));
    t.check_close(
        "a.argmax(axis=0, keepdims=True)",
        a.argmax(axis(0).keepdims(true)),
    );
    t.fails(
        "a.mean(keepdims=True)",
        a.mean(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.astype('i8')", a.astype("i8"));
    t.fails("a.count(axis=-1)", a.count(-1));
    t.fails("a.clip(0, 2)", a.clip(0, 2));
    t.check_close(
        "a.min(keepdims=True)",
        a.min(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.astype(bool)", a.astype("?"));
    t.fails("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.fails("np.ma.exp(a)", ma::exp(&a));
    t.check_close("a.argmin()", a.argmin(()));
    t.fails("a.sum(0)", a.sum(0));
    t.fails("np.ma.setdiff1d(a, b)", ma::setdiff1d(&a, &b, ()));
    t.fails("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.fails("np.ma.fmod(a, b)", ma::fmod(&a, &b));
    t.fails("a.compress(b)", a.compress(&b, ()));
    t.fails("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.fails("np.ma.bitwise_and(a, b)", ma::bitwise_and(&a, &b));
    t.fails("np.ma.maximum(a, b)", ma::maximum(&a, &b));
    t.fails("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.fails("np.ma.subtract(a, b)", ma::subtract(&a, &b));
}
#[test]
fn case_20() {
    let t = test!(case_20);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(421447).integers(0, 9, (5,)).astype('i8')).astype('M8[D]'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(217797).integers(0, 9, (4,)).astype('i8')).astype('M8[D]'), mask=np.random.default_rng(217798).random((4,)) < 0.5)");
    let _ = &b;
    t.fails("np.ma.sin(a)", ma::sin(&a));
    t.fails(
        "np.ma.masked_outside(a, 0, 1)",
        ma::masked_outside(&a, 0, 1),
    );
    t.fails("a.cumsum(axis=0)", a.cumsum(0));
    t.check_close("a.astype(bool)", a.astype("?"));
    t.fails("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.check_close("np.ma.corrcoef(a)", ma::corrcoef(&a, ()));
    t.fails("np.ma.fabs(a)", ma::fabs(&a));
    t.check_close(
        "a.min(keepdims=True)",
        a.min(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.argmax(axis=-1)", a.argmax(-1));
    t.check_close("a.argmin()", a.argmin(()));
    t.fails("a.anom()", a.anom(()));
    t.check_close("a[..., -1]", a.get((.., -1)));
    t.fails("a / b", ma::divide(&a, &b));
    t.fails("np.ma.corrcoef(a, b)", ma::corrcoef(&a, &b));
    t.fails(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.fails("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.fails("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.fails("a * b", ma::multiply(&a, &b));
    t.fails(
        "(lambda c: (c.__setitem__(b > 0, 1), c)[1])(a.copy())",
        ma::greater(&b, 0).and_then(|i| {
            let mut c = a.clone();
            c.set(&i, 1)?;
            Ok(c)
        }),
    );
}
#[test]
fn case_21() {
    let t = test!(case_21);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(884780).integers(-3, 6, (0, 3))).astype('c8'), mask=True)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(199125).integers(-3, 6, ())).astype('i4'), mask=np.random.default_rng(199126).random(()) < 0.8)");
    let _ = &b;
    t.check_close("np.ma.count_masked(a, 0)", ma::count_masked(&a, 0));
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close(
        "a.mean(axis=0, keepdims=True)",
        a.mean(axis(0).keepdims(true)),
    );
    t.fails("a[0]", a.get(0));
    t.check_close(
        "a.count(axis=0, keepdims=True)",
        a.count(axis(0).keepdims(true)),
    );
    t.check_close("a.astype('U5')", a.astype("U5"));
    t.check_close("np.ma.masked_invalid(a)", ma::masked_invalid(&a));
    t.check_close("a.min(axis=-1)", a.min(-1));
    t.check_close("a.mean(0)", a.mean(0));
    t.check_close("a.T", a.t());
    t.check_close("np.ma.median(a)", ma::median(&a, ()));
    t.check_close("a.var()", a.var(()));
    t.check_close(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.check_close("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
    t.check_close("a + b", ma::add(&a, &b));
    t.check_close("a == b", a.equal(&b));
    t.fails("np.ma.fmod(a, b)", ma::fmod(&a, &b));
    t.check_close("np.ma.less_equal(a, b)", ma::less_equal(&a, &b));
    t.check_close("a / b", ma::divide(&a, &b));
    t.check_close("a.copy().__ipow__(b)", {
        let mut c = a.clone();
        c.pow_assign(&b);
        c
    });
    t.check_close("a < b", a.less(&b));
}
#[test]
fn case_22() {
    let t = test!(case_22);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(195833).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (5,))).astype('f4'), mask=True)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(738117).integers(0, 2, (1,))).astype('?'), mask=True)");
    let _ = &b;
    t.check_close("a[..., -1]", a.get((.., -1)));
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close(
        "a.std(axis=0, keepdims=True)",
        a.std(axis(0).keepdims(true)),
    );
    t.check_close("a.argmin(0)", a.argmin(0));
    t.check_close("a.prod(0)", a.prod(0));
    t.check_close("a.max()", a.max(()));
    t.check_close("a.sum()", a.sum(()));
    t.check_close("a.any(axis=-1)", a.any(-1));
    t.check_close("np.ma.sort(a, axis=None)", ma::sort(&a, None));
    t.check_close("a.all()", a.all(()));
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close("a.repeat(2)", a.repeat(2, ()));
    t.check_close("a.copy().__itruediv__(b)", {
        let mut c = a.clone();
        c /= &b;
        c
    });
    t.check_close("np.ma.maximum(a, b)", ma::maximum(&a, &b));
    t.check_close("a / b", ma::divide(&a, &b));
    t.check_close("a % b", &a % &b);
    t.check_close("a - b", &a - &b);
    t.fails("np.ma.dstack((a, b))", ma::dstack((&a, &b)));
    t.fails("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close("np.ma.union1d(a, b)", ma::union1d(&a, &b));
    t.check_close("a.copy().__ifloordiv__(b)", {
        let mut c = a.clone();
        c.floor_divide_assign(&b);
        c
    });
    t.check_close("a - b", ma::subtract(&a, &b));
}
#[test]
fn case_23() {
    let t = test!(case_23);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(346153).integers(-3, 6, (2, 1, 3))).astype('f4'), mask=np.random.default_rng(346154).random((2, 1, 3)) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(335098).integers(0, 2, (1,))).astype('?'), mask=np.ma.nomask)");
    let _ = &b;
    t.check_close("a.ptp(0)", a.ptp(0));
    t.check_close("np.ma.sort(a, axis=None)", ma::sort(&a, None));
    t.check_close("a.min(0)", a.min(0));
    t.check_close(
        "a.mean(keepdims=True)",
        a.mean(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.ceil(a)", ma::ceil(&a));
    t.check_close("np.ma.arcsin(a)", ma::arcsin(&a));
    t.check_close("np.ma.sort(a)", ma::sort(&a, ()));
    t.check_close(
        "a.mean(axis=0, keepdims=True)",
        a.mean(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.ones_like(a)", ma::ones_like(&a, ()));
    t.check_close("np.ma.log(a)", ma::log(&a));
    t.check_close("np.ma.flatnotmasked_edges(a)", ma::flatnotmasked_edges(&a));
    t.check_close("np.ma.median(a, axis=0)", ma::median(&a, 0));
    t.check_close("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.check_close("np.ma.greater_equal(a, b)", ma::greater_equal(&a, &b));
    t.fails("np.ma.dstack((a, b))", ma::dstack((&a, &b)));
    t.check_close("a / b", &a / &b);
    t.check_close("np.ma.arctan2(a, b)", ma::arctan2(&a, &b));
    t.fails("np.ma.bitwise_xor(a, b)", ma::bitwise_xor(&a, &b));
    t.fails("np.ma.convolve(a, b)", ma::convolve(&a, &b, ()));
    t.check_close("np.ma.floor_divide(a, b)", ma::floor_divide(&a, &b));
    t.check_close(
        "np.ma.allclose(a, a, masked_equal=False)",
        ma::allclose(&a, &a, false),
    );
}
#[test]
fn case_24() {
    let t = test!(case_24);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(44894).integers(-3, 6, ())).astype('U3'), mask=np.random.default_rng(44895).random(()) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(668480).integers(-3, 6, (1,))).astype('U3'), mask=np.random.default_rng(668481).random((1,)) < 0.8)");
    let _ = &b;
    t.fails("a.ptp()", a.ptp(()));
    t.fails("a.nonzero()", a.nonzero());
    t.fails("np.ma.sort(a)", ma::sort(&a, ()));
    t.fails("a.std()", a.std(()));
    t.check_close("a.fill_value", a.fill_value());
    t.check_close(
        "a.count(keepdims=True)",
        a.count(np::Reduce::new().keepdims(true)),
    );
    t.fails("a.count(axis=-1)", a.count(-1));
    t.check_close("np.ma.minimum_fill_value(a)", ma::minimum_fill_value(&a));
    t.check_close(
        "a.all(axis=0, keepdims=True)",
        a.all(axis(0).keepdims(true)),
    );
    t.fails("np.ma.log10(a)", ma::log10(&a));
    t.check_close("np.ma.diagflat(a)", ma::diagflat(&a, ()));
    t.check_close("np.ma.atleast_2d(a)", ma::atleast_2d(&a));
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.check_close(
        "(lambda c: (c.__setitem__(Ellipsis, b), c)[1])(a.copy())",
        {
            let mut c = a.clone();
            c.set(.., &b).map(|()| c)
        },
    );
    t.fails("np.ma.corrcoef(a, b)", ma::corrcoef(&a, &b));
    t.fails("np.ma.allclose(a, b)", ma::allclose(&a, &b, ()));
    t.fails("np.ma.floor_divide(a, b)", ma::floor_divide(&a, &b));
    t.fails("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.fails("np.ma.concatenate((a, b))", ma::concatenate((&a, &b), ()));
}
#[test]
fn case_25() {
    let t = test!(case_25);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(746217).integers(-3, 6, (0, 3))).astype('f8'), mask=np.ma.nomask, fill_value=1)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(788747).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (3,))).astype('c8'), mask=np.random.default_rng(788748).random((3,)) < 0.2, fill_value=1)");
    let _ = &b;
    t.fails(
        "a.ptp(axis=0, keepdims=True)",
        a.ptp(axis(0).keepdims(true)),
    );
    t.check_close("a.filled(1)", a.filled(1));
    t.check_close("np.ma.exp(a)", ma::exp(&a));
    t.check_close("np.ma.floor(a)", ma::floor(&a));
    t.check_close("np.ma.maximum_fill_value(a)", ma::maximum_fill_value(&a));
    t.check_close("np.ma.tanh(a)", ma::tanh(&a));
    t.check_close("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.check_close("a.round(0)", a.round(()));
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close("a.cumsum(axis=0)", a.cumsum(0));
    t.check_close("a.sum(0)", a.sum(0));
    t.check_close("a.var(0)", a.var(0));
    t.check_close("np.ma.divide(a, b)", ma::divide(&a, &b));
    t.check_close("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.fails("np.ma.convolve(a, b)", ma::convolve(&a, &b, ()));
    t.fails("np.ma.bitwise_xor(a, b)", ma::bitwise_xor(&a, &b));
    t.check_close("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.check_close("np.ma.filled(a, b)", a.filled(b.data()));
    t.fails("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.fails("np.ma.bitwise_or(a, b)", ma::bitwise_or(&a, &b));
    t.check_close(
        "np.ma.allclose(a, a, masked_equal=False)",
        ma::allclose(&a, &a, false),
    );
}
#[test]
fn case_26() {
    let t = test!(case_26);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(262152).integers(-3, 6, (5,))).astype('i8'), mask=np.random.default_rng(262153).random((5,)) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(328421).integers(0, 2, (2, 1, 3))).astype('?'), mask=False)");
    let _ = &b;
    t.check_close("np.ma.median(a, axis=0)", ma::median(&a, 0));
    t.check_close("a.prod()", a.prod(()));
    t.check_close(
        "a.argmax(axis=0, keepdims=True)",
        a.argmax(axis(0).keepdims(true)),
    );
    t.check_close("a.sum()", a.sum(()));
    t.check_close("a.filled()", a.filled(()));
    t.check_close(
        "a.all(axis=0, keepdims=True)",
        a.all(axis(0).keepdims(true)),
    );
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close("np.ma.corrcoef(a)", ma::corrcoef(&a, ()));
    t.check_close(
        "a.ptp(axis=0, keepdims=True)",
        a.ptp(axis(0).keepdims(true)),
    );
    t.check_close("a.std()", a.std(()));
    t.check_close("a.std(axis=-1)", a.std(-1));
    t.check_close("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.check_close("np.ma.union1d(a, b)", ma::union1d(&a, &b));
    t.fails("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.fails("np.ma.less_equal(a, b)", ma::less_equal(&a, &b));
    t.fails("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.fails("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.check_close(
        "np.ma.allclose(a, a, masked_equal=False)",
        ma::allclose(&a, &a, false),
    );
    t.fails("np.ma.corrcoef(a, b)", ma::corrcoef(&a, &b));
    t.fails("np.ma.filled(a, b)", a.filled(b.data()));
    t.fails("np.ma.allclose(a, b)", ma::allclose(&a, &b, ()));
}
#[test]
fn case_27() {
    let t = test!(case_27);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(940382).integers(-3, 6, (3, 4))).astype('f8'), mask=np.random.default_rng(940383).random((3, 4)) < 0.8, fill_value=1)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(102110).integers(-3, 6, ())).astype('f8'), mask=np.random.default_rng(102111).random(()) < 0.8, fill_value=1)");
    let _ = &b;
    t.check_close("a.argmax(axis=-1)", a.argmax(-1));
    t.check_close("np.ma.masked_values(a, 1)", ma::masked_values(&a, 1, ()));
    t.check_close("a.var(0)", a.var(0));
    t.check_close(
        "np.ma.diff(a, axis=0)",
        ma::diff(&a, np::Diff::new().axis(0)),
    );
    t.check_close("a.var(axis=-1)", a.var(-1));
    t.check_close("a.cumprod()", a.cumprod(()));
    t.check_close("a.argmin()", a.argmin(()));
    t.check_close(
        "a.var(keepdims=True)",
        a.var(np::Reduce::new().keepdims(true)),
    );
    t.check_close(
        "np.ma.masked_outside(a, 0, 1)",
        ma::masked_outside(&a, 0, 1),
    );
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close("np.ma.arccosh(a)", ma::arccosh(&a));
    t.check_close("np.ma.masked_invalid(a)", ma::masked_invalid(&a));
    t.check_close("np.ma.logical_or(a, b)", ma::logical_or(&a, &b));
    t.check_close("np.ma.remainder(a, b)", ma::remainder(&a, &b));
    t.check_close("a != b", a.not_equal(&b));
    t.check_close("a < b", a.less(&b));
    t.check_close(
        "np.ma.maximum.outer(a, b)",
        ma::ufunc::MAXIMUM.outer(&a, &b),
    );
    t.check_close("np.ma.setxor1d(a, b)", ma::setxor1d(&a, &b, ()));
    t.check_close("np.ma.fmod(a, b)", ma::fmod(&a, &b));
    t.fails("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.check_close("a + b", &a + &b);
    t.check_close("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
}
#[test]
fn case_28() {
    let t = test!(case_28);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(972677).integers(-3, 6, (1, 4))).astype('f4'), mask=np.ma.nomask)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(549151).integers(0, 6, (3, 4))).astype('u1'), mask=np.ma.nomask)");
    let _ = &b;
    t.check_close("a.count()", a.count(()));
    t.check_close(
        "a.all(axis=0, keepdims=True)",
        a.all(axis(0).keepdims(true)),
    );
    t.fails("np.ma.vander(a)", ma::vander(&a, ()));
    t.check_close("a.std(axis=-1)", a.std(-1));
    t.check_close("np.ma.median(a)", ma::median(&a, ()));
    t.check_close("a.cumsum(axis=0)", a.cumsum(0));
    t.check_close(
        "np.ma.argsort(a, axis=-1, kind='stable')",
        ma::argsort(&a, Sort::new().stable(true)),
    );
    t.check_close(
        "a.argmax(keepdims=True)",
        a.argmax(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.astype('i8')", a.astype("i8"));
    t.check_close("np.ma.resize(a, (2, 2))", ma::resize(&a, (2, 2)));
    t.check_close(
        "a.std(axis=0, keepdims=True)",
        a.std(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.masked_values(a, 1)", ma::masked_values(&a, 1, ()));
    t.check_close("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.check_close("np.ma.maximum(a, b)", ma::maximum(&a, &b));
    t.fails("np.ma.bitwise_or(a, b)", ma::bitwise_or(&a, &b));
    t.check_close("np.ma.not_equal(a, b)", ma::not_equal(&a, &b));
    t.check_close("a * b", ma::multiply(&a, &b));
    t.check_close("np.ma.intersect1d(a, b)", ma::intersect1d(&a, &b, ()));
    t.check_close("np.ma.multiply(a, b)", ma::multiply(&a, &b));
    t.check_close("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
    t.check_close("np.ma.power(a, b)", ma::power(&a, &b));
}
#[test]
fn case_29() {
    let t = test!(case_29);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(984818).integers(-3, 6, (4,))).astype('m8[s]'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(714412).integers(-3, 6, (4,))).astype('m8[s]'), mask=np.random.default_rng(714413).random((4,)) < 0.8)");
    let _ = &b;
    t.check_close("a.count(axis=-1)", a.count(-1));
    t.fails("np.ma.logical_not(a)", ma::logical_not(&a));
    t.check_close("a.fill_value", a.fill_value());
    t.fails("np.ma.vander(a)", ma::vander(&a, ()));
    t.check_close("np.ma.masked_invalid(a)", ma::masked_invalid(&a));
    t.fails("np.ma.sinh(a)", ma::sinh(&a));
    t.check_close("np.ma.negative(a)", ma::negative(&a));
    t.check_close("a.any(0)", a.any(0));
    t.check_close("a.max()", a.max(()));
    t.check_close("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.check_close("a.compressed()", a.compressed());
    t.fails("np.ma.arctan(a)", ma::arctan(&a));
    t.check_close("np.ma.setdiff1d(a, b)", ma::setdiff1d(&a, &b, ()));
    t.check_close("a.copy().__isub__(b)", {
        let mut c = a.clone();
        c -= &b;
        c
    });
    t.check_close("np.ma.inner(a, b)", ma::inner(&a, &b));
    t.check_close("a - b", &a - &b);
    t.fails("a * b", ma::multiply(&a, &b));
    t.fails("np.ma.right_shift(a, b)", ma::right_shift(&a, &b));
    t.check_close("np.ma.isin(a, b)", ma::isin(&a, &b, ()));
    t.fails("np.ma.outer(a, b)", ma::outer(&a, &b));
    t.check_close("a % b", &a % &b);
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
}
#[test]
fn case_30() {
    let t = test!(case_30);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(570924).integers(-3, 6, (1, 4))).astype('f4'), mask=np.random.default_rng(570925).random((1, 4)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(211145).integers(-3, 6, (4,))).astype('i8'), mask=np.random.default_rng(211146).random((4,)) < 0.8)");
    let _ = &b;
    t.check_close("np.ma.median(a, axis=0)", ma::median(&a, 0));
    t.check_close("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.check_close("a.clip(0, 2)", a.clip(0, 2));
    t.check_close("np.ma.sin(a)", ma::sin(&a));
    t.check_close(
        "np.ma.argsort(a, axis=-1, kind='stable')",
        ma::argsort(&a, Sort::new().stable(true)),
    );
    t.check_close("a[a > 0]", ma::greater(&a, 0).and_then(|c| a.get(&c)));
    t.check_close("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.check_close("np.ma.count_masked(a, 0)", ma::count_masked(&a, 0));
    t.check_close("np.ma.diag(a)", ma::diag(&a, ()));
    t.check_close("a.filled()", a.filled(()));
    t.check_close("np.ma.cosh(a)", ma::cosh(&a));
    t.check_close("a.cumprod()", a.cumprod(()));
    t.fails("np.ma.column_stack((a, b))", ma::column_stack((&a, &b)));
    t.check_close("np.ma.add(a, b)", ma::add(&a, &b));
    t.fails("np.ma.left_shift(a, b)", ma::left_shift(&a, &b));
    t.check_close("a / b", &a / &b);
    t.check_close("np.ma.filled(a, b)", a.filled(b.data()));
    t.fails(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
    t.check_close("np.ma.logical_or(a, b)", ma::logical_or(&a, &b));
    t.check_close(
        "np.ma.maximum.outer(a, b)",
        ma::ufunc::MAXIMUM.outer(&a, &b),
    );
    t.check_close("np.ma.allequal(a, a)", ma::allequal(&a, &a, ()));
    t.check_close("a != b", a.not_equal(&b));
}
#[test]
fn case_31() {
    let t = test!(case_31);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(551160).integers(-3, 6, (2, 1, 3))).astype('m8[s]'), mask=np.ma.nomask)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(632049).integers(-3, 6, (4,))).astype('f8'), mask=np.random.default_rng(632050).random((4,)) < 0.5)");
    let _ = &b;
    t.check_close("-a", ma::negative(&a));
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close("np.ma.diagflat(a)", ma::diagflat(&a, ()));
    t.check_close("a.mean(0)", a.mean(0));
    t.check_close("np.ma.unique(a)", ma::unique(&a));
    t.check_close("a.min(axis=-1)", a.min(-1));
    t.check_close("a.count()", a.count(()));
    t.check_close("np.ma.minimum_fill_value(a)", ma::minimum_fill_value(&a));
    t.fails("np.ma.arccosh(a)", ma::arccosh(&a));
    t.check_close("a.filled()", a.filled(()));
    t.check_close("np.ma.flatnotmasked_edges(a)", ma::flatnotmasked_edges(&a));
    t.fails("np.ma.cos(a)", ma::cos(&a));
    t.fails(
        "np.ma.concatenate((a, b), axis=None)",
        ma::concatenate((&a, &b), None),
    );
    t.fails(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.fails("np.ma.bitwise_and(a, b)", ma::bitwise_and(&a, &b));
    t.fails("np.ma.hypot(a, b)", ma::hypot(&a, &b));
    t.check_close("(lambda c: (c.put([0, 1], b), c)[1])(a.copy())", {
        let mut c = a.clone();
        c.put([0, 1], &b, ()).map(|()| c)
    });
    t.fails("np.ma.add(a, b)", ma::add(&a, &b));
}
#[test]
fn case_32() {
    let t = test!(case_32);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(834569).integers(-3, 6, (2, 1, 3))).astype('f4'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(842562).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (1,))).astype('f2'), mask=np.random.default_rng(842563).random((1,)) < 0.2)");
    let _ = &b;
    t.check_close("np.ma.arcsinh(a)", ma::arcsinh(&a));
    t.check_close("a.max()", a.max(()));
    t.check_close("a.count(axis=-1)", a.count(-1));
    t.check_close("a.cumsum(axis=0)", a.cumsum(0));
    t.check_close(
        "a.prod(axis=0, keepdims=True)",
        a.prod(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.diagflat(a)", ma::diagflat(&a, ()));
    t.check_close(
        "a.argmin(keepdims=True)",
        a.argmin(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.diff(a)", ma::diff(&a, ()));
    t.check_close("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.check_close("np.ma.ediff1d(a)", ma::ediff1d(&a, ()));
    t.check_close("a.argmin(0)", a.argmin(0));
    t.check_close("a.compressed()", a.compressed());
    t.check_close("a >= b", a.greater_equal(&b));
    t.fails("np.ma.inner(a, b)", ma::inner(&a, &b));
    t.check_close("a - b", ma::subtract(&a, &b));
    t.check_close("np.ma.filled(a, b)", a.filled(b.data()));
    t.check_close(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.check_close("np.ma.hypot(a, b)", ma::hypot(&a, &b));
    t.check_close("np.ma.fmod(a, b)", ma::fmod(&a, &b));
    t.check_close("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.check_close("a + b", ma::add(&a, &b));
}
#[test]
fn case_33() {
    let t = test!(case_33);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(765633).integers(0, 6, (0, 3))).astype('u1'), mask=np.random.default_rng(765634).random((0, 3)) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(681218).integers(-3, 6, (1,))).astype('i1'), mask=False)");
    let _ = &b;
    t.check_close("np.ma.tan(a)", ma::tan(&a));
    t.check_close("a.filled(1)", a.filled(1));
    t.check_close("a[..., -1]", a.get((.., -1)));
    t.check_close("np.ma.floor(a)", ma::floor(&a));
    t.check_close("np.ma.unique(a)", ma::unique(&a));
    t.check_close("a.any(0)", a.any(0));
    t.check_close("np.ma.masked_values(a, 1)", ma::masked_values(&a, 1, ()));
    t.check_close("a.filled()", a.filled(()));
    t.check_close(
        "a.std(keepdims=True)",
        a.std(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.fabs(a)", ma::fabs(&a));
    t.check_close("a.sum(axis=-1)", a.sum(-1));
    t.check_close("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close(
        "np.ma.concatenate((a, b), axis=None)",
        ma::concatenate((&a, &b), None),
    );
    t.check_close("np.ma.logical_or(a, b)", ma::logical_or(&a, &b));
    t.check_close("a ^ b", &a ^ &b);
    t.check_close("a + b", &a + &b);
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.fails("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.check_close("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.check_close("a - b", ma::subtract(&a, &b));
    t.check_close("np.ma.hypot(a, b)", ma::hypot(&a, &b));
}
#[test]
fn case_34() {
    let t = test!(case_34);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(308541).integers(-3, 6, (1,))).astype('i1'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(110970).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (1,))).astype('c8'), mask=True)");
    let _ = &b;
    t.check_close(
        "np.ma.masked_outside(a, 0, 1)",
        ma::masked_outside(&a, 0, 1),
    );
    t.check_close("a.count(0)", a.count(0));
    t.check_close(
        "np.ma.diff(a, axis=0)",
        ma::diff(&a, np::Diff::new().axis(0)),
    );
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close(
        "a.argmin(keepdims=True)",
        a.argmin(np::Reduce::new().keepdims(true)),
    );
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close("np.ma.minimum_fill_value(a)", ma::minimum_fill_value(&a));
    t.check_close("np.ma.masked_all_like(a)", ma::masked_all_like(&a));
    t.check_close("a.any()", a.any(()));
    t.fails("np.ma.mask_rowcols(a)", ma::mask_rowcols(&a, ()));
    t.check_close("a.std(axis=-1)", a.std(-1));
    t.check_close("a.clip(0, 2)", a.clip(0, 2));
    t.check_close("np.ma.less_equal(a, b)", ma::less_equal(&a, &b));
    t.fails("np.ma.arctan2(a, b)", ma::arctan2(&a, &b));
    t.fails("np.ma.floor_divide(a, b)", ma::floor_divide(&a, &b));
    t.check_close(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
    t.check_close("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.check_close("a / b", &a / &b);
    t.check_close("np.ma.less(a, b)", ma::less(&a, &b));
    t.check_close("a / b", ma::divide(&a, &b));
}
#[test]
fn case_35() {
    let t = test!(case_35);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(283469).integers(-3, 6, (2, 1, 3))).astype('f8'), mask=np.ma.nomask, fill_value=1)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(627566).integers(-3, 6, (3,))).astype('f8'), mask=np.random.default_rng(627567).random((3,)) < 0.8)");
    let _ = &b;
    t.check_close("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.check_close(
        "a.mean(keepdims=True)",
        a.mean(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.diff(a)", ma::diff(&a, ()));
    t.check_close("a.argmin()", a.argmin(()));
    t.check_close("a.argmin(axis=-1)", a.argmin(-1));
    t.check_close("a.imag", a.imag());
    t.check_close(
        "a.argmax(keepdims=True)",
        a.argmax(np::Reduce::new().keepdims(true)),
    );
    t.check_close(
        "a.count(keepdims=True)",
        a.count(np::Reduce::new().keepdims(true)),
    );
    t.check_close("str(a)", a.to_string());
    t.check_close("a.any()", a.any(()));
    t.check_close("str(a)", a.to_string());
    t.check_close("a.cumsum(axis=0)", a.cumsum(0));
    t.check_close("np.ma.isin(a, b)", ma::isin(&a, &b, ()));
    t.check_close("np.ma.dot(a, b)", ma::dot(&a, &b));
    t.check_close("a % b", &a % &b);
    t.check_close("a ** b", a.pow(&b));
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.check_close(
        "(lambda c: (c.__setitem__(Ellipsis, b), c)[1])(a.copy())",
        {
            let mut c = a.clone();
            c.set(.., &b).map(|()| c)
        },
    );
    t.check_close("np.ma.power(a, b)", ma::power(&a, &b));
    t.check_close("np.ma.union1d(a, b)", ma::union1d(&a, &b));
    t.fails("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.fails("np.ma.convolve(a, b)", ma::convolve(&a, &b, ()));
}
#[test]
fn case_36() {
    let t = test!(case_36);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(528426).integers(0, 6, (3, 4))).astype('u1'), mask=np.random.default_rng(528427).random((3, 4)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(652788).integers(-3, 6, ())).astype('i4'), mask=np.ma.nomask)");
    let _ = &b;
    t.check_close(
        "a.prod(axis=0, keepdims=True)",
        a.prod(axis(0).keepdims(true)),
    );
    t.check_close("a.mean(0)", a.mean(0));
    t.check_close("a.count(0)", a.count(0));
    t.check_close(
        "a.any(axis=0, keepdims=True)",
        a.any(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.tan(a)", ma::tan(&a));
    t.check_close("np.ma.minimum_fill_value(a)", ma::minimum_fill_value(&a));
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close("np.ma.fabs(a)", ma::fabs(&a));
    t.check_close("np.ma.flatnotmasked_edges(a)", ma::flatnotmasked_edges(&a));
    t.check_close("a.max()", a.max(()));
    t.check_close("a.prod()", a.prod(()));
    t.check_close("a.ptp(axis=-1)", a.ptp(-1));
    t.check_close("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.check_close("np.ma.intersect1d(a, b)", ma::intersect1d(&a, &b, ()));
    t.check_close("a == b", a.equal(&b));
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.check_close("a < b", a.less(&b));
    t.check_close("np.ma.add(a, b)", ma::add(&a, &b));
    t.check_close("np.ma.bitwise_and(a, b)", ma::bitwise_and(&a, &b));
    t.fails("a.compress(b)", a.compress(&b, ()));
    t.check_close("a * b", ma::multiply(&a, &b));
    t.check_close("np.ma.greater_equal(a, b)", ma::greater_equal(&a, &b));
}
#[test]
fn case_37() {
    let t = test!(case_37);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(293782).integers(0, 9, (0, 3)).astype('i8')).astype('M8[D]'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(753680).integers(0, 9, (4,)).astype('i8')).astype('M8[D]'), mask=True)");
    let _ = &b;
    t.fails("a.std()", a.std(()));
    t.fails(
        "a.std(keepdims=True)",
        a.std(np::Reduce::new().keepdims(true)),
    );
    t.fails("a.mean(0)", a.mean(0));
    t.fails("a.prod()", a.prod(()));
    t.check_close("a.count()", a.count(()));
    t.fails("a.mean(axis=-1)", a.mean(-1));
    t.fails("np.ma.vander(a)", ma::vander(&a, ()));
    t.fails("np.ma.cosh(a)", ma::cosh(&a));
    t.fails("np.ma.sin(a)", ma::sin(&a));
    t.fails("np.ma.tanh(a)", ma::tanh(&a));
    t.fails("a.sum(axis=-1)", a.sum(-1));
    t.check_close("a.argmax(axis=-1)", a.argmax(-1));
    t.fails(
        "np.ma.allclose(a, a, masked_equal=False)",
        ma::allclose(&a, &a, false),
    );
    t.fails("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.fails("np.ma.bitwise_or(a, b)", ma::bitwise_or(&a, &b));
    t.fails("np.ma.greater_equal(a, b)", ma::greater_equal(&a, &b));
    t.fails("np.ma.multiply(a, b)", ma::multiply(&a, &b));
    t.fails(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
}
#[test]
fn case_38() {
    let t = test!(case_38);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(98420).integers(0, 6, (0, 3))).astype('u8'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(369478).integers(0, 6, (0, 3))).astype('u8'), mask=False)");
    let _ = &b;
    t.fails("a[0]", a.get(0));
    t.fails("a.argmin()", a.argmin(()));
    t.check_close(
        "np.ma.argsort(a, axis=-1, kind='stable')",
        ma::argsort(&a, Sort::new().stable(true)),
    );
    t.check_close("np.ma.tanh(a)", ma::tanh(&a));
    t.check_close("np.ma.getmaskarray(a)", ma::getmaskarray(&a));
    t.fails("a.take([0, 0])", a.take([0, 0], ()));
    t.check_close("np.ma.fix_invalid(a)", ma::fix_invalid(&a, ()));
    t.check_close("a.real", a.real());
    t.check_close("np.ma.flatnotmasked_edges(a)", ma::flatnotmasked_edges(&a));
    t.check_close("np.ma.ediff1d(a)", ma::ediff1d(&a, ()));
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close(
        "np.ma.sort(a, endwith=False)",
        ma::sort(&a, Sort::new().endwith(false)),
    );
    t.check_close("a / b", &a / &b);
    t.check_close("a * b", ma::multiply(&a, &b));
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.check_close(
        "np.ma.common_fill_value(a, b)",
        ma::common_fill_value(&a, &b),
    );
    t.check_close("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close("np.ma.multiply(a, b)", ma::multiply(&a, &b));
    t.check_close("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.check_close("np.ma.isin(a, b)", ma::isin(&a, &b, ()));
    t.check_close("np.ma.allequal(a, a)", ma::allequal(&a, &a, ()));
    t.check_close("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
}
#[test]
fn case_39() {
    let t = test!(case_39);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(225468).integers(0, 6, (0, 3))).astype('u1'), mask=np.ma.nomask)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(274459).integers(-3, 6, (4,))).astype('i8'), mask=np.ma.nomask)");
    let _ = &b;
    t.check_close("a.sum(axis=-1)", a.sum(-1));
    t.check_close("a.cumprod(axis=0)", a.cumprod(0));
    t.check_close("np.ma.logical_not(a)", ma::logical_not(&a));
    t.check_close("np.ma.masked_all_like(a)", ma::masked_all_like(&a));
    t.check_close("np.ma.median(a)", ma::median(&a, ()));
    t.check_close("np.ma.corrcoef(a)", ma::corrcoef(&a, ()));
    t.check_close("-a", ma::negative(&a));
    t.check_close("np.ma.count_masked(a, 0)", ma::count_masked(&a, 0));
    t.check_close("np.ma.ceil(a)", ma::ceil(&a));
    t.fails("a.take([0, 0])", a.take([0, 0], ()));
    t.fails(
        "a.argmax(keepdims=True)",
        a.argmax(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.nonzero()", a.nonzero());
    t.fails("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.fails("np.ma.remainder(a, b)", ma::remainder(&a, &b));
    t.fails("np.ma.greater(a, b)", ma::greater(&a, &b));
    t.check_close("np.ma.union1d(a, b)", ma::union1d(&a, &b));
    t.fails("np.ma.not_equal(a, b)", ma::not_equal(&a, &b));
    t.fails("a - b", ma::subtract(&a, &b));
    t.fails("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
}
#[test]
fn case_40() {
    let t = test!(case_40);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(890355).integers(0, 6, ())).astype('u1'), mask=np.ma.nomask)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(309636).integers(0, 6, (2, 1, 3))).astype('u1'), mask=False)");
    let _ = &b;
    t.check_close("a.reshape(-1, 1)", a.reshape((-1, 1)));
    t.check_close("np.ma.arccosh(a)", ma::arccosh(&a));
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close(
        "a.prod(keepdims=True)",
        a.prod(np::Reduce::new().keepdims(true)),
    );
    t.fails("np.ma.median(a, axis=0)", ma::median(&a, 0));
    t.check_close(
        "np.ma.cov(a, rowvar=False)",
        ma::cov(&a, ma::Cov::new().rowvar(false)),
    );
    t.check_close("a.sum(0)", a.sum(0));
    t.check_close("a.astype('U5')", a.astype("U5"));
    t.check_close("np.ma.ceil(a)", ma::ceil(&a));
    t.check_close("a.compressed()", a.compressed());
    t.check_close("np.ma.resize(a, (2, 2))", ma::resize(&a, (2, 2)));
    t.check_close("a.filled()", a.filled(()));
    t.check_close("a + b", &a + &b);
    t.fails("np.ma.concatenate((a, b))", ma::concatenate((&a, &b), ()));
    t.check_close(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.fails(
        "(lambda c: (c.__setitem__(Ellipsis, b), c)[1])(a.copy())",
        {
            let mut c = a.clone();
            c.set(.., &b).map(|()| c)
        },
    );
    t.fails("np.ma.dstack((a, b))", ma::dstack((&a, &b)));
    t.check_close("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.check_close("np.ma.less(a, b)", ma::less(&a, &b));
    t.check_close("np.ma.dot(a, b)", ma::dot(&a, &b));
    t.check_close("np.ma.bitwise_xor(a, b)", ma::bitwise_xor(&a, &b));
}
#[test]
fn case_41() {
    let t = test!(case_41);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(851640).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (3, 4))).astype('c16'), mask=np.random.default_rng(851641).random((3, 4)) < 0.8, fill_value=1)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(284062).integers(0, 6, (4,))).astype('u8'), mask=True)");
    let _ = &b;
    t.check_close("a.real", a.real());
    t.check_close(
        "a.all(axis=0, keepdims=True)",
        a.all(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.mask_rowcols(a)", ma::mask_rowcols(&a, ()));
    t.check_close("a.all(axis=-1)", a.all(-1));
    t.check_close(
        "a.sum(axis=0, keepdims=True)",
        a.sum(axis(0).keepdims(true)),
    );
    t.check_close(
        "np.ma.cov(a, rowvar=False)",
        ma::cov(&a, ma::Cov::new().rowvar(false)),
    );
    t.check_close("a.anom()", a.anom(()));
    t.check_close("a.min(0)", a.min(0));
    t.check_close("a.prod()", a.prod(()));
    t.check_close("np.ma.cosh(a)", ma::cosh(&a));
    t.check_close("a.var(0)", a.var(0));
    t.check_close("a.filled()", a.filled(()));
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.fails("np.ma.floor_divide(a, b)", ma::floor_divide(&a, &b));
    t.fails(
        "(lambda c: (c.__setitem__(b > 0, 1), c)[1])(a.copy())",
        ma::greater(&b, 0).and_then(|i| {
            let mut c = a.clone();
            c.set(&i, 1)?;
            Ok(c)
        }),
    );
    t.fails("np.ma.hstack((a, b))", ma::hstack((&a, &b)));
    t.check_close(
        "np.ma.concatenate((a, b), axis=None)",
        ma::concatenate((&a, &b), None),
    );
    t.check_close("a.copy().__itruediv__(b)", {
        let mut c = a.clone();
        c /= &b;
        c
    });
    t.check_close("a.copy().__iadd__(b)", {
        let mut c = a.clone();
        c += &b;
        c
    });
    t.check_close("a * b", &a * &b);
}
#[test]
fn case_42() {
    let t = test!(case_42);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(462443).integers(-3, 6, (1, 4))).astype('m8[s]'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(358085).integers(-3, 6, (1, 4))).astype('m8[s]'), mask=False)");
    let _ = &b;
    t.check_close("a.max()", a.max(()));
    t.check_close("np.ma.masked_all_like(a)", ma::masked_all_like(&a));
    t.check_close("list(a)", a.rows().map(|r| r.collect::<Vec<_>>()));
    t.check_close("a.clip(0, 2)", a.clip(0, 2));
    t.fails(
        "a.std(axis=0, keepdims=True)",
        a.std(axis(0).keepdims(true)),
    );
    t.fails("a.prod(axis=-1)", a.prod(-1));
    t.check_close("np.ma.diag(a)", ma::diag(&a, ()));
    t.fails("np.ma.arctan(a)", ma::arctan(&a));
    t.check_close("a.imag", a.imag());
    t.check_close(
        "a.ptp(keepdims=True)",
        a.ptp(np::Reduce::new().keepdims(true)),
    );
    t.fails(
        "np.ma.average(a, axis=0, returned=True)",
        ma::average_with_weights(&a, 0),
    );
    t.check_close("a.fill_value", a.fill_value());
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.check_close("a / b", ma::divide(&a, &b));
    t.check_close("np.ma.less(a, b)", ma::less(&a, &b));
    t.check_close("a >= b", a.greater_equal(&b));
    t.check_close("(lambda c: (c.put([0, 1], b), c)[1])(a.copy())", {
        let mut c = a.clone();
        c.put([0, 1], &b, ()).map(|()| c)
    });
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.check_close("np.ma.dstack((a, b))", ma::dstack((&a, &b)));
    t.fails("np.ma.dot(a, b)", ma::dot(&a, &b));
}
#[test]
fn case_43() {
    let t = test!(case_43);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(683072).integers(0, 6, (1,))).astype('u8'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(126259).integers(-3, 6, (4,))).astype('f2'), mask=np.random.default_rng(126260).random((4,)) < 0.2, fill_value=1)");
    let _ = &b;
    t.check_close("a.anom(axis=0)", a.anom(0));
    t.check_close(
        "np.ma.diff(a, axis=0)",
        ma::diff(&a, np::Diff::new().axis(0)),
    );
    t.check_close(
        "a.sum(axis=0, keepdims=True)",
        a.sum(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.arctanh(a)", ma::arctanh(&a));
    t.check_close("np.ma.sin(a)", ma::sin(&a));
    t.check_close("a.max(axis=-1)", a.max(-1));
    t.check_close("a.astype('U5')", a.astype("U5"));
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close(
        "a.argmin(keepdims=True)",
        a.argmin(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.min()", a.min(()));
    t.check_close("np.ma.masked_invalid(a)", ma::masked_invalid(&a));
    t.check_close("a.count(0)", a.count(0));
    t.fails("np.ma.bitwise_and(a, b)", ma::bitwise_and(&a, &b));
    t.fails("np.ma.dstack((a, b))", ma::dstack((&a, &b)));
    t.check_close(
        "np.ma.maximum.outer(a, b)",
        ma::ufunc::MAXIMUM.outer(&a, &b),
    );
    t.check_close("a / b", ma::divide(&a, &b));
    t.check_close("np.ma.convolve(a, b)", ma::convolve(&a, &b, ()));
    t.fails("a.compress(b)", a.compress(&b, ()));
    t.check_close("np.ma.add(a, b)", ma::add(&a, &b));
    t.check_close(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
}
#[test]
fn case_44() {
    let t = test!(case_44);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(694438).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], ())).astype('f2'), mask=False, fill_value=1)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(184137).integers(-3, 6, ())).astype('f8'), mask=np.random.default_rng(184138).random(()) < 0.8)");
    let _ = &b;
    t.check_close("a.all(0)", a.all(0));
    t.check_close("np.ma.cosh(a)", ma::cosh(&a));
    t.check_close("np.ma.masked_inside(a, 0, 1)", ma::masked_inside(&a, 0, 1));
    t.check_close(
        "a.max(keepdims=True)",
        a.max(np::Reduce::new().keepdims(true)),
    );
    t.check_close("-a", ma::negative(&a));
    t.fails("a[..., -1]", a.get((.., -1)));
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close("np.ma.sin(a)", ma::sin(&a));
    t.check_close(
        "a.all(keepdims=True)",
        a.all(np::Reduce::new().keepdims(true)),
    );
    t.fails("np.ma.sort(a, axis=0)", ma::sort(&a, 0));
    t.check_close("a.astype(bool)", a.astype("?"));
    t.check_close("a.prod(0)", a.prod(0));
    t.check_close("np.ma.intersect1d(a, b)", ma::intersect1d(&a, &b, ()));
    t.fails("a.compress(b)", a.compress(&b, ()));
    t.check_close("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.check_close("a.copy().__ifloordiv__(b)", {
        let mut c = a.clone();
        c.floor_divide_assign(&b);
        c
    });
    t.check_close("np.ma.hypot(a, b)", ma::hypot(&a, &b));
    t.check_close("np.ma.corrcoef(a, b)", ma::corrcoef(&a, &b));
    t.check_close("np.ma.less(a, b)", ma::less(&a, &b));
    t.check_close("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.check_close("np.ma.divide(a, b)", ma::divide(&a, &b));
    t.check_close("np.ma.allclose(a, b)", ma::allclose(&a, &b, ()));
}
#[test]
fn case_45() {
    let t = test!(case_45);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(21863).integers(-3, 6, (3, 4))).astype('i4'), mask=np.random.default_rng(21864).random((3, 4)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(588948).integers(-3, 6, (3, 4))).astype('c8'), mask=np.random.default_rng(588949).random((3, 4)) < 0.8)");
    let _ = &b;
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close(
        "np.ma.diff(a, axis=0)",
        ma::diff(&a, np::Diff::new().axis(0)),
    );
    t.check_close("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close(
        "a.min(axis=0, keepdims=True)",
        a.min(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.sort(a, axis=0)", ma::sort(&a, 0));
    t.check_close("np.ma.sort(a)", ma::sort(&a, ()));
    t.check_close("a.ptp(axis=-1)", a.ptp(-1));
    t.check_close("repr(a)", format!("{a:?}"));
    t.check_close("a.argmin(axis=-1)", a.argmin(-1));
    t.check_close("np.ma.median(a)", ma::median(&a, ()));
    t.check_close(
        "a.mean(keepdims=True)",
        a.mean(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.count(axis=-1)", a.count(-1));
    t.check_close("np.ma.intersect1d(a, b)", ma::intersect1d(&a, &b, ()));
    t.check_close("a + b", &a + &b);
    t.check_close("np.ma.minimum(a, b)", ma::minimum(&a, &b));
    t.check_close("(lambda c: (c.put([0, 1], b), c)[1])(a.copy())", {
        let mut c = a.clone();
        c.put([0, 1], &b, ()).map(|()| c)
    });
    t.check_close("np.ma.greater_equal(a, b)", ma::greater_equal(&a, &b));
    t.check_close("a ** b", a.pow(&b));
    t.check_close("np.ma.not_equal(a, b)", ma::not_equal(&a, &b));
}
#[test]
fn case_46() {
    let t = test!(case_46);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(402928).integers(-3, 6, (1, 4))).astype('i8'), mask=np.random.default_rng(402929).random((1, 4)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(236889).integers(0, 6, ())).astype('u1'), mask=np.random.default_rng(236890).random(()) < 0.2)");
    let _ = &b;
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close("a.take([0, 0])", a.take([0, 0], ()));
    t.check_close("a.ptp(0)", a.ptp(0));
    t.check_close("np.ma.masked_all_like(a)", ma::masked_all_like(&a));
    t.check_close("a.filled(1)", a.filled(1));
    t.check_close("a.all(axis=-1)", a.all(-1));
    t.check_close("np.ma.getmaskarray(a)", ma::getmaskarray(&a));
    t.check_close("a.mean(0)", a.mean(0));
    t.check_close("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close("a.astype('U5')", a.astype("U5"));
    t.check_close(
        "np.ma.sort(a, endwith=False)",
        ma::sort(&a, Sort::new().endwith(false)),
    );
    t.check_close("np.ma.sqrt(a)", ma::sqrt(&a));
    t.check_close(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.check_close("np.ma.greater(a, b)", ma::greater(&a, &b));
    t.check_close("np.ma.remainder(a, b)", ma::remainder(&a, &b));
    t.check_close("np.ma.floor_divide(a, b)", ma::floor_divide(&a, &b));
    t.check_close("np.ma.bitwise_or(a, b)", ma::bitwise_or(&a, &b));
    t.check_close(
        "np.ma.where(a > 1, a, b)",
        ma::greater(&a, 1).and_then(|c| ma::where_(c, &a, &b)),
    );
    t.check_close(
        "np.ma.concatenate((a, b), axis=None)",
        ma::concatenate((&a, &b), None),
    );
    t.check_close("np.ma.multiply(a, b)", ma::multiply(&a, &b));
    t.check_close("np.ma.setdiff1d(a, b)", ma::setdiff1d(&a, &b, ()));
}
#[test]
fn case_47() {
    let t = test!(case_47);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(705364).integers(-3, 6, ())).astype('c8'), mask=np.random.default_rng(705365).random(()) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(753829).integers(-3, 6, (3,))).astype('i4'), mask=np.ma.nomask)");
    let _ = &b;
    t.check_close("a.max(0)", a.max(0));
    t.check_close(
        "a.any(axis=0, keepdims=True)",
        a.any(axis(0).keepdims(true)),
    );
    t.check_close("a.argmax(axis=-1)", a.argmax(-1));
    t.fails("a.mean(axis=-1)", a.mean(-1));
    t.check_close("a.cumsum()", a.cumsum(()));
    t.check_close("str(a)", a.to_string());
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close("a.argmax()", a.argmax(()));
    t.check_close("np.ma.tan(a)", ma::tan(&a));
    t.check_close("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.check_close(
        "a.ptp(keepdims=True)",
        a.ptp(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.astype('i8')", a.astype("i8"));
    t.fails("np.ma.bitwise_and(a, b)", ma::bitwise_and(&a, &b));
    t.check_close("a * b", &a * &b);
    t.fails("(lambda c: (c.put([0, 1], b), c)[1])(a.copy())", {
        let mut c = a.clone();
        c.put([0, 1], &b, ()).map(|()| c)
    });
    t.check_close("np.ma.setdiff1d(a, b)", ma::setdiff1d(&a, &b, ()));
    t.check_close("np.ma.less_equal(a, b)", ma::less_equal(&a, &b));
    t.fails(
        "(lambda c: (c.__setitem__(b > 0, 1), c)[1])(a.copy())",
        ma::greater(&b, 0).and_then(|i| {
            let mut c = a.clone();
            c.set(&i, 1)?;
            Ok(c)
        }),
    );
    t.fails("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.fails("np.ma.floor_divide(a, b)", ma::floor_divide(&a, &b));
}
#[test]
fn case_48() {
    let t = test!(case_48);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(167669).integers(0, 2, (1, 4))).astype('?'), mask=np.random.default_rng(167670).random((1, 4)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(614989).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (3,))).astype('f2'), mask=np.random.default_rng(614990).random((3,)) < 0.8)");
    let _ = &b;
    t.check_close("a.prod(axis=-1)", a.prod(-1));
    t.check_close("a.any()", a.any(()));
    t.check_close(
        "np.ma.average(a, axis=0, returned=True)",
        ma::average_with_weights(&a, 0),
    );
    t.check_close("np.ma.masked_inside(a, 0, 1)", ma::masked_inside(&a, 0, 1));
    t.check_close("a.mean()", a.mean(()));
    t.check_close("np.ma.count_masked(a, 0)", ma::count_masked(&a, 0));
    t.check_close("a.count(0)", a.count(0));
    t.check_close("np.ma.absolute(a)", ma::absolute(&a));
    t.check_close("a.prod(0)", a.prod(0));
    t.fails("a.ptp(axis=-1)", a.ptp(-1));
    t.check_close("np.ma.flatnotmasked_edges(a)", ma::flatnotmasked_edges(&a));
    t.check_close("a.anom(axis=0)", a.anom(0));
    t.check_close(
        "np.ma.common_fill_value(a, b)",
        ma::common_fill_value(&a, &b),
    );
    t.fails("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.fails(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
    t.fails(
        "(lambda c: (c.__setitem__(b > 0, 1), c)[1])(a.copy())",
        ma::greater(&b, 0).and_then(|i| {
            let mut c = a.clone();
            c.set(&i, 1)?;
            Ok(c)
        }),
    );
    t.fails("a / b", ma::divide(&a, &b));
    t.fails("np.ma.bitwise_xor(a, b)", ma::bitwise_xor(&a, &b));
    t.fails("np.ma.maximum(a, b)", ma::maximum(&a, &b));
    t.fails("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.fails("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
}
#[test]
fn case_49() {
    let t = test!(case_49);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(286984).integers(-3, 6, (4,))).astype('i4'), mask=False)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(195719).integers(-3, 6, (4,))).astype('c16'), mask=np.ma.nomask)");
    let _ = &b;
    t.check_close(
        "np.ma.sort(a, endwith=False)",
        ma::sort(&a, Sort::new().endwith(false)),
    );
    t.check_close("np.ma.zeros_like(a)", ma::zeros_like(&a, ()));
    t.check_close("a.std(axis=-1)", a.std(-1));
    t.check_close(
        "a.all(axis=0, keepdims=True)",
        a.all(axis(0).keepdims(true)),
    );
    t.check_close("a.sum()", a.sum(()));
    t.check_close("np.ma.sin(a)", ma::sin(&a));
    t.check_close("np.ma.cosh(a)", ma::cosh(&a));
    t.check_close("a.filled()", a.filled(()));
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close(
        "a.max(keepdims=True)",
        a.max(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.max()", a.max(()));
    t.check_close("np.ma.atleast_3d(a)", ma::atleast_3d(&a));
    t.check_close("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.fails("np.ma.left_shift(a, b)", ma::left_shift(&a, &b));
    t.check_close("np.ma.allequal(a, a)", ma::allequal(&a, &a, ()));
    t.check_close("np.ma.allclose(a, b)", ma::allclose(&a, &b, ()));
    t.fails("np.ma.right_shift(a, b)", ma::right_shift(&a, &b));
    t.check_close("a / b", ma::divide(&a, &b));
    t.check_close("(lambda c: (c.put([0, 1], b), c)[1])(a.copy())", {
        let mut c = a.clone();
        c.put([0, 1], &b, ()).map(|()| c)
    });
    t.check_close("np.ma.setdiff1d(a, b)", ma::setdiff1d(&a, &b, ()));
}
#[test]
fn case_50() {
    let t = test!(case_50);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(357603).integers(-3, 6, (5,))).astype('m8[s]'), mask=np.random.default_rng(357604).random((5,)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(895270).integers(-3, 6, (5,))).astype('m8[s]'), mask=np.random.default_rng(895271).random((5,)) < 0.5)");
    let _ = &b;
    t.check_close("repr(a)", format!("{a:?}"));
    t.fails("np.ma.log2(a)", ma::log2(&a));
    t.check_close("np.ma.flatnotmasked_edges(a)", ma::flatnotmasked_edges(&a));
    t.check_close("np.ma.sort(a, axis=0)", ma::sort(&a, 0));
    t.fails("np.ma.tanh(a)", ma::tanh(&a));
    t.check_close("np.ma.sort(a, axis=None)", ma::sort(&a, None));
    t.check_close("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.fails("np.ma.vander(a)", ma::vander(&a, ()));
    t.check_close(
        "a.argmax(axis=0, keepdims=True)",
        a.argmax(axis(0).keepdims(true)),
    );
    t.check_close(
        "np.ma.sort(a, endwith=False)",
        ma::sort(&a, Sort::new().endwith(false)),
    );
    t.check_close(
        "a.count(keepdims=True)",
        a.count(np::Reduce::new().keepdims(true)),
    );
    t.fails("a.cumprod()", a.cumprod(()));
    t.check_close("np.ma.dot(a, b)", ma::dot(&a, &b));
    t.check_close("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.check_close("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.fails("np.ma.bitwise_and(a, b)", ma::bitwise_and(&a, &b));
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.check_close("a / b", &a / &b);
    t.check_close("np.ma.setdiff1d(a, b)", ma::setdiff1d(&a, &b, ()));
    t.check_close("a != b", a.not_equal(&b));
    t.check_close("np.ma.remainder(a, b)", ma::remainder(&a, &b));
}
#[test]
fn case_51() {
    let t = test!(case_51);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(69066).integers(-3, 6, (2, 1, 3))).astype('c8'), mask=np.random.default_rng(69067).random((2, 1, 3)) < 0.5)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(609991).integers(0, 2, (4,))).astype('?'), mask=np.random.default_rng(609992).random((4,)) < 0.2)");
    let _ = &b;
    t.check_close("np.ma.arcsin(a)", ma::arcsin(&a));
    t.check_close("a.sum(0)", a.sum(0));
    t.check_close("a.std(0)", a.std(0));
    t.check_close("a.std(axis=-1)", a.std(-1));
    t.check_close("a.cumsum(axis=0)", a.cumsum(0));
    t.fails("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close("np.ma.conjugate(a)", ma::conjugate(&a));
    t.check_close("np.ma.maximum_fill_value(a)", ma::maximum_fill_value(&a));
    t.fails("np.ma.diag(a)", ma::diag(&a, ()));
    t.check_close("np.ma.negative(a)", ma::negative(&a));
    t.check_close("a.clip(0, 2)", a.clip(0, 2));
    t.check_close("np.ma.minimum_fill_value(a)", ma::minimum_fill_value(&a));
    t.fails("np.ma.greater_equal(a, b)", ma::greater_equal(&a, &b));
    t.fails(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
    t.fails("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.fails("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.fails("np.ma.filled(a, b)", a.filled(b.data()));
    t.fails("np.ma.add(a, b)", ma::add(&a, &b));
    t.fails("np.ma.subtract(a, b)", ma::subtract(&a, &b));
}
#[test]
fn case_52() {
    let t = test!(case_52);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(939534).integers(-3, 6, ())).astype('i4'), mask=True)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(861385).integers(-3, 6, (1,))).astype('f8'), mask=np.random.default_rng(861386).random((1,)) < 0.5)");
    let _ = &b;
    t.check_close("np.ma.cos(a)", ma::cos(&a));
    t.check_close("np.ma.log2(a)", ma::log2(&a));
    t.check_close("a.fill_value", a.fill_value());
    t.check_close(
        "a.all(keepdims=True)",
        a.all(np::Reduce::new().keepdims(true)),
    );
    t.check_close(
        "a.count(axis=0, keepdims=True)",
        a.count(axis(0).keepdims(true)),
    );
    t.fails("np.ma.sort(a, axis=0)", ma::sort(&a, 0));
    t.check_close("np.ma.unique(a)", ma::unique(&a));
    t.check_close(
        "a.argmin(axis=0, keepdims=True)",
        a.argmin(axis(0).keepdims(true)),
    );
    t.fails("np.ma.vander(a)", ma::vander(&a, ()));
    t.check_close("a.take([0, 0])", a.take([0, 0], ()));
    t.check_close("np.ma.sqrt(a)", ma::sqrt(&a));
    t.check_close("np.ma.sin(a)", ma::sin(&a));
    t.check_close("np.ma.maximum(a, b)", ma::maximum(&a, &b));
    t.fails("np.ma.concatenate((a, b))", ma::concatenate((&a, &b), ()));
    t.check_close("np.ma.greater_equal(a, b)", ma::greater_equal(&a, &b));
    t.check_close("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
    t.check_close("a - b", &a - &b);
    t.check_close("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close("a % b", &a % &b);
    t.check_close("a + b", ma::add(&a, &b));
}
#[test]
fn case_53() {
    let t = test!(case_53);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(756762).integers(-3, 6, (2, 1, 3))).astype('i1'), mask=np.ma.nomask)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(78774).integers(-3, 6, (4,))).astype('i4'), mask=True)");
    let _ = &b;
    t.check_close("a.argmax(0)", a.argmax(0));
    t.check_close("np.ma.masked_inside(a, 0, 1)", ma::masked_inside(&a, 0, 1));
    t.check_close("a.mean()", a.mean(()));
    t.check_close("np.ma.cos(a)", ma::cos(&a));
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close(
        "np.ma.average(a, returned=True)",
        ma::average_with_weights(&a, ()),
    );
    t.check_close("np.ma.ceil(a)", ma::ceil(&a));
    t.check_close("a.var(0)", a.var(0));
    t.check_close(
        "np.ma.diff(a, axis=0)",
        ma::diff(&a, np::Diff::new().axis(0)),
    );
    t.check_close("a.min(axis=-1)", a.min(-1));
    t.fails("np.ma.corrcoef(a)", ma::corrcoef(&a, ()));
    t.check_close("np.ma.cosh(a)", ma::cosh(&a));
    t.check_close("np.ma.setdiff1d(a, b)", ma::setdiff1d(&a, &b, ()));
    t.fails(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.check_close(
        "np.ma.allclose(a, a, masked_equal=False)",
        ma::allclose(&a, &a, false),
    );
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.fails("np.ma.power(a, b)", ma::power(&a, &b));
    t.fails("np.ma.right_shift(a, b)", ma::right_shift(&a, &b));
    t.fails("a / b", ma::divide(&a, &b));
    t.fails("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
    t.check_close(
        "np.ma.common_fill_value(a, b)",
        ma::common_fill_value(&a, &b),
    );
    t.fails("np.ma.logical_xor(a, b)", ma::logical_xor(&a, &b));
}
#[test]
fn case_54() {
    let t = test!(case_54);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(756594).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (5,))).astype('c8'), mask=np.random.default_rng(756595).random((5,)) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(371909).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (3,))).astype('c8'), mask=False, fill_value=1)");
    let _ = &b;
    t.check_close("str(a)", a.to_string());
    t.check_close("np.ma.conjugate(a)", ma::conjugate(&a));
    t.check_close(
        "a.min(axis=0, keepdims=True)",
        a.min(axis(0).keepdims(true)),
    );
    t.check_close("a.count()", a.count(()));
    t.check_close("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close("np.ma.cosh(a)", ma::cosh(&a));
    t.check_close("np.ma.arccosh(a)", ma::arccosh(&a));
    t.check_close(
        "a.any(keepdims=True)",
        a.any(np::Reduce::new().keepdims(true)),
    );
    t.check_close("np.ma.sqrt(a)", ma::sqrt(&a));
    t.check_close("np.ma.masked_invalid(a)", ma::masked_invalid(&a));
    t.check_close("a.max()", a.max(()));
    t.check_close("np.ma.fix_invalid(a)", ma::fix_invalid(&a, ()));
    t.fails("np.ma.right_shift(a, b)", ma::right_shift(&a, &b));
    t.fails("a + b", ma::add(&a, &b));
    t.fails("np.ma.vstack((a, b))", ma::vstack((&a, &b)));
    t.fails("np.ma.inner(a, b)", ma::inner(&a, &b));
    t.fails("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
}
#[test]
fn case_55() {
    let t = test!(case_55);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(204725).integers(-3, 6, (5,))).astype('c16'), mask=np.random.default_rng(204726).random((5,)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(643472).integers(-3, 6, (4,))).astype('c8'), mask=np.random.default_rng(643473).random((4,)) < 0.5, fill_value=1)");
    let _ = &b;
    t.check_close("a.sum(axis=-1)", a.sum(-1));
    t.check_close("list(a)", a.rows().map(|r| r.collect::<Vec<_>>()));
    t.check_close("np.ma.getmaskarray(a)", ma::getmaskarray(&a));
    t.check_close("a.take([0, 0])", a.take([0, 0], ()));
    t.check_close("a.compressed()", a.compressed());
    t.check_close("np.ma.diag(a)", ma::diag(&a, ()));
    t.check_close(
        "a.std(axis=0, keepdims=True)",
        a.std(axis(0).keepdims(true)),
    );
    t.check_close("a.std(axis=-1)", a.std(-1));
    t.check_close("np.ma.negative(a)", ma::negative(&a));
    t.check_close("np.ma.ediff1d(a)", ma::ediff1d(&a, ()));
    t.check_close("a.ptp()", a.ptp(()));
    t.check_close("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.check_close("np.ma.outer(a, b)", ma::outer(&a, &b));
    t.fails(
        "(lambda c: (c.__setitem__(Ellipsis, b), c)[1])(a.copy())",
        {
            let mut c = a.clone();
            c.set(.., &b).map(|()| c)
        },
    );
    t.check_close("np.ma.intersect1d(a, b)", ma::intersect1d(&a, &b, ()));
    t.fails("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.fails("np.ma.allequal(a, b)", ma::allequal(&a, &b, ()));
    t.fails("np.ma.dot(a, b, strict=True)", ma::dot_strict(&a, &b));
    t.check_close("np.ma.isin(a, b)", ma::isin(&a, &b, ()));
    t.check_close("np.ma.setxor1d(a, b)", ma::setxor1d(&a, &b, ()));
    t.fails("np.ma.stack((a, b), axis=-1)", ma::stack((&a, &b), -1));
    t.fails("np.ma.dot(a, b)", ma::dot(&a, &b));
}
#[test]
fn case_56() {
    let t = test!(case_56);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(708455).integers(0, 6, (2, 1, 3))).astype('u1'), mask=True)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(267790).integers(-3, 6, (2, 1, 3))).astype('c8'), mask=True)");
    let _ = &b;
    t.check_close("a.astype('U5')", a.astype("U5"));
    t.check_close("a.anom()", a.anom(()));
    t.check_close("a.all()", a.all(()));
    t.check_close("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close(
        "a.ptp(keepdims=True)",
        a.ptp(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.real", a.real());
    t.check_close("a.std(0)", a.std(0));
    t.check_close("list(a)", a.rows().map(|r| r.collect::<Vec<_>>()));
    t.check_close(
        "a.mean(axis=0, keepdims=True)",
        a.mean(axis(0).keepdims(true)),
    );
    t.check_close(
        "np.ma.average(a, axis=0, returned=True)",
        ma::average_with_weights(&a, 0),
    );
    t.check_close("a.ravel()", a.ravel());
    t.check_close("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.fails("a.compress(b)", a.compress(&b, ()));
    t.check_close("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
    t.fails("np.ma.arctan2(a, b)", ma::arctan2(&a, &b));
    t.fails(
        "np.ma.correlate(a, b, propagate_mask=False)",
        ma::correlate(&a, &b, ma::Convolve::new().propagate_mask(false)),
    );
    t.check_close(
        "np.ma.common_fill_value(a, b)",
        ma::common_fill_value(&a, &b),
    );
    t.check_close("a == b", a.equal(&b));
}
#[test]
fn case_57() {
    let t = test!(case_57);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(354585).integers(0, 2, (1, 4))).astype('?'), mask=np.random.default_rng(354586).random((1, 4)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(751395).integers(0, 2, (0, 3))).astype('?'), mask=np.random.default_rng(751396).random((0, 3)) < 0.5, fill_value=1)");
    let _ = &b;
    t.check_close("np.ma.log2(a)", ma::log2(&a));
    t.check_close(
        "a.prod(axis=0, keepdims=True)",
        a.prod(axis(0).keepdims(true)),
    );
    t.check_close("a.argmax(0)", a.argmax(0));
    t.check_close(
        "np.ma.argsort(a, axis=0, kind='stable', endwith=False)",
        ma::argsort(&a, Sort::new().axis(0).stable(true).endwith(false)),
    );
    t.check_close("a[0]", a.get(0));
    t.check_close(
        "a.std(axis=0, keepdims=True)",
        a.std(axis(0).keepdims(true)),
    );
    t.check_close("a.all()", a.all(()));
    t.check_close("np.ma.arctanh(a)", ma::arctanh(&a));
    t.check_close("a.max(axis=-1)", a.max(-1));
    t.fails("-a", ma::negative(&a));
    t.fails("np.ma.vander(a)", ma::vander(&a, ()));
    t.check_close(
        "np.ma.average(a, returned=True)",
        ma::average_with_weights(&a, ()),
    );
    t.check_close(
        "np.ma.concatenate((a, b), axis=None)",
        ma::concatenate((&a, &b), None),
    );
    t.check_close(
        "np.ma.allclose(a, a, masked_equal=False)",
        ma::allclose(&a, &a, false),
    );
    t.fails("np.ma.dstack((a, b))", ma::dstack((&a, &b)));
    t.fails("np.ma.greater(a, b)", ma::greater(&a, &b));
    t.fails("np.ma.right_shift(a, b)", ma::right_shift(&a, &b));
    t.fails("np.ma.concatenate((a, b))", ma::concatenate((&a, &b), ()));
    t.fails("a / b", ma::divide(&a, &b));
}
#[test]
fn case_58() {
    let t = test!(case_58);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(647526).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (3, 4))).astype('c8'), mask=np.random.default_rng(647527).random((3, 4)) < 0.2)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(755065).integers(-3, 6, (3, 4))).astype('c8'), mask=False)");
    let _ = &b;
    t.check_close("np.ma.absolute(a)", ma::absolute(&a));
    t.check_close(
        "a.argmax(keepdims=True)",
        a.argmax(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.squeeze()", a.squeeze(()));
    t.check_close("str(a)", a.to_string());
    t.check_close(
        "a.min(keepdims=True)",
        a.min(np::Reduce::new().keepdims(true)),
    );
    t.check_close(
        "a.mean(axis=0, keepdims=True)",
        a.mean(axis(0).keepdims(true)),
    );
    t.fails("np.ma.ceil(a)", ma::ceil(&a));
    t.check_close("a.cumsum(axis=0)", a.cumsum(0));
    t.check_close("a.ravel()", a.ravel());
    t.check_close("np.ma.cov(a)", ma::cov(&a, ()));
    t.check_close(
        "a.std(axis=0, keepdims=True)",
        a.std(axis(0).keepdims(true)),
    );
    t.check_close("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.check_close("np.ma.inner(a, b)", ma::inner(&a, &b));
    t.check_close("a != b", a.not_equal(&b));
    t.check_close(
        "(lambda c: (c.__setitem__(Ellipsis, b), c)[1])(a.copy())",
        {
            let mut c = a.clone();
            c.set(.., &b).map(|()| c)
        },
    );
    t.check_close("np.ma.logical_and(a, b)", ma::logical_and(&a, &b));
    t.check_close("np.ma.union1d(a, b)", ma::union1d(&a, &b));
    t.check_close("a * b", &a * &b);
    t.check_close("np.ma.cov(a, b)", ma::cov(&a, &b));
    t.check_close("a + b", &a + &b);
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.fails("np.ma.arctan2(a, b)", ma::arctan2(&a, &b));
}
#[test]
fn case_59() {
    let t = test!(case_59);
    let a = t.given_masked("a = np.ma.array(np.array(np.random.default_rng(788795).integers(-3, 6, (2, 1, 3))).astype('U3'), mask=np.random.default_rng(788796).random((2, 1, 3)) < 0.8)");
    let b = t.given_masked("b = np.ma.array(np.array(np.random.default_rng(784236).integers(-3, 6, (4,))).astype('U3'), mask=False)");
    let _ = &b;
    t.check_close(
        "a.count(axis=0, keepdims=True)",
        a.count(axis(0).keepdims(true)),
    );
    t.check_close("a.ravel()", a.ravel());
    t.fails("a.cumprod(axis=0)", a.cumprod(0));
    t.check_close("a.all()", a.all(()));
    t.fails("np.ma.floor(a)", ma::floor(&a));
    t.fails("a.sum(axis=-1)", a.sum(-1));
    t.check_close("np.ma.atleast_3d(a)", ma::atleast_3d(&a));
    t.fails("np.ma.masked_greater(a, 1)", ma::masked_greater(&a, 1));
    t.fails("np.ma.masked_equal(a, 1)", ma::masked_equal(&a, 1));
    t.fails("a.min(axis=-1)", a.min(-1));
    t.fails(
        "a.prod(keepdims=True)",
        a.prod(np::Reduce::new().keepdims(true)),
    );
    t.check_close("a.argmax()", a.argmax(()));
    t.fails("np.ma.equal(a, b)", ma::equal(&a, &b));
    t.fails("np.ma.fmod(a, b)", ma::fmod(&a, &b));
    t.fails("a - b", ma::subtract(&a, &b));
    t.fails("np.ma.add(a, b)", ma::add(&a, &b));
    t.fails("np.ma.floor_divide(a, b)", ma::floor_divide(&a, &b));
    t.check_close("np.ma.append(a, b)", ma::append(&a, &b, ()));
    t.fails("np.ma.bitwise_and(a, b)", ma::bitwise_and(&a, &b));
    t.fails("np.ma.filled(a, b)", a.filled(b.data()));
    t.fails(
        "np.ma.mask_or(np.ma.getmaskarray(a), np.ma.getmaskarray(b), shrink=False)",
        ma::mask_or(
            &ma::getmaskarray(&a).unwrap(),
            &ma::getmaskarray(&b).unwrap(),
            ma::MaskOr::new().shrink(false),
        ),
    );
    t.fails("np.ma.arctan2(a, b)", ma::arctan2(&a, &b));
}
