//! What the scenarios of `functions.rs` cannot reach: the operators of Rust, and `np.errstate`.
//! The scenarios compare the functions behind the operators with NumPy.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::{ErrorKind, NdArray, Result, c64, c128, ufuncs};
use rustynumpy_ma::functions as f;
use rustynumpy_ma::{MASKED, MaArg, MaskedArray, MaskedValue};

fn same(a: impl Into<MaskedValue>, b: impl Into<MaskedValue>) {
    let (a, b) = (a.into().into_array().unwrap(), b.into().into_array().unwrap());
    assert_eq!(a.dtype(), b.dtype());
    assert_eq!(a.data().to_string(), b.data().to_string());
    assert_eq!(a.mask().is_nomask(), b.mask().is_nomask());
    if let (Some(m), Some(n)) = (a.mask().as_array(), b.mask().as_array()) {
        assert_eq!(m.to_vec::<bool>().unwrap(), n.to_vec::<bool>().unwrap());
    }
}

fn raw(
    ufunc: &rustynumpy_core::ufunc::UFunc,
    a: impl Into<MaArg>,
    b: impl Into<MaArg>,
) -> MaskedValue {
    let mut out = f::call_ufunc(ufunc, &[a.into(), b.into()], &Default::default()).unwrap();
    out.pop().unwrap()
}

fn floats() -> MaskedArray {
    MaskedArray::with_mask([1.0, -2.0, 0.0, 4.0], [false, true, false, false]).unwrap()
}
fn ints() -> MaskedArray {
    MaskedArray::with_mask([1, 2, 3, 0], [false, false, true, false]).unwrap()
}

#[test]
fn operators_call_the_functions() {
    let (x, n) = (floats(), ints());
    same(&x + &n, f::add(&x, &n).unwrap());
    same(&x - 2.0, f::subtract(&x, 2.0).unwrap());
    same(&x * [2.0, 0.0, 1.0, 3.0], f::multiply(&x, [2.0, 0.0, 1.0, 3.0]).unwrap());
    same(&x / &n, f::divide(&x, &n).unwrap());
    same(x.clone() + MASKED, f::add(&x, MASKED).unwrap());
    same(&x % 3.0, raw(&ufuncs::REMAINDER, &x, 3.0));
    same(&n & 1, raw(&ufuncs::BITWISE_AND, &n, 1));
    same(&n | 4, raw(&ufuncs::BITWISE_OR, &n, 4));
    same(&n ^ &n, raw(&ufuncs::BITWISE_XOR, &n, &n));
    same(&n << 2, raw(&ufuncs::LEFT_SHIFT, &n, 2));
    same(&n >> 1, raw(&ufuncs::RIGHT_SHIFT, &n, 1));
    let mut negative =
        f::call_ufunc(&ufuncs::NEGATIVE, &[(&x).into()], &Default::default()).unwrap();
    same(-&x, negative.remove(0));
    same(!&n, raw(&ufuncs::BITWISE_XOR, &n, -1));
}

#[test]
fn every_left_operand() {
    let (x, n) = (floats(), ints());
    same(2.0 - &x, f::subtract(2.0, &x).unwrap());
    same(2 / &n, f::divide(2, &n).unwrap());
    same(true + &n, f::add(true, &n).unwrap());
    same(c128::new(1.0, 2.0) * &x, f::multiply(c128::new(1.0, 2.0), &x).unwrap());
    same(c64::new(1.0, 2.0) * x.clone(), f::multiply(c64::new(1.0, 2.0), &x).unwrap());
    let a = NdArray::from_vec(vec![5i64, 6, 7, 8]);
    same(&a - &n, f::subtract(&a, &n).unwrap());
    same(&a % &n, raw(&ufuncs::REMAINDER, &a, &n));
    same(a.clone() << n.clone(), raw(&ufuncs::LEFT_SHIFT, &a, &n));
}

#[test]
fn assignment_operators_change_the_array() {
    macro_rules! check {
        ($($op:tt $method:ident $x:ident $v:expr;)*) => {$(
            let (mut a, mut b) = ($x().copy().unwrap(), $x().copy().unwrap());
            let data = a.data().clone();
            a $op $v;
            b.$method($v).unwrap();
            assert!(std::ptr::eq(data.data_ptr(), a.data().data_ptr()));
            same(a, b);
        )*};
    }
    check! {
        += iadd floats 1.5;
        -= isub floats [1.0, 2.0, 3.0, 4.0];
        *= imul floats &ints();
        /= itruediv floats &ints();
        %= imod floats 3.0;
        &= iand ints 1;
        |= ior ints 4;
        ^= ixor ints 3;
        <<= ilshift ints 2;
        >>= irshift ints 1;
    }
}

#[test]
fn operators_panic_where_numpy_raises() {
    let message = |f: &dyn Fn()| {
        let e = catch_unwind(AssertUnwindSafe(f)).unwrap_err();
        e.downcast_ref::<String>().unwrap().clone()
    };
    let x = floats();
    let text = message(&|| drop(&x + [1.0, 2.0]));
    assert!(text.contains("operands could not be broadcast together with shapes (4,) (2,)"));
    let text = message(&|| drop(&x & 1));
    assert!(text.contains("ufunc 'bitwise_and' not supported for the input types"), "{text}");
    let text = message(&|| {
        let mut n = ints();
        n += 1.5;
    });
    assert!(text.contains("Cannot cast ufunc 'add' output from dtype('float64')"), "{text}");
}

#[test]
fn comparisons_are_methods() {
    let x = floats();
    let list = |v: Result<MaskedValue>| {
        v.unwrap().into_array().unwrap().filled(false).unwrap().to_vec::<bool>().unwrap()
    };
    assert_eq!(list(x.eq(1.0)), [true, false, false, false]);
    assert_eq!(list(x.ne(1.0)), [false, false, true, true]);
    assert_eq!(list(x.lt(1.0)), [false, false, true, false]);
    assert_eq!(list(x.le(1.0)), [true, false, true, false]);
    assert_eq!(list(x.gt(1.0)), [false, false, false, true]);
    assert_eq!(list(x.ge(1.0)), [true, false, false, true]);
}

fn strictly<R>(f: impl FnOnce() -> R) -> R {
    errstate::with(ErrState::default().with_mode(errstate::ALL, ErrMode::Raise), f)
}

/// Functions with a domain do not report what they mask.
#[test]
fn errors_in_the_domain_are_not_raised() {
    let x = MaskedArray::with_mask([1.0, -1.0, 4.0], [false, false, true]).unwrap();
    let z = NdArray::from_vec(vec![0.0, 2.0, 0.0]);
    let compressed = |v: Result<MaskedValue>| {
        v.unwrap().into_array().unwrap().compressed().unwrap().to_vec::<f64>().unwrap()
    };
    strictly(|| {
        assert_eq!(compressed(f::divide(&x, &z)), [-0.5]);
        assert_eq!(compressed(f::floor_divide(&x, &z)), [-1.0]);
        assert_eq!(compressed(f::remainder(&x, &z)), [1.0]);
        assert_eq!(compressed(f::fmod(&x, &z)), [-1.0]);
        assert_eq!(compressed(f::sqrt(&x)), [1.0]);
        assert_eq!(compressed(f::log(&x)), [0.0]);
        assert_eq!(compressed(f::arccosh(&x)), [0.0]);
        assert!(compressed(f::arctanh(&x)).is_empty());
        assert_eq!(compressed(f::power(&x, 0.5)), [1.0]);
        assert_eq!(compressed(f::power(&x, -1.5)), [1.0]);
        assert!(
            x.var_with(None, &f::MaVarOpts { ddof: 2.into(), ..Default::default() })
                .unwrap()
                .is_masked()
        );
        assert_eq!(x.std(None).unwrap().item::<f64>().unwrap(), Some(1.0));
        for (change, expected) in [
            (MaskedArray::itruediv as fn(&mut MaskedArray, NdArray) -> Result<()>, vec![-0.5]),
            (MaskedArray::ifloordiv, vec![-1.0]),
            (MaskedArray::ipow, vec![1.0, 1.0]),
        ] {
            let mut y = x.copy().unwrap();
            change(&mut y, z.clone()).unwrap();
            assert_eq!(compressed(Ok(y.into())), expected);
        }
    });
}

#[test]
fn other_errors_are_raised() {
    let x = MaskedArray::with_mask([1.0, -1.0, 4.0], [false, false, true]).unwrap();
    let z = NdArray::from_vec(vec![0.0, 2.0, 0.0]);
    let big = MaskedArray::from_ndarray(NdArray::from_vec(vec![1e300, 1.0, 1e300])).unwrap();
    let message = |r: Result<MaskedValue>| {
        let e = r.unwrap_err();
        assert_eq!(e.kind(), ErrorKind::FloatingPoint);
        e.message().into_owned()
    };
    strictly(|| {
        let call = |ufunc, args: &[MaArg]| {
            f::call_ufunc(ufunc, args, &Default::default()).map(|mut out| out.remove(0))
        };
        let e = message(call(&ufuncs::REMAINDER, &[(&x).into(), (&z).into()]));
        assert_eq!(e, "invalid value encountered in remainder");
        let e = message(call(&ufuncs::DIVIDE, &[(&x).into(), (&z).into()]));
        assert_eq!(e, "divide by zero encountered in divide");
        let e = message(call(&ufuncs::LOG, &[(&x).into()]));
        assert_eq!(e, "invalid value encountered in log");
        assert_eq!(message(f::multiply(&big, &big)), "overflow encountered in multiply");
        assert_eq!(message(big.prod(None)), "overflow encountered in reduce");
        assert_eq!(message(f::exp(&big)), "overflow encountered in exp");
        assert_eq!(message(f::divide(&big, 1e-300)), "overflow encountered in divide");
    });
}

#[test]
fn domains_want_their_number_of_operands() {
    let x = NdArray::zeros(2, "d").unwrap();
    for (domain, right) in [(f::Domain::SafeDivide, 2), (f::Domain::Greater(0.0), 1)] {
        for n in 0..4 {
            match domain.excludes(&vec![&x; n]) {
                Ok(outside) => {
                    assert_eq!((n, outside.to_vec::<bool>().unwrap()), (right, vec![true; 2]))
                }
                Err(e) => assert!(n != right && e.kind() == ErrorKind::Type, "{e}"),
            }
        }
    }
}
