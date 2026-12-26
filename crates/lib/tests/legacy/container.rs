//! Replays `tools/golden/gen_lib_user_array.py` and `gen_lib_legacy_random.py`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rustynumpy_core::Result;
use rustynumpy_core::create::asarray;
use rustynumpy_lib::user_array::{Container, ContainerOpts, container_with};
use rustynumpy_testkit::{Arg, Case, Report, Tol, Value, golden, unknown};

use crate::late::now;
use crate::{any, scalar};

fn call(case: &Case) -> Result<Value> {
    if case.op() == "container" {
        let opts = ContainerOpts {
            dtype: match case.opt_arg(1) {
                Some(dtype) => dtype.opt_dtype(),
                None => case.kwarg_or("dtype", None, Arg::opt_dtype),
            },
            copy: match case.opt_arg(2).or_else(|| case.opt_kwarg("copy")) {
                Some(copy) => copy.opt(Arg::bool),
                None => Some(true),
            },
            ..Default::default()
        };
        let c = container_with(any(case.arg(0)), &opts)?;
        return Ok(Value::Tuple(vec![
            c.array.clone().into(),
            Value::str(&c.repr()?),
            Value::str(&c.to_string()),
            Value::Tuple(c.shape().iter().map(|&n| (n as i64).into()).collect()),
            (c.ndim() as i64).into(),
        ]));
    }
    let c = Container { array: case.arg(0).array() };
    let other = || any(case.arg(1));
    let one = |c: Result<Container>| c.map(|c| scalar(c.array));
    let two = |r: Result<(Container, Container)>| r.map(|(q, r)| (q.array, r.array).into());
    let none = |r: Result<()>| r.map(Value::from);
    match case.op() {
        "op.add" => one(c.try_add(other())),
        "op.sub" => one(c.try_sub(other())),
        "op.mul" => one(c.try_mul(other())),
        "op.mod" => one(c.try_rem(other())),
        "op.pow" => one(c.pow(other())),
        "op.lshift" => one(c.try_shl(other())),
        "op.rshift" => one(c.try_shr(other())),
        "op.and" => one(c.try_bitand(other())),
        "op.or" => one(c.try_bitor(other())),
        "op.xor" => one(c.try_bitxor(other())),
        "op.divmod" => two(c.divmod(other())),
        "op.lt" => one(c.lt(other())),
        "op.le" => one(c.le(other())),
        "op.eq" => one(c.eq(other())),
        "op.ne" => one(c.ne(other())),
        "op.gt" => one(c.gt(other())),
        "op.ge" => one(c.ge(other())),
        "rop.add" => one(c.try_radd(other())),
        "rop.sub" => one(c.try_rsub(other())),
        "rop.mul" => one(c.try_rmul(other())),
        "rop.mod" => one(c.try_rrem(other())),
        "rop.pow" => one(c.rpow(other())),
        "rop.lshift" => one(c.try_rshl(other())),
        "rop.rshift" => one(c.try_rshr(other())),
        "rop.and" => one(c.try_rbitand(other())),
        "rop.or" => one(c.try_rbitor(other())),
        "rop.xor" => one(c.try_rbitxor(other())),
        "rop.divmod" => two(c.rdivmod(other())),
        "iop.add" => none(c.try_add_assign(other())),
        "iop.sub" => none(c.try_sub_assign(other())),
        "iop.mul" => none(c.try_mul_assign(other())),
        "iop.mod" => none(c.try_rem_assign(other())),
        "iop.pow" => none(c.pow_assign(other())),
        "iop.lshift" => none(c.try_shl_assign(other())),
        "iop.rshift" => none(c.try_shr_assign(other())),
        "iop.and" => none(c.try_bitand_assign(other())),
        "iop.or" => none(c.try_bitor_assign(other())),
        "iop.xor" => none(c.try_bitxor_assign(other())),
        "un.neg" => one(c.try_neg()),
        "un.invert" => one(c.try_not()),
        "un.abs" => one(c.abs()),
        "un.pos" => c.pos().map(|c| c.array.into()),
        "copy" => one(c.copy()),
        "tobytes" => c.tobytes().map(Value::bytes),
        "byteswap" => one(c.byteswap()),
        "astype" => one(c.astype(case.arg(1).dtype())),
        "getitem" => one(c.i(case.arg(1).index())),
        "setitem" => none(c.set_i(case.arg(1).index(), any(case.arg(2)))),
        "len" => Ok((c.len()? as i64).into()),
        "float" => c.to_f64().map(Value::from),
        op => unknown(op),
    }
}

pub fn all(judge: &dyn Fn(Report)) {
    // Absolute values of complex numbers are rounded once or twice, which depends on the CPU.
    let tolerance = |case: &Case| if case.op() == "un.abs" { Tol::Ulp(1) } else { Tol::Exact };
    for topic in ["user_array", "user_array_random"] {
        judge(golden!(topic).layout().tolerance(tolerance).report(call));
    }
}

#[test]
fn golden_container() {
    all(&now);
}

/// The operators do the same as the methods, and panic with the message of the error.
#[test]
fn operators() -> Result<()> {
    let c = Container { array: asarray([1i64, 2, 3])? };
    let text = |c: Container| c.to_string();
    assert_eq!(text(&c + 1), "container([2, 3, 4])");
    assert_eq!(text(1i64 - &c), "container([ 0, -1, -2])");
    assert_eq!(text(c.clone() * &c), "container([1, 4, 9])");
    assert_eq!(text(2.5 * c.clone()), "container([2.5, 5. , 7.5])");
    assert_eq!(text(&c % 2), "container([1, 0, 1])");
    assert_eq!(text(&c << 2 >> 1), "container([2, 4, 6])");
    assert_eq!(text(&c & 1 | 4 ^ 1), "container([5, 5, 5])");
    assert_eq!(text(-&c), "container([-1, -2, -3])");
    assert_eq!(text(!c.clone()), "container([-2, -3, -4])");
    assert_eq!(format!("{c:?}"), c.to_string());

    let mut d = c.copy()?;
    d += 1;
    d *= &c;
    d -= [1, 1, 1];
    assert_eq!(d.to_vec::<i64>()?, [1, 5, 11]);
    d %= 4;
    d <<= 2;
    d >>= 1;
    d |= 1;
    d &= 6;
    d ^= 3;
    assert_eq!(d.to_vec::<i64>()?, [1, 1, 5]);
    assert_eq!(c.to_vec::<i64>()?, [1, 2, 3]);

    let message = catch_unwind(AssertUnwindSafe(|| &c + [1, 2])).unwrap_err();
    assert_eq!(
        *message.downcast_ref::<String>().unwrap(),
        "operands could not be broadcast together with shapes (3,) (2,) "
    );
    Ok(())
}
