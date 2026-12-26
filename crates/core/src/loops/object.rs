//! Loops over objects: the object loops of `loops.c.src` and the object functions of
//! `funcs.inc.src`.
//!
//! A loop holds a reference of its own to every operand while the runtime works on it, because
//! that can run code which changes the arrays. For the same reason an output is written after
//! everything else, and what it held before is released last.

use std::sync::Arc;

use crate::dtype::{DTypeClass, TypeNum};
use crate::error::Result;
use crate::object::{BinOp, CmpOp, MathFn, MethodCall, ObjectRef, UnOp, runtime};
use crate::scalar::Scalar;
use crate::ufunc::{LoopCtx, LoopData, LoopDef, LoopFn, UFuncBuilder};
use crate::{bail, err};

/// What a loop does with the objects of one iteration.
type Unary = fn(&ObjectRef) -> Result<ObjectRef>;
type Binary = fn(&ObjectRef, &ObjectRef) -> Result<ObjectRef>;

/// Call `f` with the objects of every iteration and store what it returns.
///
/// # Safety
/// The contract of kernels, for `N` inputs and one output that all hold objects.
unsafe fn for_each<const N: usize>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    mut f: impl FnMut(usize, [ObjectRef; N]) -> Result<ObjectRef>,
) -> Result<()> {
    for i in 0..dims[0] {
        let at = |arg: usize| args[arg].wrapping_offset(i as isize * steps[arg]);
        // SAFETY: the operands hold `dims[0]` objects.
        unsafe {
            let inputs = std::array::from_fn(|arg| ObjectRef::load(at(arg)));
            f(i, inputs)?.store(at(N));
        }
    }
    Ok(())
}

/// The function that was registered for the loop.
fn function<F: Copy + 'static>(ctx: &LoopCtx) -> F {
    let LoopData::Dyn(data) = ctx.static_data else { unreachable!("the loop has a function") };
    *data.downcast_ref().expect("the function has the type of the loop")
}

/// `PyUFunc_O_O`
unsafe fn unary(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let f: Unary = function(ctx);
    // SAFETY: guaranteed by the caller.
    unsafe { for_each(args, dims, steps, |_, [a]| f(&a)) }
}

/// `PyUFunc_OO_O`
unsafe fn binary(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let f: Binary = function(ctx);
    // SAFETY: guaranteed by the caller.
    unsafe { for_each(args, dims, steps, |_, [a, b]| f(&a, &b)) }
}

fn method_name(ctx: &LoopCtx) -> &'static str {
    let LoopData::Str(name) = ctx.static_data else { unreachable!("the loop has a method") };
    name
}

/// `PyUFunc_O_O_method`
unsafe fn unary_method(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let name = method_name(ctx);
    let rt = runtime();
    let call = |i, [a]: [ObjectRef; 1]| {
        let missing = || {
            err!(
                Type,
                "loop of ufunc does not support argument {i} of type {} which has no callable \
                 {name} method",
                rt.type_name(&a)
            )
        };
        match rt.call_method(&a, name, &[])? {
            MethodCall::Returned(result) => Ok(result),
            MethodCall::NoAttribute(cause) => Err(missing().with_cause(cause)),
            MethodCall::NotCallable(_) => Err(missing()),
        }
    };
    // SAFETY: guaranteed by the caller.
    unsafe { for_each(args, dims, steps, call) }
}

/// `PyUFunc_OO_O_method`
unsafe fn binary_method(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let name = method_name(ctx);
    let call = |_, [a, b]: [ObjectRef; 2]| match runtime().call_method(&a, name, &[&b])? {
        MethodCall::Returned(result) => Ok(result),
        MethodCall::NoAttribute(e) => Err(e),
        MethodCall::NotCallable(kind) => bail!(Type, "attribute of type '{kind}' is not callable"),
    };
    // SAFETY: guaranteed by the caller.
    unsafe { for_each(args, dims, steps, call) }
}

/// `OBJECT_equal` and its relatives. There is no shortcut for `a is b`: NaN is not equal to
/// itself, and an array is compared element by element.
unsafe fn compare_to_bool(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let op: CmpOp = function(ctx);
    let rt = runtime();
    for i in 0..dims[0] {
        let at = |arg: usize| args[arg].wrapping_offset(i as isize * steps[arg]);
        // SAFETY: the inputs hold `dims[0]` objects, the output as many bytes.
        unsafe {
            let result =
                rt.compare_to_bool(op, &ObjectRef::load(at(0)), &ObjectRef::load(at(1)))?;
            at(2).write(result.into());
        }
    }
    Ok(())
}

/// `OBJECT_OO_O_equal` and its relatives.
unsafe fn compare_to_object(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let op: CmpOp = function(ctx);
    // SAFETY: guaranteed by the caller.
    unsafe { for_each(args, dims, steps, |_, [a, b]| runtime().compare(op, &a, &b)) }
}

/// `OBJECT_sign`
unsafe fn sign(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let zero = int(0)?;
    let sign = |_, [a]: [ObjectRef; 1]| {
        for (op, sign) in [(CmpOp::Lt, -1), (CmpOp::Gt, 1), (CmpOp::Eq, 0)] {
            if holds(op, &a, &zero)? {
                return int(sign);
            }
        }
        bail!(Type, "unorderable types for comparison")
    };
    // SAFETY: guaranteed by the caller.
    unsafe { for_each(args, dims, steps, sign) }
}

/// The ternary loop of `clip`.
unsafe fn clip(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        for_each(args, dims, steps, |_, [a, min, max]| {
            select(CmpOp::Le, &select(CmpOp::Ge, &a, &min)?, &max)
        })
    }
}

fn int(value: i64) -> Result<ObjectRef> {
    runtime().from_scalar(&Scalar::I64(value))
}

/// `PyObject_RichCompareBool`
fn holds(op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<bool> {
    let rt = runtime();
    if op == CmpOp::Eq && rt.is_same(a, b) {
        return Ok(true);
    }
    rt.compare_to_bool(op, a, b)
}

/// `a if a <op> b else b`
fn select(op: CmpOp, a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
    Ok(if holds(op, a, b)? { a.clone() } else { b.clone() })
}

fn maximum(a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
    select(CmpOp::Ge, a, b)
}

fn minimum(a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
    select(CmpOp::Le, a, b)
}

/// `abs(a // gcd(a, b) * b)`
fn lcm(a: &ObjectRef, b: &ObjectRef) -> Result<ObjectRef> {
    let rt = runtime();
    let divisor = rt.math(MathFn::Gcd, &[a, b])?;
    // There is no remainder, and integers stay integers.
    let factor = rt.binary(BinOp::FloorDiv, a, &divisor)?;
    rt.unary(UnOp::Abs, &rt.binary(BinOp::Mul, &factor, b)?)
}

fn unary_function(ufunc: &str) -> Option<Unary> {
    Some(match ufunc {
        "square" => |a| runtime().binary(BinOp::Mul, a, a),
        "reciprocal" => |a| runtime().binary(BinOp::TrueDiv, &int(1)?, a),
        "_ones_like" => |_| int(1),
        "absolute" => |a| runtime().unary(UnOp::Abs, a),
        "negative" => |a| runtime().unary(UnOp::Neg, a),
        "positive" => |a| runtime().unary(UnOp::Pos, a),
        "invert" => |a| runtime().unary(UnOp::Invert, a),
        "logical_not" => |a| {
            let rt = runtime();
            rt.from_scalar(&Scalar::Bool(!rt.is_true(a)?))
        },
        "floor" => |a| runtime().math(MathFn::Floor, &[a]),
        "ceil" => |a| runtime().math(MathFn::Ceil, &[a]),
        "trunc" => |a| runtime().math(MathFn::Trunc, &[a]),
        _ => return None,
    })
}

fn binary_function(ufunc: &str) -> Option<Binary> {
    Some(match ufunc {
        "add" => |a, b| runtime().binary(BinOp::Add, a, b),
        "subtract" => |a, b| runtime().binary(BinOp::Sub, a, b),
        "multiply" => |a, b| runtime().binary(BinOp::Mul, a, b),
        "divide" => |a, b| runtime().binary(BinOp::TrueDiv, a, b),
        "floor_divide" => |a, b| runtime().binary(BinOp::FloorDiv, a, b),
        "remainder" => |a, b| runtime().binary(BinOp::Mod, a, b),
        "power" => |a, b| runtime().binary(BinOp::Pow, a, b),
        "left_shift" => |a, b| runtime().binary(BinOp::LShift, a, b),
        "right_shift" => |a, b| runtime().binary(BinOp::RShift, a, b),
        "bitwise_and" => |a, b| runtime().binary(BinOp::And, a, b),
        "bitwise_or" => |a, b| runtime().binary(BinOp::Or, a, b),
        "bitwise_xor" => |a, b| runtime().binary(BinOp::Xor, a, b),
        "logical_and" => |a, b| Ok(if runtime().is_true(a)? { b.clone() } else { a.clone() }),
        "logical_or" => |a, b| Ok(if runtime().is_true(a)? { a.clone() } else { b.clone() }),
        "maximum" | "fmax" => maximum,
        "minimum" | "fmin" => minimum,
        "gcd" => |a, b| runtime().math(MathFn::Gcd, &[a, b]),
        "lcm" => lcm,
        _ => return None,
    })
}

fn comparison(ufunc: &str) -> Option<CmpOp> {
    Some(match ufunc {
        "equal" => CmpOp::Eq,
        "not_equal" => CmpOp::Ne,
        "less" => CmpOp::Lt,
        "less_equal" => CmpOp::Le,
        "greater" => CmpOp::Gt,
        "greater_equal" => CmpOp::Ge,
        _ => return None,
    })
}

/// A loop with constant data and `output` as the type of its result.
fn row(b: &mut UFuncBuilder, output: TypeNum, func: LoopFn, data: LoopData) {
    let inputs = std::iter::repeat_n(TypeNum::Object, b.nin);
    let types = inputs.chain([output]).map(DTypeClass::Concrete);
    b.row_def(LoopDef::new(types, func).data(data));
}

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    use TypeNum::{Bool, Object};
    if let Some(name) = b.method {
        match b.nin {
            1 => row(b, Object, unary_method, LoopData::Str(name)),
            _ => row(b, Object, binary_method, LoopData::Str(name)),
        }
    } else if let Some(f) = unary_function(ufunc) {
        row(b, Object, unary, LoopData::Dyn(Arc::new(f)));
    } else if let Some(f) = binary_function(ufunc) {
        row(b, Object, binary, LoopData::Dyn(Arc::new(f)));
    } else if let Some(op) = comparison(ufunc) {
        row(b, Bool, compare_to_bool, LoopData::Dyn(Arc::new(op)));
        row(b, Object, compare_to_object, LoopData::Dyn(Arc::new(op)));
    } else if ufunc == "sign" {
        b.row("O->O", sign);
    } else if ufunc == "clip" {
        b.row("OOO->O", clip);
    }
}
