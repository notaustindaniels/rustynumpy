//! Products of objects: `OBJECT_matmul_inner_noblas` and `OBJECT_dotc` (`umath/matmul.c.src`),
//! `OBJECT_dot` (`multiarray/arraytypes.c.src`) and `OBJECT_vdot` (`multiarray/vdot.c`).

use super::sums::{Shape, operands};
use crate::error::Result;
use crate::object::{BinOp, MethodCall, ObjectRef, runtime};
use crate::scalar::Scalar;
use crate::ufunc::LoopCtx;

/// What the functions differ in.
#[derive(Clone, Copy)]
struct Kind {
    /// Call `conjugate` of the first factor.
    conj: bool,
    /// As in `dot`: products with elements that never got an object are `False`, and an empty
    /// sum is no object. Otherwise they are products with `None`, and an empty sum is 0.
    dot: bool,
}

/// `a.conjugate()`
fn conjugate(a: &ObjectRef) -> Result<ObjectRef> {
    match runtime().call_method(a, "conjugate", &[])? {
        MethodCall::Returned(result) => Ok(result),
        MethodCall::NoAttribute(error) => Err(error),
        MethodCall::NotCallable(class) => {
            crate::bail!(Type, "attribute of type '{class}' is not callable")
        }
    }
}

/// The sum of the products of `n` objects.
///
/// # Safety
/// Both operands must be valid for `n` objects at their steps.
unsafe fn sum(
    kind: Kind,
    x: *const u8,
    sx: isize,
    y: *const u8,
    sy: isize,
    n: usize,
) -> Result<ObjectRef> {
    let runtime = runtime();
    if n == 0 {
        return if kind.dot { Ok(ObjectRef::NONE) } else { runtime.from_scalar(&Scalar::I64(0)) };
    }
    let mut sum = None;
    for i in 0..n as isize {
        // SAFETY: element `i` exists.
        let (a, b) =
            unsafe { (ObjectRef::load(x.offset(i * sx)), ObjectRef::load(y.offset(i * sy))) };
        let missing =
            kind.dot && !runtime.null_is_none() && (a.as_raw().is_null() || b.as_raw().is_null());
        let product = if missing {
            runtime.from_scalar(&Scalar::Bool(false))?
        } else if kind.conj {
            runtime.binary(BinOp::Mul, &conjugate(&a)?, &b)?
        } else {
            runtime.binary(BinOp::Mul, &a, &b)?
        };
        sum = Some(match sum {
            None => product,
            Some(sum) => runtime.binary(BinOp::Add, &sum, &product)?,
        });
    }
    Ok(sum.expect("there is an element"))
}

/// One matrix product.
unsafe fn matrix_product(
    kind: Kind,
    a: *const u8,
    b: *const u8,
    o: *mut u8,
    s: &Shape,
) -> Result<()> {
    for m in 0..s.m as isize {
        for p in 0..s.p as isize {
            // SAFETY: the operands have these elements.
            unsafe {
                let sum = sum(kind, a.offset(m * s.a_m), s.a_n, b.offset(p * s.b_p), s.b_n, s.n)?;
                sum.store(o.offset(m * s.o_m + p * s.o_p));
            }
        }
    }
    Ok(())
}

/// The products of all iterations of a loop.
unsafe fn products(
    kind: Kind,
    args: &[*mut u8],
    count: usize,
    steps: &[isize],
    shape: Shape,
) -> Result<()> {
    for i in 0..count as isize {
        // SAFETY: iteration `i` exists.
        unsafe {
            let [a, b, o] = operands(args, steps, i);
            matrix_product(kind, a, b, o, &shape)?;
        }
    }
    Ok(())
}

macro_rules! loops {
    ($($(#[$doc:meta])* $name:ident($conj:literal, $dot:literal) = $shape:expr;)*) => {$(
        $(#[$doc])*
        pub unsafe fn $name(
            _: &LoopCtx,
            args: &[*mut u8],
            dims: &[usize],
            steps: &[isize],
        ) -> Result<()> {
            let shape: fn(&[usize], &[isize]) -> Shape = $shape;
            let kind = Kind { conj: $conj, dot: $dot };
            unsafe { products(kind, args, dims[0], steps, shape(dims, steps)) }
        }
    )*};
}
loops! {
    /// `(m,n),(n,p)->(m,p)`
    matmul(false, false) = Shape::new;
    /// `(m,n),(n)->(m)`. It works like `dot`, unlike the other two.
    matvec(false, true) = |dims, steps| Shape {
        m: dims[1], n: dims[2], p: 1, a_m: steps[3], a_n: steps[4], b_n: steps[5], b_p: 0,
        o_m: steps[6], o_p: 0,
    };
    /// `(n),(n,m)->(m)`
    vecmat(true, false) = |dims, steps| Shape {
        m: 1, n: dims[1], p: dims[2], a_m: 0, a_n: steps[3], b_n: steps[4], b_p: steps[5],
        o_m: 0, o_p: steps[6],
    };
    /// `(n),(n)->()`
    vecdot(true, false) = vector_shape;
    /// The `dot` of all rows of a matrix with all columns of another.
    dot_matrix(false, true) = Shape::new;
    /// `sum(x * y)`, with the shape of `vecdot`
    dot(false, true) = vector_shape;
    /// `sum(x.conjugate() * y)`, with the shape of `vecdot`
    vdot(true, true) = vector_shape;
}

fn vector_shape(dims: &[usize], steps: &[isize]) -> Shape {
    Shape { m: 1, n: dims[1], p: 1, a_m: 0, a_n: steps[3], b_n: steps[4], b_p: 0, o_m: 0, o_p: 0 }
}
