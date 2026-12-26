//! Replays `tools/golden/gen_lib_matrix.py` and `gen_lib_legacy_random.py`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rustynumpy_core::args::Order;
use rustynumpy_core::create::{Nested, asarray};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::index::funcs::DiagonalOpts;
use rustynumpy_core::manip::EyeOpts;
use rustynumpy_core::printing::{Legacy, PrintOpts, printoptions};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::reductions::TraceOpts;
use rustynumpy_core::{NdArray, Result, s};
use rustynumpy_lib::matrix::*;
use rustynumpy_testkit::{Arg, Case, Report, Tol, Value, golden, unknown};

use crate::late::now;
use crate::nested::{nested, operand};
use crate::{Any, any, precision};

fn view(arg: Arg) -> Result<Matrix> {
    Matrix::from_array(arg.array())
}

fn named(class: &str, v: impl Into<Value>) -> Value {
    Value::Tuple(vec![Value::str(class), v.into()])
}

/// The result as the function `parts` of the generator describes it.
fn parts(m: Matrix) -> Value {
    named("matrix", m.into_array())
}

fn item(m: MatrixItem) -> Value {
    match m {
        MatrixItem::Matrix(m) => parts(m),
        MatrixItem::Scalar(a) => named("scalar", Value::NpScalar(a)),
        other => named("matrix", other.into_array()),
    }
}

/// An argument that is a matrix if the one before it says so.
fn other(case: &Case, kind: usize) -> Result<MatrixArg> {
    let arg = case.arg(kind + 1);
    Ok(if case.arg(kind).str() == "m" { view(arg)?.into() } else { any(arg).into() })
}

fn describe(m: Matrix) -> Result<Value> {
    Ok(Value::Tuple(vec![
        m.a().into(),
        Value::str(&rustynumpy_core::printing::array_str(&m)?),
        Value::str(&m.repr()?),
    ]))
}

fn call(case: &Case) -> Result<Value> {
    let (family, name) = case.op().split_once('.').unwrap_or(("", case.op()));
    match family {
        "" => function(name, case),
        "op" => binary(name, &view(case.arg(0))?, other(case, 1)?),
        "rop" => reflected(name, &view(case.arg(0))?, any(case.arg(1))),
        "iop" => in_place(name, &view(case.arg(0))?, other(case, 1)?).map(Value::from),
        "un" => {
            let m = view(case.arg(0))?;
            match name {
                "neg" => m.try_neg().map(parts),
                "invert" => m.try_not().map(parts),
                "abs" => m.abs().map(parts),
                _ => unknown(case.op()),
            }
        }
        "red" => reduction(name, case),
        "out" => with_out(name, case),
        "attr" => attribute(name, case),
        "m" => method(name, case),
        "matrix" => {
            let opts = MatrixOpts {
                dtype: case.kwarg("dtype").opt_dtype(),
                copy: case.kwarg("copy").bool(),
                ..Default::default()
            };
            Ok(matrix_with(view(case.arg(0))?, &opts)?.into_array().into())
        }
        "bmat" => bmat(blocks(case.arg(0), true)?).map(parts),
        "bmat_str" => bmat_named(case, true),
        _ => unknown(case.op()),
    }
}

fn function(name: &str, case: &Case) -> Result<Value> {
    let order = |i: usize| case.arg_or(i, Order::C, Arg::order);
    match name {
        "matrix" => {
            let opts = MatrixOpts {
                dtype: match case.opt_arg(1) {
                    Some(dtype) => dtype.opt_dtype(),
                    None => case.kwarg_or("dtype", None, Arg::opt_dtype),
                },
                copy: match case.opt_arg(2) {
                    Some(copy) => copy.bool(),
                    None => case.kwarg_or("copy", true, Arg::bool),
                },
                ..Default::default()
            };
            describe(matrix_with(any(case.arg(0)), &opts)?)
        }
        "asmatrix" => {
            let dtype = case.arg_or(1, None, Arg::opt_dtype);
            let opts = AsmatrixOpts { dtype, ..Default::default() };
            Ok(asmatrix_with(any(case.arg(0)), &opts)?.into_array().into())
        }
        "view" => Ok(view(case.arg(0))?.into_array().into()),
        "options" => {
            let options = PrintOpts {
                precision: case.opt_kwarg("precision").map(Arg::isize),
                threshold: case.opt_kwarg("threshold").map(Arg::f64),
                edgeitems: case.opt_kwarg("edgeitems").map(Arg::isize),
                linewidth: case.opt_kwarg("linewidth").map(Arg::isize),
                legacy: case.opt_kwarg("legacy").map(|v| match v.str().as_str() {
                    "1.13" => Legacy::V1_13,
                    other => panic!("{other}"),
                }),
                ..Default::default()
            };
            let m = view(case.arg(0))?;
            let texts = printoptions(&options, |_| (m.to_string(), format!("{m:?}")))?;
            Ok(Value::Tuple(vec![Value::str(&texts.0), Value::str(&texts.1)]))
        }
        "pow" => view(case.arg(0))?.pow(PyInt::from(case.arg(1).bigint())).map(parts),
        "ipow" => view(case.arg(0))?.pow_assign(case.arg(1).i64()).map(Value::from),
        "I" => view(case.arg(0))?.inverse().map(parts),
        "getitem" => view(case.arg(0))?.i(case.arg(1).index()).map(item),
        "rows" => {
            let m = view(case.arg(0))?;
            let rows = m.rows().map(|row| row.map(|r| r.into_array().into()));
            Ok(Value::List(rows.collect::<Result<_>>()?))
        }
        "setitem" => {
            view(case.arg(0))?.set_i(case.arg(1).index(), other(case, 2)?).map(Value::from)
        }
        "tolist" => {
            let list = view(case.arg(0))?.tolist()?;
            asarray(list).map(|a| {
                let row = |i: usize| {
                    let row = a.i(i as isize).unwrap();
                    Value::List(row.to_vec::<f64>().unwrap().into_iter().map(Value::from).collect())
                };
                Value::List((0..a.shape()[0]).map(row).collect())
            })
        }
        "view_dtype" => view(case.arg(0))?.view_dtype(case.arg(1).dtype()).map(parts),
        "bmat" => bmat(blocks(case.arg(0), false)?).map(parts),
        "bmat_str" => bmat_named(case, false),
        "ones" => matlib::ones_order(shape(case), case.arg(1).dtype(), order(2)).map(parts),
        "zeros" => matlib::zeros_order(shape(case), case.arg(1).dtype(), order(2)).map(parts),
        "empty" => {
            let m = matlib::empty_order(shape(case), case.arg(1).dtype(), order(2))?;
            assert_eq!(*m.dtype(), DType::I32);
            Ok(Value::Tuple(m.shape().iter().map(|&n| (n as i64).into()).collect()))
        }
        "identity" => matlib::identity_with(case.arg(0).isize(), case.arg(1).dtype()).map(parts),
        "eye" => {
            let opts = EyeOpts {
                m: case.arg(1).opt(Arg::isize),
                k: case.arg(2).isize(),
                dtype: case.arg(3).dtype(),
                order: order(4),
                ..Default::default()
            };
            matlib::eye_with(case.arg(0).isize(), &opts).map(parts)
        }
        "repmat" => matlib::repmat(any(case.arg(0)), case.arg(1).isize(), case.arg(2).isize())
            .map(Value::from),
        op => unknown(op),
    }
}

fn shape(case: &Case) -> Vec<usize> {
    case.arg(0).shape()
}

/// `as_matrices` of the generator, if `matrices`.
fn blocks(arg: Arg, matrices: bool) -> Result<MatrixBlock> {
    fn block(v: Value, matrices: bool) -> Result<MatrixBlock> {
        Ok(match v {
            Value::List(v) => {
                MatrixBlock::List(v.into_iter().map(|v| block(v, matrices)).collect::<Result<_>>()?)
            }
            Value::Array(a) if matrices => Matrix::from_array(a)?.into(),
            Value::Array(a) => a.into(),
            v => MatrixBlock::Item(nested(v).into()),
        })
    }
    block(arg.value(), matrices)
}

fn bmat_named(case: &Case, matrices: bool) -> Result<Value> {
    let names = case.arg(1).entries();
    let blocks: Vec<(String, NdArray)> = names.into_iter().map(|(k, v)| (k, v.array())).collect();
    let lookup = |name: &str| -> Option<MatrixArg> {
        let a = blocks.iter().find(|(k, _)| k == name)?.1.clone();
        Some(if matrices { Matrix::from_array(a).unwrap().into() } else { a.into() })
    };
    bmat_str(&case.arg(0).str(), lookup).map(parts)
}

fn binary(name: &str, m: &Matrix, b: MatrixArg) -> Result<Value> {
    let result = match name {
        "add" => m.try_add(b),
        "sub" => m.try_sub(b),
        "mul" => m.try_mul(b),
        "truediv" => m.try_div(b),
        "mod" => m.try_rem(b),
        "floordiv" => m.floor_divide(b),
        "and" => m.try_bitand(b),
        "or" => m.try_bitor(b),
        "xor" => m.try_bitxor(b),
        "lshift" => m.try_shl(b),
        "rshift" => m.try_shr(b),
        "matmul" => m.matmul(b),
        "eq" => m.eq(b),
        "ne" => m.ne(b),
        "lt" => m.lt(b),
        "le" => m.le(b),
        "gt" => m.gt(b),
        "ge" => m.ge(b),
        "divmod" => {
            let (q, r) = m.divmod(b)?;
            return Ok(Value::Tuple(vec![parts(q), parts(r)]));
        }
        _ => return unknown(name),
    };
    result.map(parts)
}

fn reflected(name: &str, m: &Matrix, b: Any) -> Result<Value> {
    let result = match name {
        "add" => m.try_radd(b),
        "sub" => m.try_rsub(b),
        "mul" => m.try_rmul(b),
        "truediv" => m.try_rdiv(b),
        "mod" => m.try_rrem(b),
        "floordiv" => m.rfloor_divide(b),
        "and" => m.try_rbitand(b),
        "or" => m.try_rbitor(b),
        "xor" => m.try_rbitxor(b),
        "lshift" => m.try_rshl(b),
        "rshift" => m.try_rshr(b),
        "matmul" => m.rmatmul(b),
        "divmod" => {
            let (q, r) = m.rdivmod(b)?;
            return Ok(Value::Tuple(vec![parts(q), parts(r)]));
        }
        _ => return unknown(name),
    };
    result.map(parts)
}

fn in_place(name: &str, m: &Matrix, b: MatrixArg) -> Result<()> {
    match name {
        "add" => m.try_add_assign(b),
        "sub" => m.try_sub_assign(b),
        "mul" => m.try_mul_assign(b),
        "truediv" => m.try_div_assign(b),
        "mod" => m.try_rem_assign(b),
        "and" => m.try_bitand_assign(b),
        "or" => m.try_bitor_assign(b),
        "xor" => m.try_bitxor_assign(b),
        "lshift" => m.try_shl_assign(b),
        "rshift" => m.try_shr_assign(b),
        _ => unknown(name).map(drop),
    }
}

fn reduce(name: &str, m: &Matrix, axis: Arg, opts: MatrixVarOpts) -> Result<MatrixItem> {
    let axis = axis.axis();
    let MatrixVarOpts { dtype, out, .. } = opts.clone();
    let sum = MatrixSumOpts { dtype, out: out.clone(), ..Default::default() };
    let max = MatrixOutOpts { out, ..Default::default() };
    match name {
        "sum" => m.sum_with(axis, &sum),
        "prod" => m.prod_with(axis, &sum),
        "mean" => m.mean_with(axis, &sum),
        "std" => m.std_with(axis, &opts),
        "var" => m.var_with(axis, &opts),
        "any" => m.any_with(axis, &max),
        "all" => m.all_with(axis, &max),
        "max" => m.max_with(axis, &max),
        "min" => m.min_with(axis, &max),
        "argmax" => m.argmax_with(axis, &max),
        "argmin" => m.argmin_with(axis, &max),
        "ptp" => m.ptp_with(axis, &max),
        _ => panic!("{name}"),
    }
}

fn reduction(name: &str, case: &Case) -> Result<Value> {
    let m = view(case.arg(0))?;
    let Some(axis) = case.opt_arg(1) else {
        return Ok(item(match name {
            "sum" => m.sum(None)?,
            "prod" => m.prod(None)?,
            "mean" => m.mean(None)?,
            "std" => m.std(None)?,
            "var" => m.var(None)?,
            "any" => m.any(None)?,
            "all" => m.all(None)?,
            "max" => m.max(None)?,
            "min" => m.min(None)?,
            "argmax" => m.argmax(None)?,
            "argmin" => m.argmin(None)?,
            _ => m.ptp(None)?,
        }));
    };
    let opts = MatrixVarOpts {
        dtype: case.opt_arg(2).map(|d| d.dtype().to_type_arg()),
        ddof: case.kwarg_or("ddof", 0.into(), operand),
        ..Default::default()
    };
    reduce(name, &m, axis, opts).map(item)
}

fn with_out(name: &str, case: &Case) -> Result<Value> {
    let opts = MatrixVarOpts { out: Some(view(case.arg(2))?), ..Default::default() };
    reduce(name, &view(case.arg(0))?, case.arg(1), opts).map(item)
}

fn attribute(name: &str, case: &Case) -> Result<Value> {
    let m = view(case.arg(0))?;
    match name {
        "T" => Ok(parts(m.t())),
        "H" => m.h().map(parts),
        "real" => m.real().map(parts),
        "imag" => m.imag().map(parts),
        "A" => Ok(named("ndarray", m.a())),
        "A1" => Ok(named("ndarray", m.a1()?)),
        "mT" => m.m_t().map(parts),
        _ => unknown(name),
    }
}

fn method(name: &str, case: &Case) -> Result<Value> {
    let m = view(case.arg(0))?;
    let one = || case.arg(1);
    let axis = |i: usize| case.opt_arg(i).map_or(None.into(), Arg::axis);
    let last = |i: usize| case.opt_arg(i).map_or((-1).into(), Arg::axis);
    let order = || case.arg_or(1, Order::C, Arg::order);
    let result = match name {
        "copy" if case.num_args() == 1 => m.copy(),
        "copy" => m.copy_order(order()),
        "conj" => m.conj(),
        "conjugate" => m.conjugate(),
        "ravel" if case.num_args() == 1 => m.ravel(),
        "ravel" => m.ravel_order(order()),
        "flatten" if case.num_args() == 1 => m.flatten(),
        "flatten" => m.flatten_order(order()),
        "squeeze" => m.squeeze(axis(1)),
        "transpose" => m.transpose(axis(1)),
        "swapaxes" => m.swapaxes(one().isize(), case.arg(2).isize()),
        "reshape" => m.reshape_order(one().isizes(), case.kwarg_or("order", Order::C, Arg::order)),
        "diagonal" => {
            let offset = case.kwarg_or("offset", 0, Arg::isize);
            m.diagonal_with(&DiagonalOpts { offset, ..Default::default() })
        }
        "trace" => m.trace_with(&TraceOpts {
            offset: case.kwarg_or("offset", 0, Arg::isize),
            dtype: case.opt_kwarg("dtype").map(|d| d.dtype().to_type_arg()),
            ..Default::default()
        }),
        "cumsum" => m.cumsum(axis(1)),
        "cumprod" => m.cumprod(axis(1)),
        "byteswap" => m.byteswap(false),
        "astype" => m.astype(one().dtype()),
        "getfield" => m.getfield(one().dtype(), case.arg(2).isize()),
        "repeat" => m.repeat(any(one()), axis(2)),
        "take" => m.take(any(one()), axis(2)),
        "compress" => m.compress(any(one()), axis(2)),
        "clip" => m.clip(operand(one()), operand(case.arg(2))),
        "choose" => match nested(one().value()) {
            Nested::List(v) | Nested::Tuple(v) => {
                m.choose(v.into_iter().map(asarray).collect::<Result<Vec<_>>>()?)
            }
            v => m.choose(asarray(v)?),
        },
        "round" => m.round(case.arg(1).isize() as i32),
        "argsort" => m.argsort(last(1)),
        "argpartition" => m.argpartition(any(one()), last(2)),
        "dot" => m.dot(any(one())),
        "nonzero" => {
            let axes = m.nonzero()?;
            let axes = axes.into_iter().map(|a| named("ndarray", a));
            return Ok(Value::Tuple(axes.collect()));
        }
        _ => return unknown(name),
    };
    result.map(parts)
}

fn tolerance(case: &Case) -> Tol {
    match case.op() {
        "I" | "pow" | "ipow" => Tol::Norm(8.0 * precision(case)),
        // One rounding or two, which depends on the CPU.
        "un.abs" => Tol::Ulp(1),
        _ => Tol::Exact,
    }
}

pub fn all(judge: &dyn Fn(Report)) {
    for topic in ["matrix", "matrix_random"] {
        judge(golden!(topic).layout().tolerance(tolerance).report(call));
    }
}

#[test]
fn golden_matrix() {
    all(&now);
}

/// The operators do the same as the methods, also with arrays and numbers on the left.
#[test]
fn operators() -> Result<()> {
    let m = matrix("1 2; 3 4")?;
    let a = asarray([[1i64, 0], [2, 1]])?;
    let is = |m: Matrix, v: [i64; 4]| {
        assert_eq!(m.shape(), [2, 2]);
        assert_eq!(m.to_vec::<i64>().unwrap(), v);
    };
    is(&m * &m, [7, 10, 15, 22]);
    is(&m * &a, [5, 2, 11, 4]);
    is(&a * &m, [1, 2, 5, 8]);
    is(a.clone() * m.clone(), [1, 2, 5, 8]);
    is(&a + &m, [2, 2, 5, 5]);
    is(&m - 1, [0, 1, 2, 3]);
    is(5i64 - &m, [4, 3, 2, 1]);
    is(2i64 * m.clone(), [2, 4, 6, 8]);
    is((&m % 3) | 4, [5, 6, 4, 5]);
    is((&m << 1 >> 2) & 1 ^ 3, [3, 2, 2, 3]);
    is(-&m, [-1, -2, -3, -4]);
    is(!m.clone(), [-2, -3, -4, -5]);
    assert_eq!((&m / 2).to_vec::<f64>()?, [0.5, 1.0, 1.5, 2.0]);
    is(&m * &m.t(), [5, 11, 11, 25]);

    let mut n = m.copy()?;
    n *= &m;
    n += &m;
    n -= 1;
    is(n.clone(), [7, 11, 17, 25]);
    n %= 8;
    n <<= 2;
    n >>= 1;
    n |= 1;
    n &= 7;
    n ^= 2;
    is(n, [5, 5, 1, 1]);
    let mut n = m.astype(DType::F64)?;
    n /= 2;
    assert_eq!(n.sum(None)?.item::<f64>()?, 5.0);

    let message = catch_unwind(AssertUnwindSafe(|| &m * [1, 2])).unwrap_err();
    assert_eq!(
        *message.downcast_ref::<String>().unwrap(),
        "shapes (2,2) and (1,2) not aligned: 2 (dim 1) != 1 (dim 0)"
    );
    Ok(())
}

/// What the class adds to an array.
#[test]
fn conversions() -> Result<()> {
    let m = matrix([[1i64, 2], [3, 4]])?;
    let a: NdArray = m.clone().into();
    assert_eq!(a.data_ptr(), m.data_ptr());
    assert_eq!(m.a1()?.shape(), [4]);
    assert_eq!(asarray(&*m)?.shape(), [2, 2]);
    // Functions for arrays take matrices.
    assert_eq!(rustynumpy_core::create::concatenate(&[m.clone(), m.clone()], 0)?.shape(), [4, 2]);
    assert!(m.i(0)?.into_matrix().is_ok());
    assert!(m.i(s![0, 0])?.into_matrix().is_err());
    assert_eq!(m.i(s![0, 1])?.item::<i64>()?, 2);
    let mut n = m.copy()?;
    n.resize_in_place([1, 2], false)?;
    assert_eq!(n.to_string(), "[[1 2]]");
    Ok(())
}

/// Sizes that no memory can hold and texts that are nested too deeply are errors.
#[test]
fn limits() -> Result<()> {
    for n in [1i64 << 40, i64::MAX] {
        assert!(matlib::identity(n).is_err());
        assert!(matlib::eye(n).is_err());
        assert!(matlib::zeros([n as usize, n as usize], DType::F64).is_err());
    }
    for depth in [199, 100_000] {
        let text = format!("{}1{}", "(".repeat(depth), ")".repeat(depth));
        assert_eq!(matrix(text.as_str()).is_ok(), depth < 200);
    }
    Ok(())
}

/// Numbers with a dtype of their own multiply the elements, Python numbers use the matrix product.
#[test]
fn scalars_on_the_left() -> Result<()> {
    let m = matrix([[0.0, 2.0]])?;
    let negative_zero = |m: Matrix| m.get::<f64>(&[0, 0]).unwrap().is_sign_negative();
    assert!(negative_zero(NdArray::from_elem(-1.5) * &m));
    assert!(!negative_zero(-1.5 * &m));
    Ok(())
}

/// The results of indexing and reductions print like NumPy's.
#[test]
fn items() -> Result<()> {
    let m = matrix("1.5 2; 3 4")?;
    assert_eq!(m.i(0)?.to_string(), "[[1.5 2. ]]");
    assert_eq!(m.i(s![0, 0])?.to_string(), "1.5");
    assert_eq!(m.sum(1)?.to_string(), "[[3.5]\n [7. ]]");
    assert_eq!(m.round(0)?.to_string(), "[[2. 2.]\n [3. 4.]]");
    Ok(())
}
