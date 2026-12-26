//! The steps of `tools/golden/ma_operations.py`: functions and operators of masked arrays.

mod extras;

use rustynumpy_core::create::{ArangeOpts, Nested};
use rustynumpy_core::index::funcs::DiagonalOpts;
use rustynumpy_core::manip::FromFunctionOpts;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::raw::FrombufferOpts;
use rustynumpy_core::sorting::PartitionOpts;
use rustynumpy_core::ufunc::{Initial, UFunc, table};
use rustynumpy_core::{Axis, NdArray, Operand, Order, Result, ufuncs};
use rustynumpy_ma::array::MaCountOpts;
use rustynumpy_ma::functions::{self as f, ufuncs as objects, *};
use rustynumpy_ma::{MaArg, MaskedArray, MaskedValue};
use rustynumpy_testkit::{Arg, Value};

use crate::scenario::{
    Args, Outcome, Registers, array_value, nested, scalar, special, text, value,
};

/// The function or the method of the same name.
#[allow(clippy::large_enum_variant, reason = "few of them exist")]
enum Subject<'a> {
    Function(MaArg),
    Method(&'a MaskedArray),
}

macro_rules! on {
    ($subject:expr, $name:ident($($arg:expr),*)) => {
        match $subject {
            Subject::Function(a) => f::$name(a, $($arg),*)?,
            Subject::Method(x) => x.$name($($arg),*)?,
        }
    };
}

/// A new handle for the array that was given as `out`.
fn out_name(args: &Args) -> Option<String> {
    let out = args.get(usize::MAX, "out")?.value();
    let (kind, name) = special(&out)?;
    (kind == "ref").then(|| text(name))
}

fn out(args: &Args) -> Option<MaOut> {
    match args.opt_value(usize::MAX, "out")? {
        MaArg::Array(a) => Some(a.into()),
        a => Some(a.to_ndarray().unwrap().into()),
    }
}

/// Plain arrays with a known shape are arrays, also without dimensions.
fn result(v: MaskedValue, args: &Args) -> Outcome {
    match v {
        MaskedValue::Value(a) if out(args).is_some() => Outcome::Value(array_value(&a)),
        MaskedValue::Value(a) => scalar(a),
        v => v.into(),
    }
}

fn axis_or(args: &Args, i: usize, default: isize) -> Axis {
    args.get(i, "axis").map_or(Axis::One(default), |v| v.axis())
}

fn ufunc_opts(args: &Args) -> MaUFuncOpts {
    let default = MaUFuncOpts::default();
    let where_ = args.opt_value(usize::MAX, "where").map(|w| {
        let opts = rustynumpy_core::create::ArrayOpts {
            dtype: Some(rustynumpy_core::DType::BOOL),
            ..Default::default()
        };
        w.to_ndarray_with(&opts).unwrap()
    });
    MaUFuncOpts {
        out: out(args),
        where_,
        casting: args.get(usize::MAX, "casting").map_or(default.casting, |v| v.casting()),
        order: args.order(usize::MAX, default.order),
        dtype: args.dtype(usize::MAX).map(|d| d.to_type_arg()),
        ..default
    }
}

fn wrap_opts(args: &Args) -> MaWrapOpts {
    MaWrapOpts {
        fill_value: args.opt_value(usize::MAX, "fill_value"),
        hard_mask: args.get(usize::MAX, "hardmask").map(|v| v.bool()),
        ..Default::default()
    }
}

fn unary(name: &str) -> Option<&'static objects::MaskedUnary> {
    use objects::*;
    Some(match name {
        "exp" => &EXP,
        "conjugate" => &CONJUGATE,
        "sin" => &SIN,
        "cos" => &COS,
        "arctan" => &ARCTAN,
        "arcsinh" => &ARCSINH,
        "sinh" => &SINH,
        "cosh" => &COSH,
        "tanh" => &TANH,
        "abs" | "absolute" => &ABSOLUTE,
        "fabs" => &FABS,
        "negative" => &NEGATIVE,
        "floor" => &FLOOR,
        "ceil" => &CEIL,
        "logical_not" => &LOGICAL_NOT,
        "sqrt" => &SQRT,
        "log" => &LOG,
        "log2" => &LOG2,
        "log10" => &LOG10,
        "tan" => &TAN,
        "arcsin" => &ARCSIN,
        "arccos" => &ARCCOS,
        "arccosh" => &ARCCOSH,
        "arctanh" => &ARCTANH,
        _ => return None,
    })
}

fn binary(name: &str) -> Option<&'static objects::MaskedBinary> {
    use objects::*;
    Some(match name {
        "add" => &ADD,
        "subtract" => &SUBTRACT,
        "multiply" => &MULTIPLY,
        "arctan2" => &ARCTAN2,
        "equal" => &EQUAL,
        "not_equal" => &NOT_EQUAL,
        "less_equal" => &LESS_EQUAL,
        "greater_equal" => &GREATER_EQUAL,
        "less" => &LESS,
        "greater" => &GREATER,
        "logical_and" => &LOGICAL_AND,
        "logical_or" => &LOGICAL_OR,
        "logical_xor" => &LOGICAL_XOR,
        "bitwise_and" => &BITWISE_AND,
        "bitwise_or" => &BITWISE_OR,
        "bitwise_xor" => &BITWISE_XOR,
        "hypot" => &HYPOT,
        _ => return None,
    })
}

fn domained(name: &str) -> Option<&'static objects::MaskedDomainBinary> {
    use objects::*;
    Some(match name {
        "divide" | "true_divide" => &DIVIDE,
        "floor_divide" => &FLOOR_DIVIDE,
        "remainder" | "mod" => &REMAINDER,
        "fmod" => &FMOD,
        _ => return None,
    })
}

fn extremum(name: &str) -> Option<&'static objects::MaskedExtremum> {
    Some(match name {
        "maximum" => &objects::MAXIMUM,
        "minimum" => &objects::MINIMUM,
        _ => return None,
    })
}

fn elementwise(name: &str, args: &Args) -> Result<Option<Outcome>> {
    let opts = ufunc_opts(args);
    let v = if let Some(f) = unary(name) {
        f.call_with(args.value(0), &opts)?
    } else if let Some(f) = binary(name) {
        f.call_with(args.value(0), args.value(1), &opts)?
    } else if let Some(f) = domained(name) {
        f.call_with(args.value(0), args.value(1), &opts)?
    } else if let Some(f) = extremum(name) {
        f.call(args.value(0), args.value(1))?.into()
    } else if let Some((name, method)) = name.split_once('.') {
        let (a, b) = (args.value(0), || args.value(1));
        let has_axis = args.get(1, "axis").is_some();
        match (method, binary(name), extremum(name)) {
            ("reduce", Some(f), _) => {
                let dtype = args.dtype(2).map(|d| d.to_type_arg());
                let opts = objects::MaUFuncReduceOpts { dtype, ..Default::default() };
                f.reduce_with(a, axis_or(args, 1, 0), &opts)?
            }
            ("accumulate", Some(f), _) => f.accumulate(a, axis_or(args, 1, 0))?,
            ("outer", Some(f), _) => f.outer(a, b())?,
            ("reduce", _, Some(f)) if has_axis => f.reduce_axis(a, args.axis(1))?,
            ("reduce", _, Some(f)) => f.reduce(a)?,
            ("outer", _, Some(f)) => f.outer(a, b())?,
            _ => return Ok(None),
        }
    } else {
        return Ok(None);
    };
    Ok(Some(result(v, args)))
}

/// Reductions and other methods that are also functions.
fn method(name: &str, subject: Subject, args: &Args) -> Result<Option<Outcome>> {
    let rest = usize::MAX;
    let keepdims = args.flag("keepdims", false);
    let axis = || args.axis(0);
    let type_arg = args.dtype(rest).map(|d| d.to_type_arg());
    let fill_value = args.opt_value(rest, "fill_value");
    let out = out(args);
    let plain_out = || {
        args.opt_value(rest, "out").map(|v| match v {
            MaArg::Array(a) => a.data().clone(),
            a => a.to_ndarray().unwrap(),
        })
    };
    let v = match name {
        "sum" | "prod" | "product" | "mean" => {
            let opts = MaSumOpts { dtype: type_arg, out, keepdims, ..Default::default() };
            match name {
                "sum" => on!(subject, sum_with(axis(), &opts)),
                "mean" => on!(subject, mean_with(axis(), &opts)),
                "product" => match subject {
                    Subject::Function(a) => f::product_with(a, axis(), &opts)?,
                    Subject::Method(x) => x.prod_with(axis(), &opts)?,
                },
                _ => on!(subject, prod_with(axis(), &opts)),
            }
        }
        "all" | "any" => {
            let opts = MaAnyOpts { out, keepdims, ..Default::default() };
            match name {
                "all" => on!(subject, all_with(axis(), &opts)),
                _ => on!(subject, any_with(axis(), &opts)),
            }
        }
        "cumsum" | "cumprod" => {
            let opts = MaCumsumOpts { dtype: type_arg, out, ..Default::default() };
            match name {
                "cumsum" => on!(subject, cumsum_with(axis(), &opts)),
                _ => on!(subject, cumprod_with(axis(), &opts)),
            }
        }
        "var" | "std" => {
            let opts = MaVarOpts {
                dtype: type_arg,
                out,
                keepdims,
                ddof: args.opt_value(rest, "ddof").map_or(0.into(), |v| v.to_operand().unwrap()),
                mean: args.opt_value(rest, "mean"),
                ..Default::default()
            };
            match name {
                "var" => on!(subject, var_with(axis(), &opts)),
                _ => on!(subject, std_with(axis(), &opts)),
            }
        }
        "anom" | "anomalies" => {
            let opts = MaAnomOpts { dtype: type_arg, ..Default::default() };
            match (name, subject) {
                ("anomalies", Subject::Function(a)) => f::anomalies_with(a, axis(), &opts)?,
                (_, subject) => on!(subject, anom_with(axis(), &opts)),
            }
        }
        "min" | "max" | "ptp" => {
            let opts = MaMinOpts { out, fill_value, keepdims, ..Default::default() };
            match name {
                "min" => on!(subject, min_with(axis(), &opts)),
                "max" => on!(subject, max_with(axis(), &opts)),
                _ => on!(subject, ptp_with(axis(), &opts)),
            }
        }
        "argmin" | "argmax" if out.as_ref().is_some_and(|out| matches!(out, MaOut::Masked(_))) => {
            let out = args.opt_value(rest, "out").expect("an array").as_masked_array();
            let opts =
                MaArgminOpts { fill_value, out: plain_out(), keepdims, ..Default::default() };
            match name {
                "argmin" => on!(subject, argmin_with(axis(), &opts)),
                _ => on!(subject, argmax_with(axis(), &opts)),
            };
            out.expect("a masked array").into()
        }
        "argmin" | "argmax" => {
            let opts =
                MaArgminOpts { fill_value, out: plain_out(), keepdims, ..Default::default() };
            MaskedValue::Value(match name {
                "argmin" => on!(subject, argmin_with(axis(), &opts)),
                _ => on!(subject, argmax_with(axis(), &opts)),
            })
        }
        "trace" => {
            let int = |i, name, default| args.get(i, name).map_or(default, |v: Arg| v.isize());
            let opts = MaTraceOpts {
                offset: int(0, "offset", 0),
                axis1: int(1, "axis1", 0),
                axis2: int(2, "axis2", 1),
                dtype: args.dtype(rest),
                out,
                ..Default::default()
            };
            on!(subject, trace_with(&opts))
        }
        "round" | "round_" | "around" => {
            let decimals = args.get(0, "decimals").map_or(0, |v| v.i32());
            let opts = MaRoundOpts { out, ..Default::default() };
            match (name, subject) {
                ("round_", Subject::Function(a)) => f::round_with_(a, decimals, &opts)?,
                ("around", Subject::Function(a)) => f::around_with(a, decimals, &opts)?,
                (_, subject) => on!(subject, round_with(decimals, &opts)),
            }
        }
        "take" => {
            let opts = MaTakeOpts { out, mode: mode(args), ..Default::default() };
            on!(subject, take_with(args.value(0), args.axis(1), &opts))
        }
        "dot" => {
            let strict = args.flag("strict", false);
            let opts = MaDotOpts { strict, out, ..Default::default() };
            on!(subject, dot_with(args.value(0), &opts)).into()
        }
        "nonzero" => return Ok(Some(all(on!(subject, nonzero())))),
        "argsort" => {
            let axis = match args.get(0, "axis") {
                Some(axis) => axis.axis(),
                None => match &subject {
                    Subject::Function(a) => default_argsort_axis(a)?,
                    Subject::Method(x) => default_argsort_axis(*x)?,
                },
            };
            MaskedValue::Value(on!(subject, argsort_with(axis, &sort_opts(args))))
        }
        _ => return Ok(None),
    };
    Ok(Some(result(v, args)))
}

fn mode(args: &Args) -> rustynumpy_core::index::funcs::ClipMode {
    args.get(usize::MAX, "mode").map_or(Default::default(), |v| v.str().parse().unwrap())
}

fn all(arrays: Vec<NdArray>) -> Outcome {
    Outcome::Value(Value::List(arrays.iter().map(array_value).collect()))
}

fn strings(v: Arg) -> Vec<String> {
    match v.value() {
        Value::Str(_) => vec![v.str()],
        _ => v.items().into_iter().map(|v| v.str()).collect(),
    }
}

fn sort_opts(args: &Args) -> MaSortOpts {
    let rest = usize::MAX;
    let flag = |name| args.get(rest, name).filter(|v| !v.is_none()).map(|v| v.bool());
    MaSortOpts {
        kind: args.get(rest, "kind").filter(|v| !v.is_none()).map(|v| v.str().parse().unwrap()),
        order: args.get(rest, "order").filter(|v| !v.is_none()).map(strings),
        endwith: args.flag("endwith", true),
        fill_value: args.opt_value(rest, "fill_value"),
        stable: flag("stable"),
        descending: flag("descending"),
        ..Default::default()
    }
}

fn operand(args: &Args, i: usize) -> Operand {
    args.value(i).to_operand().unwrap()
}

fn bound(args: &Args, i: usize, name: &str) -> MaBound {
    match args.get(i, name) {
        None => MaBound::Missing,
        Some(v) if v.is_none() => MaBound::None,
        Some(v) => value(args.regs, &v.value()).into(),
    }
}

/// Functions without a method, or whose arguments are in another order.
fn function(name: &str, args: &Args) -> Result<Option<Outcome>> {
    let rest = usize::MAX;
    let a = || args.value(0);
    let int = |i: usize, name: &str, default: isize| {
        args.get(i, name).map_or(default, |v: Arg| v.isize())
    };
    let plain = |a: NdArray| Outcome::Value(array_value(&a));
    let of_plain = |v: MaskedValue| match v {
        MaskedValue::Value(a) => plain(a),
        v => v.into(),
    };
    Ok(Some(match name {
        "power" if args.items.len() == 3 => {
            result(power_mod(a(), args.value(1), args.value(2))?, args)
        }
        "power" => result(power(a(), args.value(1))?, args),
        "alltrue" => result(alltrue(a(), axis_or(args, 1, 0))?, args),
        "sometrue" => result(sometrue(a(), axis_or(args, 1, 0))?, args),
        "amax" | "amin" => {
            let opts = MaAmaxOpts {
                out: out(args),
                keepdims: args.flag("keepdims", false),
                initial: args
                    .opt_value(rest, "initial")
                    .map_or(Initial::Default, |v| Initial::Value(v.to_operand().unwrap())),
                where_: args.opt_value(rest, "where").map(|v| v.to_ndarray().unwrap()),
                ..Default::default()
            };
            let f = if name == "amax" { amax_with } else { amin_with };
            result(f(a(), args.axis(1), &opts)?, args)
        }
        "sort" => of_plain(sort_with(a(), axis_or(args, 1, -1), &sort_opts(args))?),
        "compress" => {
            let opts = MaCompressOpts { out: out(args), ..Default::default() };
            compress_with(a(), args.value(1), args.axis(2), &opts)?.into()
        }
        "compressed" => compressed(a())?.into(),
        "count" => {
            let keepdims = args.flag("keepdims", false);
            count_with(a(), args.axis(1), &MaCountOpts { keepdims, ..Default::default() })?.into()
        }
        "where" => match args.items.len() {
            1 => all(nonzero(a())?),
            _ => where_(a(), args.value(1), args.value(2))?.into(),
        },
        "choose" => {
            let opts = MaChooseOpts { out: out(args), mode: mode(args), ..Default::default() };
            result(choose_with(a(), args.value(1), &opts)?, args)
        }
        "concatenate" => {
            let items = match a() {
                MaArg::List(v) | MaArg::Tuple(v) => v,
                MaArg::Nested(Nested::List(v)) => v.into_iter().map(MaArg::Nested).collect(),
                a => panic!("{a:?} is no list"),
            };
            concatenate(items, axis_or(args, 1, 0))?.into()
        }
        "append" => append(a(), args.value(1), args.axis(2))?.into(),
        "resize" => resize(a(), args.arg(1).isizes())?.into(),
        "diag" => diag(a(), int(1, "k", 0))?.into(),
        "transpose" => of_plain(transpose(a(), args.axis(1))?),
        "reshape" => {
            of_plain(reshape_order(a(), args.arg(1).isizes(), args.order(rest, Order::C))?)
        }
        "expand_dims" => of_plain(expand_dims(a(), args.axis(1))?),
        "ravel" => ravel_order(a(), args.order(1, Order::C))?.into(),
        "repeat" => repeat(a(), nested(&args.arg(1).value()), args.axis(2))?.into(),
        "swapaxes" => swapaxes(a(), int(1, "axis1", 0), int(2, "axis2", 0))?.into(),
        "diagonal" => {
            let (offset, axis1, axis2) =
                (int(1, "offset", 0), int(2, "axis1", 0), int(3, "axis2", 1));
            let opts = DiagonalOpts { offset, axis1, axis2, ..Default::default() };
            diagonal_with(a(), &opts)?.into()
        }
        "squeeze" => squeeze_with(a(), args.axis(1), &wrap_opts(args))?.into(),
        "ndim" => Outcome::Value((ndim(a())? as i64).into()),
        "size" => Outcome::Value((size(a(), args.axis(1))? as i64).into()),
        "shape" => {
            let shape = shape(a())?;
            Outcome::Value(Value::Tuple(shape.into_iter().map(|n| (n as i64).into()).collect()))
        }
        "diff" => {
            let opts = MaDiffOpts {
                prepend: args.opt_value(rest, "prepend"),
                append: args.opt_value(rest, "append"),
                ..Default::default()
            };
            of_plain(diff_with(a(), int(1, "n", 1), int(2, "axis", -1), &opts)?)
        }
        "inner" => result(inner(a(), args.value(1))?, args),
        "innerproduct" => result(innerproduct(a(), args.value(1))?, args),
        "outer" => outer(a(), args.value(1))?.into(),
        "outerproduct" => outerproduct(a(), args.value(1))?.into(),
        "correlate" | "convolve" => {
            let opts = MaCorrelateOpts {
                mode: args.get(2, "mode").map(|v| v.str().parse()).transpose()?,
                propagate_mask: args.flag("propagate_mask", true),
                ..Default::default()
            };
            match name {
                "correlate" => correlate_with(a(), args.value(1), &opts)?.into(),
                _ => convolve_with(a(), args.value(1), &opts)?.into(),
            }
        }
        "left_shift" => left_shift(a(), args.value(1))?.into(),
        "right_shift" => right_shift(a(), args.value(1))?.into(),
        "allequal" => {
            let fill_value = args.get(2, "fill_value").is_none_or(|v| v.bool());
            Outcome::Value(allequal(a(), args.value(1), fill_value)?.into())
        }
        "allclose" => {
            let default = MaAllcloseOpts::default();
            let opts = MaAllcloseOpts {
                masked_equal: args.flag("masked_equal", true),
                rtol: args.opt_value(rest, "rtol").unwrap_or(default.rtol),
                atol: args.opt_value(rest, "atol").unwrap_or(default.atol),
                ..Default::default()
            };
            Outcome::Value(allclose_with(a(), args.value(1), &opts)?.into())
        }
        "clip" => {
            let bounds = MaClipBounds {
                a_min: bound(args, 1, "a_min"),
                a_max: bound(args, 2, "a_max"),
                min: bound(args, rest, "min"),
                max: bound(args, rest, "max"),
                ..Default::default()
            };
            let opts =
                MaClipOpts { ufunc: ufunc_opts(args), wrap: wrap_opts(args), ..Default::default() };
            result(clip_with(a(), &bounds, &opts)?, args)
        }
        "angle" => result(angle(a(), args.get(1, "deg").is_some_and(|v| v.bool()))?, args),
        "zeros" | "ones" | "empty" => {
            let opts = MaZerosOpts {
                dtype: args.dtype(1).unwrap_or(rustynumpy_core::DType::F64),
                order: args.order(2, Order::C),
                wrap: wrap_opts(args),
                ..Default::default()
            };
            let shape = args.arg(0).shape();
            match name {
                "zeros" => zeros_with(shape, &opts)?.into(),
                "ones" => ones_with(shape, &opts)?.into(),
                _ => empty_with(shape, &opts)?.into(),
            }
        }
        "zeros_like" | "ones_like" | "empty_like" => {
            let opts = MaLikeOpts {
                dtype: args.dtype(1),
                order: args.order(2, Order::K),
                subok: args.flag("subok", true),
                shape: args.get(rest, "shape").map(|v| v.shape()),
                ..Default::default()
            };
            match name {
                "zeros_like" => zeros_like_with(a(), &opts)?.into(),
                "ones_like" => ones_like_with(a(), &opts)?.into(),
                _ => empty_like_with(a(), &opts)?.into(),
            }
        }
        "arange" => {
            let opts = MaArangeOpts {
                arange: ArangeOpts { dtype: args.dtype(3), ..Default::default() },
                wrap: wrap_opts(args),
                ..Default::default()
            };
            match args.items.len() {
                1 => arange_with(0, operand(args, 0), 1, &opts)?,
                2 => arange_with(operand(args, 0), operand(args, 1), 1, &opts)?,
                _ => arange_with(operand(args, 0), operand(args, 1), operand(args, 2), &opts)?,
            }
            .into()
        }
        "identity" => {
            let opts = MaIdentityOpts {
                dtype: args.dtype(1),
                wrap: wrap_opts(args),
                ..Default::default()
            };
            identity_with(args.arg(0).isize(), &opts)?.into()
        }
        "indices" => {
            let opts =
                MaIndicesOpts { dtype: args.dtype(1), wrap: wrap_opts(args), ..Default::default() };
            indices_with(args.arg(0).shape(), &opts)?.into()
        }
        "frombuffer" => {
            let opts = FrombufferOpts {
                dtype: args.dtype(1),
                count: int(2, "count", -1),
                offset: int(3, "offset", 0),
                ..Default::default()
            };
            frombuffer_with(args.arg(0).bytes(), &opts)?.into()
        }
        "fromfile" => fromfile("nothing", "f8")?.into(),
        _ => return Ok(None),
    }))
}

/// `args` without the first one, which is the array.
fn after_first<'a>(args: &Args<'a>) -> Args<'a> {
    Args { regs: args.regs, items: args.items[1..].to_vec(), named: args.named.clone() }
}

fn call(ufunc: &UFunc, inputs: &[MaArg], args: &Args) -> Result<Outcome> {
    let mut results = call_ufunc(ufunc, inputs, &ufunc_opts(args))?;
    if results.len() == 1 {
        return Ok(result(results.pop().expect("one result"), args));
    }
    let results = results.into_iter().map(|v| match result(v, args) {
        Outcome::Array(a) => crate::scenario::result_value(&a.into()),
        Outcome::Value(v) => v,
        Outcome::Nothing => Value::None,
    });
    Ok(Outcome::Value(Value::List(results.collect())))
}

fn compare_op(name: &str) -> Option<CmpOp> {
    Some(match name {
        "eq" => CmpOp::Eq,
        "ne" => CmpOp::Ne,
        "lt" => CmpOp::Lt,
        "le" => CmpOp::Le,
        "gt" => CmpOp::Gt,
        "ge" => CmpOp::Ge,
        _ => return None,
    })
}

/// `a op b`
fn operator(name: &str, a: MaArg, b: MaArg, args: &Args) -> Result<Option<Outcome>> {
    let checked = match name {
        "add" => f::add(&a, &b)?,
        "sub" => f::subtract(&a, &b)?,
        "mul" => f::multiply(&a, &b)?,
        "truediv" => f::divide(&a, &b)?,
        "floordiv" => return Ok(Some(result(f::floor_divide(&a, &b)?, args))),
        "pow" => match a {
            MaArg::Array(a) => return Ok(Some(result(a.pow(b)?, args))),
            a => return Ok(Some(result(power(a, b)?, args))),
        },
        "matmul" => {
            return match a {
                MaArg::Array(a) => Ok(Some(result(a.matmul(b)?, args))),
                a => call(&ufuncs::MATMUL, &[a, b], args).map(Some),
            };
        }
        name => {
            let ufunc: &UFunc = match name {
                "mod" => &ufuncs::REMAINDER,
                "and" => &ufuncs::BITWISE_AND,
                "or" => &ufuncs::BITWISE_OR,
                "xor" => &ufuncs::BITWISE_XOR,
                "lshift" => &ufuncs::LEFT_SHIFT,
                "rshift" => &ufuncs::RIGHT_SHIFT,
                _ => return Ok(None),
            };
            return call(ufunc, &[a, b], args).map(Some);
        }
    };
    Ok(Some(result(checked, args)))
}

fn change(name: &str, x: &mut MaskedArray, args: &Args) -> Option<Result<()>> {
    let v = || args.value(0);
    Some(match name {
        "i.add" => x.iadd(v()),
        "i.sub" => x.isub(v()),
        "i.mul" => x.imul(v()),
        "i.truediv" => x.itruediv(v()),
        "i.floordiv" => x.ifloordiv(v()),
        "i.pow" => x.ipow(v()),
        "i.mod" => x.imod(v()),
        "i.and" => x.iand(v()),
        "i.or" => x.ior(v()),
        "i.xor" => x.ixor(v()),
        "i.lshift" => x.ilshift(v()),
        "i.rshift" => x.irshift(v()),
        "m.sort" => x.sort_with(axis_or(args, 0, -1), &sort_opts(args)),
        "m.partition" => x.partition_with(
            nested(&args.arg(0).value()),
            axis_or(args, 1, -1),
            &partition_opts(args),
        ),
        "m.put" => x.put_mode(v(), args.value(1), mode(args)),
        _ => return None,
    })
}

fn partition_opts(args: &Args) -> PartitionOpts {
    let order = args.get(usize::MAX, "order").map(strings);
    PartitionOpts { order, ..Default::default() }
}

fn read(op: &str, x: &MaskedArray, args: &Args) -> Result<Option<Outcome>> {
    if let Some(name) = op.strip_prefix("b.") {
        if let Some(op) = compare_op(name) {
            return Ok(Some(result(x.rich_compare(args.value(0), op)?, args)));
        }
        match name {
            "neg" => return call(&ufuncs::NEGATIVE, &[x.into()], args).map(Some),
            "invert" => return call(&ufuncs::INVERT, &[x.into()], args).map(Some),
            "pos" => return call(&ufuncs::POSITIVE, &[x.into()], args).map(Some),
            "abs" => return call(&ufuncs::ABSOLUTE, &[x.into()], args).map(Some),
            _ => {}
        }
        return operator(name, x.into(), args.value(0), args);
    }
    if let Some(name) = op.strip_prefix("r.") {
        // The operators of NumPy's scalars call the ufunc.
        let ufunc = match (args.value(0), name) {
            (MaArg::Nested(Nested::Scalars(_)), "add") => Some(&ufuncs::ADD),
            (MaArg::Nested(Nested::Scalars(_)), "sub") => Some(&ufuncs::SUBTRACT),
            (MaArg::Nested(Nested::Scalars(_)), "mul") => Some(&ufuncs::MULTIPLY),
            (MaArg::Nested(Nested::Scalars(_)), "truediv") => Some(&ufuncs::DIVIDE),
            (MaArg::Nested(Nested::Scalars(_)), "floordiv") => Some(&ufuncs::FLOOR_DIVIDE),
            (MaArg::Nested(Nested::Scalars(_)), "pow") => Some(&ufuncs::POWER),
            _ => None,
        };
        if let Some(ufunc) = ufunc {
            return call(ufunc, &[args.value(0), x.into()], args).map(Some);
        }
        return operator(name, args.value(0), x.into(), args);
    }
    let Some(name) = op.strip_prefix("m.") else { return Ok(None) };
    Ok(Some(match name {
        "real" => x.real()?.into(),
        "imag" => x.imag()?.into(),
        "conjugate" | "conj" => result(x.conjugate()?, args),
        "iscontiguous" => Outcome::Value(x.iscontiguous().into()),
        "__float__" => Outcome::Value(x.to_f64()?.into()),
        "__int__" => Outcome::Value(x.to_i64()?.into()),
        "compress" => {
            let opts = MaCompressOpts { out: out(args), ..Default::default() };
            x.compress_with(args.value(0), args.axis(1), &opts)?.into()
        }
        "argpartition" => {
            let kth = nested(&args.arg(0).value());
            x.argpartition_with(kth, axis_or(args, 1, -1), &partition_opts(args))?.into()
        }
        "clip" => {
            let given = |i, name| match bound(args, i, name) {
                MaBound::Missing => MaBound::None,
                bound => bound,
            };
            result(x.clip_with(given(0, "min"), given(1, "max"), &ufunc_opts(args))?, args)
        }
        name => return method(name, Subject::Method(x), args),
    }))
}

fn make(op: &str, args: &Args) -> Result<Option<Outcome>> {
    if let Some(name) = op.strip_prefix("np.") {
        let ufunc = table::ALL.iter().find(|u| u.name() == name).expect("a ufunc of the table");
        let inputs: Vec<MaArg> = (0..args.items.len()).map(|i| args.value(i)).collect();
        return call(ufunc, &inputs, args).map(Some);
    }
    if let Some(name) = op.strip_prefix("e.") {
        return extras::extra(name, args);
    }
    let Some(name) = op.strip_prefix("f.") else { return Ok(None) };
    if name == "fromfunction" {
        // The function is always the same here.
        let opts = FromFunctionOpts {
            dtype: args.dtype(usize::MAX).unwrap_or(rustynumpy_core::DType::F64),
            ..Default::default()
        };
        let sum = |p: &[NdArray]| rustynumpy_core::umath::add(&p[0], &p[1]);
        return Ok(Some(fromfunction_with(sum, args.arg(0).shape(), &opts)?.into()));
    }
    if let Some(out) = elementwise(name, args)? {
        return Ok(Some(out));
    }
    if let Some(out) = function(name, args)? {
        return Ok(Some(out));
    }
    if args.items.is_empty() {
        return Ok(None);
    }
    method(name, Subject::Function(args.value(0)), &after_first(args))
}

/// The steps of this module, for [`run_with`](crate::scenario::run_with).
pub fn step(op: &str, regs: &mut Registers, target: &Arg, args: &Args) -> Option<Result<Outcome>> {
    let mut done = make(op, args).transpose();
    if done.is_none() {
        // Functions that change their first argument.
        if let "f.put" | "f.putmask" = op {
            let (_, name) = special(&args.arg(0).value()).map(|(k, v)| (k, text(v)))?;
            let x = regs.get_mut(&name)?;
            let done = match op {
                "f.put" => put_mode(x, args.value(1), args.value(2), mode(args)),
                _ => putmask(x, args.value(1), args.value(2)),
            };
            return Some(done.map(Outcome::from));
        }
        let Some(x) = regs.get_mut(&target.clone().str()) else {
            return Some(Ok(Outcome::Value("no register".into())));
        };
        done = match change(op, x, args) {
            Some(done) => Some(done.map(Outcome::from)),
            None => read(op, x, args).transpose(),
        };
    }
    if let Some(name) = out_name(args) {
        match &done {
            // These return another array.
            _ if op.ends_with("compress") || op.ends_with("trace") => {}
            Some(Ok(Outcome::Array(a))) => {
                regs.insert(name, a.clone());
            }
            // The mask of the result, which is masked. There is no handle that could have the new mask of `out`.
            Some(Ok(Outcome::Value(Value::Str(_))))
                if op.ends_with("take") && regs[&name].mask().is_nomask() =>
            {
                regs.get_mut(&name)?.set_mask(true).unwrap();
            }
            _ => {}
        }
    }

    done
}
