//! The steps of `tools/golden/ma_extras.py`: the functions of `numpy.ma.extras`.

use rustynumpy_core::create::Nested;
use rustynumpy_core::manip::{GridSlice, JoinOpts, Sections, VanderOpts};
use rustynumpy_core::{Axis, NdArray, Result, Slice, s};
use rustynumpy_ma::extras::*;
use rustynumpy_ma::functions as f;
use rustynumpy_ma::{MaArg, MaskedArray, MaskedValue};
use rustynumpy_testkit::{Arg, Value};

use super::{out, result};
use crate::scenario::{Args, Outcome, array_value, masked_value, result_value, scalar};

/// A result that is part of a list.
fn part(v: &MaskedValue) -> Value {
    match v {
        MaskedValue::Value(a) if a.ndim() > 0 => array_value(a),
        MaskedValue::Array(a) => masked_value(a),
        v => result_value(v),
    }
}

fn slice(s: &Slice) -> Value {
    let part = |v: Option<isize>| v.map(|v| v as i64).into();
    Value::Slice(Box::new([part(s.start), part(s.stop), part(s.step)]))
}

fn slices(v: &[Slice]) -> Value {
    Value::List(v.iter().map(slice).collect())
}

fn list<'a>(v: impl IntoIterator<Item = &'a NdArray>) -> Value {
    Value::List(v.into_iter().map(array_value).collect())
}

/// The entries of the first argument.
fn arrays(args: &Args) -> Vec<MaArg> {
    match args.value(0) {
        MaArg::List(v) | MaArg::Tuple(v) => v,
        MaArg::Nested(Nested::List(v) | Nested::Tuple(v)) => {
            v.into_iter().map(MaArg::Nested).collect()
        }
        v => panic!("{v:?} is no list"),
    }
}

fn lanes(name: &str, table: Vec<MaArg>) -> impl FnMut(&MaskedArray) -> Result<MaArg> {
    let mut table = table.into_iter();
    move |r| {
        Ok(match name {
            "first" => r.i(0)?.into(),
            "second" => r.i(1)?.into(),
            "same" => r.into(),
            "reversed" => r.i(s![..;-1])?.into(),
            "sum" => r.sum(None)?.into(),
            "mean" => r.mean(None)?.into(),
            "outer" => f::outer(r, r)?.into(),
            "greater" => r.gt(1)?.into(),
            "count" => r.count(None)?.into(),
            "data" => r.data().into(),
            "table" => table.next().expect("a result for each call"),
            name => panic!("unknown function {name}"),
        })
    }
}

fn over_axes(name: &str, x: &MaskedValue, axis: isize) -> Result<MaskedValue> {
    match name {
        "sum" => f::sum(x, axis),
        "max" => f::max(x, axis),
        "mean" => f::mean(x, axis),
        "cumsum" => f::cumsum(x, axis),
        "total" => f::sum(x, None),
        "plain" => Ok(MaskedValue::Value(x.data().sum(axis)?)),
        name => panic!("unknown function {name}"),
    }
}

fn item(args: &Args, i: usize) -> MaItem {
    let arg = args.arg(i);
    match arg.value() {
        Value::Str(_) => return MaItem::Directive(arg.str()),
        Value::Tuple(v) if matches!(v.first(), Some(Value::Str(_))) => {
            let v = arg.items();
            let bound = |i: usize| (!v[i].is_none()).then(|| v[i].clone().operand());
            let (start, stop, step) = (bound(1), bound(2), bound(3));
            return GridSlice { start, stop, step }.into();
        }
        _ => {}
    }
    args.value(i).into()
}

fn sections(v: Arg) -> Sections {
    match v.value() {
        Value::Int(_) | Value::NpScalar(_) => v.isize().into(),
        _ => v.isizes().into(),
    }
}

pub fn extra(name: &str, args: &Args) -> Result<Option<Outcome>> {
    let rest = usize::MAX;
    let a = || args.value(0);
    let b = || args.value(1);
    let flag = |i: usize, name: &str, default: bool| {
        args.get(i, name).map_or(default, |v| v.bool())
    };
    let join = || {
        let default = JoinOpts::default();
        let casting = args.get(rest, "casting").map_or(default.casting, |v| v.casting());
        JoinOpts { dtype: args.dtype(rest), casting, ..default }
    };
    let set_opts =
        || MaSetOpts { assume_unique: flag(2, "assume_unique", false), ..Default::default() };
    let isin_opts = || MaIsinOpts {
        assume_unique: flag(2, "assume_unique", false),
        invert: flag(3, "invert", false),
        ..Default::default()
    };
    let rows_opts =
        || MaskRowsOpts { axis: args.get(1, "axis").map(|v| v.axis()), ..Default::default() };
    Ok(Some(match name {
        "count_masked" => scalar(count_masked(a(), args.axis(1))?),
        "masked_all" => {
            masked_all(args.arg(0).shape(), args.dtype(1).unwrap_or(rustynumpy_core::DType::F64))?.into()
        }
        "masked_all_like" => masked_all_like(a())?.into(),
        "atleast_1d" => atleast_1d(a())?.into(),
        "atleast_2d" => atleast_2d(a())?.into(),
        "atleast_3d" => atleast_3d(a())?.into(),
        "vstack" => vstack_with(arrays(args), &join())?.into(),
        "row_stack" => row_stack_with(arrays(args), &join())?.into(),
        "hstack" => hstack_with(arrays(args), &join())?.into(),
        "column_stack" => column_stack(arrays(args))?.into(),
        "dstack" => dstack(arrays(args))?.into(),
        "stack" => {
            let default = MaStackOpts::default();
            let casting = args.get(rest, "casting").map_or(default.casting, |v| v.casting());
            let opts =
                MaStackOpts { out: out(args), dtype: args.dtype(rest), casting, ..default };
            let axis = args.get(1, "axis").map_or(Axis::One(0), |v| v.axis());
            stack_with(arrays(args), axis, &opts)?.into()
        }
        "hsplit" => hsplit(a(), sections(args.arg(1)))?.into(),
        "diagflat" => diagflat(a(), args.get(1, "k").map_or(0, |v| v.isize()))?.into(),
        "apply_along_axis" => {
            let table = (3..args.items.len()).map(|i| args.value(i)).collect();
            let name = args.arg(0).str();
            let lanes = lanes(&name, table);
            apply_along_axis(lanes, args.arg(1).isize(), args.value(2))?.into()
        }
        "apply_over_axes" => {
            let name = args.arg(0).str();
            let axes = args.axis(2);
            let v = apply_over_axes(|x, axis| over_axes(&name, x, axis), b(), axes)?;
            result(v, args)
        }
        "average" => {
            let opts = AverageOpts {
                axis: args.axis(1),
                weights: args.opt_value(2, "weights"),
                returned: args.flag("returned", false),
                keepdims: args.flag("keepdims", false),
                ..Default::default()
            };
            let AverageResult { average, sum_of_weights } = average_with(a(), &opts)?;
            match sum_of_weights {
                Some(sum) => Outcome::Value(Value::List(vec![part(&average), part(&sum)])),
                None => result(average, args),
            }
        }
        "median" => {
            let opts = MaMedianOpts {
                out: out(args),
                overwrite_input: args.flag("overwrite_input", false),
                keepdims: args.flag("keepdims", false),
                ..Default::default()
            };
            result(median_with(a(), args.axis(1), &opts)?, args)
        }
        "compress_nd" => compress_nd(a(), args.axis(1))?.into(),
        "compress_rowcols" => compress_rowcols(a(), args.axis(1))?.into(),
        "compress_rows" => compress_rows(a())?.into(),
        "compress_cols" => compress_cols(a())?.into(),
        "mask_rowcols" => mask_rowcols(a(), args.axis(1))?.into(),
        "mask_rows" => mask_rows_with(a(), &rows_opts())?.into(),
        "mask_cols" => mask_cols_with(a(), &rows_opts())?.into(),
        "ediff1d" => {
            let to_begin = args.opt_value(2, "to_begin");
            let to_end = args.opt_value(1, "to_end");
            ediff1d_with(a(), &MaEdiff1dOpts { to_begin, to_end, ..Default::default() })?.into()
        }
        "unique" => {
            let return_index = flag(1, "return_index", false);
            let return_inverse = flag(2, "return_inverse", false);
            let opts = MaUniqueOpts { return_index, return_inverse, ..Default::default() };
            let found = unique_with(a(), &opts)?;
            if !return_index && !return_inverse {
                return Ok(Some(found.values.into()));
            }
            let mut parts = vec![part(&found.values.into())];
            parts.extend(found.index.iter().chain(&found.inverse).map(array_value));
            Outcome::Value(Value::List(parts))
        }
        "intersect1d" => intersect1d_with(a(), b(), &set_opts())?.into(),
        "setxor1d" => setxor1d_with(a(), b(), &set_opts())?.into(),
        "setdiff1d" => setdiff1d_with(a(), b(), &set_opts())?.into(),
        "union1d" => union1d(a(), b())?.into(),
        "in1d" => result(in1d_with(a(), b(), &isin_opts())?, args),
        "isin" => result(isin_with(a(), b(), &isin_opts())?, args),
        "cov" => {
            let ddof = args.get(5, "ddof").filter(|v| !v.is_none()).map(|v| v.operand());
            let opts = MaCovOpts {
                y: args.opt_value(1, "y"),
                rowvar: flag(2, "rowvar", true),
                bias: flag(3, "bias", false),
                allow_masked: flag(4, "allow_masked", true),
                ddof,
                ..Default::default()
            };
            cov_with(a(), &opts)?.into()
        }
        "corrcoef" => {
            let opts = MaCorrcoefOpts {
                y: args.opt_value(1, "y"),
                rowvar: flag(2, "rowvar", true),
                allow_masked: flag(3, "allow_masked", true),
                ..Default::default()
            };
            corrcoef_with(a(), &opts)?.into()
        }
        "mr_" => mr_(&(0..args.items.len()).map(|i| item(args, i)).collect::<Vec<_>>())?.into(),
        "ndenumerate" => {
            let items = if flag(1, "compressed", true) {
                ndenumerate(a())?
            } else {
                ndenumerate_all(a())?
            };
            let items = items.map(|item| {
                let (index, v) = item?;
                let index = index.iter().map(|&i| (i as i64).into()).collect();
                Ok(Value::List(vec![Value::List(index), part(&v)]))
            });
            Outcome::Value(Value::List(items.collect::<Result<_>>()?))
        }
        "flatnotmasked_edges" => match flatnotmasked_edges(a())? {
            Some(edges) => edges.into(),
            None => ().into(),
        },
        "notmasked_edges" => match notmasked_edges(a(), args.axis(1))? {
            NotMaskedEdges::Flat(Some(edges)) => edges.into(),
            NotMaskedEdges::Flat(None) => ().into(),
            NotMaskedEdges::Axis { first, last } => {
                Outcome::Value(Value::List(vec![list(&first), list(&last)]))
            }
        },
        "flatnotmasked_contiguous" => Outcome::Value(slices(&flatnotmasked_contiguous(a())?)),
        "notmasked_contiguous" => {
            Outcome::Value(match notmasked_contiguous(a(), args.axis(1))? {
                NotMaskedContiguous::Flat(v) => slices(&v),
                NotMaskedContiguous::Axis(v) => {
                    Value::List(v.iter().map(|v| slices(v)).collect())
                }
            })
        }
        "clump_masked" => Outcome::Value(slices(&clump_masked(a())?)),
        "clump_unmasked" => Outcome::Value(slices(&clump_unmasked(a())?)),
        "vander" => {
            let n = args.get(1, "n").filter(|v| !v.is_none()).map(|v| v.isize());
            vander_with(a(), &VanderOpts { n, ..Default::default() })?.into()
        }
        _ => return Ok(None),
    }))
}

