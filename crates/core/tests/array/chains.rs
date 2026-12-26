//! Random sequences of view operations (`tools/golden/gen_array_chains.py`).

use rustynumpy_core::args::Axis;
use rustynumpy_core::array::stride_tricks::{
    AsStridedOpts, SlidingWindowOpts, as_strided_with, sliding_window_view_with,
};
use rustynumpy_core::array::{self, ReshapeOpts, may_share_memory, shares_memory};
use rustynumpy_core::{ArrayFlags, DType, NdArray, Order, Result};
use rustynumpy_testkit::{Arg, golden};

/// One operation; `op(0)` is its name and the others are its arguments.
fn apply<'a>(a: &NdArray, op: impl Fn(usize) -> Arg<'a>) -> Result<NdArray> {
    let shape = || op(1).isizes();
    let unsigned = || op(1).isizes().into_iter().map(|n| n as usize).collect::<Vec<_>>();
    let int = |i: usize| op(i).isize();
    let flag = |i: usize| op(i).opt(Arg::bool);
    match op(0).str().as_str() {
        "reshape" => {
            let opts = ReshapeOpts {
                order: op(2).order(),
                copy: op(3).opt(Arg::bool),
                ..Default::default()
            };
            a.reshape_with(shape(), &opts)
        }
        "ravel" => a.ravel_order(op(1).order()),
        "flatten" => a.flatten_order(op(1).order()),
        "copy" => a.copy_order(op(1).order()),
        "transpose" => a.transpose(Axis::from(shape())),
        "t" => Ok(a.t()),
        "mT" => a.m_t(),
        "moveaxis" => array::moveaxis(a, op(1).axis(), op(2).axis()),
        "swapaxes" => a.swapaxes(int(1), int(2)),
        "rollaxis" => array::rollaxis(a, int(1), int(2)),
        "squeeze" => a.squeeze(op(1).axis()),
        "expand_dims" => array::expand_dims(a, op(1).axis()),
        "atleast_1d" => Ok(array::atleast_1d(a)),
        "atleast_2d" => Ok(array::atleast_2d(a)),
        "atleast_3d" => Ok(array::atleast_3d(a)),
        "view" => a.view_dtype(op(1).dtype()),
        "getfield" => a.getfield(op(1).dtype(), int(2)),
        "field" => a.field_view(&op(1).str()),
        "real" => a.real(),
        "imag" => a.imag(),
        "byteswap" => a.byteswap(false),
        "broadcast_to" => a.broadcast_to(&unsigned()[..]),
        "broadcast_arrays" => {
            let other = NdArray::zeros(&unsigned()[..], DType::F64)?;
            Ok(array::broadcast_arrays(&[a, &other])?.remove(0))
        }
        "as_strided" => {
            let opts = AsStridedOpts {
                shape: op(1).opt(|s| s.shape().into()),
                strides: op(2).opt(|s| s.isizes()[..].into()),
                writeable: op(3).bool(),
                ..Default::default()
            };
            as_strided_with(a, &opts)
        }
        "sliding_window_view" => {
            let opts = SlidingWindowOpts {
                axis: op(2).axis(),
                writeable: op(3).bool(),
                ..Default::default()
            };
            sliding_window_view_with(a, shape(), &opts)
        }
        "resize" => {
            let mut a = a.copy_order(Order::A)?;
            a.resize_in_place(shape(), true)?;
            Ok(a)
        }
        name => {
            let mut v = a.view();
            match name {
                "set_shape" => v.set_shape_unwarned(&shape())?,
                "set_strides" => v.set_strides(&shape())?,
                "set_dtype" => v.set_dtype_unwarned(op(1).dtype())?,
                "setflags" => v.set_flags(flag(1), flag(2), flag(3))?,
                _ => panic!("unknown operation {name}"),
            }
            Ok(v)
        }
    }
}

#[test]
fn chains() {
    // A longer file from the same generator can be replayed by its name.
    let topic = std::env::var("CHAINS").unwrap_or("array_chains".into());
    golden!(&topic).layout().run(|case| {
        let first = case.arg(0).array();
        let mut a = first.clone();
        for step in 0..case.arg(1).items().len() {
            a = apply(&a, |i| case.arg(1).items().swap_remove(step).items().swap_remove(i))?;
        }
        let layout = ArrayFlags::C_CONTIGUOUS | ArrayFlags::F_CONTIGUOUS | ArrayFlags::OWNDATA;
        let flags = if a.itemsize() == 0 { a.flags() - layout } else { a.flags() };
        let num = i64::from(flags.num());
        let shared = (may_share_memory(&first, &a, None)?, shares_memory(&first, &a, None)?);
        Ok((a, num, shared).into())
    });
}
