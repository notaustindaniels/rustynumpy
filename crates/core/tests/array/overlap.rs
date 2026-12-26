//! Broadcasting, stride tricks and overlapping memory
//! (`tools/golden/gen_array_overlap.py`).

use rustynumpy_core::args::Dims;
use rustynumpy_core::array::overlap::{
    Overlap, Term, diophantine_simplify, offset_bounds, solve_diophantine,
    solve_may_have_internal_overlap,
};
use rustynumpy_core::array::stride_tricks::{
    AsStridedOpts, SlidingWindowOpts, as_strided_with, sliding_window_view_with,
};
use rustynumpy_core::array::{broadcast_arrays, broadcast_shapes, may_share_memory, shares_memory};
use rustynumpy_core::error::{Error, ErrorKind};
use rustynumpy_core::{DType, NdArray, Result};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use super::{flagged, with_flags};

fn dims(shape: &Dims) -> Value {
    shape.clone().into()
}

fn shapes(case: &Case) -> Vec<Vec<usize>> {
    case.args().into_iter().map(Arg::shape).collect()
}

fn write_broadcast(case: &Case) -> Result<Value> {
    let other = NdArray::zeros(case.arg(1).shape(), DType::F64)?;
    let mut r = broadcast_arrays(&[case.arg(0).array(), other])?.remove(0);
    match case.arg(2).str().as_str() {
        "view first" => {
            r.view().fill(1i64)?;
            r.fill(2i64)?;
        }
        "twice" => {
            r.fill(1i64)?;
            r.fill(2i64)?;
        }
        "view later" => {
            r.fill(1i64)?;
            r.view().fill(2i64)?;
        }
        "transposed" => r.t().fill(1i64)?,
        "allowed" => {
            r.set_writeable(true)?;
            r.fill(1i64)?;
        }
        how => panic!("{how}"),
    }
    Ok(i64::from(r.flags().num()).into())
}

fn internal_overlap(case: &Case) -> Result<Value> {
    let max_work = case.kwarg_or("max_work", -1, Arg::isize);
    match solve_may_have_internal_overlap(&case.arg(0).array(), max_work) {
        Overlap::No => Ok(false.into()),
        Overlap::Yes => Ok(true.into()),
        Overlap::TooHard => Err(Error::new(ErrorKind::Value, "Exceeded max_work")),
        Overlap::Overflow => {
            Err(Error::new(ErrorKind::Overflow, "Integer overflow in computing overlap"))
        }
        Overlap::Invalid => Err(Error::new(ErrorKind::Runtime, "Error in computing overlap")),
    }
}

/// The helper of NumPy's own tests.
fn diophantine(case: &Case) -> Result<Value> {
    let ints = |i: usize| case.arg(i).items().into_iter().map(Arg::i64).collect::<Vec<_>>();
    let mut terms: smallvec::SmallVec<[Term; 8]> =
        ints(0).into_iter().zip(ints(1)).map(|(a, ub)| Term { a, ub }).collect();
    let (b, max_work) = (case.arg(2).i64(), case.arg(3).isize());
    let (simplify, nontrivial) = (case.arg(4).isize() != 0, case.arg(5).isize() != 0);
    let simplified =
        if simplify && !nontrivial { diophantine_simplify(&mut terms, b) } else { Ok(()) };
    let mut x = vec![0; terms.len()];
    let result = match simplified {
        Ok(()) => solve_diophantine(&terms, b, max_work, nontrivial, &mut x),
        Err(e) => e,
    };
    match result {
        Overlap::Yes => Ok(Value::Tuple(x.into_iter().map(Value::from).collect())),
        Overlap::No => Ok(().into()),
        Overlap::Invalid => Err(Error::new(ErrorKind::Value, "Invalid arguments")),
        Overlap::Overflow => Err(Error::new(ErrorKind::Overflow, "Integer overflow")),
        Overlap::TooHard => Err(Error::new(ErrorKind::Runtime, "Too much work done")),
    }
}

fn far_apart(case: &Case) -> Result<Value> {
    let block = NdArray::zeros(case.arg(1).usize(), DType::U8)?;
    let dtype = case.arg(2).dtype();
    let part = |i: usize| -> Result<NdArray> {
        let mut place = case.arg(i).items().into_iter();
        let mut next = || place.next().expect("offset, shape, strides");
        let (offset, shape, strides) = (next().isize(), next().shape(), next().isizes());
        let item = dtype.itemsize();
        let first = block
            .view_layout(offset, Dims::from_slice(&[item]), [1isize][..].into())?
            .view_dtype(dtype.clone())?;
        first.view_layout(0, shape.into(), strides[..].into())
    };
    let (a, b, max_work) = (part(3)?, part(4)?, Some(case.arg(5).isize()));
    match case.arg(0).str().as_str() {
        "shares_memory" => shares_memory(&a, &b, max_work),
        _ => may_share_memory(&a, &b, max_work),
    }
    .map(Value::from)
}

#[test]
fn overlap() {
    golden!("array_overlap").layout().run(|case| {
        let a = || case.arg(0).array();
        let max_work = || case.opt_kwarg("max_work").map(Arg::isize);
        match case.op() {
            "broadcast_shapes" => broadcast_shapes(&shapes(case)).map(|s| dims(&s)),
            "broadcast" => {
                let shapes = shapes(case);
                let shapes: Vec<&[usize]> = shapes.iter().map(|s| &s[..]).collect();
                rustynumpy_core::array::broadcast(&shapes).map(|s| dims(&s))
            }
            "iterator_shape" => {
                let shapes = shapes(case);
                let shapes: Vec<&[usize]> = shapes.iter().map(|s| &s[..]).collect();
                rustynumpy_core::array::broadcast_operands(&shapes).map(|s| dims(&s))
            }
            "broadcast_to" => flagged(a().broadcast_to(case.arg(1).shape())),
            "broadcast_to_layout" => {
                let r = a().broadcast_to(case.arg(1).shape())?;
                let strides = r.strides().iter().map(|&s| Value::from(s as i64)).collect();
                let Value::Tuple(flags) = with_flags(r.clone()) else { unreachable!() };
                Ok(Value::Tuple(vec![
                    Dims::from_slice(r.shape()).into(),
                    Value::Tuple(strides),
                    flags[1].clone(),
                ]))
            }
            "broadcast_arrays" => {
                let arrays: Vec<NdArray> = case.args().into_iter().map(Arg::array).collect();
                let one = |r: NdArray| {
                    let num = i64::from(r.flags().num());
                    Value::from((r, num))
                };
                Ok(Value::List(broadcast_arrays(&arrays)?.into_iter().map(one).collect()))
            }
            "write_broadcast" => write_broadcast(case),
            "as_strided" => {
                let opts = AsStridedOpts {
                    shape: case.arg(1).opt(|s| s.shape().into()),
                    strides: case.arg(2).opt(|s| s.isizes()[..].into()),
                    writeable: case.arg(3).bool(),
                    ..Default::default()
                };
                flagged(as_strided_with(&a(), &opts))
            }
            "sliding_window_view" => {
                let opts = SlidingWindowOpts {
                    axis: case.arg(2).axis(),
                    writeable: case.arg(3).bool(),
                    ..Default::default()
                };
                flagged(sliding_window_view_with(&a(), case.arg(1).isizes(), &opts))
            }
            "byte_bounds" => {
                let x = a();
                let (lo, hi) = offset_bounds(x.itemsize(), x.shape(), x.strides());
                // NumPy counts one element even if there are none.
                let (start, bounds) =
                    (x.data_ptr() as i64, rustynumpy_core::array::byte_bounds(&x));
                if x.size() > 0 {
                    assert_eq!(bounds.0 as i64 - start, lo as i64);
                    assert_eq!(bounds.1 as i64 - start, hi as i64);
                }
                Ok((bounds.0 as i64 - start, bounds.1 as i64 - start).into())
            }
            "shares_memory" => {
                shares_memory(&a(), &case.arg(1).array(), max_work()).map(Value::from)
            }
            "may_share_memory" => {
                may_share_memory(&a(), &case.arg(1).array(), max_work()).map(Value::from)
            }
            "internal_overlap" => internal_overlap(case),
            "far_apart" => far_apart(case),
            "solve_diophantine" => diophantine(case),
            other => unknown(other),
        }
    });
}
