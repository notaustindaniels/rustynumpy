//! Reshaping and rearranging axes (`tools/golden/gen_array_shape.py`).

use rustynumpy_core::array::{self, ReshapeOpts, ndenumerate, ndindex};
use rustynumpy_core::{NdArray, Result};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use super::{flagged, with_flags};

/// Reshape as NumPy's methods do it, which take the target as a list.
fn reshape(case: &Case) -> Result<Value> {
    let opts = ReshapeOpts {
        order: case.kwarg("order").order(),
        copy: case.kwarg("copy").opt(Arg::bool),
        ..Default::default()
    };
    flagged(case.arg(0).array().reshape_with(case.arg(1).isizes(), &opts))
}

fn resize_shared(case: &Case) -> Result<Value> {
    let source = case.arg(0).array();
    let (shape, refcheck) = (case.arg(1).isizes(), case.arg(2).bool());
    let mut a = source.copy()?;
    let mut other = None;
    match case.arg(3).str().as_str() {
        "view" => other = Some(a.view()),
        "handle" => {
            // The other name of a Python object is resized as well.
            let handle = a.clone();
            a.resize_in_place(shape, refcheck)?;
            assert_eq!(handle.to_vec::<i64>()?, source.to_vec::<i64>()?);
            return Ok((with_flags(a.clone()), a).into());
        }
        "of view" => a = a.view(),
        "read-only" => a.set_writeable(false)?,
        how => panic!("{how}"),
    }
    a.resize_in_place(shape, refcheck)?;
    Ok((with_flags(a), other).into())
}

#[test]
fn shapes() {
    golden!("array_shape").layout().run(|case| {
        let a = || case.arg(0).array();
        let int = |i: usize| case.arg(i).isize();
        let mut own: NdArray;
        match case.op() {
            "reshape" => reshape(case),
            "set_shape" => {
                own = a();
                own = own.view();
                own.set_shape(case.arg(1).isizes())?;
                Ok(with_flags(own))
            }
            "set_strides" => {
                own = a().view();
                own.set_strides(&case.arg(1).isizes())?;
                Ok(with_flags(own))
            }
            "resize" => {
                own = a().copy_order(rustynumpy_core::Order::K)?;
                own.resize_in_place(case.arg(1).isizes(), case.arg(2).bool())?;
                Ok(with_flags(own))
            }
            "resize_shared" => resize_shared(case),
            "resize_view" => {
                own = a();
                own.resize_in_place(case.arg(1).isizes(), true)?;
                Ok(().into())
            }
            "ravel" => flagged(a().ravel_order(case.kwarg("order").order())),
            "flatten" => flagged(a().flatten_order(case.kwarg("order").order())),
            "transpose" => flagged(a().transpose(case.arg(1).axis())),
            "t" => Ok(with_flags(a().t())),
            "mT" => flagged(a().m_t()),
            "matrix_transpose" => flagged(array::matrix_transpose(&a())),
            "swapaxes" => flagged(array::swapaxes(&a(), int(1), int(2))),
            "rollaxis" => flagged(array::rollaxis(&a(), int(1), int(2))),
            "moveaxis" => flagged(array::moveaxis(&a(), case.arg(1).axis(), case.arg(2).axis())),
            "squeeze" => flagged(array::squeeze(&a(), case.arg(1).axis())),
            "expand_dims" => flagged(array::expand_dims(&a(), case.arg(1).axis())),
            "atleast_1d" => Ok(with_flags(array::atleast_1d(&a()))),
            "atleast_2d" => Ok(with_flags(array::atleast_2d(&a()))),
            "atleast_3d" => Ok(with_flags(array::atleast_3d(&a()))),
            "size" => array::size(&a(), case.arg(1).axis()).map(Value::from),
            "ndim" => Ok(array::ndim(&a()).into()),
            "shape" => Ok(array::shape(&a()).into()),
            "ndindex" => Ok(ndindex(case.arg(0).shape()).collect::<Vec<_>>().into()),
            "ndenumerate" => ndenumerate(&a())
                .map(|(i, v)| Ok(Value::from((i, v?))))
                .collect::<Result<Vec<_>>>()
                .map(Value::from),
            "normalize_axis_index" => {
                let prefix = case.arg(2).opt_str();
                array::normalize_axis_index(int(0), case.arg(1).usize(), prefix.as_deref())
                    .map(Value::from)
            }
            "normalize_axis_tuple" => {
                let (axes, name) = (case.arg(0).isizes(), case.arg(2).opt_str());
                let ndim = case.arg(1).usize();
                array::normalize_axis_tuple(&axes, ndim, name.as_deref(), case.arg(3).bool())
                    .map(Value::from)
            }
            "iterable" => Ok(array::iterable(&a()).into()),
            other => unknown(other),
        }
    });
}
