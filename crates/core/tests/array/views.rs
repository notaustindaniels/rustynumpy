//! Dtype views, fields, parts, byte swapping and flags
//! (`tools/golden/gen_array_views.py`).

use rustynumpy_core::args::Dims;
use rustynumpy_core::array::{self, NdArray, ReshapeOpts, broadcast_arrays};
use rustynumpy_core::{ArrayFlags, DType, Result};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use super::{flagged, with_flags};

/// The first result of broadcasting `a` to `shape`, whose first write is deprecated.
fn warned(a: &NdArray, shape: &[usize]) -> Result<NdArray> {
    let other = NdArray::zeros(Dims::from_slice(shape), DType::F64)?;
    Ok(broadcast_arrays(&[a, &other])?.remove(0))
}

fn describe_flags(a: &NdArray) -> Result<Value> {
    let f = a.flags();
    let contiguity = (Value::from(f.fnc()), f.forc(), f.farray());
    let writing = (f.behaved()?, f.carray()?, f.writeable()?);
    Ok(Value::Tuple(vec![
        f.to_string().into(),
        i64::from(f.num()).into(),
        contiguity.0,
        contiguity.1.into(),
        contiguity.2.into(),
        writing.0.into(),
        writing.1.into(),
        writing.2.into(),
        array::isfortran(a).into(),
    ]))
}

fn set_flags(case: &Case) -> Result<Value> {
    let x = case.arg(0).array();
    let doubled: Vec<usize> = [2].iter().chain(x.shape()).copied().collect();
    let owner;
    let mut a = match case.arg(1).str().as_str() {
        "owner" => x.copy()?,
        "view" => x.copy()?.view(),
        "of read-only" => {
            let mut locked = x.copy()?;
            let mut v = locked.view();
            v.set_writeable(false)?;
            locked.set_writeable(false)?;
            v
        }
        "broadcast" => x.broadcast_to(&doubled[..])?,
        "warned" => warned(&x, &doubled)?,
        "unaligned" => {
            owner = NdArray::zeros(17, DType::U8)?;
            owner
                .view_layout(1, Dims::from_slice(&[16]), [1].as_slice().into())?
                .view_dtype(DType::F64)?
        }
        how => panic!("{how}"),
    };
    let flag = |i: usize| case.arg(i).opt(Arg::bool);
    let before = a.flags().num();
    if let Err(e) = a.set_flags(flag(2), flag(3), flag(4)) {
        let change = i64::from(a.flags().num()) - i64::from(before);
        return Ok((e.message().into_owned(), change).into());
    }
    Ok(("", i64::from(a.flags().num()), i64::from(a.view().flags().num())).into())
}

/// What NumPy returns as a scalar has no flags of its own.
fn flagged_or_scalar(a: Result<NdArray>) -> Result<Value> {
    a.map(|a| if a.ndim() == 0 { (a, None::<i64>).into() } else { with_flags(a) })
}

fn replay(case: &Case) -> Result<Value> {
    let a = || case.arg(0).array();
    match case.op() {
        "view" => flagged_or_scalar(a().view_dtype(case.arg(1).dtype())),
        "getfield" => flagged_or_scalar(a().getfield(case.arg(1).dtype(), case.arg(2).isize())),
        "field" => flagged_or_scalar(a().field_view(&case.arg(1).str())),
        "set_dtype" => {
            let mut v = a().view();
            v.set_dtype(case.arg(1).dtype())?;
            Ok(with_flags(v))
        }
        "real" => flagged_or_scalar(array::real(&a())),
        "imag" => flagged_or_scalar(array::imag(&a())),
        "set_real" => a().set_real(case.arg(1).operand()).map(Value::from),
        "set_imag" => a().set_imag(case.arg(1).operand()).map(Value::from),
        "setfield" => a()
            .setfield(case.arg(1).operand(), case.arg(2).dtype(), case.arg(3).isize())
            .map(Value::from),
        "byteswap" => flagged_or_scalar(a().byteswap(false)),
        "byteswap_inplace" => flagged_or_scalar(a().byteswap(true)),
        "newbyteorder" => flagged_or_scalar(a().newbyteorder(&case.arg(1).str())),
        "flags" => describe_flags(&a()),
        "flag" => a().flags().get(&case.arg(1).str()).map(Value::from),
        "flags_warned" => describe_flags(&warned(&a(), &[2, 6])?),
        "flag_warned" => warned(&a(), &[2, 6])?.flags().get(&case.arg(1).str()).map(Value::from),
        "setflags" => set_flags(case),
        "set_flag" => {
            let mut x = a().copy()?;
            x.set_flag_by_name(&case.arg(1).str(), case.arg(2).bool())?;
            Ok(i64::from(x.flags().num()).into())
        }
        "set_warn" => {
            let mut x = a().copy()?;
            x.set_writeable(case.arg(1).bool())?;
            x.set_warn_on_write(case.arg(2).bool())?;
            Ok(i64::from(x.flags().num()).into())
        }
        "ravel" => flagged(a().ravel_order(case.kwarg("order").order())),
        "flatten" => flagged(a().flatten_order(case.kwarg("order").order())),
        "reshape" => flagged(a().reshape(case.arg(1).isizes())),
        "reshape_copy" => {
            let opts = ReshapeOpts { copy: Some(true), ..Default::default() };
            flagged(a().reshape_with(case.arg(1).isizes(), &opts))
        }
        "resize" => {
            let mut a = a();
            a.resize_in_place(case.arg(1).isizes(), false)?;
            Ok(a.into())
        }
        other => unknown(other),
    }
}

#[test]
fn views() {
    golden!("array_views").layout().run(replay);
}

#[test]
fn views_with_casts() {
    golden!("array_views_casts").layout().run(replay);
}

#[test]
#[ignore = "late: needs F-create"]
fn views_of_strings_without_length() {
    golden!("array_views_unsized").layout().run(replay);
}

#[test]
fn views_with_names() {
    golden!("array_views_names").run(replay);
}

#[test]
#[ignore = "late: needs F-object"]
fn parts_of_objects() {
    golden!("array_objects").layout_if(|case| case.op() != "resize").run(replay);
}

#[test]
fn references() {
    golden!("array_references").run(replay);
}

#[test]
fn flags_of_scalars() {
    assert_eq!(ArrayFlags::SCALAR.num(), 0x107);
}
