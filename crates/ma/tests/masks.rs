//! Functions on masks, and fill values for dtypes.

mod scenario;

use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::{Operand, Result, Scalar};
use rustynumpy_ma::Mask;
use rustynumpy_ma::array::{
    HasDType, default_fill_value, getdata, maximum_fill_value, minimum_fill_value,
};
use rustynumpy_ma::masks::{
    MakeMaskNoneOpts, MakeMaskOpts, MaskOrOpts, check_mask_axis, flatten_mask, getmask,
    getmaskarray, is_mask, is_masked, make_mask_descr, make_mask_none_with, make_mask_with,
    mask_or_with,
};
use rustynumpy_testkit::{Value, golden, unknown};
use scenario::{mask, mask_value, named_arrays, value};

/// A fill value: a number, text, a scalar, or an array for dtypes with fields or a shape.
fn fill(v: Option<Operand>) -> Result<Value> {
    Ok(match v {
        None => Value::None,
        Some(Operand::Weak(WeakScalar::Int(v))) => v.to_bigint().into(),
        Some(Operand::Weak(WeakScalar::Float(v))) => v.into(),
        Some(Operand::Weak(WeakScalar::Complex(v))) => v.into(),
        Some(Operand::Array(a)) if a.ndim() == 0 && !a.dtype().has_fields() => {
            match a.to_scalar()? {
                Scalar::Bool(v) => v.into(),
                Scalar::Str(v) => Value::Str(v),
                Scalar::Bytes(v) => Value::Bytes(v),
                v => v.into(),
            }
        }
        Some(Operand::Array(a)) => a.into(),
    })
}

#[test]
fn masks() {
    let regs = named_arrays();
    golden!("masks").run(|case| {
        let data = |i: usize| value(&regs, &case.arg(i).value());
        let mask = |i: usize| mask(&regs, &case.arg(i).value());
        let flag = |name: &str, default: bool| case.opt_kwarg(name).map_or(default, |v| v.bool());
        Ok(match case.op() {
            "make_mask_descr" => make_mask_descr(&case.arg(0).dtype())?.into(),
            op @ ("default_fill_value" | "minimum_fill_value" | "maximum_fill_value") => {
                let dtype = match case.arg(0).value() {
                    Value::DType(dtype) => dtype,
                    _ => data(0).dtype_of()?,
                };
                fill(match op {
                    "default_fill_value" => Some(default_fill_value(&dtype)?),
                    "minimum_fill_value" => minimum_fill_value(&dtype)?,
                    _ => maximum_fill_value(&dtype)?,
                })?
            }
            "getmask" => mask_value(&getmask(data(0))),
            "getmaskarray" => getmaskarray(data(0))?.into(),
            "getdata" => getdata(data(0))?.into(),
            "is_mask" => is_mask(mask(0)).into(),
            "is_masked" => is_masked(data(0))?.into(),
            "flatten_mask" => flatten_mask(mask(0))?.into(),
            "make_mask" => {
                let mut opts = MakeMaskOpts {
                    copy: flag("copy", false),
                    shrink: flag("shrink", true),
                    ..Default::default()
                };
                if let Some(dtype) = case.opt_kwarg("dtype") {
                    opts.dtype = dtype.dtype();
                }
                mask_value(&make_mask_with(mask(0), &opts)?)
            }
            "mask_or" => {
                let opts = MaskOrOpts {
                    copy: flag("copy", false),
                    shrink: flag("shrink", true),
                    ..Default::default()
                };
                let second = if case.num_args() == 1 { mask(0) } else { mask(1) };
                mask_value(&mask_or_with(mask(0), second, &opts)?)
            }
            "make_mask_none" => {
                let dtype = (case.num_args() == 2).then(|| case.arg(1).dtype());
                let opts = MakeMaskNoneOpts { dtype, ..Default::default() };
                make_mask_none_with(case.arg(0).shape(), &opts)?.into()
            }
            "check_mask_axis" => {
                let m = Mask::Array(case.arg(0).array());
                let result = check_mask_axis(&m, case.arg(1).axis(), flag("keepdims", false))?;
                match result {
                    Mask::Array(a) if a.ndim() == 0 => Value::NpScalar(a),
                    m => mask_value(&m),
                }
            }
            op => return unknown(op),
        })
    });
}
