//! `np.datetime64(object, unit)` and `np.timedelta64(object, unit)`.

use rustynumpy_core::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::datetime::calendar::DateTimeFields;
use rustynumpy_core::datetime::convert::{TimeSource, to_datetime, to_timedelta};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::scalar::Scalar;
use rustynumpy_testkit::{Value, golden};

use crate::functions;

#[test]
#[cfg_attr(miri, ignore)]
fn scalars_of_objects() {
    golden!("times_scalars").run(|case| {
        let source = match case.arg(0).value() {
            Value::Date([year, month, day]) => {
                TimeSource::Date(DateTimeFields::from_date(year, month as i32, day as i32)?)
            }
            Value::DateTime(v) => {
                let [month, day, hour, minute, second, us] =
                    std::array::from_fn(|i| v[i + 1] as i32);
                TimeSource::PyDateTime(DateTimeFields::from_datetime(
                    v[0], month, day, hour, minute, second, us,
                )?)
            }
            Value::TimeDelta([days, seconds, us]) => {
                TimeSource::PyTimeDelta { days, seconds: seconds as i32, microseconds: us as i32 }
            }
            Value::Tuple(_) | Value::List(_) => TimeSource::Other,
            _ => functions::source(case.arg(0))?,
        };
        let is_timedelta = case.op() == "timedelta64";
        let kind = if is_timedelta { "m8" } else { "M8" };
        let meta = case.opt_arg(1).map(|unit| match &unit.str()[..] {
            "generic" => DType::from_text(kind, false).unwrap().datetime_meta(),
            unit => DType::from_text(&format!("{kind}[{unit}]"), false).unwrap().datetime_meta(),
        });
        let scalar = if is_timedelta {
            let (value, meta) = to_timedelta(&source, meta, Casting::SameKind)?;
            Scalar::TimeDelta(value, meta)
        } else {
            let (value, meta) = to_datetime(&source, meta, Casting::SameKind)?;
            Scalar::DateTime(value, meta)
        };
        Ok(NdArray::from_scalar(&scalar).into())
    });
}
