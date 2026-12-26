//! Arrays of `datetime64` and `timedelta64`: ufunc loops, ranges, text and business
//! days. The calendar arithmetic itself is in [`crate::datetime`].

mod arange;
pub mod busday;
pub mod loops;
mod text;

pub use arange::arange;
pub use text::{TimeZone, datetime_as_string};

use crate::dtype::{DType, DatetimeMeta};
use crate::error::{Error, Result};

/// `numpy.datetime_data(dtype)`: the unit and its multiplier. Python gets the
/// [name](crate::dtype::DatetimeUnit::name) of the unit.
pub fn datetime_data(dtype: &DType) -> Result<DatetimeMeta> {
    dtype
        .datetime_meta()
        .ok_or_else(|| Error::type_("cannot get datetime metadata from non-datetime type"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_of_dtypes() {
        let data = |text| {
            datetime_data(&DType::parse(text).unwrap())
                .map(|meta| (meta.unit.name(), meta.num))
                .map_err(|error| error.message().to_owned())
        };
        assert_eq!(data("M8[25s]"), Ok(("s", 25)));
        assert_eq!(data("m8"), Ok(("generic", 1)));
        assert_eq!(
            data("i8"),
            Err("cannot get datetime metadata from non-datetime type".into())
        );
    }
}
