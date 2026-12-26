//! Record arrays: `numpy.rec` (`_core/records.py`).
//!
//! A [`RecArray`] is an array of a structured dtype whose elements are [`Record`]s: fields can be
//! taken with [`attr`](RecArray::attr) and nested fields are record arrays again.
//!
//! ```
//! use rustynumpy_lib::rec;
//! let opts = rec::FromrecordsOpts { names: Some("x, y".into()), ..Default::default() };
//! let r = rec::fromrecords_with([(1i64, 2.5), (3, 4.0)], &opts)?;
//! assert_eq!(format!("{:?}", r.attr("y")?.as_array()), "array([2.5, 4. ])");
//! assert_eq!(
//!     format!("{r:?}"),
//!     "rec.array([(1, 2.5), (3, 4. )],\n          dtype=[('x', '<i8'), ('y', '<f8')])"
//! );
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

mod create;
mod format;
mod memory;
mod recarray;
mod record;
#[doc(hidden)]
pub mod values;

pub use create::{
    FromarraysOpts, FromfileOpts, FromrecordsOpts, FromstringOpts, RecOpts, RecSource, array,
    array_from, array_with, fromarrays, fromarrays_with, fromfile, fromfile_from, fromrecords,
    fromrecords_with, fromstring,
};
pub use format::{FieldNames, Format, FormatParserOpts, Formats, find_duplicate, format_parser};
pub use memory::RecShape;
pub use recarray::{FieldKey, RecArray, RecArrayOpts, RecValue};
pub use record::Record;
