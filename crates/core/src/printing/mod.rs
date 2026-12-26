//! Text of arrays and numbers: `np.array2string`, `np.array_repr`, `np.set_printoptions`,
//! `np.format_float_positional`, and `str` and `repr` of NumPy's scalars.

mod array;
mod element;
mod float;
mod floating;
mod number;
mod options;
mod python;
mod scalar;
mod wrap;

pub use array::{
    Array2StringOpts, ArrayReprOpts, ArrayStrOpts, array_format, array_repr, array_repr_with,
    array_str, array_str_with, array2string, array2string_with, dtype_is_implied, dtype_short_repr,
};
pub use float::{
    FormatFloatPositionalOpts, FormatFloatScientificOpts, Trim, format_float_positional,
    format_float_positional_with, format_float_scientific, format_float_scientific_with,
};
pub use options::{
    FloatMode, FormatFn, FormatterKey, Formatters, Legacy, OverrideRepr, PrintOptions, PrintOpts,
    Provider, Sign, get_printoptions, printoptions, set_printoptions, set_provider,
};
pub use python::{item_repr, item_str};
pub(crate) use scalar::write_or_error;
pub use scalar::{scalar_format, scalar_repr, scalar_str, scalar_text_at};

pub(crate) use number::{TextKind, write_number};
pub(crate) use options::{legacy_mode, legacy_or_default};
pub(crate) use python::{date_text, datetime_text, timedelta_text};
