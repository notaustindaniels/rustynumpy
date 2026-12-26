//! `mr_`: the class `MAxisConcatenator` (`ma/extras.py`).

use std::ops::Range;

use rustynumpy_core::create::{ArrayOpts, IntoArray, Nested, array_with as plain_array_with};
use rustynumpy_core::dtype::{ResultArg, result_type};
use rustynumpy_core::manip::{AxisConcatenator, GridSlice, as_matrix};
use rustynumpy_core::{NdArray, Result, bail};

use crate::array::{MaArrayOpts, array_with};
use crate::functions::concatenate;
use crate::{MaArg, MaskedArray, MaskedConstant, MaskedValue};

/// One entry between the brackets of `np.ma.mr_[...]`.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant, reason = "arguments live as long as one call")]
pub enum MaItem {
    /// Text that changes how the other entries are joined. It must come first.
    Directive(String),
    /// The numbers of a slice.
    Slice(Box<GridSlice>),
    /// A number, an array or a masked array. Numbers without a dtype adapt to the other entries.
    Value(MaArg),
}

impl From<&str> for MaItem {
    fn from(text: &str) -> MaItem {
        MaItem::Directive(text.to_owned())
    }
}
impl From<GridSlice> for MaItem {
    fn from(s: GridSlice) -> MaItem {
        MaItem::Slice(Box::new(s))
    }
}
macro_rules! values {
    ($($t:ty),*) => {$(
        impl From<$t> for MaItem {
            fn from(v: $t) -> MaItem { MaItem::Value(v.into()) }
        }
    )*};
}
values!(
    MaArg, MaskedArray, &MaskedArray, MaskedConstant, MaskedValue, NdArray, &NdArray, bool, i32,
    i64, isize, usize, f32, f64
);
impl<T: IntoArray, const N: usize> From<[T; N]> for MaItem {
    fn from(v: [T; N]) -> MaItem {
        MaItem::Value(v.into())
    }
}
macro_rules! ranges {
    ($($t:ty),*) => {$(
        impl From<Range<$t>> for MaItem {
            fn from(r: Range<$t>) -> MaItem { GridSlice::from(r).into() }
        }
    )*};
}
ranges!(i32, i64, isize, usize, f64);

/// Join arrays, numbers and slices along the first axis: `np.ma.mr_[...]`.
///
/// This is [`r_`](rustynumpy_core::manip::r_) for masked arrays, with the same directives. A
/// matrix is a masked array with two dimensions. NumPy refuses a directive alone, with a `MAError`
/// if it is not in a tuple; here it is always the error for no arrays.
///
/// ```
/// use rustynumpy_ma::{MASKED, MaskedArray, extras::mr_};
/// let x = MaskedArray::with_mask([1, 2], [false, true])?;
/// let y = mr_(&[(&x).into(), 0.into(), (5..7).into()])?;
/// assert_eq!(y.filled(-1)?.to_vec::<i64>()?, [1, -1, 0, 5, 6]);
/// assert_eq!(mr_(&["0,2".into(), (&x).into(), (&x).into()])?.shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn mr_(key: &[MaItem]) -> Result<MaskedArray> {
    let mut settings = AxisConcatenator::ROWS.settings();
    let mut is_column = false;
    let mut parts: Vec<MaArg> = Vec::with_capacity(key.len());
    let mut types: Vec<ResultArg> = Vec::with_capacity(key.len());
    for (k, item) in key.iter().enumerate() {
        let array: MaArg = match item {
            MaItem::Directive(text) => {
                if k != 0 {
                    bail!(Value, "special directives must be the first entry.");
                }
                is_column = settings.apply(text)?;
                continue;
            }
            MaItem::Slice(s) => settings.numbers(s)?.into(),
            MaItem::Value(MaArg::Nested(v)) if is_number(v) => {
                let v = MaArg::Nested(v.clone());
                types.push(v.to_operand()?.into());
                parts.push(v);
                continue;
            }
            MaItem::Value(v) => match v.as_masked_array() {
                Some(a) => a.map(|a| settings.expanded(a))?.into(),
                None => {
                    if matches!(v, MaArg::List(_) | MaArg::Tuple(_)) {
                        // NumPy converts a list once to count its dimensions, with all warnings.
                        v.to_ndarray()?;
                    }
                    settings.expanded(&v.to_ndarray()?)?.into()
                }
            },
        };
        types.push(array.to_ndarray()?.dtype().into());
        parts.push(array);
    }
    let mut arrays: Vec<MaArg> = Vec::with_capacity(parts.len());
    if !parts.is_empty() {
        let dtype = result_type(types)?;
        let ndmin = settings.ndmin()?;
        let opts = ArrayOpts { dtype: Some(dtype.clone()), copy: None, ndmin, ..Default::default() };
        for part in parts {
            arrays.push(match part {
                MaArg::Array(a) => {
                    let a = if *a.dtype() == dtype { a } else { a.astype(&dtype)? };
                    a.map(|a| {
                        let opts = ArrayOpts { copy: None, ndmin, ..Default::default() };
                        plain_array_with(a, &opts)
                    })?
                    .into()
                }
                part => part.to_ndarray_with(&opts)?.into(),
            });
        }
    }
    let joined = concatenate(arrays, settings.axis()?)?;
    if !settings.matrix {
        return Ok(joined);
    }
    let opts = MaArrayOpts { mask: joined.mask().clone().into(), ..Default::default() };
    let matrix = array_with(as_matrix(joined.data())?, &opts)?;
    if joined.ndim() == 1 && is_column { matrix.t() } else { Ok(matrix) }
}

/// Is the type of the value one of `ScalarType`?
fn is_number(v: &Nested) -> bool {
    match v {
        Nested::Int(_) => true,
        Nested::Values(a) | Nested::Scalars(a) => a.ndim() == 0,
        _ => false,
    }
}
