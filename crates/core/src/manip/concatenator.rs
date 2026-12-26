//! `r_` and `c_`: the class `AxisConcatenator` (`lib/_index_tricks_impl.py`), and what the
//! constructor of `matrix` (`matrixlib/defmatrix.py`) does with their results.

use std::ops::Range;

use num_bigint::BigInt;
use num_traits::ToPrimitive;

use super::grids::arange_length;
use super::{GridSlice, linspace};
use crate::args::Axis;
use crate::array::NdArray;
use crate::create::{ArrayOpts, array_with, concatenate};
use crate::dtype::{ResultArg, result_type};
use crate::error::{Error, Result};
use crate::index::Slice;
use crate::operand::Operand;
use crate::pytext::{parse_int, repr_str};
use crate::{bail, err};

/// One entry between the brackets of `np.r_[...]`.
#[derive(Clone, Debug)]
pub enum Item {
    /// Text that changes how the other entries are joined. It must come first; see [`r_`].
    Directive(String),
    /// The numbers of a slice. With a complex step they are those of
    /// [`linspace`](super::linspace).
    Slice(Box<GridSlice>),
    /// A number. Those without a dtype adapt to the other entries.
    Scalar(Operand),
    Array(NdArray),
}

impl From<&str> for Item {
    fn from(text: &str) -> Item {
        Item::Directive(text.to_owned())
    }
}
impl From<GridSlice> for Item {
    fn from(s: GridSlice) -> Item {
        Item::Slice(Box::new(s))
    }
}
impl From<NdArray> for Item {
    fn from(a: NdArray) -> Item {
        Item::Array(a)
    }
}
impl From<&NdArray> for Item {
    fn from(a: &NdArray) -> Item {
        Item::Array(a.clone())
    }
}
macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl From<$t> for Item {
            fn from(v: $t) -> Item { Item::Scalar(v.into()) }
        }
    )*};
}
numbers!(bool, i32, i64, isize, usize, f32, f64, crate::c64, crate::c128);
macro_rules! ranges {
    ($($t:ty),*) => {$(
        impl From<Range<$t>> for Item {
            fn from(r: Range<$t>) -> Item { GridSlice::from(r).into() }
        }
    )*};
}
ranges!(i32, i64, isize, usize, f64);

/// How [`AxisConcatenator::get`] joins arrays: the settings that the directive can change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxisConcatenator {
    /// Axis along which the arrays are joined.
    pub axis: isize,
    /// Make a matrix of the result: it has two dimensions.
    pub matrix: bool,
    /// All arrays have at least so many dimensions.
    pub ndmin: isize,
    /// The position of the first dimension of arrays that have fewer than `ndmin`
    /// dimensions. The missing ones are put in front with -1, and behind them with 0.
    pub trans1d: isize,
}

impl AxisConcatenator {
    /// The settings of `np.r_`.
    pub const ROWS: AxisConcatenator =
        AxisConcatenator { axis: 0, matrix: false, ndmin: 1, trans1d: -1 };
    /// The settings of `np.c_`.
    pub const COLUMNS: AxisConcatenator =
        AxisConcatenator { axis: -1, matrix: false, ndmin: 2, trans1d: 0 };

    #[doc(hidden)]
    pub fn settings(&self) -> Settings {
        Settings {
            axis: self.axis as i128,
            matrix: self.matrix,
            ndmin: self.ndmin as i128,
            trans1d: self.trans1d as i128,
        }
    }

    /// Join the entries of an index: see [`r_`].
    pub fn get(&self, key: &[Item]) -> Result<NdArray> {
        let mut settings = self.settings();
        let mut is_column = false;
        let mut parts: Vec<Operand> = Vec::with_capacity(key.len());
        let mut types: Vec<ResultArg> = Vec::with_capacity(key.len());
        for (k, item) in key.iter().enumerate() {
            let array = match item {
                Item::Directive(text) => {
                    if k != 0 {
                        bail!(Value, "special directives must be the first entry.");
                    }
                    is_column = settings.apply(text)?;
                    continue;
                }
                Item::Scalar(v) => {
                    parts.push(v.clone());
                    types.push(v.into());
                    continue;
                }
                Item::Slice(s) => settings.numbers(s)?,
                Item::Array(a) => settings.expanded(a)?,
            };
            types.push(array.dtype().into());
            parts.push(array.into());
        }
        let mut arrays = Vec::with_capacity(parts.len());
        if !parts.is_empty() {
            let dtype = result_type(types)?;
            let opts = ArrayOpts {
                dtype: Some(dtype),
                copy: None,
                ndmin: settings.ndmin()?,
                ..Default::default()
            };
            for part in parts {
                arrays.push(array_with(part, &opts)?);
            }
        }
        let joined = concatenate(&arrays, settings.axis()?)?;
        if !settings.matrix {
            return Ok(joined);
        }
        let matrix = as_matrix(&joined)?;
        Ok(if joined.ndim() == 1 && is_column { matrix.t() } else { matrix })
    }
}

/// An [`AxisConcatenator`] at work. Python's integers have any size, and only fail where
/// NumPy hands them to C, so these are what a directive says, or the closest `i128`.
///
/// Masked arrays are joined with these, too.
#[doc(hidden)]
pub struct Settings {
    axis: i128,
    pub matrix: bool,
    ndmin: i128,
    trans1d: i128,
}

impl Settings {
    /// The axis for `concatenate`. The smallest C `int` means there that everything is
    /// flattened.
    pub fn axis(&self) -> Result<Axis> {
        let axis = c_int(self.axis, |_| err!(Value, "integer won't fit into a C int"))?;
        Ok(if axis == i32::MIN as isize { Axis::None } else { axis.into() })
    }

    /// The number of dimensions for `array`.
    pub fn ndmin(&self) -> Result<isize> {
        c_int(self.ndmin, |_| err!(Overflow, "Python int too large to convert to C int"))
    }

    /// The position of a new axis for `swapaxes`.
    fn trans1d(&self) -> Result<isize> {
        c_int(self.trans1d, |v| {
            let what = if v > 0 { "greater than maximum" } else { "less than minimum" };
            err!(Overflow, "signed integer is {what}")
        })
    }

    /// Follow a directive. Is it the one for a column?
    pub fn apply(&mut self, text: &str) -> Result<bool> {
        if text == "r" || text == "c" {
            self.matrix = true;
            return Ok(text == "c");
        }
        let integer = |s: &str| -> Option<i128> {
            let chars: Vec<u32> = s.chars().map(u32::from).collect();
            let v = parse_int(&chars, 10)?;
            let closest = if v < BigInt::ZERO { i128::MIN } else { i128::MAX };
            Some(v.to_i128().unwrap_or(closest))
        };
        if text.contains(',') {
            let items: Vec<&str> = text.split(',').collect();
            let mut numbers = Vec::with_capacity(3);
            for item in &items[..if items.len() == 3 { 3 } else { 2 }] {
                let Some(n) = integer(item) else {
                    let chars: Vec<u32> = text.chars().map(u32::from).collect();
                    bail!(Value, "unknown special directive {}", repr_str(&chars));
                };
                numbers.push(n);
            }
            (self.axis, self.ndmin) = (numbers[0], numbers[1]);
            if let Some(&n) = numbers.get(2) {
                self.trans1d = n;
            }
            return Ok(false);
        }
        let Some(axis) = integer(text) else {
            bail!(Value, "unknown special directive");
        };
        self.axis = axis;
        Ok(false)
    }

    pub fn numbers(&self, s: &GridSlice) -> Result<NdArray> {
        let a = match s.count()? {
            Some((_, n)) => {
                let Some(stop) = s.stop.clone() else { return Err(s.no_end()) };
                linspace(s.first(), stop, arange_length(&n)?)?
            }
            None => s.range()?,
        };
        if self.ndmin <= 1 {
            return Ok(a);
        }
        let a = self.with_ndmin(&a)?;
        if self.trans1d == -1 { Ok(a) } else { a.swapaxes(-1, self.trans1d()?) }
    }

    fn with_ndmin(&self, a: &NdArray) -> Result<NdArray> {
        array_with(a, &ArrayOpts { copy: None, ndmin: self.ndmin()?, ..Default::default() })
    }

    /// `a` with `ndmin` dimensions, the new ones at the place that `trans1d` gives.
    pub fn expanded(&self, a: &NdArray) -> Result<NdArray> {
        let new = self.with_ndmin(a)?;
        // The array exists, so this is a small number.
        let ndmin = self.ndmin()?;
        let missing = ndmin - a.ndim() as isize;
        if self.trans1d == -1 || missing <= 0 {
            return Ok(new);
        }
        // Slices take positions of any size.
        let trans1d = self.trans1d.clamp(isize::MIN as i128, isize::MAX as i128) as isize;
        let place = if trans1d < 0 { trans1d.saturating_add(missing + 1) } else { trans1d };
        let all: Vec<isize> = (0..ndmin).collect();
        let part = |start: Option<isize>, stop: Option<isize>| {
            let (start, _, n) = Slice { start, stop, step: None }.indices(all.len())?;
            Ok::<_, Error>(&all[start as usize..][..n])
        };
        let axes = [
            part(None, Some(place))?,
            part(Some(missing), None)?,
            part(Some(place), Some(missing))?,
        ]
        .concat();
        new.transpose(axes)
    }
}

/// Pass a Python integer to C code. `error` is for those that fit into a `long` only.
fn c_int(v: i128, error: impl FnOnce(i128) -> Error) -> Result<isize> {
    if i64::try_from(v).is_err() {
        return Err(err!(Overflow, "Python int too large to convert to C long"));
    }
    i32::try_from(v).map(|v| v as isize).map_err(|_| error(v))
}

/// The array that `np.matrix(a)` holds: a copy with two dimensions.
#[doc(hidden)]
pub fn as_matrix(a: &NdArray) -> Result<NdArray> {
    let long = |n: &&usize| **n > 1;
    let shape: Vec<usize> = match a.ndim() {
        0..=2 => a.shape().to_vec(),
        _ => a.shape().iter().filter(long).copied().collect(),
    };
    let shape = match shape[..] {
        [] => [1, 1],
        [n] => [1, n],
        [m, n] => [m, n],
        _ => bail!(Value, "shape too large to be a matrix."),
    };
    a.reshape(shape)?.copy()
}

/// Join arrays, numbers and slices along the first axis: `np.r_[...]`.
///
/// A directive in front of them changes that. It consists of up to three integers with
/// commas between them: the axis to join along, the number of dimensions that all entries
/// must have at least, and the position of the first dimension of those that had fewer,
/// which is -1 for the last one. `"r"` and `"c"` make a matrix, in which a
/// one-dimensional result is a row or a column.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::{GridSlice, r_}};
/// let a = r_(&[(1..4).into(), 0.into(), GridSlice::new(-1, 1).points(3).into()])?;
/// assert_eq!(a.to_vec::<f64>()?, [1., 2., 3., 0., -1., 0., 1.]);
/// let row = NdArray::from_vec(vec![1, 2]);
/// assert_eq!(r_(&["0,2".into(), (&row).into(), (&row).into()])?.shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn r_(key: &[Item]) -> Result<NdArray> {
    AxisConcatenator::ROWS.get(key)
}

/// Join arrays along the last axis, and one-dimensional ones as columns: `np.c_[...]`,
/// which is `np.r_["-1,2,0", ...]`.
pub fn c_(key: &[Item]) -> Result<NdArray> {
    AxisConcatenator::COLUMNS.get(key)
}
