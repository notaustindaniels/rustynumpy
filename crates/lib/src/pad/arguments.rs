//! The arguments of `pad` (`_as_pairs` and the checks of `pad` in `lib/_arraypad_impl.py`).

use std::fmt;
use std::str::FromStr;

use rustynumpy_core::array::broadcast_to;
use rustynumpy_core::create::{IntoArray, Nested, asarray};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{DType, Error, NdArray, Result, TypeNum, bail, s};

use crate::statistics::scalars::{any, from_object, integer};

/// What to put around an array (`mode=`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PadMode {
    /// `"constant"`: the numbers of [`PadOpts::constant_values`].
    #[default]
    Constant,
    /// `"edge"`: the elements at the edges.
    Edge,
    /// `"linear_ramp"`: numbers between the edge and [`PadOpts::end_values`].
    LinearRamp,
    /// `"maximum"` of the elements of the lane, or of [`PadOpts::stat_length`] of them.
    Maximum,
    /// `"mean"`
    Mean,
    /// `"median"`
    Median,
    /// `"minimum"`
    Minimum,
    /// `"reflect"`: the elements in reverse, without the one at the edge.
    Reflect,
    /// `"symmetric"`: the elements in reverse, starting with the one at the edge.
    Symmetric,
    /// `"wrap"`: the elements from the other end.
    Wrap,
    /// `"empty"`: arbitrary values, which are zeros here.
    Empty,
}

const ALL: [PadMode; 11] = [
    PadMode::Constant,
    PadMode::Edge,
    PadMode::LinearRamp,
    PadMode::Maximum,
    PadMode::Mean,
    PadMode::Median,
    PadMode::Minimum,
    PadMode::Reflect,
    PadMode::Symmetric,
    PadMode::Wrap,
    PadMode::Empty,
];

impl PadMode {
    /// NumPy's name of the mode.
    pub fn as_str(self) -> &'static str {
        match self {
            PadMode::Constant => "constant",
            PadMode::Edge => "edge",
            PadMode::LinearRamp => "linear_ramp",
            PadMode::Maximum => "maximum",
            PadMode::Mean => "mean",
            PadMode::Median => "median",
            PadMode::Minimum => "minimum",
            PadMode::Reflect => "reflect",
            PadMode::Symmetric => "symmetric",
            PadMode::Wrap => "wrap",
            PadMode::Empty => "empty",
        }
    }
}

impl fmt::Display for PadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PadMode {
    type Err = Error;
    fn from_str(name: &str) -> Result<PadMode> {
        match ALL.into_iter().find(|mode| mode.as_str() == name) {
            Some(mode) => Ok(mode),
            None => bail!(Value, "mode '{name}' is not supported"),
        }
    }
}

/// How the modes `Reflect` and `Symmetric` continue an array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReflectType {
    /// `"even"`: with the elements themselves.
    #[default]
    Even,
    /// `"odd"`: with twice the element at the edge minus the elements.
    Odd,
}

/// NumPy checks for `"odd"` only: everything else means `"even"`.
impl From<&str> for ReflectType {
    fn from(name: &str) -> ReflectType {
        if name == "odd" { ReflectType::Odd } else { ReflectType::Even }
    }
}

/// How many elements to add (`pad_width=`): anything that `np.array` takes, or pairs for some of
/// the axes.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum PadWidth {
    /// Integers that can be broadcast to the shape `(ndim, 2)`.
    Widths(Nested),
    /// Axes with the numbers of elements before and after them. Nothing is added to the others.
    Axes(Vec<(isize, (isize, isize))>),
}

impl<T: IntoArray> From<T> for PadWidth {
    fn from(widths: T) -> PadWidth {
        PadWidth::Widths(widths.into_nested())
    }
}

/// Options of [`pad_with`](super::pad_with). All but the mode have to be `None` if the mode does
/// not use them.
#[derive(Clone, Debug, Default)]
pub struct PadOpts {
    /// What fills the space around the elements.
    pub mode: PadMode,
    /// The numbers for the mode `Constant`: one, a pair for the sides before and after the
    /// elements, or a pair for each axis. The default is 0.
    pub constant_values: Option<NdArray>,
    /// The numbers at the ends for the mode `LinearRamp`, in the same form.
    pub end_values: Option<NdArray>,
    /// How many elements at the edges the modes `Maximum`, `Mean`, `Median` and `Minimum` use,
    /// in the same form. By default they use all.
    pub stat_length: Option<NdArray>,
    /// For the modes `Reflect` and `Symmetric`.
    pub reflect_type: Option<ReflectType>,
    #[doc(hidden)]
    pub __more: (),
}

impl PadOpts {
    /// Refuse options that the mode does not know.
    pub(super) fn check(&self) -> Result<()> {
        use PadMode::*;
        let PadOpts { mode, constant_values, end_values, stat_length, reflect_type, __more: () } =
            self;
        let is_known = |name| match name {
            "constant_values" => matches!(mode, Constant),
            "end_values" => matches!(mode, LinearRamp),
            "stat_length" => matches!(mode, Maximum | Mean | Median | Minimum),
            _ => matches!(mode, Reflect | Symmetric),
        };
        let unsupported: Vec<String> = [
            ("constant_values", constant_values.is_some()),
            ("end_values", end_values.is_some()),
            ("stat_length", stat_length.is_some()),
            ("reflect_type", reflect_type.is_some()),
        ]
        .iter()
        .filter(|(name, is_given)| *is_given && !is_known(*name))
        .map(|(name, _)| format!("'{name}'"))
        .collect();
        if !unsupported.is_empty() {
            let names = unsupported.join(", ");
            bail!(Value, "unsupported keyword arguments for mode '{mode}': {{{names}}}");
        }
        Ok(())
    }
}

/// The number of elements to add before and after each axis.
pub(super) fn pad_widths(widths: PadWidth, ndim: usize) -> Result<Vec<(usize, usize)>> {
    let widths = match widths {
        PadWidth::Widths(widths) => asarray(widths)?,
        PadWidth::Axes(axes) => {
            let mut widths = vec![(0i64, 0i64); ndim];
            for (axis, (before, after)) in axes {
                let axis = if axis < 0 { axis.saturating_add_unsigned(ndim) } else { axis };
                match usize::try_from(axis).ok().and_then(|axis| widths.get_mut(axis)) {
                    Some(width) => *width = (before as i64, after as i64),
                    None => bail!(Index, "list assignment index out of range"),
                }
            }
            asarray(widths)?
        }
    };
    if widths.dtype().kind() != 'i' {
        bail!(Type, "`pad_width` must be of integral type.");
    }
    count_pairs(&widths, ndim)
}

/// The numbers of elements that statistics use, where `None` stands for all.
pub(super) fn lengths(
    lengths: Option<&NdArray>,
    ndim: usize,
) -> Result<Vec<Option<(usize, usize)>>> {
    match lengths {
        None => Ok(vec![None; ndim]),
        Some(lengths) => Ok(count_pairs(lengths, ndim)?.into_iter().map(Some).collect()),
    }
}

/// `_as_pairs(counts, ndim, as_index=True)`
fn count_pairs(counts: &NdArray, ndim: usize) -> Result<Vec<(usize, usize)>> {
    let counts = counts.round(0)?.astype(DType::INTP)?;
    // The minimum of nothing is an error.
    let is_negative = if counts.ndim() < 3 && matches!(counts.size(), 1 | 2) {
        any(&counts.lt(0)?)?
    } else {
        any(&counts.min(None)?.lt(0)?)?
    };
    if is_negative {
        bail!(Value, "index can't contain negative values");
    }
    let counts = match shared_pair(&counts)? {
        Some((before, after)) => {
            vec![(before.item::<i64>()?, after.item::<i64>()?); ndim]
        }
        None => {
            let counts = broadcast_to(&counts, (ndim, 2))?.to_vec::<i64>()?;
            counts.as_chunks().0.iter().map(|&[before, after]| (before, after)).collect()
        }
    };
    Ok(counts.into_iter().map(|(before, after)| (before as usize, after as usize)).collect())
}

/// One number or two for all axes, if `x` has no more.
fn shared_pair(x: &NdArray) -> Result<Option<(NdArray, NdArray)>> {
    if x.ndim() >= 3 {
        return Ok(None);
    }
    let last = match x.size() {
        1 => 0,
        2 if x.shape() != [2, 1] => 1,
        _ => return Ok(None),
    };
    let x = x.ravel()?;
    Ok(Some((x.i(0)?, x.i(last)?)))
}

/// A value to put into an array: it is converted as in `a[...] = value`.
pub(super) type Value = Nested;

/// `_as_pairs(values, ndim)` of the values before and after each axis; zeros by default.
pub(super) fn values(values: Option<&NdArray>, ndim: usize) -> Result<Vec<(Value, Value)>> {
    let values = match values {
        Some(values) => values.clone(),
        None => asarray(0i64)?,
    };
    if let Some((before, after)) = shared_pair(&values)? {
        // Elements of an array keep their dtype.
        let scalar = |a: NdArray| match a.dtype().num() {
            TypeNum::Object => python_value(&a),
            _ => Ok::<_, Error>(a.to_scalar()?.into_nested()),
        };
        return Ok(vec![(scalar(before)?, scalar(after)?); ndim]);
    }
    let values = broadcast_to(&values, (ndim, 2))?;
    (0..ndim as isize)
        .map(|axis| {
            Ok((python_value(&values.i(s![axis, 0])?)?, python_value(&values.i(s![axis, 1])?)?))
        })
        .collect()
}

/// The element of an array as `tolist` returns it: a Python object, if there is a type for it.
fn python_value(a: &NdArray) -> Result<Value> {
    let num = a.dtype().num();
    if num.is_integer() {
        let value = integer(&a.into())?.expect("an integer");
        return Ok(PyInt::from(value).into_nested());
    }
    Ok(match num {
        TypeNum::Half | TypeNum::Float | TypeNum::Double => {
            WeakScalar::Float(a.astype(DType::F64)?.item::<f64>()?).into_nested()
        }
        TypeNum::CFloat | TypeNum::CDouble => {
            WeakScalar::Complex(a.astype(DType::C128)?.item()?).into_nested()
        }
        TypeNum::Bool => a.item::<bool>()?.into_nested(),
        TypeNum::Object => from_object(a.clone())?,
        _ => a.to_scalar()?.into_nested(),
    })
}
