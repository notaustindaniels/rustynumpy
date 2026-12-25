//! Small argument types shared by many functions: memory order, casting rule,
//! axis selection and shape conversion.

use std::fmt;
use std::str::FromStr;

use smallvec::SmallVec;

use crate::error::{Error, Result};

/// Maximum number of array dimensions (`NPY_MAXDIMS`).
pub const MAXDIMS: usize = 64;
/// Maximum number of operands of a ufunc or iterator (`NPY_MAXARGS`).
pub const MAXARGS: usize = 64;

/// Dimension list. Up to four dimensions are stored inline.
pub type Dims = SmallVec<[usize; 4]>;
/// Stride list in bytes. Up to four dimensions are stored inline.
pub type Strides = SmallVec<[isize; 4]>;

/// Memory layout request (`order=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Order {
    /// Row-major.
    C,
    /// Column-major.
    F,
    /// Fortran order if the input is Fortran (and not C) contiguous, else C.
    A,
    /// Keep the layout of the input as closely as possible.
    #[default]
    K,
}

impl FromStr for Order {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "C" | "c" => Ok(Order::C),
            "F" | "f" => Ok(Order::F),
            "A" | "a" => Ok(Order::A),
            "K" | "k" => Ok(Order::K),
            _ => {
                Err(Error::value(format!("order must be one of 'C', 'F', 'A', or 'K' (got '{s}')")))
            }
        }
    }
}

/// Which casts are permitted (`casting=`). Ordered from strictest to loosest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Casting {
    No,
    Equiv,
    Safe,
    #[default]
    SameKind,
    /// Like `Unsafe`, but every value must survive the round trip.
    SameValue,
    Unsafe,
}

impl Casting {
    /// NumPy's spelling, e.g. `same_kind`.
    pub fn as_str(self) -> &'static str {
        match self {
            Casting::No => "no",
            Casting::Equiv => "equiv",
            Casting::Safe => "safe",
            Casting::SameKind => "same_kind",
            Casting::SameValue => "same_value",
            Casting::Unsafe => "unsafe",
        }
    }
}

impl fmt::Display for Casting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Casting {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "no" => Casting::No,
            "equiv" => Casting::Equiv,
            "safe" => Casting::Safe,
            "same_kind" => Casting::SameKind,
            "same_value" => Casting::SameValue,
            "unsafe" => Casting::Unsafe,
            _ => {
                return Err(Error::value(format!(
                    "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe', 'same_value' (got '{s}')"
                )));
            }
        })
    }
}

/// Axis selection for reductions and friends (`axis=`).
///
/// `None` means "all axes" (or "ravel first", depending on the function).
/// Functions take `impl Into<Axis>`, so `a.sum(None)`, `a.sum(0)`,
/// `a.sum(-1)` and `a.sum([0, 2])` all work.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Axis {
    #[default]
    None,
    One(isize),
    Many(SmallVec<[isize; 4]>),
}

impl Axis {
    /// Normalised, sorted-as-given list of axes; `None` gives every axis.
    ///
    /// Fails like NumPy for out-of-range axes and for duplicates.
    pub fn resolve(&self, ndim: usize) -> Result<SmallVec<[usize; 4]>> {
        match self {
            Axis::None => Ok((0..ndim).collect()),
            Axis::One(a) => Ok(SmallVec::from_slice(&[normalize_axis_index(*a, ndim, None)?])),
            Axis::Many(v) => normalize_axis_tuple(v, ndim, None, false),
        }
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Axis::None)
    }
}

impl From<isize> for Axis {
    fn from(v: isize) -> Self {
        Axis::One(v)
    }
}
impl From<i32> for Axis {
    fn from(v: i32) -> Self {
        Axis::One(v as isize)
    }
}
impl From<i64> for Axis {
    fn from(v: i64) -> Self {
        Axis::One(v as isize)
    }
}
impl From<usize> for Axis {
    fn from(v: usize) -> Self {
        Axis::One(v as isize)
    }
}
impl From<Option<isize>> for Axis {
    fn from(v: Option<isize>) -> Self {
        v.map_or(Axis::None, Axis::One)
    }
}
impl From<&[isize]> for Axis {
    fn from(v: &[isize]) -> Self {
        Axis::Many(SmallVec::from_slice(v))
    }
}
impl From<Vec<isize>> for Axis {
    fn from(v: Vec<isize>) -> Self {
        Axis::Many(SmallVec::from_vec(v))
    }
}
impl<const N: usize> From<[isize; N]> for Axis {
    fn from(v: [isize; N]) -> Self {
        Axis::Many(SmallVec::from_slice(&v))
    }
}

/// `numpy.lib.array_utils.normalize_axis_index`.
pub fn normalize_axis_index(axis: isize, ndim: usize, prefix: Option<&str>) -> Result<usize> {
    let n = ndim as isize;
    if axis < -n || axis >= n {
        return Err(Error::axis(axis, ndim, prefix));
    }
    Ok(if axis < 0 { axis + n } else { axis } as usize)
}

/// `numpy.lib.array_utils.normalize_axis_tuple`.
pub fn normalize_axis_tuple(
    axes: &[isize],
    ndim: usize,
    argname: Option<&str>,
    allow_duplicate: bool,
) -> Result<SmallVec<[usize; 4]>> {
    let mut out: SmallVec<[usize; 4]> = SmallVec::with_capacity(axes.len());
    for &a in axes {
        out.push(normalize_axis_index(a, ndim, argname)?);
    }
    if !allow_duplicate {
        for i in 1..out.len() {
            if out[..i].contains(&out[i]) {
                return Err(Error::value(match argname {
                    Some(n) => format!("repeated axis in `{n}` argument"),
                    None => "repeated axis".to_owned(),
                }));
            }
        }
    }
    Ok(out)
}

/// Anything accepted as the shape of a new array.
pub trait IntoShape {
    fn into_shape(self) -> Dims;
}
impl IntoShape for usize {
    fn into_shape(self) -> Dims {
        SmallVec::from_slice(&[self])
    }
}
impl IntoShape for () {
    fn into_shape(self) -> Dims {
        SmallVec::new()
    }
}
impl IntoShape for &[usize] {
    fn into_shape(self) -> Dims {
        SmallVec::from_slice(self)
    }
}
impl IntoShape for Vec<usize> {
    fn into_shape(self) -> Dims {
        SmallVec::from_vec(self)
    }
}
impl IntoShape for Dims {
    fn into_shape(self) -> Dims {
        self
    }
}
impl IntoShape for &Dims {
    fn into_shape(self) -> Dims {
        self.clone()
    }
}
impl<const N: usize> IntoShape for [usize; N] {
    fn into_shape(self) -> Dims {
        SmallVec::from_slice(&self)
    }
}
impl<const N: usize> IntoShape for &[usize; N] {
    fn into_shape(self) -> Dims {
        SmallVec::from_slice(self)
    }
}

/// Anything accepted as a `reshape` target, where one entry may be `-1`.
pub trait IntoNewShape {
    fn into_new_shape(self) -> SmallVec<[isize; 4]>;
}
impl IntoNewShape for isize {
    fn into_new_shape(self) -> SmallVec<[isize; 4]> {
        SmallVec::from_slice(&[self])
    }
}
impl IntoNewShape for () {
    fn into_new_shape(self) -> SmallVec<[isize; 4]> {
        SmallVec::new()
    }
}
impl IntoNewShape for &[isize] {
    fn into_new_shape(self) -> SmallVec<[isize; 4]> {
        SmallVec::from_slice(self)
    }
}
impl IntoNewShape for Vec<isize> {
    fn into_new_shape(self) -> SmallVec<[isize; 4]> {
        SmallVec::from_vec(self)
    }
}
impl<const N: usize> IntoNewShape for [isize; N] {
    fn into_new_shape(self) -> SmallVec<[isize; 4]> {
        SmallVec::from_slice(&self)
    }
}
impl IntoNewShape for &[usize] {
    fn into_new_shape(self) -> SmallVec<[isize; 4]> {
        self.iter().map(|&d| d as isize).collect()
    }
}
impl IntoNewShape for &Dims {
    fn into_new_shape(self) -> SmallVec<[isize; 4]> {
        self.iter().map(|&d| d as isize).collect()
    }
}

/// Number of elements of `shape`, or `None` on overflow.
pub fn checked_size(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .filter(|&n| n <= isize::MAX as usize)
}

/// C-order (row-major) strides for `shape`, as NumPy fills them for a new array.
pub fn c_strides(shape: &[usize], itemsize: usize) -> Strides {
    let mut st: Strides = SmallVec::from_elem(0, shape.len());
    let mut acc = itemsize as isize;
    for i in (0..shape.len()).rev() {
        st[i] = acc;
        // A zero-length axis must not zero the outer strides.
        acc *= shape[i].max(1) as isize;
    }
    st
}

/// Fortran-order (column-major) strides for `shape`.
pub fn f_strides(shape: &[usize], itemsize: usize) -> Strides {
    let mut st: Strides = SmallVec::from_elem(0, shape.len());
    let mut acc = itemsize as isize;
    for i in 0..shape.len() {
        st[i] = acc;
        acc *= shape[i].max(1) as isize;
    }
    st
}

/// Format a shape the way NumPy prints tuples: `()`, `(3,)`, `(2,3)`.
///
/// This is the compact form without a space after the comma used in ufunc and
/// broadcasting messages.
pub fn fmt_shape(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => {
            let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", parts.join(","))
        }
    }
}
