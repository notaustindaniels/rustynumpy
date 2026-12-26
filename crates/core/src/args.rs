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
///
/// There is no `Default`: NumPy's default differs from function to function
/// (`C` for `ndarray.copy`, `K` for `np.copy` and `astype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Order {
    /// Row-major.
    C,
    /// Column-major.
    F,
    /// Fortran order if the input is Fortran (and not C) contiguous, else C.
    A,
    /// Keep the layout of the input as closely as possible.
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

/// Which conversions the caller permits (`casting=`).
///
/// Deliberately not ordered: `SameValue` is not a level between the others. Use
/// [`Casting::allows`] to test what a conversion needs against it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Casting {
    No,
    Equiv,
    Safe,
    SameKind,
    Unsafe,
    /// Any conversion between numbers, but every value must survive it. Only
    /// `astype` accepts this.
    SameValue,
}

impl Casting {
    /// NumPy's spelling, e.g. `same_kind`.
    pub fn as_str(self) -> &'static str {
        match self {
            Casting::No => "no",
            Casting::Equiv => "equiv",
            Casting::Safe => "safe",
            Casting::SameKind => "same_kind",
            Casting::Unsafe => "unsafe",
            Casting::SameValue => "same_value",
        }
    }

    /// Error for functions other than `astype`, which do not know `same_value`.
    pub fn reject_same_value(self) -> Result<()> {
        match self {
            Casting::SameValue => Err(Error::value(
                "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' (got 'same_value')",
            )),
            _ => Ok(()),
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
            "unsafe" => Casting::Unsafe,
            "same_value" => Casting::SameValue,
            _ => {
                return Err(Error::value(format!(
                    "casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe', 'same_value' (got '{s}')"
                )));
            }
        })
    }
}

/// Axis selection (`axis=`).
///
/// `None` means "all axes" (or "ravel first", depending on the function).
/// Functions take `impl Into<Axis>`, so `a.sum(None)`, `a.sum(0)`, `a.sum(-1)`,
/// `a.sum([0, 2])`, `a.sum((0, -1))` and `a.sum(())` all work.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Axis {
    #[default]
    None,
    One(isize),
    Many(SmallVec<[isize; 4]>),
}

impl Axis {
    /// Normalised list of axes in the given order; `None` gives every axis.
    /// The rules and messages are those of `normalize_axis_tuple`, which NumPy
    /// uses in functions written in Python.
    pub fn resolve(&self, ndim: usize) -> Result<SmallVec<[usize; 4]>> {
        match self {
            Axis::None => Ok((0..ndim).collect()),
            Axis::One(a) => Ok(SmallVec::from_slice(&[normalize_axis_index(*a, ndim, None)?])),
            Axis::Many(v) => normalize_axis_tuple(v, ndim, None, false),
        }
    }

    /// Axes to reduce over, in increasing order: `PyArray_ConvertMultiAxis`,
    /// used by `ufunc.reduce` and everything built on it. A 0-d array accepts
    /// axis 0 and -1 (and then has nothing to reduce).
    pub fn resolve_reduce(&self, ndim: usize) -> Result<SmallVec<[usize; 4]>> {
        match self {
            Axis::One(0 | -1) if ndim == 0 => Ok(SmallVec::new()),
            Axis::Many(v) => {
                let mut out: SmallVec<[usize; 4]> = SmallVec::with_capacity(v.len());
                for &a in v {
                    let ax = normalize_axis_index(a, ndim, None)?;
                    if out.contains(&ax) {
                        return Err(Error::value("duplicate value in 'axis'"));
                    }
                    out.push(ax);
                }
                out.sort_unstable();
                Ok(out)
            }
            _ => self.resolve(ndim),
        }
    }

    /// The one axis of a function that takes a single integer (not `None`).
    pub fn single(&self, ndim: usize) -> Result<usize> {
        match self {
            Axis::One(a) => normalize_axis_index(*a, ndim, None),
            Axis::None => {
                Err(Error::type_("'NoneType' object cannot be interpreted as an integer"))
            }
            Axis::Many(_) => {
                Err(Error::type_("'tuple' object cannot be interpreted as an integer"))
            }
        }
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Axis::None)
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A signed count or axis given as a plain Rust integer.
///
/// Sealed: exactly `i32` (the type of an unsuffixed literal), `i64`, `isize` and
/// `usize`. Another type would make literals ambiguous in every caller.
pub trait SignedArg: sealed::Sealed + Copy {
    fn to_isize(self) -> isize;
}
macro_rules! signed_arg {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl SignedArg for $t {
            #[inline]
            fn to_isize(self) -> isize {
                isize::try_from(self).unwrap_or(isize::MAX)
            }
        }
        impl From<$t> for Axis {
            fn from(v: $t) -> Self {
                Axis::One(v.to_isize())
            }
        }
        impl IntoNewShape for $t {
            fn into_new_shape(self) -> NewShape {
                NewShape::from_slice(&[self.to_isize()])
            }
        }
    )*};
}
signed_arg!(i32, i64, isize, usize);

/// Target of a reshape: one entry per new axis, at most one of them `-1`.
pub type NewShape = SmallVec<[isize; 4]>;

/// Anything accepted as a `reshape` target, where one entry may be `-1`.
///
/// Closed list: integers ([`SignedArg`]), arrays, slices and vectors of them,
/// tuples that may mix integer types, `()` and shapes.
pub trait IntoNewShape {
    fn into_new_shape(self) -> NewShape;
}

/// Anything accepted as the shape of a new array.
///
/// Closed list: `usize`, arrays, slices, vectors and tuples of `usize`, `()`.
pub trait IntoShape {
    fn into_shape(self) -> Dims;
}

impl From<()> for Axis {
    /// The empty tuple: no axes at all.
    fn from(_: ()) -> Self {
        Axis::Many(SmallVec::new())
    }
}
// The only `Option`: a second one would make a literal `None` ambiguous.
impl From<Option<isize>> for Axis {
    fn from(v: Option<isize>) -> Self {
        v.map_or(Axis::None, Axis::One)
    }
}
impl From<&Axis> for Axis {
    fn from(v: &Axis) -> Self {
        v.clone()
    }
}

macro_rules! integer_lists {
    ($([$($generic:tt)*] $t:ty),* $(,)?) => {$(
        impl<$($generic)*> From<$t> for Axis {
            fn from(v: $t) -> Self {
                Axis::Many(v.iter().map(|a| a.to_isize()).collect())
            }
        }
        impl<$($generic)*> IntoNewShape for $t {
            fn into_new_shape(self) -> NewShape {
                self.iter().map(|a| a.to_isize()).collect()
            }
        }
    )*};
}
integer_lists! {
    [T: SignedArg] &[T], [T: SignedArg] Vec<T>, [T: SignedArg] &Vec<T>,
    [T: SignedArg, const N: usize] [T; N], [T: SignedArg, const N: usize] &[T; N],
}
macro_rules! shape_lists {
    ($([$($generic:tt)*] $t:ty),* $(,)?) => {$(
        impl<$($generic)*> IntoShape for $t {
            fn into_shape(self) -> Dims {
                SmallVec::from_slice(&self[..])
            }
        }
    )*};
}
shape_lists! {
    [] &[usize], [] Vec<usize>, [] &Vec<usize>, [] &Dims,
    [const N: usize] [usize; N], [const N: usize] &[usize; N],
}
impl IntoShape for usize {
    fn into_shape(self) -> Dims {
        SmallVec::from_slice(&[self])
    }
}
impl IntoShape for Dims {
    fn into_shape(self) -> Dims {
        self
    }
}
impl IntoShape for () {
    fn into_shape(self) -> Dims {
        SmallVec::new()
    }
}
impl IntoNewShape for () {
    fn into_new_shape(self) -> NewShape {
        SmallVec::new()
    }
}
impl IntoNewShape for &Dims {
    fn into_new_shape(self) -> NewShape {
        self.iter().map(|d| d.to_isize()).collect()
    }
}
impl IntoNewShape for NewShape {
    fn into_new_shape(self) -> NewShape {
        self
    }
}

macro_rules! tuples {
    ($(($($T:ident $U:ident),+))*) => {$(
        impl<$($T: SignedArg),+> From<($($T,)+)> for Axis {
            #[allow(non_snake_case)]
            fn from(($($T,)+): ($($T,)+)) -> Self {
                Axis::Many(SmallVec::from_slice(&[$($T.to_isize()),+]))
            }
        }
        impl<$($T: SignedArg),+> IntoNewShape for ($($T,)+) {
            #[allow(non_snake_case)]
            fn into_new_shape(self) -> NewShape {
                let ($($T,)+) = self;
                SmallVec::from_slice(&[$($T.to_isize()),+])
            }
        }
        impl IntoShape for ($($U,)+) {
            #[allow(non_snake_case)]
            fn into_shape(self) -> Dims {
                let ($($T,)+) = self;
                SmallVec::from_slice(&[$($T),+])
            }
        }
    )*};
}
tuples! {
    (A usize) (A usize, B usize) (A usize, B usize, C usize)
    (A usize, B usize, C usize, D usize) (A usize, B usize, C usize, D usize, E usize)
    (A usize, B usize, C usize, D usize, E usize, F usize)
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

/// Bytes taken by `shape` elements of `itemsize` bytes. As in NumPy, axes of
/// length 0 count as 1 while checking for overflow and make the result 0.
/// Every array, views included, must pass this check.
pub fn checked_nbytes(shape: &[usize], itemsize: usize) -> Result<usize> {
    shape
        .iter()
        .try_fold(itemsize.max(1), |acc, &d| acc.checked_mul(d.max(1)))
        .filter(|&n| n <= isize::MAX as usize)
        .map(|n| if itemsize == 0 || shape.contains(&0) { 0 } else { n })
        .ok_or_else(|| {
            Error::value(
                "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.",
            )
        })
}

/// Dimensions of an array of `shape` whose elements have the dimensions `sub` themselves
/// ([`crate::dtype::DType::array_parts`]).
pub fn with_subarray(shape: &[usize], sub: &[usize]) -> Result<Dims> {
    let mut full = Dims::from_slice(shape);
    full.extend_from_slice(sub);
    if full.len() > MAXDIMS && shape.len() <= MAXDIMS {
        crate::bail!(Value, "number of dimensions must be within [0, {MAXDIMS}]");
    }
    Ok(full)
}

/// C-order (row-major) strides for `shape`, as NumPy fills them for a new array.
/// They mean nothing if the shape does not pass [`checked_nbytes`].
pub fn c_strides(shape: &[usize], itemsize: usize) -> Strides {
    let mut st: Strides = SmallVec::from_elem(0, shape.len());
    let mut acc = itemsize as isize;
    for i in (0..shape.len()).rev() {
        st[i] = acc;
        // A zero-length axis must not zero the outer strides.
        acc = acc.wrapping_mul(shape[i].max(1) as isize);
    }
    st
}

/// Fortran-order (column-major) strides for `shape`.
pub fn f_strides(shape: &[usize], itemsize: usize) -> Strides {
    let mut st: Strides = SmallVec::from_elem(0, shape.len());
    let mut acc = itemsize as isize;
    for i in 0..shape.len() {
        st[i] = acc;
        acc = acc.wrapping_mul(shape[i].max(1) as isize);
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

/// Format a shape like `str(tuple)` does: `()`, `(3,)`, `(2, 3)`.
pub fn fmt_tuple(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => {
            let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", parts.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axes(a: impl Into<Axis>, ndim: usize) -> Result<Vec<usize>> {
        Ok(a.into().resolve_reduce(ndim)?.to_vec())
    }

    #[test]
    fn axis_accepts_every_spelling() {
        assert_eq!(axes(None, 3).unwrap(), [0, 1, 2]);
        assert_eq!(axes(-1, 3).unwrap(), [2]);
        assert_eq!(axes([-1, 0], 3).unwrap(), [0, 2]);
        assert_eq!(axes((1usize, -3), 3).unwrap(), [0, 1]);
        assert_eq!(axes((), 3).unwrap(), Vec::<usize>::new());
        assert_eq!(axes(vec![1i64], 2).unwrap(), [1]);
        assert_eq!(axes(0, 0).unwrap(), Vec::<usize>::new());
        assert_eq!(axes([0, 0], 2).unwrap_err().message(), "duplicate value in 'axis'");
        assert_eq!(
            axes(2, 2).unwrap_err().message(),
            "axis 2 is out of bounds for array of dimension 2"
        );
        assert!(Axis::from(1).single(2).is_ok() && Axis::None.single(2).is_err());
    }

    #[test]
    fn shapes_accept_every_spelling() {
        assert_eq!((2, 3).into_shape().as_slice(), &[2, 3]);
        assert_eq!(().into_shape().as_slice(), &[] as &[usize]);
        let n = 4usize;
        assert_eq!((n, -1).into_new_shape().as_slice(), &[4, -1]);
        assert_eq!((-1).into_new_shape().as_slice(), &[-1]);
        assert_eq!([2usize, 2].into_new_shape().as_slice(), &[2, 2]);
    }

    #[test]
    fn sizes_are_checked_like_numpy() {
        assert_eq!(checked_nbytes(&[2, 3], 8).unwrap(), 48);
        assert_eq!(checked_nbytes(&[2, 0], 8).unwrap(), 0);
        assert!(checked_nbytes(&[0, 1 << 62, 8], 8).is_err());
        assert!(checked_nbytes(&[1 << 40, 1 << 40], 1).is_err());
    }
}
