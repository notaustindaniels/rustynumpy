//! `split`, `array_split`, `hsplit`, `vsplit` and `dsplit`
//! (`lib/_shape_base_impl.py`).

use super::at_axis;
use crate::args::{Axis, SignedArg};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::index::Slice;

/// How to split an axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sections {
    /// Into so many parts.
    Count(isize),
    /// Before these positions, with the meaning they have in a slice: negative ones
    /// count from the end.
    Indices(Vec<isize>),
}

macro_rules! sections {
    ($($t:ty),*) => {$(
        impl From<$t> for Sections {
            fn from(n: $t) -> Sections { Sections::Count(n.to_isize()) }
        }
        impl<const N: usize> From<[$t; N]> for Sections {
            fn from(v: [$t; N]) -> Sections { v.as_slice().into() }
        }
        impl<const N: usize> From<&[$t; N]> for Sections {
            fn from(v: &[$t; N]) -> Sections { v.as_slice().into() }
        }
        impl From<Vec<$t>> for Sections {
            fn from(v: Vec<$t>) -> Sections { v.as_slice().into() }
        }
        impl From<&[$t]> for Sections {
            fn from(v: &[$t]) -> Sections {
                Sections::Indices(v.iter().map(|n| n.to_isize()).collect())
            }
        }
    )*};
}
sections!(i32, i64, isize, usize);

/// An array of positions, or the number of parts as an array without dimensions.
impl TryFrom<&NdArray> for Sections {
    type Error = Error;
    fn try_from(a: &NdArray) -> Result<Sections> {
        if a.ndim() == 0 {
            return Ok(Sections::Count(a.astype(DType::INTP)?.item::<isize>()?));
        }
        if a.ndim() > 1 {
            bail!(Type, "only integer scalar arrays can be converted to a scalar index");
        }
        if a.size() == 0 {
            return Ok(Sections::Indices(vec![]));
        }
        if !a.dtype().num().is_integer() {
            bail!(Type, "slice indices must be integers or None or have an __index__ method");
        }
        if a.dtype().num().is_unsigned() {
            let clip = |n: u64| isize::try_from(n).unwrap_or(isize::MAX);
            let all = a.astype(DType::U64)?.to_vec::<u64>()?;
            return Ok(Sections::Indices(all.into_iter().map(clip).collect()));
        }
        Ok(Sections::Indices(a.astype(DType::INTP)?.to_vec::<isize>()?))
    }
}

/// `a.shape[axis]`, with the errors of a Python tuple.
fn axis_of(a: &NdArray, axis: impl Into<Axis>) -> Result<usize> {
    let axis = match axis.into() {
        Axis::One(axis) => axis,
        Axis::None => bail!(Type, "tuple indices must be integers or slices, not NoneType"),
        Axis::Many(_) => bail!(Type, "tuple indices must be integers or slices, not tuple"),
    };
    let n = a.ndim() as isize;
    if !(-n..n).contains(&axis) {
        bail!(Index, "tuple index out of range");
    }
    Ok(axis.rem_euclid(n) as usize)
}

/// Views of the parts of `a` along `axis`. If the length is not a multiple of the
/// number of parts, the first ones have one element more.
pub fn array_split(
    a: &NdArray,
    indices_or_sections: impl Into<Sections>,
    axis: impl Into<Axis>,
) -> Result<Vec<NdArray>> {
    let axis = axis_of(a, axis)?;
    parts(a, &indices_or_sections.into(), axis)
}

fn parts(a: &NdArray, sections: &Sections, axis: usize) -> Result<Vec<NdArray>> {
    let total = a.shape()[axis] as isize;
    let part = |start: isize, stop: isize| {
        a.index(&at_axis(axis, Slice { start: Some(start), stop: Some(stop), step: None }))
    };
    match sections {
        Sections::Count(n) => {
            if *n <= 0 {
                bail!(Value, "number sections must be larger than 0.");
            }
            let (each, extras) = (total / n, total % n);
            let start = |i: isize| i * each + i.min(extras);
            let mut parts = Vec::new();
            if parts.try_reserve_exact(*n as usize).is_err() {
                bail!(Memory, "");
            }
            for i in 0..*n {
                parts.push(part(start(i), start(i + 1))?);
            }
            Ok(parts)
        }
        Sections::Indices(indices) => {
            let starts = std::iter::once(0).chain(indices.iter().copied());
            let stops = indices.iter().copied().chain([total]);
            starts.zip(stops).map(|(start, stop)| part(start, stop)).collect()
        }
    }
}

/// Views of equal parts of `a` along `axis`, or of the parts between given positions.
/// Fails if a number of parts does not divide the length.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::split};
/// let a = NdArray::from_vec(vec![1, 2, 3, 4, 5, 6]);
/// assert_eq!(split(&a, 3, 0)?[1].to_vec::<i32>()?, [3, 4]);
/// assert_eq!(split(&a, [1, 5], 0)?[1].to_vec::<i32>()?, [2, 3, 4, 5]);
/// assert!(split(&a, 4, 0).is_err());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn split(
    a: &NdArray,
    indices_or_sections: impl Into<Sections>,
    axis: impl Into<Axis>,
) -> Result<Vec<NdArray>> {
    let sections = indices_or_sections.into();
    let axis = axis_of(a, axis)?;
    if let Sections::Count(n) = sections {
        if n == 0 {
            bail!(ZeroDivision, "integer modulo by zero");
        }
        if (a.shape()[axis] as isize).checked_rem(n).unwrap_or(0) != 0 {
            bail!(Value, "array split does not result in an equal division");
        }
    }
    parts(a, &sections, axis)
}

/// [`split`] along the second axis, or along the only one.
pub fn hsplit(a: &NdArray, indices_or_sections: impl Into<Sections>) -> Result<Vec<NdArray>> {
    if a.ndim() == 0 {
        bail!(Value, "hsplit only works on arrays of 1 or more dimensions");
    }
    split(a, indices_or_sections, if a.ndim() > 1 { 1 } else { 0 })
}

/// [`split`] along the first axis of an array with two or more.
pub fn vsplit(a: &NdArray, indices_or_sections: impl Into<Sections>) -> Result<Vec<NdArray>> {
    if a.ndim() < 2 {
        bail!(Value, "vsplit only works on arrays of 2 or more dimensions");
    }
    split(a, indices_or_sections, 0)
}

/// [`split`] along the third axis.
pub fn dsplit(a: &NdArray, indices_or_sections: impl Into<Sections>) -> Result<Vec<NdArray>> {
    if a.ndim() < 3 {
        bail!(Value, "dsplit only works on arrays of 3 or more dimensions");
    }
    split(a, indices_or_sections, 2)
}
