//! `flip`, `rot90` (`lib/_function_base_impl.py`), `fliplr`, `flipud`
//! (`lib/_twodim_base_impl.py`) and `roll` (`_core/numeric.py`).

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use smallvec::{SmallVec, smallvec};

use super::range_of;
use crate::args::{Axis, normalize_axis_tuple};
use crate::array::{NdArray, broadcast};
use crate::bail;
use crate::create::{IntoArray, Nested, asarray, empty_like, truncate, weak_from_scalar};
use crate::dtype::DType;
use crate::error::Result;
use crate::index::{Index, Slice};
use crate::object::runtime;
use crate::operand::WeakScalar;
use crate::pyint::PyInt;
use crate::pytext::{parse_int, repr_bytes, repr_str};
use crate::scalar::Scalar;
use crate::warnings::{Category, warn};

const REVERSED: Slice = Slice { start: None, stop: None, step: Some(-1) };

/// View with the order of the elements reversed along the given axes, or along all. The
/// result for an array without axes is a copy, because NumPy returns a scalar.
pub fn flip(m: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    let mut index: Vec<Index> = vec![(..).into(); m.ndim()];
    for axis in axis.into().resolve(m.ndim())? {
        index[axis] = REVERSED.into();
    }
    m.index(&index)
}

/// View with the columns in reverse order (axis 1).
pub fn fliplr(m: &NdArray) -> Result<NdArray> {
    if m.ndim() < 2 {
        bail!(Value, "Input must be >= 2-d.");
    }
    m.index(&[(..).into(), REVERSED.into()])
}

/// View with the rows in reverse order (axis 0).
pub fn flipud(m: &NdArray) -> Result<NdArray> {
    if m.ndim() < 1 {
        bail!(Value, "Input must be >= 1-d.");
    }
    m.index(&[REVERSED.into()])
}

/// Options of [`rot90_with`].
#[derive(Clone, Debug)]
pub struct Rot90Opts {
    /// Number of quarter turns. Negative ones go the other way.
    pub k: isize,
    /// The two axes of the plane: the rotation goes from the first to the second.
    pub axes: Axis,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for Rot90Opts {
    fn default() -> Self {
        Rot90Opts { k: 1, axes: Axis::Many(smallvec![0, 1]), __more: () }
    }
}

/// View turned by 90 degrees from the first axis to the second. For a matrix, that is
/// counterclockwise.
pub fn rot90(m: &NdArray) -> Result<NdArray> {
    rot90_with(m, &Rot90Opts::default())
}

/// `np.rot90(m, k, axes)`
pub fn rot90_with(m: &NdArray, opts: &Rot90Opts) -> Result<NdArray> {
    let axes = match &opts.axes {
        Axis::Many(axes) => axes,
        Axis::One(_) => bail!(Type, "'int' object is not iterable"),
        Axis::None => bail!(Type, "'NoneType' object is not iterable"),
    };
    let &[a, b] = &axes[..] else { bail!(Value, "len(axes) must be 2.") };
    let ndim = m.ndim() as isize;
    if a == b || a.abs_diff(b) == m.ndim() {
        bail!(Value, "Axes must be different.");
    }
    if a >= ndim || a < -ndim || b >= ndim || b < -ndim {
        bail!(Value, "Axes=({a}, {b}) out of range for array of ndim={ndim}.");
    }
    let (a, b) = (a.rem_euclid(ndim), b.rem_euclid(ndim));
    match opts.k.rem_euclid(4) {
        0 => Ok(m.view()),
        1 => flip(m, b)?.swapaxes(a, b),
        2 => flip(&flip(m, a)?, b),
        _ => flip(&m.swapaxes(a, b)?, b),
    }
}

/// Copy of an array with the elements moved by `shift` places along `axis`. Those that
/// leave at the end come in again at the start. Without an axis, the array is taken as
/// one long list.
///
/// `shift` and `axis` can be lists: every shift goes with an axis, a single one with
/// all of them, and shifts of the same axis add up. Shifts can be integers of any size.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::roll};
/// let a = NdArray::from_shape_vec([2, 3], vec![0, 1, 2, 3, 4, 5])?;
/// assert_eq!(roll(&a, 1, None)?.to_vec::<i32>()?, [5, 0, 1, 2, 3, 4]);
/// assert_eq!(roll(&a, [1, -1], [0, 1])?.to_vec::<i32>()?, [4, 5, 3, 1, 2, 0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn roll(a: &NdArray, shift: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    let axis = axis.into();
    if axis.is_none() {
        return roll(&a.ravel()?, shift, 0)?.reshape(a.shape());
    }
    let (axes, axes_shape): (SmallVec<[usize; 4]>, &[usize]) = match &axis {
        Axis::Many(v) => (normalize_axis_tuple(v, a.ndim(), None, true)?, &[v.len()]),
        one => (smallvec![one.single(a.ndim())?], &[1]),
    };
    let (shape, shifts) = shift_values(shift)?;
    let pairs = broadcast(&[&shape, axes_shape])?;
    let &[pairs] = &pairs[..] else {
        bail!(Value, "'shift' and 'axis' should be scalars or 1D sequences");
    };
    let mut offsets = vec![0usize; a.ndim()];
    for i in 0..pairs {
        let shift = &shifts[if shifts.len() == 1 { 0 } else { i }];
        let axis = axes[if axes.len() == 1 { 0 } else { i }];
        let shift = python_int(shift)?;
        let n = a.shape()[axis].max(1);
        offsets[axis] = ((offsets[axis] as u128 + modulo(&shift, n) as u128) % n as u128) as usize;
    }

    if a.ndim() == 0 {
        bail!(Value, "not enough values to unpack (expected 2, got 0)");
    }
    let result = empty_like(a)?;
    if a.size() == 0 {
        return Ok(result);
    }
    // Copy the blocks that stay together.
    let rolled: SmallVec<[usize; 4]> = (0..a.ndim()).filter(|&i| offsets[i] != 0).collect();
    // These axes have two elements or more, so the number of blocks is not larger than `a`.
    for block in 0..1usize << rolled.len() {
        let (mut from, mut to) = (a.view(), result.view());
        for (bit, &axis) in rolled.iter().enumerate() {
            let (n, offset) = (a.shape()[axis], offsets[axis]);
            if block >> bit & 1 == 0 {
                from = range_of(&from, axis, 0, n - offset)?;
                to = range_of(&to, axis, offset, n)?;
            } else {
                from = range_of(&from, axis, n - offset, n)?;
                to = range_of(&to, axis, 0, offset)?;
            }
        }
        to.assign(&from)?;
    }
    Ok(result)
}

fn modulo(v: &PyInt, n: usize) -> usize {
    if let Some(v) = v.as_i64() {
        return v.rem_euclid(n as i64) as usize;
    }
    let n = BigInt::from(n);
    let rest = ((v.to_bigint() % &n) + &n) % n;
    rest.to_usize().expect("smaller than a length")
}

/// Shape and elements of the `shift` argument. Integers that fit no dtype stay what
/// they are.
fn shift_values(shift: impl IntoArray) -> Result<(Vec<usize>, Vec<Shift>)> {
    match shift.into_nested() {
        Nested::Int(v) => Ok((vec![], vec![Shift::Int(v)])),
        // As an array, these would be objects: only then are they exact.
        Nested::List(items) | Nested::Tuple(items) if items.iter().any(is_huge) => {
            let mut all = Vec::with_capacity(items.len());
            for item in items {
                let (shape, values) = shift_values(item)?;
                if !shape.is_empty() {
                    bail!(Value, "'shift' and 'axis' should be scalars or 1D sequences");
                }
                all.extend(values);
            }
            Ok((vec![all.len()], all))
        }
        other => {
            let a = asarray(other)?;
            if a.ndim() > 1 {
                // The elements do not matter: this fails later.
                return Ok((a.shape().to_vec(), vec![]));
            }
            let all = (0..a.size()).map(|i| Shift::Element(a.view_element(i))).collect();
            Ok((a.shape().to_vec(), all))
        }
    }
}

/// Is this a Python `int` that no integer dtype can hold?
fn is_huge(v: &Nested) -> bool {
    let Nested::Int(v) = v else { return false };
    v.as_i64().is_none() && v.as_u64().is_none()
}

enum Shift {
    Int(PyInt),
    Element(NdArray),
}

/// Python's `int(shift)`
fn python_int(shift: &Shift) -> Result<PyInt> {
    let element = match shift {
        Shift::Int(v) => return Ok(v.clone()),
        Shift::Element(a) => a,
    };
    let text = |s: &[u32], shown: String| match parse_int(s, 10) {
        Some(v) => Ok(PyInt::from(v)),
        None => bail!(Value, "invalid literal for int() with base 10: {shown}"),
    };
    match element.to_scalar()? {
        Scalar::Str(s) => {
            let shown = format!("np.str_({})", repr_str(&s));
            text(&s, shown)
        }
        Scalar::Bytes(b) => {
            let shown = repr_bytes(&b);
            text(&b.into_iter().map(u32::from).collect::<Vec<u32>>(), shown)
        }
        v if v.num().is_number() || v.num().is_bool() => match weak_from_scalar(&v)? {
            WeakScalar::Int(v) => Ok(v),
            WeakScalar::Float(v) => truncate(v),
            WeakScalar::Complex(v) => {
                warn(
                    Category::Complex,
                    "Casting complex values to real discards the imaginary part",
                )?;
                truncate(v.re)
            }
        },
        Scalar::Object(v) => match runtime().nested(&v)?.content() {
            Nested::Int(v) => Ok(v.clone()),
            _ => Ok(element.astype(DType::I64)?.item::<i64>()?.into()),
        },
        _ => Ok(element.astype(DType::I64)?.item::<i64>()?.into()),
    }
}
