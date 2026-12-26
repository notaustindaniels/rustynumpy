//! `outer`, `tensordot`, `cross` (`_core/numeric.py`) and `kron` (`lib/_shape_base_impl.py`).

use smallvec::SmallVec;

use super::dot;
use crate::args::{Axis, Dims, SignedArg, normalize_axis_index};
use crate::array::{NdArray, broadcast_shapes, expand_dims, moveaxis};
use crate::bail;
use crate::create::{ArrayOpts, array_with, empty};
use crate::dtype::promote_types;
use crate::error::{Error, Result};
use crate::operand::Operand;
use crate::ufuncs;
use crate::{Ellipsis, s};

/// Options of [`outer_with`].
#[derive(Clone, Debug, Default)]
pub struct OuterOpts {
    /// Array for the result, as for ufuncs.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// The products of every element of `a` with every element of `b`, as a matrix: `np.outer(a, b)`.
/// Both are flattened.
pub fn outer(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<NdArray> {
    outer_with(a, b, &OuterOpts::default())
}

/// `np.outer(a, b, out)`
pub fn outer_with(
    a: impl Into<Operand>,
    b: impl Into<Operand>,
    opts: &OuterOpts,
) -> Result<NdArray> {
    let (a, b) = (a.into().to_array()?.ravel()?, b.into().to_array()?.ravel()?);
    let operands = [expand_dims(&a, 1)?.into(), expand_dims(&b, 0)?.into()];
    match &opts.out {
        None => ufuncs::MULTIPLY.call(operands),
        Some(out) => {
            ufuncs::MULTIPLY.call_into(operands, out)?;
            Ok(out.clone())
        }
    }
}

/// The axes over which [`tensordot`] sums.
///
/// Made from an integer or from a pair, whose members can be anything that is an [`Axis`]:
/// `2`, `(0, 1)`, `([1, 2], [0, 1])`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensordotAxes {
    /// The last axes of the first and the first axes of the second array, so many each: none if this
    /// is negative. NumPy's default is 2.
    Count(isize),
    /// Axes of the first and axes of the second array, pair by pair.
    Pairs(Axis, Axis),
}

impl<T: SignedArg> From<T> for TensordotAxes {
    fn from(n: T) -> Self {
        TensordotAxes::Count(n.to_isize())
    }
}
impl<A: Into<Axis>, B: Into<Axis>> From<(A, B)> for TensordotAxes {
    fn from((a, b): (A, B)) -> Self {
        TensordotAxes::Pairs(a.into(), b.into())
    }
}

type AxisList = SmallVec<[isize; 4]>;

impl TensordotAxes {
    fn lists(self) -> Result<(AxisList, AxisList)> {
        let list = |axes| match axes {
            Axis::One(axis) => Ok(AxisList::from_slice(&[axis])),
            Axis::Many(axes) => Ok(axes),
            Axis::None => {
                Err(Error::type_("tuple indices must be integers or slices, not NoneType"))
            }
        };
        match self {
            TensordotAxes::Count(n) => {
                // No array has more axes, so the first index beyond them is as good as all.
                let n = n.clamp(0, crate::args::MAXDIMS as isize + 1);
                Ok(((-n..0).collect(), (0..n).collect()))
            }
            TensordotAxes::Pairs(a, b) => Ok((list(a)?, list(b)?)),
        }
    }
}

/// Sum of products over any number of axes of two arrays: `np.tensordot(a, b, axes)`.
///
/// The remaining axes of `a`, followed by those of `b`, are the axes of the result.
///
/// ```
/// use rustynumpy_core::linear::products::tensordot;
/// use rustynumpy_core::{DType, NdArray};
/// let (a, b) = (NdArray::zeros([2, 3, 4], DType::F64)?, NdArray::zeros([4, 3, 5], DType::F64)?);
/// assert_eq!(tensordot(&a, &b, ([1, 2], [1, 0]))?.shape(), [2, 5]);
/// assert_eq!(tensordot(&a, &b, 1)?.shape(), [2, 3, 3, 5]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn tensordot(
    a: impl Into<Operand>,
    b: impl Into<Operand>,
    axes: impl Into<TensordotAxes>,
) -> Result<NdArray> {
    let (mut axes_a, mut axes_b) = axes.into().lists()?;
    for axes in [&axes_a, &axes_b] {
        if (1..axes.len()).any(|i| axes[..i].contains(&axes[i])) {
            bail!(Value, "duplicate axes are not allowed in tensordot");
        }
    }
    let (a, b) = (a.into().to_array()?, b.into().to_array()?);
    let mismatch = || Error::value("shape-mismatch for sum");
    if axes_a.len() != axes_b.len() {
        return Err(mismatch());
    }
    /// The axis counted from the front, and its length.
    fn lookup(a: &NdArray, axis: isize) -> Result<(isize, usize)> {
        let index = if axis < 0 { axis.checked_add(a.ndim() as isize) } else { Some(axis) };
        match index.and_then(|i| a.shape().get(usize::try_from(i).ok()?).map(|&n| (i, n))) {
            Some(found) => Ok(found),
            None => bail!(Index, "tuple index out of range"),
        }
    }
    for (x, y) in axes_a.iter_mut().zip(&mut axes_b) {
        let (i, m) = lookup(&a, *x)?;
        let (j, n) = lookup(&b, *y)?;
        if m != n {
            return Err(mismatch());
        }
        (*x, *y) = (i, j);
    }

    let others = |a: &NdArray, axes: &AxisList| -> AxisList {
        (0..a.ndim() as isize).filter(|axis| !axes.contains(axis)).collect()
    };
    let lengths = |a: &NdArray, axes: &AxisList| -> Dims {
        axes.iter().map(|&i| a.shape()[i as usize]).collect()
    };
    // A product too large for any array makes `reshape` fail.
    let product = |shape: &Dims| shape.iter().fold(1usize, |n, &d| n.saturating_mul(d));
    let (others_a, others_b) = (others(&a, &axes_a), others(&b, &axes_b));
    let (shape_a, shape_b) = (lengths(&a, &others_a), lengths(&b, &others_b));
    let order_a: AxisList = others_a.iter().chain(&axes_a).copied().collect();
    let order_b: AxisList = axes_b.iter().chain(&others_b).copied().collect();
    let sizes_a = [product(&shape_a), product(&lengths(&a, &axes_a))];
    let sizes_b = [product(&lengths(&b, &axes_b)), product(&shape_b)];

    let a = a.transpose(Axis::Many(order_a))?.reshape(sizes_a)?;
    let b = b.transpose(Axis::Many(order_b))?.reshape(sizes_b)?;
    let shape: Dims = shape_a.into_iter().chain(shape_b).collect();
    dot(&a, &b)?.reshape(&shape)
}

/// Options of [`cross_with`].
#[derive(Clone, Debug)]
pub struct CrossOpts {
    /// Axis of `a` with the components of the vectors, by default the last one.
    pub axisa: isize,
    /// Axis of `b` with the components of the vectors, by default the last one.
    pub axisb: isize,
    /// Axis of the result with the components of the vectors, by default the last one.
    pub axisc: isize,
    /// Overrides the other three.
    pub axis: Option<isize>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for CrossOpts {
    fn default() -> Self {
        CrossOpts { axisa: -1, axisb: -1, axisc: -1, axis: None, __more: () }
    }
}

/// Cross product of vectors with three components, which the last axes hold: `np.cross(a, b)`.
pub fn cross(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<NdArray> {
    cross_with(a, b, &CrossOpts::default())
}

/// `np.cross(a, b, axisa, axisb, axisc, axis)`
pub fn cross_with(
    a: impl Into<Operand>,
    b: impl Into<Operand>,
    opts: &CrossOpts,
) -> Result<NdArray> {
    let [axisa, axisb, axisc] = opts.axis.map_or([opts.axisa, opts.axisb, opts.axisc], |x| [x; 3]);
    let (a, b) = (a.into().to_array()?, b.into().to_array()?);
    if a.ndim() < 1 || b.ndim() < 1 {
        bail!(Value, "At least one array has zero dimension");
    }
    let axisa = normalize_axis_index(axisa, a.ndim(), Some("axisa"))?;
    let axisb = normalize_axis_index(axisb, b.ndim(), Some("axisb"))?;
    let (a, b) = (moveaxis(&a, axisa, -1)?, moveaxis(&b, axisb, -1)?);
    let ([rest_a @ .., x], [rest_b @ .., y]) = (a.shape(), b.shape()) else {
        unreachable!("both have an axis")
    };
    if (*x, *y) != (3, 3) {
        bail!(
            Value,
            "Both input arrays must be (arrays of) 3-dimensional vectors, but they are {x} and \
             {y} dimensional instead."
        );
    }
    let mut shape = broadcast_shapes(&[rest_a, rest_b])?;
    shape.push(3);
    let axisc = normalize_axis_index(axisc, shape.len(), Some("axisc"))?;
    let dtype = promote_types(a.dtype(), b.dtype())?;
    let result = empty(shape, &dtype)?;
    let (a, b) = (a.astype(&dtype)?, b.astype(&dtype)?);

    let part = |x: &NdArray, i: isize| x.i(s![Ellipsis, i]);
    let mut product: Option<NdArray> = None;
    for (i, (j, k)) in [(1, 2), (2, 0), (0, 1)].into_iter().enumerate() {
        let out = part(&result, i as isize)?;
        ufuncs::MULTIPLY.call_into([part(&a, j)?.into(), part(&b, k)?.into()], &out)?;
        let operands = [part(&a, k)?.into(), part(&b, j)?.into()];
        let subtrahend = match product.take() {
            None => ufuncs::MULTIPLY.call(operands)?,
            Some(product) => {
                ufuncs::MULTIPLY.call_into(operands, &product)?;
                product
            }
        };
        ufuncs::SUBTRACT.call_into([(&out).into(), (&subtrahend).into()], &out)?;
        product = Some(subtrahend);
    }
    moveaxis(&result, -1, axisc)
}

/// Kronecker product: `np.kron(a, b)`. Every element of `a` is replaced by its product with `b`.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_core::linear::products::kron;
/// let c = kron(&array([1i64, 10])?, &array([5i64, 6, 7])?)?;
/// assert_eq!(c.to_vec::<i64>()?, [5, 6, 7, 50, 60, 70]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn kron(a: impl Into<Operand>, b: impl Into<Operand>) -> Result<NdArray> {
    let (mut a, b) = (a.into().to_array()?, b.into().to_array()?);
    if a.ndim() < b.ndim() {
        let opts = ArrayOpts { copy: None, ndmin: b.ndim() as isize, ..Default::default() };
        a = array_with(&a, &opts)?;
    }
    if a.ndim() == 0 || b.ndim() == 0 {
        return ufuncs::MULTIPLY.call([a.into(), b.into()]);
    }
    let n = a.ndim();
    // The axes of `b` go between those of `a`.
    let missing: AxisList = (0..(n - b.ndim()) as isize).collect();
    let b = if missing.is_empty() { b } else { expand_dims(&b, Axis::Many(missing))? };
    let every_other = |start: isize| Axis::Many((0..n as isize).map(|i| start + 2 * i).collect());
    let (wide_a, wide_b) = (expand_dims(&a, every_other(1))?, expand_dims(&b, every_other(0))?);
    let shape: Dims = a.shape().iter().zip(b.shape()).map(|(&m, &n)| m.saturating_mul(n)).collect();
    ufuncs::MULTIPLY.call([wide_a.into(), wide_b.into()])?.reshape(&shape)
}
