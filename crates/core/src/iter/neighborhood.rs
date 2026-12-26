//! Neighbourhood iterators (`PyArray_NeighborhoodIterNew` in `iterators.c` and
//! `_neighborhood_iterator_imp.h`).

use std::cell::RefCell;
use std::sync::Arc;

use smallvec::SmallVec;

use super::flat::FlatIter;
use crate::args::{Dims, Strides};
use crate::array::NdArray;
use crate::bail;
use crate::create::{FullOpts, IntoArray, assign_element, full_with};
use crate::dtype::TypeNum;
use crate::error::Result;

/// What is found outside of the array.
#[derive(Clone, Debug)]
pub enum Padding {
    /// The number 0.
    Zero,
    /// The number 1.
    One,
    /// The only element of an array.
    Constant(NdArray),
    /// The array mirrored at its edges, which are repeated: `2 1 | 1 2 3 | 3 2`.
    Mirror,
    /// The array over and over again: `2 3 | 1 2 3 | 1 2`.
    Circular,
}

type Coordinates = SmallVec<[isize; 4]>;

/// Iterator over the elements around the current element of another iterator.
///
/// ```
/// use rustynumpy_core::create::arange;
/// use rustynumpy_core::iter::{NeighborhoodIter, Padding};
///
/// let a = arange(1i64, 5, 1)?;
/// let it = a.flat()?;
/// let around = NeighborhoodIter::new(&it, &[(-1, 1)], &Padding::Zero)?;
/// let mut sums = vec![];
/// while it.next_value().is_some() {
///     let [l, m, r] = around.to_array()?.to_vec::<i64>()?[..] else { unreachable!() };
///     sums.push(l + m + r);
/// }
/// // The position moved on before the neighbours were read.
/// assert_eq!(sums, [6, 9, 7, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
///
/// Handles share their position, see [`NeighborhoodIter::clone_handle`].
pub struct NeighborhoodIter(Arc<Neighborhood>);

/// The iterator whose neighbourhood it is.
enum Center {
    Array(FlatIter),
    Neighborhood(Arc<Neighborhood>),
}

/// Rules for positions outside of the limits of the inner iterator.
enum Outside {
    /// This element instead.
    Constant(NdArray),
    Mirror,
    Circular,
}

struct Neighborhood {
    center: Center,
    /// First and last position along each axis, relative to the current element.
    bounds: SmallVec<[(isize, isize); 4]>,
    /// Valid positions for iterators on top of this one.
    limits: SmallVec<[(isize, isize); 4]>,
    size: isize,
    outside: Outside,
    /// Relative to the current element.
    coordinates: RefCell<Coordinates>,
}

/// `__npy_pos_remainder`: position in a row of `n` elements mirrored at both ends.
fn mirror(i: i128, n: i128) -> i128 {
    let i = if i < 0 { -i - 1 } else { i };
    let (k, l) = (i / n, i % n);
    if k % 2 == 0 { l } else { n - 1 - l }
}

impl Center {
    fn array(&self) -> &NdArray {
        match self {
            Center::Array(it) => it.base(),
            Center::Neighborhood(it) => it.center.array(),
        }
    }

    fn coordinates(&self) -> Coordinates {
        match self {
            Center::Array(it) => it.coords(),
            Center::Neighborhood(it) => it.coordinates.borrow().clone(),
        }
    }

    fn limits(&self, axis: usize) -> (isize, isize) {
        match self {
            Center::Array(it) => (0, it.base().shape()[axis] as isize - 1),
            Center::Neighborhood(it) => it.limits[axis],
        }
    }

    /// The element at a position that keeps the limits.
    fn element(&self, at: &[isize]) -> NdArray {
        match self {
            Center::Neighborhood(it) => it.element(at),
            Center::Array(it) => {
                let a = it.base();
                let p = at
                    .iter()
                    .zip(a.strides())
                    .fold(a.data_ptr(), |p, (&i, &s)| p.wrapping_offset(i.wrapping_mul(s)));
                // SAFETY: the limits of an iterator over an array are those of the array.
                unsafe { a.view_raw(p, a.dtype().clone(), Dims::new(), Strides::new()) }
            }
        }
    }
}

impl Neighborhood {
    /// The element at a position relative to the current one (`translate`).
    fn element(&self, at: &[isize]) -> NdArray {
        let mut position = self.center.coordinates();
        for (axis, (p, &i)) in position.iter_mut().zip(at).enumerate() {
            let (low, high) = self.center.limits(axis);
            // The bounds can be any numbers.
            let (low, high) = (low as i128, high as i128);
            let (i, len) = (i as i128 + *p as i128, high - low + 1);
            let inside = match &self.outside {
                Outside::Constant(value) if i < low || i > high => return value.view(),
                Outside::Constant(_) => i,
                Outside::Mirror => low + mirror(i - low, len),
                Outside::Circular => low + (i - low).rem_euclid(len),
            };
            // It keeps the limits.
            *p = inside as isize;
        }
        self.center.element(&position)
    }
}

impl NeighborhoodIter {
    /// Neighbours of the current element of `center`. `bounds` has the first and last distance
    /// for each axis, both included.
    ///
    /// In NumPy a new iterator changes what `center.coords` is after the last element; so does
    /// this one.
    pub fn new(
        center: &FlatIter,
        bounds: &[(isize, isize)],
        padding: &Padding,
    ) -> Result<NeighborhoodIter> {
        Self::build(Center::Array(center.clone_handle()), bounds, padding)
    }

    /// Neighbours of the current element of another iterator of this kind. What that one
    /// covers counts as the inside.
    pub fn stacked(
        center: &NeighborhoodIter,
        bounds: &[(isize, isize)],
        padding: &Padding,
    ) -> Result<NeighborhoodIter> {
        Self::build(Center::Neighborhood(center.0.clone()), bounds, padding)
    }

    #[allow(clippy::arc_with_non_send_sync)] // as for `NdIter`
    fn build(
        center: Center,
        bounds: &[(isize, isize)],
        padding: &Padding,
    ) -> Result<NeighborhoodIter> {
        let a = center.array();
        if bounds.len() != a.ndim() {
            bail!(Value, "bounds sequence size not compatible with x input");
        }
        let mut size = Some(1isize);
        let mut limits = SmallVec::new();
        for (&(low, high), &n) in bounds.iter().zip(a.shape()) {
            let count = high.checked_sub(low).and_then(|n| n.checked_add(1));
            size = size.zip(count).and_then(|(size, n)| size.checked_mul(n.max(0)));
            limits.push((low.min(0), high.max(n as isize - 1)));
        }
        let Some(size) = size else { bail!(Value, "the neighborhood is too large") };
        let number = |n: i64| {
            let dtype = Some(a.dtype().clone());
            full_with((), n, &FullOpts { dtype, ..Default::default() }).map(Outside::Constant)
        };
        let outside = match padding {
            Padding::Zero => number(0)?,
            Padding::One => number(1)?,
            Padding::Constant(fill) => {
                let element = NdArray::zeros((), a.dtype())?;
                if a.dtype().num() == TypeNum::Object {
                    // The object itself, not an array with it.
                    element.assign(&fill.reshape(())?)?;
                } else {
                    assign_element(&element, &fill.into_nested())?;
                }
                Outside::Constant(element)
            }
            Padding::Mirror | Padding::Circular
                if (0..a.ndim()).any(|i| {
                    let (low, high) = center.limits(i);
                    high < low
                }) =>
            {
                // NumPy divides by zero.
                bail!(Value, "an array without elements cannot be repeated")
            }
            Padding::Mirror => Outside::Mirror,
            Padding::Circular => Outside::Circular,
        };
        if let Center::Array(it) = &center {
            it.count_axes();
        }
        let coordinates = RefCell::new(bounds.iter().map(|b| b.0).collect());
        let bounds = SmallVec::from_slice(bounds);
        Ok(NeighborhoodIter(Arc::new(Neighborhood {
            center,
            bounds,
            limits,
            size,
            outside,
            coordinates,
        })))
    }

    /// Another handle of the same iterator.
    pub fn clone_handle(&self) -> NeighborhoodIter {
        NeighborhoodIter(self.0.clone())
    }

    /// Number of neighbours.
    pub fn size(&self) -> usize {
        self.0.size as usize
    }

    /// Distance of the current neighbour from the center.
    pub fn coordinates(&self) -> SmallVec<[isize; 4]> {
        self.0.coordinates.borrow().clone()
    }

    /// The current neighbour, without dimensions: a view of an element of the array or of the
    /// padding, which must not be written to.
    pub fn value(&self) -> NdArray {
        self.0.element(&self.0.coordinates.borrow())
    }

    /// Go to the next neighbour, and from the last one back to the first.
    pub fn advance(&self) {
        let mut at = self.0.coordinates.borrow_mut();
        for (i, &(low, high)) in at.iter_mut().zip(&self.0.bounds).rev() {
            if *i < high {
                *i += 1;
                return;
            }
            *i = low;
        }
    }

    /// Go to the first neighbour.
    pub fn reset(&self) {
        let mut at = self.0.coordinates.borrow_mut();
        at.iter_mut().zip(&self.0.bounds).for_each(|(i, &(low, _))| *i = low);
    }

    /// All neighbours as a new array with the shape of the neighbourhood. The iterator is at
    /// the first one afterwards.
    pub fn to_array(&self) -> Result<NdArray> {
        let shape: Dims = self.0.bounds.iter().map(|&(l, h)| (h - l + 1).max(0) as usize).collect();
        let out = NdArray::zeros(&shape[..], self.0.center.array().dtype())?;
        self.reset();
        for i in 0..out.size() {
            out.view_element(i).assign(&self.value())?;
            self.advance();
        }
        Ok(out)
    }
}
