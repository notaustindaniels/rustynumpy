//! The class `np.broadcast` (`PyArrayMultiIter_Type` in `iterators.c`).

use std::cell::Cell;
use std::sync::Arc;

use smallvec::SmallVec;

use super::flat::FlatIter;
use crate::args::{Dims, MAXARGS};
use crate::array::{self, NdArray};
use crate::bail;
use crate::create::{IntoArray, asarray};
use crate::error::Result;
use crate::scalar::Scalar;

/// Up to 64 arrays broadcast against each other (`np.broadcast(a, b, ...)`). Iterating over it
/// gives the elements that belong together.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_core::iter::Broadcast;
///
/// let (x, y) = (array([[1i64], [2], [3]])?, array([4i64, 5, 6])?);
/// let b = Broadcast::new([&x, &y])?;
/// assert_eq!(b.shape(), [3, 3]);
/// let second = b.skip(3).next().unwrap()?;
/// assert_eq!(array(second)?.to_vec::<i64>()?, [2, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
///
/// The type is a handle: see [`Broadcast::clone_handle`]. For the shape alone there is
/// [`array::broadcast`].
pub struct Broadcast(Arc<Multi>);

struct Multi {
    shape: Dims,
    size: isize,
    index: Cell<isize>,
    iters: Vec<FlatIter>,
}

/// Arguments of [`Broadcast::new`]: arrays, and other broadcast objects, which stand for
/// all of their arrays.
#[derive(Default, Debug, Clone)]
pub struct BroadcastArgs(Vec<NdArray>);

impl BroadcastArgs {
    /// No arguments so far.
    pub fn new() -> BroadcastArgs {
        BroadcastArgs::default()
    }
    /// Add something that can be converted to an array.
    pub fn array(self, value: impl IntoArray) -> Result<BroadcastArgs> {
        if self.0.len() >= MAXARGS {
            return Err(too_many());
        }
        self.extend([asarray(value)?])
    }
    /// Add the arrays of another object.
    pub fn broadcast(self, other: &Broadcast) -> Result<BroadcastArgs> {
        if self.0.len() + other.numiter() > MAXARGS {
            return Err(too_many());
        }
        self.extend(other.0.iters.iter().map(|it| it.base().clone()))
    }
    fn extend(mut self, arrays: impl IntoIterator<Item = NdArray>) -> Result<BroadcastArgs> {
        for a in arrays {
            // Reports too many dimensions before the next argument is looked at.
            FlatIter::new(&a)?;
            self.0.push(a);
        }
        Ok(self)
    }
}

#[cold]
fn too_many() -> crate::error::Error {
    crate::err!(Value, "Need at least 0 and at most {MAXARGS} array objects.")
}

impl Broadcast {
    /// Broadcast arrays, scalars or lists.
    pub fn new<T: IntoArray>(
        args: impl IntoIterator<Item = T, IntoIter: ExactSizeIterator>,
    ) -> Result<Broadcast> {
        let args = args.into_iter();
        if args.len() > MAXARGS {
            return Err(too_many());
        }
        let args = args.into_iter().try_fold(BroadcastArgs::new(), |args, a| args.array(a))?;
        Self::from_args(args)
    }

    /// Broadcast arguments of different kinds.
    #[allow(clippy::arc_with_non_send_sync)] // as for `NdIter`
    pub fn from_args(args: BroadcastArgs) -> Result<Broadcast> {
        let shapes: SmallVec<[&[usize]; 8]> = args.0.iter().map(NdArray::shape).collect();
        let shape = array::broadcast(&shapes)?;
        let iters = args.0.iter().map(|a| FlatIter::broadcast(a, &shape));
        Ok(Broadcast(Arc::new(Multi {
            iters: iters.collect::<Result<_>>()?,
            size: shape.iter().product::<usize>() as isize,
            index: Cell::new(0),
            shape,
        })))
    }

    /// Another handle of the same object: both share their position.
    pub fn clone_handle(&self) -> Broadcast {
        Broadcast(self.0.clone())
    }

    /// Shape after broadcasting (`b.shape`).
    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    /// Number of dimensions (`b.nd` and `b.ndim`).
    pub fn ndim(&self) -> usize {
        self.0.shape.len()
    }
    /// Number of elements (`b.size`).
    pub fn size(&self) -> usize {
        self.0.size as usize
    }
    /// Number of steps that were made (`b.index`).
    pub fn index(&self) -> isize {
        self.0.index.get()
    }
    /// Number of arrays (`b.numiter`).
    pub fn numiter(&self) -> usize {
        self.0.iters.len()
    }
    /// Iterators over the elements of each array (`b.iters`). They move with this object.
    pub fn iters(&self) -> &[FlatIter] {
        &self.0.iters
    }

    /// Go back to the start (`b.reset()`).
    pub fn reset(&self) {
        self.0.index.set(0);
        self.0.iters.iter().for_each(FlatIter::reset);
    }

    /// The next element of each array, or `None` at the end (`next(b)`).
    pub fn next_values(&self) -> Option<Result<Vec<Scalar>>> {
        self.step(FlatIter::next_value)
    }

    /// Addresses of the next elements, for those who have scalars of their own; moves on like
    /// [`Broadcast::next_values`].
    pub fn next_ptrs(&self) -> Option<Result<Vec<*mut u8>>> {
        self.step(|it| it.next_ptr().map(Ok))
    }

    fn step<T>(&self, next: impl Fn(&FlatIter) -> Option<Result<T>>) -> Option<Result<Vec<T>>> {
        let index = self.0.index.get();
        if index >= self.0.size {
            return None;
        }
        let next = |it: &FlatIter| {
            // Only possible if somebody else has moved it. NumPy reads beyond the array.
            next(it).unwrap_or_else(|| {
                bail!(Runtime, "an iterator of the broadcast object is past its end")
            })
        };
        let values = self.0.iters.iter().map(next).collect::<Result<_>>();
        self.0.index.set(index + 1);
        Some(values)
    }
}

impl Iterator for Broadcast {
    type Item = Result<Vec<Scalar>>;
    fn next(&mut self) -> Option<Result<Vec<Scalar>>> {
        self.next_values()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = (self.0.size - self.index()) as usize;
        (left, Some(left))
    }
}

impl std::fmt::Debug for Broadcast {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Broadcast")
            .field("shape", &self.0.shape)
            .field("numiter", &self.numiter())
            .field("index", &self.index())
            .finish()
    }
}
