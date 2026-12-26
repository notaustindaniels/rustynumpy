//! Broadcasting (`lib/_stride_tricks_impl.py`, `PyArray_Broadcast` of
//! `iterators.c`, shape checks of `nditer_constr.c`).

use smallvec::SmallVec;

use super::{ArrayFlags, NdArray};
use crate::args::{
    Dims, IntoShape, MAXARGS, MAXDIMS, Strides, checked_nbytes, fmt_shape, fmt_tuple,
};
use crate::bail;
use crate::error::Result;
use crate::warnings::{self, Category};

/// What writing to an array returned by `broadcast_arrays` leads to.
pub(super) fn warn_on_write() -> Result<()> {
    warnings::warn(
        Category::Deprecation,
        "Numpy has detected that you (may be) writing to an array with\n\
         overlapping memory from np.broadcast_arrays. If this is intentional\n\
         set the WRITEABLE flag True or make a copy immediately before writing.",
    )
}

/// Most dimensions of an operand of `np.broadcast`, which has not grown with
/// [`MAXDIMS`].
const MAXDIMS_BROADCAST: usize = 32;

/// Does the number of elements overflow? As in NumPy a length of zero prevents that
/// only for the axes after it.
fn too_large(shape: &[usize]) -> bool {
    let mut n = 1isize;
    shape.iter().any(|&d| {
        let product = isize::try_from(d).ok().and_then(|d| n.checked_mul(d));
        n = product.unwrap_or(0);
        product.is_none()
    })
}

/// Common shape, or the numbers of the first two operands that do not fit.
fn combine(shapes: &[&[usize]]) -> std::result::Result<Dims, (usize, usize)> {
    let ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out: Dims = SmallVec::from_elem(1, ndim);
    for (axis, dim) in out.iter_mut().enumerate() {
        let mut from = 0;
        for (j, s) in shapes.iter().enumerate() {
            // Shapes are aligned at their last axes.
            let Some(k) = (axis + s.len()).checked_sub(ndim) else { continue };
            if s[k] == 1 || s[k] == *dim {
                continue;
            }
            if *dim != 1 {
                return Err((from, j));
            }
            (*dim, from) = (s[k], j);
        }
    }
    Ok(out)
}

/// Shape of up to 64 operands of up to 32 dimensions after broadcasting, as the class
/// `np.broadcast` computes it. For ufuncs and iterators, which word the error differently, see
/// [`broadcast_operands`].
pub fn broadcast(shapes: &[&[usize]]) -> Result<Dims> {
    if shapes.len() > MAXARGS {
        bail!(Value, "Need at least 0 and at most {MAXARGS} array objects.");
    }
    if let Some(s) = shapes.iter().find(|s| s.len() > MAXDIMS_BROADCAST) {
        bail!(
            Runtime,
            "this function only supports up to {MAXDIMS_BROADCAST} dimensions but the array has {}.",
            s.len()
        );
    }
    let out = match combine(shapes) {
        Ok(out) => out,
        Err((i, j)) => bail!(
            Value,
            "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is \
             between arg {i} with shape {} and arg {j} with shape {}.",
            fmt_tuple(shapes[i]),
            fmt_tuple(shapes[j])
        ),
    };
    if too_large(&out) {
        bail!(Value, "broadcast dimensions too large.");
    }
    Ok(out)
}

/// Shape of the operands of a ufunc or an iterator after broadcasting.
pub fn broadcast_operands(shapes: &[&[usize]]) -> Result<Dims> {
    if let Ok(out) = combine(shapes) {
        return Ok(out);
    }
    let mut text = String::new();
    for s in shapes {
        text.push_str(&fmt_shape(s));
        text.push(' ');
    }
    bail!(Value, "operands could not be broadcast together with shapes {text}")
}

/// Shape that arrays of the given shapes broadcast to (`np.broadcast_shapes`), for
/// any number of shapes.
pub fn broadcast_shapes<S: AsRef<[usize]>>(shapes: &[S]) -> Result<Dims> {
    for s in shapes {
        check_ndim(s.as_ref())?;
    }
    let shapes: SmallVec<[&[usize]; 8]> = shapes.iter().map(AsRef::as_ref).collect();
    broadcast_many(&shapes)
}

/// `_broadcast_shape`: 64 at a time, so that the numbers in the message of an error
/// count from the last intermediate result.
fn broadcast_many(shapes: &[&[usize]]) -> Result<Dims> {
    let (first, mut rest) = shapes.split_at(shapes.len().min(MAXARGS));
    let mut out = broadcast(first)?;
    while !rest.is_empty() {
        // NumPy goes on with an array of integers of this shape.
        checked_nbytes(&out, size_of::<i64>())?;
        let (next, later) = rest.split_at(rest.len().min(MAXARGS - 1));
        let group: Vec<&[usize]> = std::iter::once(&out[..]).chain(next.iter().copied()).collect();
        out = broadcast(&group)?;
        rest = later;
    }
    Ok(out)
}

fn check_ndim(shape: &[usize]) -> Result<()> {
    if shape.len() > MAXDIMS {
        bail!(
            Value,
            "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
            shape.len()
        );
    }
    Ok(())
}

impl NdArray {
    /// Strides that broadcast `self` to `shape`, or `None` if incompatible.
    pub fn broadcast_strides(&self, shape: &[usize]) -> Option<Strides> {
        let lead = shape.len().checked_sub(self.ndim())?;
        let mut st: Strides = SmallVec::from_elem(0, shape.len());
        for i in 0..self.ndim() {
            let (have, want) = (self.shape[i], shape[lead + i]);
            if have == want {
                st[lead + i] = if have == 1 { 0 } else { self.strides[i] };
            } else if have != 1 {
                return None;
            }
        }
        Some(st)
    }

    /// Read-only view broadcast to `shape` (`np.broadcast_to`).
    pub fn broadcast_to(&self, shape: impl IntoShape) -> Result<NdArray> {
        let mut v = self.broadcast_view(shape.into_shape())?;
        v.flags.remove(ArrayFlags::WRITEABLE);
        Ok(v)
    }

    /// View broadcast to `shape` that is as writeable as `self`.
    fn broadcast_view(&self, shape: Dims) -> Result<NdArray> {
        if shape.is_empty() && self.ndim() > 0 {
            bail!(Value, "cannot broadcast a non-scalar to a scalar array");
        }
        check_ndim(&shape)?;
        let Some(st) = self.broadcast_strides(&shape) else {
            if self.ndim() > shape.len() {
                bail!(
                    Value,
                    "input operand has more dimensions than allowed by the axis remapping"
                );
            }
            bail!(
                Value,
                "operands could not be broadcast together with remapped shapes \
                 [original->remapped]: {}  and requested shape {}",
                fmt_shape(&self.shape),
                fmt_shape(&shape)
            );
        };
        if too_large(&shape) {
            bail!(Value, "iterator is too large");
        }
        self.view_layout(0, shape, st)
    }
}

/// Read-only view of `a` broadcast to `shape` (`np.broadcast_to`).
pub fn broadcast_to(a: &NdArray, shape: impl IntoShape) -> Result<NdArray> {
    a.broadcast_to(shape)
}

/// Views of any number of arrays broadcast against each other
/// (`np.broadcast_arrays`). Arrays that have the right shape already are returned
/// as they are.
///
/// Several elements of a view may share one place in memory, so writing to it is
/// deprecated: the first write through each of the returned handles issues a
/// `DeprecationWarning`, unless `set_writeable(true)` is called before.
pub fn broadcast_arrays<A: std::borrow::Borrow<NdArray>>(arrays: &[A]) -> Result<Vec<NdArray>> {
    let shapes: SmallVec<[&[usize]; 8]> = arrays.iter().map(|a| a.borrow().shape()).collect();
    let shape = broadcast_many(&shapes)?;
    let mut out = Vec::with_capacity(arrays.len());
    for a in arrays {
        let a = a.borrow();
        if a.shape() == &shape[..] {
            out.push(a.clone());
            continue;
        }
        let v = a.broadcast_view(shape.clone())?;
        if v.is_writeable() {
            v.warn_on_write.set(true);
        }
        out.push(v);
    }
    Ok(out)
}
