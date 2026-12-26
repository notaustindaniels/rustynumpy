//! `np.tile` (`lib/_shape_base_impl.py`).

use crate::args::{IntoNewShape, NewShape};
use crate::array::NdArray;
use crate::create::{ArrayOpts, array_with};
use crate::err;
use crate::error::Result;

/// Repeat an array as a whole, `reps[i]` times along axis `i`. If `a` and `reps`
/// differ in length, the shorter one is filled up with ones in front.
///
/// The result never shares memory with `a`, unless it is empty.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::tile};
/// let a = NdArray::from_vec(vec![0, 1]);
/// assert_eq!(tile(&a, 2)?.to_vec::<i32>()?, [0, 1, 0, 1]);
/// assert_eq!(tile(&a, (2, 1))?.shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn tile(a: &NdArray, reps: impl IntoNewShape) -> Result<NdArray> {
    let reps = reps.into_new_shape();
    let ndmin = reps.len() as isize;
    if reps.iter().all(|&n| n == 1) {
        return array_with(a, &ArrayOpts { ndmin, ..Default::default() });
    }
    let mut c = array_with(a, &ArrayOpts { copy: None, ndmin, ..Default::default() })?;
    let shape = c.shape().to_vec();
    let mut all: NewShape = NewShape::from_elem(1, shape.len() - reps.len());
    all.extend(reps);

    let mut n = c.size();
    if n > 0 {
        for (&dim, &count) in shape.iter().zip(&all) {
            if count != 1 {
                c = c.reshape((-1, n as isize))?.repeat(count, 0)?;
            }
            n /= dim;
        }
    }
    let shape = shape
        .iter()
        .zip(&all)
        .map(|(&dim, &count)| (dim as isize).checked_mul(count))
        .collect::<Option<NewShape>>()
        .ok_or_else(|| err!(Value, "Maximum allowed dimension exceeded"))?;
    c.reshape(&shape[..])
}
