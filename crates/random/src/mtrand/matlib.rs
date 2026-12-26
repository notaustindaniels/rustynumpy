//! The functions of `numpy.matlib` that draw random numbers.

use rustynumpy_core::array::NdArray;
use rustynumpy_core::bail;
use rustynumpy_core::error::Result;
use rustynumpy_core::warnings::{Category, warn};

use crate::common::Size;

/// A matrix of uniform numbers from `[0, 1)`, from the [global generator](super::global).
///
/// `size` has two dimensions. One dimension gives a row, `()` a single number, and more dimensions
/// are possible if no more than two of them differ from 1. Several arguments in Python, as in
/// `rand(2, 3)`, are a tuple here.
///
/// ```
/// use rustynumpy_random::mtrand::matlib;
/// assert_eq!(matlib::rand((2, 3))?.shape(), [2, 3]);
/// assert_eq!(matlib::rand(3)?.shape(), [1, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn rand(size: impl Into<Size>) -> Result<NdArray> {
    matrix(super::rand(given(size.into())?)?)
}

/// A matrix of numbers from the normal distribution with the mean 0 and the standard deviation 1.
/// See [`rand`] for `size`.
pub fn randn(size: impl Into<Size>) -> Result<NdArray> {
    matrix(super::randn(given(size.into())?)?)
}

/// Without any argument, NumPy looks for the first one in vain.
fn given(size: Size) -> Result<Size> {
    if size.shape().is_none() {
        bail!(Index, "tuple index out of range");
    }
    Ok(size)
}

/// `np.asmatrix(a)`
fn matrix(a: NdArray) -> Result<NdArray> {
    warn(
        Category::PendingDeprecation,
        "the matrix subclass is not the recommended way to represent matrices or deal with linear \
         algebra (see https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html). Please \
         adjust your code to use regular ndarray.",
    )?;
    let shape = match *a.shape() {
        [] => [1, 1],
        [n] => [1, n],
        [_, _] => return Ok(a),
        ref all => {
            let long: Vec<usize> = all.iter().copied().filter(|&n| n > 1).collect();
            match long[..] {
                [] => [1, 1],
                [n] => [1, n],
                [m, n] => [m, n],
                _ => bail!(Value, "shape too large to be a matrix."),
            }
        }
    };
    a.reshape(shape)
}
