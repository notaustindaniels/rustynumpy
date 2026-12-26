//! Matrices, which always have two dimensions and whose `*` is the matrix product
//! (`matrixlib/defmatrix.py`).
//!
//! NumPy advises against [`Matrix`] in new code: arrays with [`dot`](Matrix::dot) or `matmul` do the
//! same. Making one emits a `PendingDeprecationWarning`, as in Python.

mod arg;
mod build;
mod indexing;
pub mod matlib;
mod methods;
mod ops;

use std::borrow::Borrow;
use std::fmt;
use std::ops::Deref;

use rustynumpy_core::printing::{ArrayReprOpts, array_repr_with, array_str};
use rustynumpy_core::{NdArray, Result, bail};

pub use arg::MatrixArg;
pub use build::{
    AsmatrixOpts, MatrixBlock, MatrixOpts, asmatrix, asmatrix_with, bmat, bmat_str, matrix,
    matrix_with,
};
pub use indexing::MatrixItem;
pub use methods::{MatrixOutOpts, MatrixSumOpts, MatrixVarOpts};

use crate::poly::text::write_or_error;

/// A matrix: `np.matrix`. It always has two dimensions.
///
/// * `*` is the matrix product, [`pow`](Self::pow) the power of a square matrix. All other
///   operators work elementwise.
/// * Indexing gives matrices again: `m.i(0)` is a row, `m.i(s![.., 0])` a column.
/// * Reductions like [`sum`](Self::sum) along an axis give a row or a column.
///
/// A matrix can be used wherever a method of [`NdArray`] or a function that takes `&NdArray` is
/// wanted. Those that have a method of the same name here return matrices, the others plain arrays;
/// [`Matrix::from_array`] makes matrices of these. Clones share their elements.
///
/// The operators panic with NumPy's message where Python raises an error; methods like
/// [`try_mul`](Self::try_mul) return it.
///
/// ```
/// use rustynumpy_core::s;
/// use rustynumpy_lib::matrix::matrix;
/// let m = matrix("1 2; 3 4")?;
/// assert_eq!(format!("{:?}", &m * &m), "matrix([[ 7, 10],\n        [15, 22]])");
/// assert_eq!(m.i(s![.., 0])?.shape(), [2, 1]);
/// assert_eq!(m.sum(0)?.to_vec::<i64>()?, [4, 6]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone)]
pub struct Matrix(NdArray);

impl Matrix {
    /// The array as a matrix that uses the same memory: `a.view(np.matrix)`.
    ///
    /// One dimension becomes a row. If there are more than two, those of length 1 are left out, and
    /// at most two may remain.
    pub fn from_array(a: impl Borrow<NdArray>) -> Result<Matrix> {
        let a = a.borrow();
        if let [_, _] = a.shape() {
            return Ok(Matrix(a.clone()));
        }
        let shape: Vec<usize> = match a.ndim() {
            0 | 1 => a.shape().to_vec(),
            // An axis of length 0 is left out as well, which then fails to fit.
            _ => a.shape().iter().copied().filter(|&n| n > 1).collect(),
        };
        let shape = match shape[..] {
            [] => [1, 1],
            [n] => [1, n],
            [m, n] => [m, n],
            _ => bail!(Value, "shape too large to be a matrix."),
        };
        a.reshape(shape).map(Matrix)
    }

    /// The matrix as a plain array that uses the same memory: `m.A`.
    pub fn a(&self) -> NdArray {
        self.0.clone()
    }

    /// The elements as a plain array with one dimension: `m.A1`.
    pub fn a1(&self) -> Result<NdArray> {
        self.0.ravel()
    }

    /// The plain array inside.
    pub fn into_array(self) -> NdArray {
        self.0
    }

    /// `repr(m)`
    pub fn repr(&self) -> Result<String> {
        let class_name = "matrix".into();
        array_repr_with(&self.0, &ArrayReprOpts { class_name, ..Default::default() })
    }
}

impl Deref for Matrix {
    type Target = NdArray;
    fn deref(&self) -> &NdArray {
        &self.0
    }
}
impl AsRef<NdArray> for Matrix {
    fn as_ref(&self) -> &NdArray {
        &self.0
    }
}
impl Borrow<NdArray> for Matrix {
    fn borrow(&self) -> &NdArray {
        &self.0
    }
}
impl From<Matrix> for NdArray {
    fn from(m: Matrix) -> NdArray {
        m.0
    }
}

/// `repr(m)`, see [`Matrix::repr`]. Errors become part of the text.
impl fmt::Debug for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.repr())
    }
}
/// `str(m)`. Errors become part of the text.
impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, array_str(&self.0))
    }
}
