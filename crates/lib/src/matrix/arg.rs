use rustynumpy_core::create::{IntoArray, Nested, asarray};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::{NdArray, Operand, Result};

use super::Matrix;

/// What functions for matrices take: a matrix, or everything that `np.array` takes.
///
/// Arrays without axes stand for NumPy's scalars, so that `m * a` multiplies all elements by them.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MatrixArg {
    Matrix(Matrix),
    /// A number without a dtype.
    Number(WeakScalar),
    Value(Nested),
}

impl From<Matrix> for MatrixArg {
    fn from(m: Matrix) -> MatrixArg {
        MatrixArg::Matrix(m)
    }
}
impl From<&Matrix> for MatrixArg {
    fn from(m: &Matrix) -> MatrixArg {
        MatrixArg::Matrix(m.clone())
    }
}
impl<T: IntoArray> From<T> for MatrixArg {
    fn from(v: T) -> MatrixArg {
        match v.as_weak() {
            Some(v) => MatrixArg::Number(v),
            None => MatrixArg::Value(v.into_nested()),
        }
    }
}

impl MatrixArg {
    pub(super) fn into_nested(self) -> Nested {
        match self {
            MatrixArg::Matrix(m) => m.0.into_nested(),
            MatrixArg::Number(v) => v.into_nested(),
            MatrixArg::Value(v) => v,
        }
    }

    /// `np.asarray(value)`
    pub(super) fn into_array(self) -> Result<NdArray> {
        asarray(self.into_nested())
    }

    /// The operand of an elementwise operation.
    pub(super) fn into_operand(self) -> Result<Operand> {
        match self {
            MatrixArg::Number(v) => Ok(v.into()),
            v => v.into_array().map(Operand::from),
        }
    }

    /// `np.isscalar(value)`
    pub(super) fn is_scalar(&self) -> bool {
        match self {
            MatrixArg::Matrix(_) => false,
            MatrixArg::Number(_) | MatrixArg::Value(Nested::Int(_)) => true,
            MatrixArg::Value(Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a)) => {
                a.ndim() == 0
            }
            MatrixArg::Value(_) => false,
        }
    }

    /// Is it a number with a dtype of its own?
    pub(super) fn is_numpy_scalar(&self) -> bool {
        matches!(self, MatrixArg::Value(Nested::Array(a) | Nested::Scalars(a)) if a.ndim() == 0)
    }

    /// Is it an `ndarray`, of which `matrix` is a subclass?
    pub(super) fn is_array(&self) -> bool {
        matches!(self, MatrixArg::Matrix(_) | MatrixArg::Value(Nested::Array(_)))
    }
}
