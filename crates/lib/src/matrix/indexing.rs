use std::fmt;
use std::ops::Deref;

use rustynumpy_core::create::Nested;
use rustynumpy_core::index::IntoIndex;
use rustynumpy_core::{Ellipsis, Index, NdArray, Result, TypeNum, bail};

use super::{Matrix, MatrixArg};

/// Part of a matrix, or the result of a reduction, whose kind depends on the arguments. It can be
/// used like the [`NdArray`] inside.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MatrixItem {
    Matrix(Matrix),
    /// A single element, as an array without axes.
    Scalar(NdArray),
    /// An array with more than two axes, which some indices give.
    Array(NdArray),
}

impl MatrixItem {
    /// The matrix; an error if it is something else.
    pub fn into_matrix(self) -> Result<Matrix> {
        match self {
            MatrixItem::Matrix(m) => Ok(m),
            MatrixItem::Scalar(_) => bail!(Type, "a single element is not a matrix"),
            MatrixItem::Array(_) => bail!(Value, "shape too large to be a matrix."),
        }
    }

    /// The plain array inside.
    pub fn into_array(self) -> NdArray {
        match self {
            MatrixItem::Matrix(m) => m.into_array(),
            MatrixItem::Scalar(a) | MatrixItem::Array(a) => a,
        }
    }
}

impl Deref for MatrixItem {
    type Target = NdArray;
    fn deref(&self) -> &NdArray {
        match self {
            MatrixItem::Matrix(m) => m,
            MatrixItem::Scalar(a) | MatrixItem::Array(a) => a,
        }
    }
}
/// `str(item)`
impl fmt::Display for MatrixItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}
impl From<MatrixItem> for NdArray {
    fn from(v: MatrixItem) -> NdArray {
        v.into_array()
    }
}

/// NumPy fails to write lists of rows to a matrix of the same shape: it writes the first list to
/// `m[0]`, which for a matrix has two dimensions, too.
fn refuse_rows(value: &Nested, target: &NdArray) -> Result<()> {
    let (Nested::List(rows) | Nested::Tuple(rows)) = value else { return Ok(()) };
    let [m, n] = *target.shape() else { return Ok(()) };
    let has_fields = target.dtype().fields().is_some();
    let is_list = |v: &Nested| match v {
        Nested::List(_) => true,
        Nested::Tuple(_) => !has_fields,
        _ => false,
    };
    let fits = |row: &Nested| match row {
        Nested::List(row) | Nested::Tuple(row) => row.len() == n && !row.iter().any(is_list),
        _ => true,
    };
    if n != 1 && rows.len() == m && rows.iter().any(is_list) && rows.iter().all(fits) {
        bail!(
            Runtime,
            "Inconsistent object during array creation? Content of sequences changed (length \
             inconsistent)."
        );
    }
    Ok(())
}

impl Matrix {
    /// `m[index]`: like [`NdArray::i`], but rows and columns stay matrices.
    ///
    /// A result with one dimension is a column if the second of several entries of the index is an
    /// integer or a boolean, otherwise a row.
    ///
    /// ```
    /// use rustynumpy_core::s;
    /// use rustynumpy_lib::matrix::{MatrixItem, matrix};
    /// let m = matrix("1 2 3; 4 5 6")?;
    /// assert_eq!(m.i(1)?.shape(), [1, 3]);
    /// assert_eq!(m.i(s![.., 1])?.shape(), [2, 1]);
    /// assert!(matches!(m.i(s![0, 1])?, MatrixItem::Scalar(_)));
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn i(&self, index: impl IntoIndex) -> Result<MatrixItem> {
        self.index(&index.into_index())
    }

    /// `m[index]` for a list of entries: see [`Matrix::i`].
    pub fn index(&self, index: &[Index]) -> Result<MatrixItem> {
        let out = self.0.index(index)?;
        let is_scalar = |entry: &Index| match entry {
            Index::Int(_) => true,
            Index::Array(a) => a.ndim() == 0 && a.dtype().num() == TypeNum::Bool,
            _ => false,
        };
        Ok(match out.ndim() {
            0 => MatrixItem::Scalar(out),
            1 => {
                let n = out.size();
                let is_column = index.get(1).is_some_and(is_scalar);
                let shape = if is_column { [n, 1] } else { [1, n] };
                MatrixItem::Matrix(Matrix(out.reshape(shape)?))
            }
            2 => MatrixItem::Matrix(Matrix(out)),
            _ => MatrixItem::Array(out),
        })
    }

    /// `m[index] = value`: like [`NdArray::set_i`], but the value has to fit to the shape of
    /// `m[index]`, which can be a column. As in NumPy, a list of lists must be made an array before.
    pub fn set_i(&self, index: impl IntoIndex, value: impl Into<MatrixArg>) -> Result<()> {
        self.set_index(&index.into_index(), value)
    }

    /// `m[index] = value` for a list of entries: see [`Matrix::set_i`].
    pub fn set_index(&self, index: &[Index], value: impl Into<MatrixArg>) -> Result<()> {
        let is_int = |i: &Index| matches!(i, Index::Int(_));
        let is_basic = index.iter().all(|i| {
            matches!(i, Index::Int(_) | Index::Slice(_) | Index::NewAxis | Index::Ellipsis)
        });
        let is_element = index.len() == 2 && index.iter().all(is_int);
        let whole = [Index::Ellipsis];
        // As in NumPy, which takes views of subclasses with their own way of indexing.
        let (target, index) = if is_basic && !is_element {
            self.0.require_writeable("assignment destination")?;
            let target = self.index(index)?;
            if let MatrixItem::Scalar(_) = target {
                bail!(Runtime, "Getitem not returning array");
            }
            (target.into_array(), &whole[..])
        } else {
            (self.0.clone(), index)
        };
        let value = match value.into() {
            MatrixArg::Number(v) => return target.set_index(index, v),
            v => v.into_nested(),
        };
        match index {
            [Index::Ellipsis] => refuse_rows(&value, &target)?,
            [Index::Field(_) | Index::Fields(_)] => refuse_rows(&value, &target.index(index)?)?,
            _ => {}
        }
        target.set_index(index, value)
    }

    /// The rows one by one, as matrices: `iter(m)`.
    pub fn rows(&self) -> impl Iterator<Item = Result<Matrix>> + '_ {
        (0..self.shape()[0]).map(|i| self.i(i)?.into_matrix())
    }

    /// `m[...] = value`
    pub(super) fn assign_all(&self, value: impl Into<MatrixArg>) -> Result<()> {
        self.set_i(Ellipsis, value)
    }
}
