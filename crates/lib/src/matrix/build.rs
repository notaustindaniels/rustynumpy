use rustynumpy_core::args::{Order, c_strides, f_strides};
use rustynumpy_core::array::stride_tricks::as_strided;
use rustynumpy_core::create::{ArrayOpts, IntoArray, Nested, array_with, concatenate};
use rustynumpy_core::io::npy::Literal;
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::strings::unicode::is_space;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{DType, NdArray, Result, Scalar, TypeNum, bail, err, pytext};

use super::{Matrix, MatrixArg};

/// Options of [`matrix_with`].
#[derive(Clone, Debug)]
pub struct MatrixOpts {
    /// Dtype of the matrix, by default that of the data.
    pub dtype: Option<DType>,
    /// Copy the elements even if the data is an array of the right dtype.
    pub copy: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MatrixOpts {
    fn default() -> Self {
        MatrixOpts { dtype: None, copy: true, __more: () }
    }
}

/// Options of [`asmatrix_with`].
#[derive(Clone, Debug, Default)]
pub struct AsmatrixOpts {
    /// Dtype of the matrix, by default that of the data.
    pub dtype: Option<DType>,
    #[doc(hidden)]
    pub __more: (),
}

/// A new matrix: `np.matrix(data)`.
///
/// The data are a matrix, an array, nested lists, or a text whose rows end with semicolons and whose
/// entries are separated by spaces or commas. One dimension becomes a row.
///
/// ```
/// use rustynumpy_lib::matrix::matrix;
/// assert_eq!(matrix("1 2; 3 4")?.to_string(), "[[1 2]\n [3 4]]");
/// assert_eq!(matrix([1, 2, 3])?.shape(), [1, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn matrix(data: impl Into<MatrixArg>) -> Result<Matrix> {
    matrix_with(data, &MatrixOpts::default())
}

/// `np.matrix(data, dtype, copy)`
pub fn matrix_with(data: impl Into<MatrixArg>, opts: &MatrixOpts) -> Result<Matrix> {
    warn(
        Category::PendingDeprecation,
        "the matrix subclass is not the recommended way to represent matrices or deal with linear \
         algebra (see https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html). Please \
         adjust your code to use regular ndarray.",
    )?;
    let data = match data.into() {
        MatrixArg::Matrix(m) => {
            let dtype = opts.dtype.as_ref().unwrap_or(m.dtype());
            if !opts.copy && dtype == m.dtype() {
                return Ok(m);
            }
            return m.astype(dtype);
        }
        MatrixArg::Value(Nested::Array(a)) => {
            let new = Matrix::from_array(&a)?;
            return match &opts.dtype {
                Some(dtype) if dtype != a.dtype() => new.astype(dtype),
                _ if opts.copy => new.copy(),
                _ => Ok(new),
            };
        }
        MatrixArg::Value(Nested::Values(a) | Nested::Scalars(a))
            if a.ndim() == 0 && a.dtype().num() == TypeNum::Unicode =>
        {
            let Scalar::Str(text) = a.to_scalar()? else { unreachable!("a string") };
            parse_rows(&text)?
        }
        data => data.into_nested(),
    };

    let copy = if opts.copy { Some(true) } else { None };
    let a = array_with(data, &ArrayOpts { dtype: opts.dtype.clone(), copy, ..Default::default() })?;
    match *a.shape() {
        // NumPy makes a new array around the memory. One with a single row counts as Fortran.
        [m, n] if a.is_f_contiguous() => {
            Matrix::from_array(as_strided(&a, [m, n], &f_strides(&[m, n], a.itemsize()))?)
        }
        [m, n] => Matrix::from_array(as_strided(&a, [m, n], &c_strides(&[m, n], a.itemsize()))?),
        [] | [_] => Matrix::from_array(a),
        _ => bail!(Value, "matrix must be 2-dimensional"),
    }
}

/// The data as a matrix, which uses the same memory if they are a matrix or an array of the right
/// dtype: `np.asmatrix(data)`.
pub fn asmatrix(data: impl Into<MatrixArg>) -> Result<Matrix> {
    asmatrix_with(data, &AsmatrixOpts::default())
}

/// `np.asmatrix(data, dtype)`
pub fn asmatrix_with(data: impl Into<MatrixArg>, opts: &AsmatrixOpts) -> Result<Matrix> {
    let AsmatrixOpts { dtype, __more: () } = opts.clone();
    matrix_with(data, &MatrixOpts { dtype, copy: false, ..Default::default() })
}

/// Words between commas and whitespace.
fn words(row: &[u32]) -> impl Iterator<Item = String> + '_ {
    let is_separator = |&c: &u32| c == ',' as u32 || is_space(c);
    // Single surrogates occur neither in literals nor in names.
    let text = |w: &[u32]| w.iter().map(|&c| char::from_u32(c).unwrap_or('\u{fffd}')).collect();
    row.split(is_separator).filter(|w| !w.is_empty()).map(text)
}

/// `_convert_from_string`: the rows of a text like `"1 2; 3 4"`. Square brackets do not count.
fn parse_rows(text: &[u32]) -> Result<Nested> {
    let text: Vec<u32> =
        text.iter().copied().filter(|&c| c != '[' as u32 && c != ']' as u32).collect();
    let mut rows: Vec<Vec<Literal>> = Vec::new();
    for row in text.split(|&c| c == ';' as u32) {
        let row = words(row).map(|word| word.parse()).collect::<Result<Vec<Literal>>>()?;
        if rows.first().is_some_and(|first| first.len() != row.len()) {
            bail!(Value, "Rows not the same size.");
        }
        rows.push(row);
    }
    literal_value(Literal::List(rows.into_iter().map(Literal::List).collect()))
}

fn literal_value(v: Literal) -> Result<Nested> {
    let nested =
        |items: Vec<Literal>| items.into_iter().map(literal_value).collect::<Result<Vec<_>>>();
    Ok(match v {
        Literal::None => ObjectRef::NONE.into_nested(),
        Literal::Bool(v) => v.into_nested(),
        Literal::Int(v) => v.into_nested(),
        Literal::Float(v) => v.into_nested(),
        Literal::Complex(re, im) => rustynumpy_core::c128::new(re, im).into_nested(),
        Literal::Str(v) => Nested::Values(NdArray::from_scalar(&Scalar::Str(v))),
        Literal::Bytes(v) => Nested::Values(NdArray::from_scalar(&Scalar::Bytes(v))),
        Literal::Tuple(v) => Nested::Tuple(nested(v)?),
        Literal::List(v) => Nested::List(nested(v)?),
        v => bail!(NotImplemented, "matrix elements of type {}", v.type_name()),
    })
}

/// Argument of [`bmat`]: a block, a row of blocks, or a list of rows.
#[derive(Clone, Debug)]
pub enum MatrixBlock {
    Item(MatrixArg),
    List(Vec<MatrixBlock>),
}

macro_rules! items {
    ($($t:ty),*) => {$(
        impl From<$t> for MatrixBlock {
            fn from(v: $t) -> MatrixBlock {
                MatrixBlock::Item(v.into())
            }
        }
    )*};
}
items!(MatrixArg, Matrix, &Matrix, NdArray, &NdArray, i32, i64, f64);

impl<B: Into<MatrixBlock>> From<Vec<B>> for MatrixBlock {
    fn from(v: Vec<B>) -> MatrixBlock {
        MatrixBlock::List(v.into_iter().map(Into::into).collect())
    }
}
impl<B: Into<MatrixBlock>, const N: usize> From<[B; N]> for MatrixBlock {
    fn from(v: [B; N]) -> MatrixBlock {
        MatrixBlock::List(v.into_iter().map(Into::into).collect())
    }
}

impl MatrixBlock {
    fn into_nested(self) -> Nested {
        match self {
            MatrixBlock::Item(v) => v.into_nested(),
            MatrixBlock::List(v) => {
                Nested::List(v.into_iter().map(MatrixBlock::into_nested).collect())
            }
        }
    }
}

/// `np.concatenate(blocks, axis)`, which is a matrix if one of the blocks is.
fn join(blocks: Vec<MatrixBlock>, axis: isize) -> Result<MatrixArg> {
    let is_matrix = blocks.iter().any(|b| matches!(b, MatrixBlock::Item(MatrixArg::Matrix(_))));
    let arrays = blocks
        .into_iter()
        .map(|b| MatrixArg::Value(b.into_nested()).into_array())
        .collect::<Result<Vec<_>>>()?;
    let joined = concatenate(&arrays, axis)?;
    Ok(if is_matrix { Matrix::from_array(joined)?.into() } else { joined.into() })
}

/// A matrix made of blocks: `np.bmat(obj)`.
///
/// ```
/// use rustynumpy_lib::matrix::{bmat, matrix};
/// let (a, b) = (matrix("1 1; 1 1")?, matrix("2; 2")?);
/// assert_eq!(bmat([&a, &b])?.to_string(), "[[1 1 2]\n [1 1 2]]");
/// assert_eq!(bmat([[&a, &b], [&b, &a]])?.shape(), [4, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn bmat(obj: impl Into<MatrixBlock>) -> Result<Matrix> {
    let rows = match obj.into() {
        MatrixBlock::Item(block) if block.is_array() => return matrix(block),
        MatrixBlock::Item(_) => bail!(Type, "bmat() needs an array or a list of rows"),
        MatrixBlock::List(rows) => rows,
    };
    let mut joined = Vec::new();
    for row in &rows {
        match row {
            // This is a single row.
            MatrixBlock::Item(block) if block.is_array() => return matrix(join(rows, -1)?),
            MatrixBlock::Item(_) => {
                bail!(Type, "dispatcher for __array_function__ did not return an iterable")
            }
            MatrixBlock::List(row) => joined.push(MatrixBlock::Item(join(row.clone(), -1)?)),
        }
    }
    matrix(join(joined, 0)?)
}

/// A matrix made of blocks with names, written like the text for [`matrix`]:
/// `np.bmat(text, ldict, gdict)`.
///
/// `lookup` finds the block with a name, which Python looks up among the variables of the caller.
///
/// ```
/// use std::collections::HashMap;
/// use rustynumpy_lib::matrix::{bmat_str, matrix};
/// let blocks = HashMap::from([("A", matrix("1 1; 1 1")?), ("B", matrix("2 2; 2 2")?)]);
/// let m = bmat_str("A, B; B, A", |name| blocks.get(name).cloned())?;
/// assert_eq!(m.shape(), [4, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn bmat_str<T: Into<MatrixArg>>(
    text: &str,
    mut lookup: impl FnMut(&str) -> Option<T>,
) -> Result<Matrix> {
    let text: Vec<u32> = text.chars().map(u32::from).collect();
    let mut rows = Vec::new();
    for row in text.split(|&c| c == ';' as u32) {
        let mut blocks = Vec::new();
        for name in words(row) {
            let block = lookup(&name).ok_or_else(|| {
                let name: Vec<u32> = name.chars().map(u32::from).collect();
                err!(Name, "name {} is not defined", pytext::repr_str(&name))
            })?;
            blocks.push(MatrixBlock::Item(block.into()));
        }
        rows.push(MatrixBlock::Item(join(blocks, -1)?));
    }
    matrix(join(rows, 0)?)
}

impl Matrix {
    /// A copy with the elements in C order: `m.copy()`.
    pub fn copy(&self) -> Result<Matrix> {
        self.copy_order(Order::C)
    }
}
