use rustynumpy_core::args::{Axis, Order};
use rustynumpy_core::array::AstypeOpts;
use rustynumpy_core::compare::{Bound, ClipOpts};
use rustynumpy_core::create::IntoArray;
use rustynumpy_core::dtype::{IntoDType, TypeArg};
use rustynumpy_core::index::funcs::{ChooseOpts, CompressOpts, DiagonalOpts, Sequence, TakeOpts};
use rustynumpy_core::linear::products::DotOpts;
use rustynumpy_core::reductions::{
    AnyOpts, ArgmaxOpts, CumsumOpts, MaxOpts, MeanOpts, PtpOpts, RoundOpts, SumOpts, TraceOpts, VarOpts,
};
use rustynumpy_core::sorting::{PartitionOpts, SortOpts};
use rustynumpy_core::{NdArray, Operand, Result, TypeNum, bail, umath};
use rustynumpy_linalg::basic::inv;
use rustynumpy_linalg::spectral::pinv;

use super::{Matrix, MatrixArg, MatrixItem, asmatrix};

/// Options of [`Matrix::sum_with`], [`Matrix::prod_with`] and [`Matrix::mean_with`].
#[derive(Clone, Debug, Default)]
pub struct MatrixSumOpts {
    /// Dtype to compute with and of the result.
    pub dtype: Option<TypeArg>,
    /// Matrix to write the result to: a row, a column, or a single element without an axis.
    pub out: Option<Matrix>,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of [`Matrix::std_with`] and [`Matrix::var_with`].
#[derive(Clone, Debug)]
pub struct MatrixVarOpts {
    /// Dtype to compute with and of the result.
    pub dtype: Option<TypeArg>,
    /// Matrix to write the result to: a row, a column, or a single element without an axis.
    pub out: Option<Matrix>,
    /// Delta degrees of freedom: the sum is divided by the number of elements minus `ddof`.
    pub ddof: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MatrixVarOpts {
    fn default() -> Self {
        MatrixVarOpts { dtype: None, out: None, ddof: 0.into(), __more: () }
    }
}

/// Options of the reductions of a [`Matrix`] without a choice of dtypes.
#[derive(Clone, Debug, Default)]
pub struct MatrixOutOpts {
    /// Matrix to write the result to: a row, a column, or a single element without an axis.
    ///
    /// As in NumPy, `any` and `all` always fail with it, and `argmax`, `argmin` and `ptp`, whose
    /// results have too few dimensions for any matrix.
    pub out: Option<Matrix>,
    #[doc(hidden)]
    pub __more: (),
}

fn array(out: &Option<Matrix>) -> Option<NdArray> {
    out.as_ref().map(|m| m.0.clone())
}

/// `_collapse`: without an axis the result is the element.
fn collapse(a: NdArray, axis: &Axis) -> Result<MatrixItem> {
    let m = Matrix::from_array(a)?;
    if axis.is_none() { m.first() } else { Ok(MatrixItem::Matrix(m)) }
}

/// `_align`: positions and ranges along the rows become a column.
fn align(a: NdArray, axis: &Axis) -> Result<MatrixItem> {
    let m = Matrix::from_array(a)?;
    match axis {
        Axis::None => m.first(),
        Axis::One(0) => Ok(MatrixItem::Matrix(m)),
        Axis::One(1) => Ok(MatrixItem::Matrix(m.t())),
        _ => bail!(Value, "unsupported axis"),
    }
}

/// [`align`] for a matrix that comes out of a ufunc, whose strides are zero if it is empty.
fn align_new(a: NdArray, axis: &Axis) -> Result<MatrixItem> {
    align(if a.size() == 0 { NdArray::zeros([1, 0], a.dtype().clone())? } else { a }, axis)
}

/// NumPy hands over `out` as the argument `dtype`.
fn refuse_out(opts: &MatrixOutOpts) -> Result<()> {
    if opts.out.is_some() {
        bail!(Type, "Cannot construct a dtype from an array");
    }
    Ok(())
}

macro_rules! reductions {
    ($($(#[$doc:meta])* $name:ident $with:ident: $Opts:ident { $($field:ident),* }
       => $Core:ident, $finish:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(&self, axis: impl Into<Axis>) -> Result<MatrixItem> {
            self.$with(axis, &$Opts::default())
        }

        #[doc = concat!("[`", stringify!($name), "`](Self::", stringify!($name),
                        ") with keyword arguments.")]
        pub fn $with(&self, axis: impl Into<Axis>, opts: &$Opts) -> Result<MatrixItem> {
            let axis = axis.into();
            let opts = $Core {
                out: array(&opts.out),
                $($field: reductions!(@$field opts),)*
                ..Default::default()
            };
            $finish(self.0.$with(axis.clone(), &opts)?, &axis)
        }
    )*};
    (@keepdims $opts:ident) => { true };
    (@$field:ident $opts:ident) => { $opts.$field.clone() };
}

impl Matrix {
    reductions! {
        /// Sum along an axis as a row (`0`) or a column (`1`), or of all elements.
        sum sum_with: MatrixSumOpts { dtype, keepdims } => SumOpts, collapse;
        /// Product along an axis as a row or a column, or of all elements.
        prod prod_with: MatrixSumOpts { dtype, keepdims } => SumOpts, collapse;
        /// Mean along an axis as a row or a column, or of all elements.
        mean mean_with: MatrixSumOpts { dtype, keepdims } => MeanOpts, collapse;
        /// Standard deviation along an axis as a row or a column, or of all elements.
        std std_with: MatrixVarOpts { dtype, ddof, keepdims } => VarOpts, collapse;
        /// Variance along an axis as a row or a column, or of all elements.
        var var_with: MatrixVarOpts { dtype, ddof, keepdims } => VarOpts, collapse;
        /// Largest element along an axis as a row or a column, or of the matrix.
        max max_with: MatrixOutOpts { keepdims } => MaxOpts, collapse;
        /// Smallest element along an axis as a row or a column, or of the matrix.
        min min_with: MatrixOutOpts { keepdims } => MaxOpts, collapse;
        /// Position of the largest element along an axis as a row (`0`) or a column (`1`), or
        /// among all elements in C order. Negative axes are not supported.
        argmax argmax_with: MatrixOutOpts {} => ArgmaxOpts, align;
        /// Position of the smallest element, like [`argmax`](Self::argmax).
        argmin argmin_with: MatrixOutOpts {} => ArgmaxOpts, align;
        /// Difference of the largest and the smallest element along an axis as a row (`0`) or a
        /// column (`1`), or of the matrix. Negative axes are not supported.
        ptp ptp_with: MatrixOutOpts {} => PtpOpts, align_new;
    }

    /// Is any element along an axis true, as a row or a column, or any at all?
    pub fn any(&self, axis: impl Into<Axis>) -> Result<MatrixItem> {
        self.any_with(axis, &MatrixOutOpts::default())
    }
    /// [`any`](Self::any) with keyword arguments. As in NumPy, `out` is always an error.
    pub fn any_with(&self, axis: impl Into<Axis>, opts: &MatrixOutOpts) -> Result<MatrixItem> {
        refuse_out(opts)?;
        let axis = axis.into();
        let opts = AnyOpts { keepdims: true, ..Default::default() };
        collapse(self.0.any_with(axis.clone(), &opts)?, &axis)
    }
    /// Are all elements along an axis true, as a row or a column, or all of them?
    pub fn all(&self, axis: impl Into<Axis>) -> Result<MatrixItem> {
        self.all_with(axis, &MatrixOutOpts::default())
    }
    /// [`all`](Self::all) with keyword arguments. As in NumPy, `out` is always an error.
    pub fn all_with(&self, axis: impl Into<Axis>, opts: &MatrixOutOpts) -> Result<MatrixItem> {
        refuse_out(opts)?;
        let axis = axis.into();
        let opts = AnyOpts { keepdims: true, ..Default::default() };
        collapse(self.0.all_with(axis.clone(), &opts)?, &axis)
    }

    /// `m[0, 0]`
    fn first(&self) -> Result<MatrixItem> {
        self.0.i(rustynumpy_core::s![0, 0]).map(MatrixItem::Scalar)
    }

    /// The transposed matrix, as a view: `m.T`.
    pub fn t(&self) -> Matrix {
        Matrix(self.0.t())
    }

    /// The conjugate transpose: `m.H`. For real numbers it is a view.
    pub fn h(&self) -> Result<Matrix> {
        let t = self.t();
        if self.dtype().num().is_complex() { t.conjugate() } else { Ok(t) }
    }

    /// The inverse, or the pseudo-inverse of a matrix that is not square: `m.I`.
    ///
    /// ```
    /// use rustynumpy_lib::matrix::matrix;
    /// let m = matrix("2 0; 0 4")?;
    /// assert_eq!(m.inverse()?.to_string(), "[[0.5  0.  ]\n [0.   0.25]]");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn inverse(&self) -> Result<Matrix> {
        let [m, n] = [self.shape()[0], self.shape()[1]];
        let inverse = if m == n { inv(&self.0)? } else { pinv(&self.0)? };
        asmatrix(inverse)
    }

    /// The elements as a new matrix with one row: `m.flatten()`.
    pub fn flatten(&self) -> Result<Matrix> {
        self.flatten_order(Order::C)
    }

    /// The elements as a matrix with one row, if possible as a view: `m.ravel()`.
    pub fn ravel(&self) -> Result<Matrix> {
        self.ravel_order(Order::C)
    }

    /// Product with another matrix or array, like `np.dot`: `m.dot(b)`.
    pub fn dot(&self, b: impl Into<MatrixArg>) -> Result<Matrix> {
        Matrix::from_array(self.0.dot(b.into().into_operand()?)?)
    }

    /// `m.dot(b, out)`
    pub fn dot_with(&self, b: impl Into<MatrixArg>, opts: &DotOpts) -> Result<Matrix> {
        Matrix::from_array(self.0.dot_with(b.into().into_operand()?, opts)?)
    }

    /// The complex conjugate of each element: `m.conjugate()`.
    ///
    /// The conjugate of real numbers is the matrix itself.
    pub fn conjugate(&self) -> Result<Matrix> {
        let num = self.dtype().num();
        if num.is_number() && !num.is_complex() {
            return Ok(self.clone());
        }
        if !num.is_complex() && num != TypeNum::Object && num != TypeNum::User {
            bail!(Type, "cannot conjugate non-numeric dtype");
        }
        umath::conjugate(&self.0).map(Matrix)
    }

    /// The same as [`conjugate`](Self::conjugate).
    pub fn conj(&self) -> Result<Matrix> {
        self.conjugate()
    }

    /// Change the shape and the size of the matrix itself: `m.resize(shape, refcheck)`, see
    /// [`NdArray::resize_in_place`].
    pub fn resize_in_place(&mut self, shape: [usize; 2], refcheck: bool) -> Result<()> {
        self.0.resize_in_place(shape, refcheck)
    }
}

/// Methods of arrays whose result is a matrix again.
macro_rules! delegate {
    ($($name:ident($($arg:ident: $t:ty),*);)*) => {
        impl Matrix {$(
            #[doc = concat!("[`NdArray::", stringify!($name), "`] as a matrix.")]
            pub fn $name(&self, $($arg: $t),*) -> Result<Matrix> {
                Matrix::from_array(self.0.$name($($arg),*)?)
            }
        )*}
    };
}
delegate! {
    transpose(axes: impl Into<Axis>);
    m_t();
    swapaxes(axis1: isize, axis2: isize);
    reshape(shape: impl rustynumpy_core::args::IntoNewShape);
    reshape_order(shape: impl rustynumpy_core::args::IntoNewShape, order: Order);
    ravel_order(order: Order);
    flatten_order(order: Order);
    squeeze(axis: impl Into<Axis>);
    copy_order(order: Order);
    astype(dtype: impl IntoDType);
    astype_with(dtype: impl IntoDType, opts: &AstypeOpts);
    byteswap(inplace: bool);
    newbyteorder(order: &str);
    view_dtype(dtype: impl IntoDType);
    getfield(dtype: impl IntoDType, offset: isize);
    real();
    imag();
    cumsum(axis: impl Into<Axis>);
    cumsum_with(axis: impl Into<Axis>, opts: &CumsumOpts);
    cumprod(axis: impl Into<Axis>);
    cumprod_with(axis: impl Into<Axis>, opts: &CumsumOpts);
    trace();
    trace_with(opts: &TraceOpts);
    diagonal();
    diagonal_with(opts: &DiagonalOpts);
    repeat(repeats: impl IntoArray, axis: impl Into<Axis>);
    take(indices: impl IntoArray, axis: impl Into<Axis>);
    take_with(indices: impl IntoArray, axis: impl Into<Axis>, opts: &TakeOpts);
    compress(condition: impl IntoArray, axis: impl Into<Axis>);
    compress_with(condition: impl IntoArray, axis: impl Into<Axis>, opts: &CompressOpts);
    choose(choices: impl Into<Sequence>);
    choose_with(choices: impl Into<Sequence>, opts: &ChooseOpts);
    clip(min: impl Into<Bound>, max: impl Into<Bound>);
    clip_with(min: impl Into<Bound>, max: impl Into<Bound>, opts: &ClipOpts);
    round(decimals: i32);
    round_with(decimals: i32, opts: &RoundOpts);
    argsort(axis: impl Into<Axis>);
    argsort_with(axis: impl Into<Axis>, opts: &SortOpts);
    argpartition(kth: impl IntoArray, axis: impl Into<Axis>);
    argpartition_with(kth: impl IntoArray, axis: impl Into<Axis>, opts: &PartitionOpts);
}
