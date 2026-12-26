//! `diag`, `diagflat` (`lib/_twodim_base_impl.py`), `fill_diagonal`, `diag_indices` and
//! `diag_indices_from` (`lib/_index_tricks_impl.py`).

use smallvec::smallvec;

use super::count_to;
use crate::args::SignedArg;
use crate::array::{NdArray, may_overlap};
use crate::create::{AsarrayOpts, IntoArray, asarray_with, resize, zeros};
use crate::dtype::DType;
use crate::error::Result;
use crate::index::funcs::DiagonalOpts;
use crate::{bail, err};

/// The `k`-th diagonal of a matrix as a read-only view, or the square matrix with the
/// elements of a one-dimensional array on that diagonal. Positive ones are above the
/// main diagonal.
pub fn diag(v: &NdArray, k: isize) -> Result<NdArray> {
    match v.ndim() {
        1 => {
            let n = isize::try_from(k.unsigned_abs())
                .ok()
                .and_then(|k| k.checked_add_unsigned(v.size()))
                .ok_or_else(|| err!(Value, "Maximum allowed dimension exceeded"))?;
            let res = zeros([n as usize; 2], v.dtype())?;
            res.diagonal_mut(&DiagonalOpts { offset: k, ..Default::default() })?.assign(v)?;
            Ok(res)
        }
        // The offset is a C `int` there.
        2 if k > i32::MAX as isize => bail!(Overflow, "signed integer is greater than maximum"),
        2 if k < i32::MIN as isize => bail!(Overflow, "signed integer is less than minimum"),
        2 => v.diagonal_with(&DiagonalOpts { offset: k, ..Default::default() }),
        _ => bail!(Value, "Input must be 1- or 2-d."),
    }
}

/// The square matrix with all elements of an array, in C order, on its `k`-th diagonal.
pub fn diagflat(v: &NdArray, k: isize) -> Result<NdArray> {
    diag(&v.ravel()?, k)
}

/// Options of [`fill_diagonal_with`].
#[derive(Clone, Debug, Default)]
pub struct FillDiagonalOpts {
    /// Start again in matrices with more rows than columns: the diagonal goes on in the
    /// first column, after a row that is left out.
    pub wrap: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Write `val` to the main diagonal of a matrix, or of an array with more dimensions
/// that all have the same length. The elements of `val` are taken in C order, and again
/// from the start if there are not enough.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::fill_diagonal};
/// let a = NdArray::zeros([3, 3], "i8")?;
/// fill_diagonal(&a, [4, 5])?;
/// assert_eq!(a.to_vec::<i8>()?, [4, 0, 0, 0, 5, 0, 0, 0, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fill_diagonal(a: &NdArray, val: impl IntoArray) -> Result<()> {
    fill_diagonal_with(a, val, &FillDiagonalOpts::default())
}

/// `np.fill_diagonal(a, val, wrap)`
pub fn fill_diagonal_with(a: &NdArray, val: impl IntoArray, opts: &FillDiagonalOpts) -> Result<()> {
    if a.ndim() < 2 {
        bail!(Value, "array must be at least 2-d");
    }
    require_equal_lengths(if a.ndim() == 2 { &[] } else { a.shape() })?;
    a.require_writeable("underlying array")?;
    let dtype = Some(a.dtype().clone());
    let val = asarray_with(val, &AsarrayOpts { dtype, ..Default::default() })?;
    if val.size() == 0 || a.size() == 0 {
        return Ok(());
    }

    // The pieces of the diagonal: distance from the first element, and length.
    let along: isize = a.strides().iter().sum();
    let (rows, columns) = (a.shape()[0], a.shape()[1]);
    let block = columns + (opts.wrap && a.ndim() == 2) as usize;
    let starts = if block > columns { rows.div_ceil(block) } else { 1 };
    let pieces = || (0..starts).map(move |i| (i * block, (rows - i * block).min(columns)));
    let piece = |(row, n): (usize, usize)| {
        a.view_layout(row as isize * a.strides()[0], smallvec![n], smallvec![along])
    };
    if may_overlap(a, &val) {
        // Elements are written one after the other, and values read just before.
        let mut taken = 0;
        for p in pieces() {
            let to = piece(p)?;
            for i in 0..p.1 {
                to.view_element(i).assign(&val.view_element(taken % val.size()))?;
                taken += 1;
            }
        }
        return Ok(());
    }
    if val.size() == 1 {
        let val = val.view_element(0);
        return pieces().try_for_each(|p| piece(p)?.assign(&val));
    }
    let count: usize = pieces().map(|p| p.1).sum();
    let val = resize(&val, count)?;
    let mut taken = 0;
    for p in pieces() {
        let from = val.view_layout(
            (taken * val.itemsize()) as isize,
            smallvec![p.1],
            smallvec![val.itemsize() as isize],
        )?;
        piece(p)?.assign(&from)?;
        taken += p.1;
    }
    Ok(())
}

fn require_equal_lengths(shape: &[usize]) -> Result<()> {
    if shape.windows(2).any(|n| n[0] != n[1]) {
        bail!(Value, "All dimensions of input must be of equal length");
    }
    Ok(())
}

/// Index of the main diagonal of an array with `ndim` dimensions of length `n`: one
/// array of positions for each of them.
pub fn diag_indices(n: impl SignedArg, ndim: usize) -> Result<Vec<NdArray>> {
    Ok(vec![count_to(n.to_isize(), &DType::I64)?; ndim])
}

/// [`diag_indices`] for an array, whose dimensions must all have the same length.
pub fn diag_indices_from(a: &NdArray) -> Result<Vec<NdArray>> {
    if a.ndim() < 2 {
        bail!(Value, "input array must be at least 2-d");
    }
    require_equal_lengths(a.shape())?;
    diag_indices(a.shape()[0], a.ndim())
}
