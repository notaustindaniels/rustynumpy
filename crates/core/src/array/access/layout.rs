//! Memory layouts of new arrays that follow existing ones
//! (`PyArray_NewLikeArrayWithShape`, `PyArray_CreateSortedStridePerm`).

use smallvec::SmallVec;

use super::super::{NdArray, strides_for};
use crate::args::{Dims, MAXDIMS, Order, Strides, checked_nbytes};
use crate::dtype::{DType, TypeNum};
use crate::error::Result;

/// The dtype an array of `dtype` really gets: a string dtype without a length
/// (`S`, `U`) becomes one of length 1.
pub(crate) fn sized(dtype: &DType) -> DType {
    if !dtype.is_unsized() {
        return dtype.clone();
    }
    if dtype.num() == TypeNum::Void {
        // Subarrays without elements are not told apart from `V`.
        return if dtype.is_structured() { DType::void(0) } else { dtype.clone() };
    }
    let one = if dtype.num() == TypeNum::String { DType::bytes(1) } else { DType::str_(1) };
    one.with_byteorder(dtype.byteorder()).with_metadata(dtype.metadata().cloned())
}

/// Dimensions of an array of a subarray dtype.
fn with_subarray(shape: &[usize], sub: &[usize]) -> Result<Dims> {
    let full: Dims = shape.iter().chain(sub).copied().collect();
    if full.len() > MAXDIMS && shape.len() <= MAXDIMS {
        crate::bail!(Value, "number of dimensions must be within [0, {MAXDIMS}]");
    }
    Ok(full)
}

/// Contiguous strides for axes listed from the outermost to the innermost.
fn strides_by_axes(shape: &[usize], itemsize: usize, axes: &[usize]) -> Strides {
    let mut st: Strides = SmallVec::from_elem(0, shape.len());
    let mut step = itemsize as isize;
    for &ax in axes.iter().rev() {
        st[ax] = step;
        step = step.wrapping_mul(shape[ax] as isize);
    }
    st
}

impl NdArray {
    /// New array laid out like `self`, for contents that are about to be
    /// written. Order `K` keeps the axes sorted by stride if the number of
    /// dimensions stays the same.
    ///
    /// # Safety
    /// See [`NdArray::uninit`].
    pub(crate) unsafe fn uninit_like(
        &self,
        shape: Option<&[usize]>,
        dtype: &DType,
        order: Order,
    ) -> Result<NdArray> {
        self.new_like(shape, dtype, order, false)
    }

    /// [`NdArray::uninit_like`] with zeros.
    pub(crate) fn zeros_like(
        &self,
        shape: Option<&[usize]>,
        dtype: &DType,
        order: Order,
    ) -> Result<NdArray> {
        self.new_like(shape, dtype, order, true)
    }

    fn new_like(
        &self,
        shape: Option<&[usize]>,
        dtype: &DType,
        order: Order,
        zero: bool,
    ) -> Result<NdArray> {
        let dtype = sized(dtype);
        let shape = shape.unwrap_or(&self.shape);
        let order = match order {
            Order::A if self.is_f_contiguous() && !self.is_c_contiguous() => Order::F,
            Order::A => Order::C,
            Order::K if shape.len() != self.ndim() || shape.len() <= 1 => Order::C,
            Order::K if self.is_c_contiguous() => Order::C,
            Order::K if self.is_f_contiguous() => Order::F,
            order => order,
        };
        if order != Order::K {
            return Self::with_order(shape, dtype, order, zero);
        }
        let mut axes: SmallVec<[usize; 4]> = (0..shape.len()).collect();
        axes.sort_by_key(|&ax| std::cmp::Reverse(self.strides[ax].unsigned_abs()));
        Self::with_axes(shape, dtype, &axes, zero)
    }

    /// New array in C or Fortran order. String dtypes keep the length zero.
    pub(in crate::array) fn with_order(
        shape: &[usize],
        dtype: DType,
        order: Order,
        zero: bool,
    ) -> Result<NdArray> {
        checked_nbytes(shape, dtype.itemsize())?;
        // The dimensions of a subarray dtype take part in the order.
        let (full, base) = match dtype.subarray_parts() {
            Some((base, sub)) => (with_subarray(shape, sub)?, base.clone()),
            None => (Dims::from_slice(shape), dtype),
        };
        let st = strides_for(&full, base.itemsize(), order);
        Self::allocate(full, base, st, zero)
    }

    /// New array whose axes, listed from the outermost to the innermost, are
    /// contiguous. String dtypes keep the length zero.
    fn with_axes(shape: &[usize], dtype: DType, axes: &[usize], zero: bool) -> Result<NdArray> {
        checked_nbytes(shape, dtype.itemsize())?;
        let mut st = strides_by_axes(shape, dtype.itemsize(), axes);
        let (full, base) = match dtype.subarray_parts() {
            Some((base, sub)) => {
                st.extend(strides_for(sub, base.itemsize(), Order::C));
                (with_subarray(shape, sub)?, base.clone())
            }
            None => (Dims::from_slice(shape), dtype),
        };
        Self::allocate(full, base, st, zero)
    }

    /// New array for the contents of several arrays that differ along one axis
    /// only, in the memory order they have in common. Lengths of zero of string
    /// dtypes are kept.
    ///
    /// # Safety
    /// See [`NdArray::uninit`].
    pub(crate) unsafe fn uninit_joined(
        shape: &[usize],
        dtype: &DType,
        like: &[&NdArray],
    ) -> Result<NdArray> {
        Self::with_axes(shape, dtype.clone(), &joined_axes(shape.len(), like), false)
    }
}

impl NdArray {
    /// Give an empty array the strides that `PyArray_Resize` computes, where a
    /// new one has zeros.
    pub(crate) fn with_resized_strides(mut self) -> NdArray {
        debug_assert_eq!(self.size(), 0);
        let mut step = self.itemsize() as isize;
        for (stride, &n) in self.strides.iter_mut().zip(&self.shape).rev() {
            *stride = step;
            step *= n.max(1) as isize;
        }
        self
    }
}

/// `PyArray_CreateMultiSortedStridePerm`: axes from the largest to the smallest
/// stride. In contrast to the iterator's sort, an axis is left out of the
/// comparison because its length is 1, not because its stride is 0.
fn joined_axes(ndim: usize, arrays: &[&NdArray]) -> SmallVec<[usize; 4]> {
    let mut perm: SmallVec<[usize; 4]> = (0..ndim).collect();
    for i in 1..ndim {
        let axis = perm[i];
        let mut pos = i;
        for j in (0..i).rev() {
            let other = perm[j];
            // Operands that disagree leave the axes in C order.
            let mut swap = None;
            for a in arrays {
                if a.shape[axis] != 1 && a.shape[other] != 1 {
                    if a.strides[axis].unsigned_abs() <= a.strides[other].unsigned_abs() {
                        swap = Some(false);
                    } else if swap.is_none() {
                        swap = Some(true);
                    }
                }
            }
            match swap {
                Some(true) => pos = j,
                Some(false) => break,
                None => {}
            }
        }
        if pos != i {
            perm.remove(i);
            perm.insert(pos, axis);
        }
    }
    perm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joined_axes_ignore_axes_of_length_one() {
        let zeros =
            |shape: &[usize], order| NdArray::zeros_order(shape, DType::I16, order).unwrap();
        let c = zeros(&[2, 3, 4], Order::C);
        let f = zeros(&[2, 3, 4], Order::F);
        let t =
            f.view_layout(0, Dims::from_slice(&[2, 4, 3]), { Strides::from_slice(&[2, 12, 4]) });
        let one = zeros(&[1, 3, 4], Order::F);
        assert_eq!(joined_axes(3, &[&c])[..], [0, 1, 2]);
        assert_eq!(joined_axes(3, &[&f])[..], [2, 1, 0]);
        assert_eq!(joined_axes(3, &[&f, &c])[..], [0, 1, 2]);
        assert_eq!(joined_axes(3, &[&t.unwrap()])[..], [1, 2, 0]);
        assert_eq!(joined_axes(3, &[&one])[..], [0, 2, 1]);
    }
}
