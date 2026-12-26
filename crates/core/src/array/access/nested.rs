//! `tolist` and `tobytes` (`convert.c`).

use super::super::NdArray;
use crate::args::Order;
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::scalar::Scalar;
use crate::strided::{LoopNest, NestOrder};

/// The result of `a.tolist()`: lists nested as deep as the array has
/// dimensions.
#[derive(Clone, Debug)]
pub enum NestedList {
    List(Vec<NestedList>),
    Item(Scalar),
}

impl NestedList {
    /// The entries of a list; `None` for an item.
    pub fn as_list(&self) -> Option<&[NestedList]> {
        match self {
            NestedList::List(v) => Some(v),
            NestedList::Item(_) => None,
        }
    }
    /// The value of an item; `None` for a list.
    pub fn as_item(&self) -> Option<&Scalar> {
        match self {
            NestedList::List(_) => None,
            NestedList::Item(v) => Some(v),
        }
    }
}

impl NdArray {
    /// The elements as nested lists of scalars: `a.tolist()`. An array without
    /// dimensions gives an item.
    pub fn tolist(&self) -> Result<NestedList> {
        let Some((&n, inner_shape)) = self.shape.split_first() else {
            return Ok(NestedList::Item(self.to_scalar()?));
        };
        let mut list = Vec::with_capacity(n);
        for i in 0..n {
            let start = self.data.wrapping_offset(i as isize * self.strides[0]);
            list.push(if inner_shape.is_empty() {
                // SAFETY: the address of element `i`.
                NestedList::Item(unsafe { self.scalar_at(start)? })
            } else {
                let (shape, strides) = (inner_shape.into(), self.strides[1..].into());
                // SAFETY: row `i` of this array.
                unsafe { self.view_raw(start, self.dtype.clone(), shape, strides) }.tolist()?
            });
        }
        Ok(NestedList::List(list))
    }

    /// The bytes of the elements in the given order, `C` in `a.tobytes()`. `A`
    /// means Fortran order for Fortran contiguous arrays and C order for all
    /// others. `K` means C order too, but the order in memory for dtypes with `str`,
    /// `StringDType` or `object` elements.
    ///
    /// The bytes of elements that are references (`object`, `StringDType`) are
    /// addresses without a meaning outside of this process.
    pub fn tobytes(&self, order: Order) -> Result<Vec<u8>> {
        if self.nbytes() == 0 {
            // A copy of an array of empty texts would have texts of length one.
            return Ok(Vec::new());
        }
        let (c, f) = (self.is_c_contiguous(), self.is_f_contiguous());
        if order == Order::K && !c && needs_init(self.dtype()) {
            return self.bytes_as_in_memory();
        }
        let ready = match order {
            Order::C if c => self.clone(),
            Order::F if f => self.clone(),
            Order::K if c => self.clone(),
            Order::A if c || f => self.clone(),
            Order::F => self.copy_order(Order::F)?,
            Order::C | Order::A | Order::K => self.copy()?,
        };
        // SAFETY: the array is contiguous, copies of the bytes of any element are
        // valid, and padding of structured elements is initialised.
        Ok(unsafe { std::slice::from_raw_parts(ready.data, ready.nbytes()) }.to_vec())
    }

    /// The bytes of the elements, visited in the order of `ravel("K")`.
    fn bytes_as_in_memory(&self) -> Result<Vec<u8>> {
        let size = self.itemsize();
        let mut out = Vec::with_capacity(self.nbytes());
        if size > 0 {
            let nest =
                LoopNest::new(&self.shape, &[(self.data, &self.strides)], NestOrder::KNoFlip);
            // SAFETY: the bytes of all elements can be read, see `tobytes`.
            unsafe {
                nest.run(|p, s, n| {
                    for i in 0..n as isize {
                        let element = p[0].wrapping_offset(i * s[0]);
                        out.extend_from_slice(std::slice::from_raw_parts(element, size));
                    }
                    Ok(())
                })?;
            }
        }
        Ok(out)
    }
}

/// `NPY_NEEDS_INIT`: has NumPy decided that memory of this dtype must be initialised?
fn needs_init(dtype: &DType) -> bool {
    match dtype.subarray_parts() {
        Some((base, _)) => needs_init(base),
        None => match dtype.fields() {
            Some(fields) => fields.iter().any(|f| needs_init(&f.dtype)),
            None => dtype.is_refcounted() || dtype.num() == TypeNum::Unicode,
        },
    }
}
