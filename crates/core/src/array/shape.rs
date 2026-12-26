//! Reshaping and rearranging axes (`shape.c`, `getset.c`, `fromnumeric.py`,
//! `numeric.py`, `shape_base.py`, `lib/_shape_base_impl.py`).

use smallvec::SmallVec;

use super::{ArrayFlags, NdArray, references_fit, strides_for};
use crate::args::{
    Axis, Dims, IntoNewShape, MAXDIMS, NewShape, Order, Strides, checked_nbytes,
    normalize_axis_index, normalize_axis_tuple,
};
use crate::error::Result;
use crate::object::{self, ObjectRef};
use crate::scalar::Scalar;
use crate::storage::Storage;
use crate::strided::best_axis_order;
use crate::warnings::{self, Category};
use crate::{bail, err};

/// Options of [`NdArray::reshape_with`].
#[derive(Clone, Debug)]
pub struct ReshapeOpts {
    /// Order in which the elements are read and written: `C`, `F` or `A`.
    pub order: Order,
    /// `None` copies if it is necessary, `Some(true)` always, and `Some(false)` makes
    /// it an error if a copy would be necessary.
    pub copy: Option<bool>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ReshapeOpts {
    fn default() -> Self {
        ReshapeOpts { order: Order::C, copy: None, __more: () }
    }
}

/// The target of a reshape as error messages show it (`convert_shape_to_string`).
fn fmt_new_shape(shape: &[isize]) -> String {
    let start = shape.iter().position(|&n| n >= 0).unwrap_or(shape.len());
    let mut text = String::from("(");
    for (i, &n) in shape.iter().enumerate().skip(start) {
        if i > start {
            text.push(',');
        }
        match n {
            0.. => text.push_str(&n.to_string()),
            _ => text.push_str("newaxis"),
        }
    }
    // A single entry gets a comma only if nothing was left out before it.
    text.push_str(if shape.len() == 1 && start == 0 { ",)" } else { ")" });
    text
}

/// Replace the one negative entry (any negative number will do).
fn fix_unknown_dimension(size: usize, shape: &[isize]) -> Result<Dims> {
    let mut known = Some(1isize);
    let mut unknown = None;
    for (i, &n) in shape.iter().enumerate() {
        if n < 0 {
            if unknown.replace(i).is_some() {
                bail!(Value, "can only specify one unknown dimension");
            }
        } else {
            known = known.and_then(|k| k.checked_mul(n));
        }
    }
    let mut out: Dims = shape.iter().map(|&n| n as usize).collect();
    let known = known.map(|k| k as usize);
    let fits = match (unknown, known) {
        (_, None) | (Some(_), Some(0)) => false,
        (Some(i), Some(k)) => {
            out[i] = size / k;
            size.is_multiple_of(k)
        }
        (None, Some(k)) => k == size,
    };
    if !fits {
        bail!(Value, "cannot reshape array of size {size} into shape {}", fmt_new_shape(shape));
    }
    Ok(out)
}

/// Strides with which the memory of `a` has the new shape, if there are any
/// (`_attempt_nocopy_reshape`). `a` must not be empty.
///
/// Runs of old and new axes with the same number of elements are matched. If the
/// old axes of a run are contiguous among themselves, the new ones can be laid out
/// over them.
fn nocopy_strides(a: &NdArray, shape: &[usize], fortran: bool) -> Option<Strides> {
    let (mut old, mut old_strides) = (Dims::new(), Strides::new());
    for (&n, &s) in a.shape.iter().zip(&a.strides).filter(|(n, _)| **n != 1) {
        old.push(n);
        old_strides.push(s);
    }
    let mut st: Strides = SmallVec::from_elem(0, shape.len());
    let (mut oi, mut ni) = (0, 0);
    while ni < shape.len() && oi < old.len() {
        let (mut oj, mut nj) = (oi + 1, ni + 1);
        let (mut np, mut op) = (shape[ni], old[oi]);
        // The total sizes agree, so neither index runs over the end.
        while np != op {
            if np < op {
                np *= shape[nj];
                nj += 1;
            } else {
                op *= old[oj];
                oj += 1;
            }
        }
        for k in oi..oj - 1 {
            let contiguous = if fortran {
                old_strides[k + 1] == (old[k] as isize).wrapping_mul(old_strides[k])
            } else {
                old_strides[k] == (old[k + 1] as isize).wrapping_mul(old_strides[k + 1])
            };
            if !contiguous {
                return None;
            }
        }
        if fortran {
            st[ni] = old_strides[oi];
            for k in ni + 1..nj {
                st[k] = st[k - 1] * shape[k - 1] as isize;
            }
        } else {
            st[nj - 1] = old_strides[oj - 1];
            for k in (ni + 1..nj).rev() {
                st[k - 1] = st[k] * shape[k] as isize;
            }
        }
        (oi, ni) = (oj, nj);
    }
    // What is left are axes of length one.
    let mut last = match ni {
        0 => a.itemsize() as isize,
        _ => st[ni - 1],
    };
    if fortran && ni > 0 {
        last = last.wrapping_mul(shape[ni - 1] as isize);
    }
    st[ni..].fill(last);
    Some(st)
}

impl NdArray {
    /// `order='A'` resolved for this array.
    fn c_or_f(&self, order: Order) -> Order {
        match order {
            Order::A if self.flags.fnc() => Order::F,
            Order::A => Order::C,
            other => other,
        }
    }

    /// The same memory with another layout that is known to be right.
    fn relayout(&self, offset: isize, shape: Dims, strides: Strides) -> NdArray {
        let data = self.data.wrapping_offset(offset);
        debug_assert!(references_fit(self, data, &self.dtype, &shape, &strides));
        // SAFETY: callers only rearrange axes that exist, so the view reaches the
        // same elements.
        unsafe { self.view_raw(data, self.dtype.clone(), shape, strides) }
    }

    /// Same elements, in C order, in another shape. One entry may be `-1` and is
    /// then computed. The result shares memory with `self` if possible, otherwise
    /// it is a copy.
    pub fn reshape(&self, shape: impl IntoNewShape) -> Result<NdArray> {
        self.reshape_impl(&shape.into_new_shape(), Order::C, None)
    }

    /// [`NdArray::reshape`] with an order (`a.reshape(shape, order=..)`).
    pub fn reshape_order(&self, shape: impl IntoNewShape, order: Order) -> Result<NdArray> {
        self.reshape_impl(&shape.into_new_shape(), order, None)
    }

    /// [`NdArray::reshape`] with all options.
    pub fn reshape_with(&self, shape: impl IntoNewShape, opts: &ReshapeOpts) -> Result<NdArray> {
        self.reshape_impl(&shape.into_new_shape(), opts.order, opts.copy)
    }

    /// `PyArray_Newshape`
    fn reshape_impl(&self, shape: &[isize], order: Order, copy: Option<bool>) -> Result<NdArray> {
        let order = match self.c_or_f(order) {
            Order::K => bail!(Value, "order 'K' is not permitted for reshaping"),
            order => order,
        };
        if shape.len() > MAXDIMS {
            bail!(
                Value,
                "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
                shape.len()
            );
        }
        let same = shape.iter().zip(&self.shape).all(|(&n, &old)| n == old as isize);
        if shape.len() == self.ndim() && copy != Some(true) && same {
            return Ok(self.view());
        }
        let shape = fix_unknown_dimension(self.size(), shape)?;
        checked_nbytes(&shape, self.itemsize())?;
        let contiguous = match order {
            Order::F => self.is_f_contiguous(),
            _ => self.is_c_contiguous(),
        };
        if copy != Some(true) && !contiguous {
            if let Some(st) = nocopy_strides(self, &shape, order == Order::F) {
                return Ok(self.relayout(0, shape, st));
            }
            if copy == Some(false) {
                bail!(Value, "Unable to avoid creating a copy while reshaping.");
            }
        }
        if copy == Some(true) || !contiguous {
            // The elements of the copy may be larger: strings have at least one character.
            let a = self.copy_order(order)?;
            let st = strides_for(&shape, a.itemsize(), order);
            return Ok(a.relayout(0, shape, st));
        }
        let st = strides_for(&shape, self.itemsize(), order);
        Ok(self.relayout(0, shape, st))
    }

    /// Change the shape of this handle in place (`a.shape = ..`), which fails if
    /// the elements would have to move. Deprecated by NumPy, hence the warning; use
    /// [`NdArray::reshape`].
    pub fn set_shape(&mut self, shape: impl IntoNewShape) -> Result<()> {
        warnings::warn(
            Category::Deprecation,
            "Setting the shape on a NumPy array has been deprecated in NumPy 2.5.\n\
             As an alternative, you can create a new view using np.reshape \
             (with copy=False if needed).",
        )?;
        self.set_shape_unwarned(&shape.into_new_shape())
    }

    /// `ndarray._set_shape`: [`NdArray::set_shape`] without the warning.
    pub fn set_shape_unwarned(&mut self, shape: &[isize]) -> Result<()> {
        let new = self.reshape_impl(shape, Order::C, None)?;
        if new.data != self.data {
            bail!(
                Attribute,
                "Incompatible shape for in-place modification. Use `.reshape()` to make a copy \
                 with the desired shape."
            );
        }
        self.set_layout(&new);
        Ok(())
    }

    /// Change the strides of this handle in place (`a.strides = ..`). Deprecated by
    /// NumPy, hence the warning; use [`crate::array::stride_tricks::as_strided`].
    pub fn set_strides(&mut self, strides: &[isize]) -> Result<()> {
        warnings::warn(
            Category::Deprecation,
            "Setting the strides on a NumPy array has been deprecated in NumPy 2.4.\n\
             As an alternative, you can create a new view using \
             np.lib.stride_tricks.as_strided.",
        )?;
        if strides.len() != self.ndim() {
            bail!(Value, "strides must be  same length as shape ({})", self.ndim());
        }
        let strides = Strides::from_slice(strides);
        match self.view_layout(0, self.shape.clone(), strides) {
            Ok(new) => self.set_layout(&new),
            Err(_) => bail!(Value, "strides is not compatible with available memory"),
        }
        Ok(())
    }

    /// Change shape and size of this array in place (`a.resize(shape, refcheck)`).
    /// New elements are zero.
    ///
    /// The memory must be contiguous and owned by this array. With `refcheck`, it
    /// must not be shared either: no views and no other handles. Without, those
    /// keep the old memory; they never see the resized one.
    pub fn resize_in_place(&mut self, shape: impl IntoNewShape, refcheck: bool) -> Result<()> {
        let shape = shape.into_new_shape();
        if shape.len() > MAXDIMS {
            bail!(
                Value,
                "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
                shape.len()
            );
        }
        if !self.flags.forc() {
            bail!(Value, "resize only works on single-segment arrays");
        }
        // The first zero, negative number or overflow counts. NumPy keeps negative
        // lengths behind a zero, which makes no sense for an array.
        let mut size = 1usize;
        for &n in &shape {
            if n < 0 {
                bail!(Value, "negative dimensions not allowed");
            }
            size = match size.checked_mul(n as usize) {
                Some(size) if size <= isize::MAX as usize => size,
                _ => bail!(Memory, ""),
            };
        }
        let shape: Dims = shape.iter().map(|&n| n as usize).collect();
        let item = self.itemsize();
        let nbytes = checked_nbytes(&shape, item).map_err(|_| err!(Memory, ""))?;
        debug_assert_eq!(nbytes, size * item);
        let (old_nbytes, fortran) = (self.nbytes(), self.flags.fnc());
        if nbytes != old_nbytes {
            if !self.flags.contains(ArrayFlags::OWNDATA) {
                bail!(Value, "cannot resize this array: it does not own its data");
            }
            if refcheck && !self.storage.is_unique() {
                bail!(
                    Value,
                    "cannot resize an array that references or is referenced\n\
                     by another object in this way.\n\
                     Use the np.resize function to get a new resized copy or\n \
                     set refcheck=False to disable this check"
                );
            }
            // Faster than a new block, but only without references and other handles.
            let is_whole =
                self.data == self.storage.as_ptr() && self.storage.nbytes() == old_nbytes;
            if is_whole && item > 0 && self.storage.try_resize(nbytes) {
                self.data = self.storage.as_ptr();
            } else {
                let mut storage = Storage::zeroed(nbytes)
                    .ok_or_else(|| err!(Memory, "cannot allocate memory for array"))?;
                storage.set_owner_read_only(self.storage.is_owner_read_only());
                let kept = nbytes.min(old_nbytes);
                // SAFETY: both blocks have at least `kept` bytes, the array is contiguous,
                // and nothing refers to the new block yet. The references copied are
                // registered for the new block after they have been counted.
                unsafe {
                    let new = storage.as_ptr();
                    new.copy_from_nonoverlapping(self.data, kept);
                    object::clone_elements(new, &self.dtype, kept / item);
                    storage.set_items(&self.dtype, nbytes / item);
                    fill_zero_objects(self, new, kept / item, nbytes / item)?;
                }
                self.data = storage.as_ptr();
                // The old block goes away here, or stays with those who still use it.
                self.storage = storage;
            }
        }
        self.strides = strides_for(&shape, item, if fortran { Order::F } else { Order::C });
        self.shape = shape;
        let contiguity = ArrayFlags::C_CONTIGUOUS | ArrayFlags::F_CONTIGUOUS;
        let before = self.flags & contiguity;
        self.update_flags();
        if self.shape.is_empty() {
            // NumPy forgets to do so for a single element.
            self.flags = (self.flags - contiguity) | before;
        }
        Ok(())
    }

    /// One-dimensional array of all elements, in C order (`a.ravel()`): a view if
    /// they are contiguous in memory, otherwise a copy.
    pub fn ravel(&self) -> Result<NdArray> {
        self.ravel_order(Order::C)
    }

    /// [`NdArray::ravel`] in another order. `K` is the order in memory, where axes
    /// with negative strides are read forward nevertheless.
    pub fn ravel_order(&self, order: Order) -> Result<NdArray> {
        let order = match order {
            Order::K if self.is_c_contiguous() => Order::C,
            Order::K if self.is_f_contiguous() => Order::F,
            order => self.c_or_f(order),
        };
        let contiguous = match order {
            Order::C => self.is_c_contiguous(),
            Order::F => self.is_f_contiguous(),
            _ => {
                if let Some(v) = self.ravel_permuted() {
                    return Ok(v);
                }
                false
            }
        };
        if contiguous { self.reshape_impl(&[-1], order, None) } else { self.flatten_order(order) }
    }

    /// One-dimensional view if the axes in the order of their strides are
    /// contiguous.
    fn ravel_permuted(&self) -> Option<NdArray> {
        let item = self.itemsize() as isize;
        let mut axes: SmallVec<[usize; 4]> = (0..self.ndim()).collect();
        axes.sort_by_key(|&i| self.strides[i].unsigned_abs());
        let mut stride = item;
        // NumPy sorts by descending stride and starts from the end.
        for &i in &axes {
            if self.shape[i] == 1 {
                continue;
            }
            if self.strides[i] != stride {
                return None;
            }
            stride = stride.wrapping_mul(self.shape[i] as isize);
        }
        let (n, st) = (Dims::from_slice(&[self.size()]), Strides::from_slice(&[item]));
        Some(self.relayout(0, n, st))
    }

    /// One-dimensional copy of all elements in C order (`a.flatten()`).
    pub fn flatten(&self) -> Result<NdArray> {
        self.flatten_order(Order::C)
    }

    /// [`NdArray::flatten`] in another order.
    pub fn flatten_order(&self, order: Order) -> Result<NdArray> {
        // A copy in the order asked for is contiguous when read in that order.
        let mut a = match self.c_or_f(order) {
            Order::K => {
                // The order of NumPy's iterator. A copy in `K` order sorts the axes in
                // another way.
                let axes = best_axis_order(&self.shape, &[&self.strides]);
                self.permuted(&axes).copy_order(Order::C)?
            }
            order => self.copy_order(order)?,
        };
        let n = a.size();
        a.shape = Dims::from_slice(&[n]);
        a.strides = Strides::from_slice(&[if a.nbytes() == 0 { 0 } else { a.itemsize() as isize }]);
        a.update_flags();
        Ok(a)
    }

    /// Reverse the axes (`a.T`).
    pub fn t(&self) -> NdArray {
        let mut v = self.view();
        v.shape.reverse();
        v.strides.reverse();
        v.update_flags();
        v
    }

    /// Permute the axes: axis `i` of the result is axis `axes[i]` of `self`. `None`
    /// reverses them (`a.transpose(axes)`).
    pub fn transpose(&self, axes: impl Into<Axis>) -> Result<NdArray> {
        match axes.into() {
            Axis::None => Ok(self.t()),
            Axis::One(i) => self.transpose_axes(&[i]),
            Axis::Many(v) => self.transpose_axes(&v),
        }
    }

    fn transpose_axes(&self, axes: &[isize]) -> Result<NdArray> {
        if axes.len() != self.ndim() {
            bail!(Value, "axes don't match array");
        }
        let mut order: SmallVec<[usize; 4]> = SmallVec::new();
        for &a in axes {
            let a = normalize_axis_index(a, self.ndim(), None)?;
            if order.contains(&a) {
                bail!(Value, "repeated axis in transpose");
            }
            order.push(a);
        }
        Ok(self.permuted(&order))
    }

    /// The axes in the given order, which must be a permutation.
    fn permuted(&self, order: &[usize]) -> NdArray {
        let mut v = self.view();
        for (to, &from) in order.iter().enumerate() {
            v.shape[to] = self.shape[from];
            v.strides[to] = self.strides[from];
        }
        v.update_flags();
        v
    }

    /// Transpose the last two axes (`a.mT`).
    pub fn m_t(&self) -> Result<NdArray> {
        let n = self.ndim();
        if n < 2 {
            bail!(Value, "matrix transpose with ndim < 2 is undefined");
        }
        Ok(self.swapped(n - 2, n - 1))
    }

    fn swapped(&self, i: usize, j: usize) -> NdArray {
        let mut v = self.view();
        v.shape.swap(i, j);
        v.strides.swap(i, j);
        v.update_flags();
        v
    }

    /// Exchange two axes (`a.swapaxes(axis1, axis2)`).
    pub fn swapaxes(&self, axis1: isize, axis2: isize) -> Result<NdArray> {
        let i = normalize_axis_index(axis1, self.ndim(), Some("axis1"))?;
        let j = normalize_axis_index(axis2, self.ndim(), Some("axis2"))?;
        Ok(self.swapped(i, j))
    }

    /// Remove axes of length one: all of them for `None` (`a.squeeze(axis)`).
    pub fn squeeze(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        let axis = axis.into();
        let mut drop: SmallVec<[bool; 8]> = SmallVec::from_elem(false, self.ndim());
        if axis.is_none() {
            drop.iter_mut().zip(&self.shape).for_each(|(d, &n)| *d = n == 1);
        } else {
            for i in axis.resolve_reduce(self.ndim())? {
                if self.shape[i] != 1 {
                    bail!(
                        Value,
                        "cannot select an axis to squeeze out which has size not equal to one"
                    );
                }
                drop[i] = true;
            }
        }
        if !drop.contains(&true) {
            return Ok(self.clone());
        }
        let mut v = self.view();
        let mut keep = drop.iter().map(|d| !d);
        v.shape.retain(|_| keep.next().unwrap());
        let mut keep = drop.iter().map(|d| !d);
        v.strides.retain(|_| keep.next().unwrap());
        v.update_flags();
        Ok(v)
    }

    /// New axes of length one and stride zero at the given increasing positions of
    /// the result, like indexing with `np.newaxis`.
    fn with_new_axes(&self, at: &[usize]) -> NdArray {
        let mut v = self.view();
        for &i in at {
            v.shape.insert(i, 1);
            v.strides.insert(i, 0);
        }
        v.update_flags();
        v
    }
}

/// `np.zeros` of dtype object holds the integer 0 in every element, and so do the
/// elements that `resize` adds to an array of objects or structures with objects.
///
/// # Safety
/// `new` must point to `to` elements of the dtype of `a`; those from `from` on must
/// be zeroed.
pub(super) unsafe fn fill_zero_objects(
    a: &NdArray,
    new: *mut u8,
    from: usize,
    to: usize,
) -> Result<()> {
    let mut references = super::References::new();
    super::push_references(&a.dtype, 0, &mut references);
    references.retain(|r| r.kind == crate::dtype::TypeNum::Object);
    if references.is_empty() || from >= to || !a.is_writeable() {
        return Ok(());
    }
    let zero = object::runtime().from_scalar(&Scalar::I64(0))?;
    for i in from..to {
        for r in &references {
            unsafe { ObjectRef::store(zero.clone(), new.add(i * a.itemsize() + r.at)) };
        }
    }
    Ok(())
}

/// [`NdArray::reshape`]
pub fn reshape(a: &NdArray, shape: impl IntoNewShape) -> Result<NdArray> {
    a.reshape(shape)
}

/// [`NdArray::ravel`]
pub fn ravel(a: &NdArray) -> Result<NdArray> {
    a.ravel()
}

/// [`NdArray::transpose`]
pub fn transpose(a: &NdArray, axes: impl Into<Axis>) -> Result<NdArray> {
    a.transpose(axes)
}

/// Another name of [`transpose`].
pub fn permute_dims(a: &NdArray, axes: impl Into<Axis>) -> Result<NdArray> {
    a.transpose(axes)
}

/// Transpose a matrix or a stack of matrices: exchange the last two axes.
pub fn matrix_transpose(a: &NdArray) -> Result<NdArray> {
    if a.ndim() < 2 {
        bail!(Value, "Input array must be at least 2-dimensional, but it is {}", a.ndim());
    }
    a.m_t()
}

/// [`NdArray::swapaxes`]
pub fn swapaxes(a: &NdArray, axis1: isize, axis2: isize) -> Result<NdArray> {
    a.swapaxes(axis1, axis2)
}

/// [`NdArray::squeeze`]
pub fn squeeze(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    a.squeeze(axis)
}

/// Axis numbers as a list; a single one is a list of one.
fn axis_list(axis: Axis) -> Result<SmallVec<[isize; 4]>> {
    match axis {
        Axis::None => Err(err!(Type, "'NoneType' object is not iterable")),
        Axis::One(i) => Ok(SmallVec::from_slice(&[i])),
        Axis::Many(v) => Ok(v),
    }
}

/// Move axes to new positions; the others keep their order (`np.moveaxis`).
pub fn moveaxis(
    a: &NdArray,
    source: impl Into<Axis>,
    destination: impl Into<Axis>,
) -> Result<NdArray> {
    let (source, destination) = (axis_list(source.into())?, axis_list(destination.into())?);
    let source = normalize_axis_tuple(&source, a.ndim(), Some("source"), false)?;
    let destination = normalize_axis_tuple(&destination, a.ndim(), Some("destination"), false)?;
    if source.len() != destination.len() {
        bail!(Value, "`source` and `destination` arguments must have the same number of elements");
    }
    let mut order: SmallVec<[usize; 4]> = (0..a.ndim()).filter(|n| !source.contains(n)).collect();
    let mut moves: SmallVec<[(usize, usize); 4]> =
        destination.iter().copied().zip(source.iter().copied()).collect();
    moves.sort_unstable();
    for (to, from) in moves {
        order.insert(to, from);
    }
    Ok(a.permuted(&order))
}

/// Move `axis` backwards until it lies before the axis `start` (`np.rollaxis`,
/// where `start` is 0 by default). Prefer [`moveaxis`].
pub fn rollaxis(a: &NdArray, axis: isize, start: isize) -> Result<NdArray> {
    let n = a.ndim();
    let axis = normalize_axis_index(axis, n, None)?;
    let shifted = if start < 0 { start.saturating_add_unsigned(n) } else { start };
    if !(0..n as isize + 1).contains(&shifted) {
        bail!(Axis, "'start' arg requires -{n} <= start < {}, but {shifted} was passed in", n + 1);
    }
    let mut to = shifted as usize;
    if axis < to {
        to -= 1; // the axis has been removed by then
    }
    let mut order: SmallVec<[usize; 4]> = (0..n).filter(|&i| i != axis).collect();
    order.insert(to, axis);
    Ok(a.permuted(&order))
}

/// Insert axes of length one at the given positions of the result
/// (`np.expand_dims`).
pub fn expand_dims(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    let axis = axis_list(axis.into())?;
    let ndim = axis.len() + a.ndim();
    let axis = normalize_axis_tuple(&axis, ndim, None, false)?;
    let mut old = a.shape().iter().map(|&n| n as isize);
    let shape: NewShape =
        (0..ndim).map(|i| if axis.contains(&i) { 1 } else { old.next().unwrap() }).collect();
    a.reshape(shape)
}

/// `a` itself, or a view with one axis if it has none (`np.atleast_1d`, for each of
/// several arrays: call it on each).
pub fn atleast_1d(a: &NdArray) -> NdArray {
    match a.ndim() {
        0 => with_ones(a, 1),
        _ => a.clone(),
    }
}

/// `a` itself, or a view with axes added in front (`np.atleast_2d`).
pub fn atleast_2d(a: &NdArray) -> NdArray {
    match a.ndim() {
        0 => with_ones(a, 2),
        1 => a.with_new_axes(&[0]),
        _ => a.clone(),
    }
}

/// `a` itself, or a view of shape `(1, n, 1)` or `(m, n, 1)` (`np.atleast_3d`).
pub fn atleast_3d(a: &NdArray) -> NdArray {
    match a.ndim() {
        0 => with_ones(a, 3),
        1 => a.with_new_axes(&[0, 2]),
        2 => a.with_new_axes(&[2]),
        _ => a.clone(),
    }
}

/// Reshape a zero-dimensional array to `(1, 1, ..)`.
fn with_ones(a: &NdArray, ndim: usize) -> NdArray {
    let st = SmallVec::from_elem(a.itemsize() as isize, ndim);
    a.relayout(0, SmallVec::from_elem(1, ndim), st)
}
