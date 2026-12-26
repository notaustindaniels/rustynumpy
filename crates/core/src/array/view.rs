//! The same memory seen as another type (`common.c::_check_compatibility_with_new_dtype`,
//! `methods.c::PyArray_GetField`, `getset.c`, `PyArray_Byteswap` and the
//! `copyswapn` functions of `arraytypes.c.src`).

use smallvec::SmallVec;

use super::shape::fill_zero_objects;
use super::{NdArray, references_fit};
use crate::args::{Dims, Order, Strides, c_strides, checked_nbytes, with_subarray};
use crate::dtype::{ByteOrder, DType, DTypeClass, Field, IntoDType, TypeNum};
use crate::error::Result;
use crate::object::{self, ObjectRef};
use crate::operand::Operand;
use crate::scalar::Scalar;
use crate::strided::{LoopNest, NestOrder};
use crate::warnings::{self, Category};
use crate::{bail, err};

impl NdArray {
    /// View of the same bytes as another dtype (`a.view(dtype)`). If the sizes
    /// differ, the last axis, which has to be contiguous, becomes longer or
    /// shorter. Memory with references can only be seen as what it is.
    pub fn view_dtype(&self, dtype: impl IntoDType) -> Result<NdArray> {
        self.view_as(dtype.into_dtype()?)
    }

    fn view_as(&self, new: DType) -> Result<NdArray> {
        let old = &self.dtype;
        if (old.is_refcounted() || new.is_refcounted()) && !old.is_equivalent(&new) {
            bail!(Type, "Cannot change data-type for array of references.");
        }
        let (old_size, new_size) = (old.itemsize(), new.itemsize());
        if new.subarray_parts().is_some() {
            if old_size != new_size {
                bail!(
                    Value,
                    "Changing the dtype to a subarray type is only supported if the total \
                     itemsize is unchanged"
                );
            }
            return self.view_at(0, new);
        }
        if old_size == new_size {
            return self.view_at(0, new);
        }
        if new.is_unsized() && new.num() == TypeNum::Void {
            return self.view_at(0, DType::void(old_size));
        }
        let Some(last) = self.ndim().checked_sub(1) else {
            bail!(
                Value,
                "Changing the dtype of a 0d array is only supported if the itemsize is unchanged"
            );
        };
        let n = self.shape[last];
        if n != 1 && self.size() != 0 && self.strides[last] != old_size as isize {
            bail!(
                Value,
                "To change to a dtype of a different size, the last axis must be contiguous"
            );
        }
        let (mut shape, mut strides) = (self.shape.clone(), self.strides.clone());
        if new_size < old_size {
            if new_size == 0 || old_size % new_size != 0 {
                bail!(
                    Value,
                    "When changing to a smaller dtype, its size must be a divisor of the size of \
                     original dtype"
                );
            }
            // A zero-length axis may stand before an enormous one.
            shape[last] = n.saturating_mul(old_size / new_size);
        } else {
            if !(n * old_size).is_multiple_of(new_size) {
                bail!(
                    Value,
                    "When changing to a larger dtype, its size must be a divisor of the total \
                     size in bytes of the last axis of the array."
                );
            }
            shape[last] = n * old_size / new_size;
        }
        strides[last] = new_size as isize;
        checked_nbytes(&shape, new_size)?;
        self.raw_view(0, new, shape, strides)
    }

    /// Each element from byte `offset` on as `dtype`, which has to fit into it.
    /// The dimensions of a subarray dtype are added to those of the array.
    fn view_at(&self, offset: usize, dtype: DType) -> Result<NdArray> {
        let (shape, mut strides) = (self.shape.clone(), self.strides.clone());
        let (base, sub) = dtype.array_parts();
        if sub.is_empty() {
            return self.raw_view(offset, dtype, shape, strides);
        }
        let shape = with_subarray(&shape, &sub)?;
        strides.extend_from_slice(&c_strides(&sub, base.itemsize()));
        checked_nbytes(&shape, base.itemsize())?;
        self.raw_view(offset, base.clone(), shape, strides)
    }

    /// The caller has checked that the bytes lie inside the elements of `self` and
    /// that NumPy allows the dtype.
    fn raw_view(
        &self,
        offset: usize,
        dtype: DType,
        shape: Dims,
        strides: Strides,
    ) -> Result<NdArray> {
        let data = self.data.wrapping_add(offset);
        if !references_fit(self, data, &dtype, &shape, &strides) {
            bail!(Type, "Cannot change data-type for array of references.");
        }
        // SAFETY: within the elements of `self`, references seen as what they are,
        // and size checked by the caller; plain memory may be seen as anything.
        Ok(unsafe { self.view_raw(data, dtype, shape, strides) })
    }

    /// Change the dtype of this handle in place (`a.dtype = ..`). Deprecated by
    /// NumPy, hence the warning; use [`NdArray::view_dtype`].
    pub fn set_dtype(&mut self, dtype: impl IntoDType) -> Result<()> {
        warnings::warn(
            Category::Deprecation,
            "Setting the dtype on a NumPy array has been deprecated in NumPy 2.5.\n\
             Instead of changing the dtype on an array x, create a new array with \
             x.view(new_dtype)",
        )?;
        self.set_dtype_unwarned(dtype.into_dtype()?)
    }

    /// `ndarray._set_dtype`: [`NdArray::set_dtype`] without the warning.
    pub fn set_dtype_unwarned(&mut self, dtype: DType) -> Result<()> {
        let v = self.view_as(dtype)?;
        self.dtype = v.dtype;
        self.shape = v.shape;
        self.strides = v.strides;
        self.update_flags();
        Ok(())
    }

    /// The bytes from `offset` on of each element as `dtype`
    /// (`a.getfield(dtype, offset)`).
    pub fn getfield(&self, dtype: impl IntoDType, offset: isize) -> Result<NdArray> {
        let new = dtype.into_dtype()?;
        let old = &self.dtype;
        if (old.is_refcounted() || new.is_refcounted())
            && !(offset == 0 && old.is_equivalent(&new))
            && !old.fields().is_some_and(|fields| {
                let same = |f: &Field| f.offset as isize == offset && f.dtype.is_equivalent(&new);
                fields.iter().any(same)
            })
        {
            bail!(Type, "Cannot get/set field of an object array");
        }
        if new.itemsize() > old.itemsize() {
            bail!(Value, "new type is larger than original type");
        }
        if offset < 0 {
            bail!(Value, "offset is negative");
        }
        if offset as usize > old.itemsize() - new.itemsize() {
            bail!(Value, "new type plus offset is larger than original type");
        }
        self.view_at(offset as usize, new)
    }

    /// Assign to the bytes from `offset` on of each element, seen as `dtype`
    /// (`a.setfield(value, dtype, offset)`).
    pub fn setfield(
        &self,
        value: impl Into<Operand>,
        dtype: impl IntoDType,
        offset: isize,
    ) -> Result<()> {
        self.require_writeable("assignment destination")?;
        self.getfield(dtype, offset)?.assign_operand(&value.into())
    }

    /// View of one field of a structured array (`a[name]`), found by name or title.
    pub fn field_view(&self, name: &str) -> Result<NdArray> {
        if !self.dtype.has_fields() {
            bail!(
                Index,
                "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer \
                 or boolean arrays are valid indices"
            );
        }
        match self.dtype.field(name) {
            Some(f) => self.view_at(f.offset, f.dtype.clone()),
            None => Err(err!(Value, "no field of name {name}")),
        }
    }

    // ----------------------------------------------------------------- //
    // Real and imaginary parts
    // ----------------------------------------------------------------- //

    /// The real or imaginary part of a complex array as a view.
    fn complex_part(&self, imaginary: bool) -> Option<NdArray> {
        let part = match self.dtype.num() {
            TypeNum::CFloat => DType::F32,
            TypeNum::CDouble => DType::F64,
            TypeNum::CLongDouble => DType::LONGDOUBLE,
            _ => return None,
        };
        let order = if self.dtype.is_swapped() { ByteOrder::Swapped } else { ByteOrder::Native };
        let offset = if imaginary { part.itemsize() } else { 0 };
        let part = part.with_byteorder(order);
        Some(self.view_at(offset, part).expect("complex numbers have two parts"))
    }

    /// Real part (`a.real`): a view of a complex array, a read-only array of the
    /// `real` attributes of objects, and the array itself for every other dtype.
    pub fn real(&self) -> Result<NdArray> {
        match self.dtype.num() {
            TypeNum::Object => self.object_part("real"),
            _ => Ok(self.complex_part(false).unwrap_or_else(|| self.clone())),
        }
    }

    /// Imaginary part (`a.imag`): a view of a complex array, a read-only array of
    /// the `imag` attributes of objects, and read-only zeros for every other dtype.
    pub fn imag(&self) -> Result<NdArray> {
        if let Some(v) = self.complex_part(true) {
            return Ok(v);
        }
        if self.dtype.num() == TypeNum::Object {
            return self.object_part("imag");
        }
        let order = if self.flags.fnc() { Order::F } else { Order::C };
        // New strings have at least one character.
        let dtype = match self.dtype.num() {
            TypeNum::String if self.itemsize() == 0 => DType::bytes(1),
            TypeNum::Unicode if self.itemsize() == 0 => {
                DType::str_(1).with_byteorder(self.dtype.byteorder())
            }
            _ => self.dtype.clone(),
        };
        let mut a = NdArray::zeros_order(self.shape.clone(), &dtype, order)?;
        // SAFETY: the array is new and contiguous.
        unsafe { fill_zero_objects(&a, a.data, 0, a.size()) }?;
        a.set_writeable(false)?;
        Ok(a)
    }

    /// New array with an attribute of each object. Objects without it count as real
    /// numbers.
    fn object_part(&self, name: &str) -> Result<NdArray> {
        // SAFETY: arrays of objects are zeroed.
        let mut out =
            unsafe { NdArray::uninit_k_order(&self.shape, DType::OBJECT, &[&self.strides]) }?;
        let rt = object::runtime();
        let ops = [(out.data, &out.strides[..]), (self.data, &self.strides[..])];
        let nest = LoopNest::new(&self.shape, &ops, NestOrder::KNoFlip);
        // SAFETY: both arrays hold objects at these places and stay alive.
        unsafe {
            nest.run(|p, s, n| {
                for i in 0..n as isize {
                    let x = ObjectRef::load(p[1].offset(i * s[1]));
                    let v = match rt.get_attr(&x, name)? {
                        Some(v) => v,
                        None if name == "imag" => rt.from_scalar(&Scalar::I64(0))?,
                        None => x,
                    };
                    ObjectRef::store(v, p[0].offset(i * s[0]));
                }
                Ok(())
            })?;
        }
        out.set_writeable(false)?;
        Ok(out)
    }

    /// `a.real = value`. For an array that is not complex this sets the elements.
    pub fn set_real(&self, value: impl Into<Operand>) -> Result<()> {
        if self.dtype.num() == TypeNum::Object {
            bail!(Type, "Cannot set real part when `.real` isn't a view.");
        }
        match self.complex_part(false) {
            Some(v) => v.assign_operand(&value.into()),
            None => self.assign_operand(&value.into()),
        }
    }

    /// `a.imag = value`, for complex arrays only.
    pub fn set_imag(&self, value: impl Into<Operand>) -> Result<()> {
        match self.complex_part(true) {
            Some(v) => v.assign_operand(&value.into()),
            None if self.dtype.num() == TypeNum::Object => {
                bail!(Type, "Cannot set imaginary part when `.imag` isn't a view.")
            }
            None => bail!(Type, "Cannot set imaginary part of non-complex array."),
        }
    }

    // ----------------------------------------------------------------- //
    // Byte order
    // ----------------------------------------------------------------- //

    /// Swap the bytes of every number, in a copy or in place, without changing the
    /// dtype (`a.byteswap(inplace)`), so the values change. In place, the result is
    /// another handle to `self`.
    pub fn byteswap(&self, inplace: bool) -> Result<NdArray> {
        if inplace {
            self.require_writeable("array to be byte-swapped")?;
        }
        let mut units = Units::new();
        push_units(&self.dtype, 0, &mut units)?;
        let out = if inplace { self.clone() } else { self.copy_order(Order::A)? };
        if units.is_empty() {
            return Ok(out);
        }
        let nest = LoopNest::new(&out.shape, &[(out.data, &out.strides)], NestOrder::Any);
        // SAFETY: the units lie inside the elements and hold no references.
        unsafe {
            nest.run(|p, s, n| {
                for u in &units {
                    let first = p[0].add(u.at);
                    if u.count == 1 {
                        swap_run(first, s[0], n, u.size);
                    } else if s[0] == (u.size * u.count) as isize {
                        swap_run(first, u.size as isize, n * u.count, u.size);
                    } else {
                        for i in 0..n as isize {
                            swap_run(first.offset(i * s[0]), u.size as isize, u.count, u.size);
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(out)
    }

    /// The same memory with the dtype in another byte order, so the values change:
    /// `a.view(a.dtype.newbyteorder(order))`. See [`DType::newbyteorder`].
    pub fn newbyteorder(&self, order: &str) -> Result<NdArray> {
        self.view_as(self.dtype.newbyteorder(order)?)
    }
}

impl DType {
    /// The error of functions that copy element by element with `copyswap` (`np.place`,
    /// `a.flat = v`), if this is a structure with a field whose class does not have it. Classes
    /// without it are fine on their own, and so are structures with references, because
    /// casts are used for them.
    pub fn check_fields_copyswap(&self) -> Result<()> {
        fn check(dtype: &DType) -> Result<()> {
            if let Some(fields) = dtype.fields() {
                return fields.iter().try_for_each(|field| check(&field.dtype));
            }
            if let Some((base, _)) = dtype.subarray_parts() {
                // New classes have no type number, so NumPy takes them for plain memory here.
                let plain = base.itemsize() == 0 || !base.is_structured();
                return if plain { Ok(()) } else { check(base) };
            }
            match dtype.class() {
                DTypeClass::User(class) if !class.get().is_legacy() => {
                    bail!(Type, "dtype {dtype} does not implement copyswap")
                }
                _ => Ok(()),
            }
        }
        if self.is_refcounted() || !self.is_structured() { Ok(()) } else { check(self) }
    }
}

/// `count` consecutive numbers of `size` bytes, from byte `at` of an element on.
struct Unit {
    at: usize,
    size: usize,
    count: usize,
}
type Units = SmallVec<[Unit; 4]>;

/// Add the numbers of `dtype` whose bytes `byteswap` reverses.
fn push_units(dtype: &DType, at: usize, out: &mut Units) -> Result<()> {
    if let Some(fields) = dtype.fields() {
        for f in fields {
            push_units(&f.dtype, at + f.offset, out)?;
        }
        return Ok(());
    }
    if let Some((base, shape)) = dtype.subarray_parts() {
        let n = shape.iter().product();
        let mut inner = Units::new();
        if base.itemsize() > 0 {
            push_units(base, at, &mut inner)?;
        }
        match &inner[..] {
            [u] if u.size * u.count == base.itemsize() => {
                out.push(Unit { at, size: u.size, count: u.count * n });
            }
            _ => {
                for i in 0..n {
                    let shifted = |u: &Unit| Unit { at: u.at + i * base.itemsize(), ..*u };
                    out.extend(inner.iter().map(shifted));
                }
            }
        }
        return Ok(());
    }
    let item = dtype.itemsize();
    let (size, count) = match dtype.num() {
        TypeNum::VString => bail!(Type, "dtype {dtype} does not implement copyswap"),
        TypeNum::Bool | TypeNum::Byte | TypeNum::UByte | TypeNum::Object => return Ok(()),
        TypeNum::String | TypeNum::Void => return Ok(()),
        TypeNum::Unicode => (4, item / 4),
        TypeNum::CFloat | TypeNum::CDouble | TypeNum::CLongDouble => (item / 2, 2),
        TypeNum::User => match user_swap_unit(dtype) {
            Some(0) => return Ok(()),
            Some(size) => (size, item / size),
            None => bail!(Type, "dtype {dtype} does not implement copyswap"),
        },
        _ => (item, 1),
    };
    if count > 0 {
        out.push(Unit { at, size, count });
    }
    Ok(())
}

fn user_swap_unit(dtype: &DType) -> Option<usize> {
    let DTypeClass::User(class) = dtype.class() else { return None };
    class.get().swap_unit()
}

/// Reverse the bytes of `n` numbers.
///
/// # Safety
/// They must be plain data that may be written.
unsafe fn swap_run(p: *mut u8, step: isize, n: usize, size: usize) {
    macro_rules! run {
        ($t:ty) => {{
            let swap = |q: *mut $t| q.write_unaligned(q.read_unaligned().swap_bytes());
            if step == size as isize {
                // The compiler makes use of the constant step.
                (0..n).for_each(|i| swap((p as *mut $t).add(i)));
            } else {
                (0..n as isize).for_each(|i| swap(p.offset(i * step) as *mut $t));
            }
        }};
    }
    unsafe {
        match size {
            2 => run!(u16),
            4 => run!(u32),
            8 => run!(u64),
            _ => unreachable!("numbers have 2, 4 or 8 bytes"),
        }
    }
}

/// [`NdArray::real`]
pub fn real(a: &NdArray) -> Result<NdArray> {
    a.real()
}

/// [`NdArray::imag`]
pub fn imag(a: &NdArray) -> Result<NdArray> {
    a.imag()
}
