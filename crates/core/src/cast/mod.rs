//! Conversion of array elements between dtypes.
//!
//! Everything that copies or converts array data (`astype`, assignment, ufunc
//! buffering) works in two steps, as NumPy's `ArrayMethod`s do:
//!
//! 1. [`cast_info`] tells what a conversion means: how safe it is, and which
//!    exact dtype comes out if only a class such as `S` was asked for;
//! 2. [`get_cast`] returns a strided kernel for two concrete dtypes. Whether the
//!    conversion is allowed was decided before, with [`Casting::allows`].
//!
//! Which module is responsible for a pair of classes is decided in one place,
//! the private function `route`.
//!
//! Ports `convert_datatype.c`, `array_method.c`, `usertypes.c` and `dtype_transfer.c` of
//! `numpy/_core/src/multiarray`. NumPy's transfer functions for unaligned and swapped
//! elements, which wrap a cast between two copies, are part of the kernels here.

mod datetime;
mod numeric;
mod object;
mod steps;
pub(crate) mod strings;
mod structured;
mod vstring;

use std::sync::Arc;

use bitflags::bitflags;
use smallvec::SmallVec;

pub use numeric::CastTo;
pub(crate) use object::to_subarrays as objects_to_subarrays;
pub use steps::copy_loop;
pub(crate) use strings::codec::{decode_utf8, text_to_utf8};
pub use strings::long_double_from_str;

use crate::args::Casting;
use crate::array::NdArray;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::element::Element;
use crate::error::{Error, Result};
use crate::object::ObjectRef;
use crate::{err, errstate};

/// How much a conversion may change the values, from least to most.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum CastLevel {
    /// The bytes stay as they are.
    No,
    /// Only the byte order changes.
    Equiv,
    /// Every value can be represented.
    Safe,
    /// Safe, or within one kind such as `float64` to `float32`.
    SameKind,
    /// Any conversion that exists.
    Unsafe,
}

/// What a conversion to `to` means.
#[derive(Clone, Debug)]
pub struct CastInfo {
    /// The dtype the elements will have, with all parameters.
    pub to: DType,
    pub level: CastLevel,
    /// Can the conversion check that no value changes (`casting="same_value"`)?
    pub same_value: bool,
    /// `Some(offset)` if the target elements are already there, `offset` bytes
    /// after the start of the source elements.
    pub view_offset: Option<isize>,
}

impl CastInfo {
    pub fn new(to: DType, level: CastLevel) -> CastInfo {
        let view_offset = (level == CastLevel::No).then_some(0);
        CastInfo { to, level, same_value: false, view_offset }
    }
    pub fn same_value(mut self) -> CastInfo {
        self.same_value = true;
        self
    }
}

impl Casting {
    /// Does this rule permit the conversion?
    pub fn allows(self, cast: &CastInfo) -> bool {
        match self {
            Casting::No => cast.level <= CastLevel::No,
            Casting::Equiv => cast.level <= CastLevel::Equiv,
            Casting::Safe => cast.level <= CastLevel::Safe,
            Casting::SameKind => cast.level <= CastLevel::SameKind,
            Casting::Unsafe => true,
            Casting::SameValue => cast.same_value,
        }
    }
}

/// Requests to a cast kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CastOpts {
    /// Fail with a `ValueError` if a value changes.
    pub same_value: bool,
}

bitflags! {
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub struct CastFlags: u8 {
        /// The kernel never raises floating point errors.
        const NO_FPE = 1;
    }
}

/// Converts `n` elements from `src` to `dst`.
///
/// # Safety
/// Both sides must be valid for `n` elements at their strides, and may be
/// unaligned. The two regions do not overlap, except that a source and a target
/// element of the same size may be the same memory. Source elements are only
/// borrowed. Target elements are initialised if their dtype is refcounted: the
/// kernel releases what it overwrites.
pub type CastFn = unsafe fn(
    src: *const u8,
    src_stride: isize,
    dst: *mut u8,
    dst_stride: isize,
    n: usize,
) -> Result<()>;

/// Closure form of [`CastFn`] for conversions with parameters.
pub type DynCast = dyn Fn(*const u8, isize, *mut u8, isize, usize) -> Result<()> + Send + Sync;

/// A conversion between two concrete dtypes.
#[derive(Clone)]
pub struct CastLoop {
    imp: Imp,
    pub flags: CastFlags,
}

#[derive(Clone)]
enum Imp {
    Direct(CastFn),
    Dyn(Arc<DynCast>),
}

impl CastLoop {
    pub fn direct(f: CastFn) -> CastLoop {
        CastLoop { imp: Imp::Direct(f), flags: CastFlags::empty() }
    }
    /// Kernel from a closure, which has to keep the contract of [`CastFn`].
    pub fn from_closure(
        f: impl Fn(*const u8, isize, *mut u8, isize, usize) -> Result<()> + Send + Sync + 'static,
    ) -> CastLoop {
        CastLoop { imp: Imp::Dyn(Arc::new(f)), flags: CastFlags::empty() }
    }
    /// The same kernel, known to raise no floating point errors.
    pub fn no_fpe(mut self) -> CastLoop {
        self.flags |= CastFlags::NO_FPE;
        self
    }

    /// Convert `n` elements.
    ///
    /// # Safety
    /// See [`CastFn`].
    #[inline]
    pub unsafe fn call(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        match &self.imp {
            Imp::Direct(f) => unsafe { f(src, src_stride, dst, dst_stride, n) },
            Imp::Dyn(f) => f(src, src_stride, dst, dst_stride, n),
        }
    }

    /// Run `f`, which uses this kernel, and report the floating point errors it
    /// raised as "... encountered in cast".
    #[inline]
    pub fn checked<R>(&self, f: impl FnOnce() -> Result<R>) -> Result<R> {
        if self.flags.contains(CastFlags::NO_FPE) { f() } else { errstate::checked("cast", f) }
    }
}

/// The module responsible for a pair of classes.
enum Route {
    User,
    VString,
    Object,
    Structured,
    DateTime,
    Strings,
    Numeric,
}

/// The first group that one of the two classes belongs to. As in NumPy, user dtypes get
/// their conversions from and to `void` from the void dtype, and `StringDType` brings its
/// own ones along.
fn route(from: DTypeClass, to: DTypeClass) -> Route {
    use TypeNum::*;
    let either = |f: fn(TypeNum) -> bool| [from, to].iter().any(|c| c.type_num().is_some_and(f));
    let user = matches!((from, to), (DTypeClass::User(_), _) | (_, DTypeClass::User(_)));
    if user && !either(|n| n == Void) {
        Route::User
    } else if either(|n| n == Object) {
        Route::Object
    } else if either(|n| n == VString) {
        Route::VString
    } else if either(|n| n == Void) {
        Route::Structured
    } else if either(TypeNum::is_datetime) {
        Route::DateTime
    } else if either(|n| matches!(n, String | Unicode)) {
        Route::Strings
    } else {
        Route::Numeric
    }
}

/// `cast_info` of the responsible module. `given` is the exact target, if known.
fn info(from: &DType, to: DTypeClass, given: Option<&DType>) -> Result<Option<CastInfo>> {
    match route(from.class(), to) {
        Route::User => {
            let class = if let DTypeClass::User(u) = from.class() { u } else { user(to) };
            class.get().cast_info(from, to, given)
        }
        Route::Object => object::cast_info(from, to, given),
        Route::VString => vstring::cast_info(from, to, given),
        Route::Structured => structured::cast_info(from, to, given),
        Route::DateTime => datetime::cast_info(from, to, given),
        Route::Strings => strings::cast_info(from, to, given),
        Route::Numeric => numeric::cast_info(from, to, given),
    }
}

fn user(class: DTypeClass) -> crate::dtype::UserClass {
    match class {
        DTypeClass::User(u) => u,
        _ => unreachable!("route() found a user dtype"),
    }
}

/// How safe the conversion between two dtypes is; `None` if there is none.
///
/// Unlike [`crate::dtype::DType::is_unsized`] suggests, `S0`, `U0` and `V0` are taken literally:
/// use [`cast_info_to_class`] for "whatever length is needed".
pub fn cast_info(from: &DType, to: &DType) -> Result<Option<CastInfo>> {
    info(from, to.class(), Some(to))
}

/// Dtype of the given class that holds all values of `from`, for example `S21`
/// for `int64` to `S`, and how safe the conversion is.
pub fn cast_info_to_class(from: &DType, to: DTypeClass) -> Result<Option<CastInfo>> {
    info(from, to, None)
}

/// Dtype of the given class for the elements of `a`. Looks at the elements where
/// the dtype alone does not tell, as for objects to strings or strings to `datetime64`
/// (`PyArray_AdaptDescriptorToArray`).
pub fn adapt_dtype(a: &NdArray, to: DTypeClass) -> Result<DType> {
    let from = a.dtype();
    if from.class() == to {
        return Ok(from.clone());
    }
    if !to.is_parametric() {
        return Ok(to.default_dtype());
    }
    if from.num() == TypeNum::Object {
        return object::discover_dtype(a, to);
    }
    if to.type_num() == Some(TypeNum::DateTime)
        && matches!(from.num(), TypeNum::String | TypeNum::Unicode)
    {
        return datetime::discover_dtype(a);
    }
    let failed = || err!(Type, "cannot cast dtype {from} to {to}.");
    match cast_info_to_class(from, to) {
        Ok(Some(cast)) => Ok(cast.to),
        Ok(None) => Err(failed()),
        Err(cause) => Err(failed().with_cause(cause)),
    }
}

/// Can elements of one dtype be used as the other without touching them? The
/// question ufuncs and copies ask, so it is directional: a shorter string can
/// be read as part of a longer one only in one direction.
pub fn equiv_types(from: &DType, to: &DType) -> bool {
    from.is_same(to)
        || matches!(cast_info(from, to), Ok(Some(c)) if c.level == CastLevel::No && c.view_offset == Some(0))
}

/// Is a dtype with a registered class the same as one without it, but under another name? Then the
/// conversion has nothing to do (`PyArray_EquivTypes`).
pub(crate) fn equiv_to_user(a: &DType, b: &DType) -> bool {
    a.num() != TypeNum::Void
        && b.num() != TypeNum::Void
        && matches!(cast_info(a, b), Ok(Some(c)) if c.level == CastLevel::No)
}

/// The error for a conversion that `casting` does not allow
/// (`npy_set_invalid_cast_error`). `is_scalar`: the operand is zero-dimensional.
#[cold]
pub fn cast_error(from: &DType, to: &DType, casting: Casting, is_scalar: bool) -> Error {
    let what = if is_scalar { "scalar" } else { "array data" };
    err!(Type, "Cannot cast {what} from {from:?} to {to:?} according to the rule '{casting}'")
}

/// The error for two dtypes between which there is no conversion at all.
#[cold]
fn no_cast_error(from: &DType, to: &DType) -> Error {
    err!(Type, "Cannot cast array data from {from:?} to {to:?}.")
}

/// Kernel converting elements of `from` into elements of `to`, regardless of
/// casting safety.
///
/// Ask for one kernel per operation: asking for a conversion from complex to real numbers
/// issues the `ComplexWarning`.
pub fn get_cast(from: &DType, to: &DType, opts: CastOpts) -> Result<CastLoop> {
    kernel(from, to, opts, Place::Array)
}

/// Where the elements of a conversion are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Place {
    Array,
    /// Fields of a structure. NumPy treats them as misaligned, even if they are not. That
    /// shows in what an error leaves behind, and in a few results out of range.
    Structure,
}

/// See [`get_cast`].
fn kernel(from: &DType, to: &DType, opts: CastOpts, place: Place) -> Result<CastLoop> {
    if from.is_equivalent(to) && from.num() != TypeNum::Void {
        return Ok(if from.is_refcounted() {
            clone_loop(from)
        } else {
            copy_loop(from.itemsize())
        });
    }
    match route(from.class(), to.class()) {
        Route::User => {
            let class = if let DTypeClass::User(u) = from.class() { u } else { user(to.class()) };
            // Casts within a class always exist.
            if from.class() != to.class()
                && class.get().cast_info(from, to.class(), Some(to))?.is_none()
            {
                return Err(err!(Type, "Cannot cast data from {from} to {to}."));
            }
            class.get().cast_loop(from, to, opts)
        }
        Route::Object => object::cast_loop(from, to, opts),
        Route::VString => vstring::cast_loop(from, to, place),
        Route::Structured => structured::cast_loop(from, to, opts, place),
        Route::DateTime => datetime::cast_loop(from, to, place),
        Route::Strings => strings::cast_loop(from, to, place),
        Route::Numeric => numeric::cast_loop(from, to, opts, place),
    }
}

/// Kernel converting elements of `from` to Rust values of type `T`. In contrast
/// to [`get_cast`] the result is a valid `T` for all bytes an array can hold:
/// memory of a bool array may contain bytes other than 0 and 1.
pub fn read_cast<T: Element>(from: &DType, opts: CastOpts) -> Result<CastLoop> {
    if T::NUM == TypeNum::Bool && from.num() == TypeNum::Bool {
        return Ok(numeric::normalize_bool());
    }
    get_cast(from, &T::DTYPE, opts)
}

/// Convert one element, for example a scalar about to be stored in an array, and report
/// floating point errors (`npy_cast_raw_scalar_item`).
///
/// # Safety
/// `src` must be readable as an element of `from`, `dst` writable as one of `to` and
/// initialised if that is refcounted. The two do not overlap.
pub unsafe fn cast_raw(from: &DType, to: &DType, src: *const u8, dst: *mut u8) -> Result<()> {
    let kernel = get_cast(from, to, CastOpts::default())?;
    // SAFETY: one element, valid according to the caller.
    kernel.checked(|| unsafe { kernel.call(src, 0, dst, 0, 1) })
}

/// Copy of elements that hold references: the target gets its own ones and releases what
/// it had.
fn clone_loop(dtype: &DType) -> CastLoop {
    if dtype.num() == TypeNum::VString {
        return vstring::between_params(dtype, dtype);
    }
    if dtype.num() == TypeNum::Object {
        return CastLoop::from_closure(|src, ss, dst, ds, n| {
            for i in 0..n as isize {
                // SAFETY: the caller guarantees `n` objects at these strides.
                unsafe {
                    ObjectRef::load(src.wrapping_offset(i * ss)).store(dst.wrapping_offset(i * ds));
                }
            }
            Ok(())
        })
        .no_fpe();
    }
    let dtype = dtype.clone();
    CastLoop::from_closure(move |src, ss, dst, ds, n| {
        for i in 0..n as isize {
            // SAFETY: the caller guarantees `n` valid elements at these strides.
            unsafe {
                clone_element(src.wrapping_offset(i * ss), dst.wrapping_offset(i * ds), &dtype)
            }
        }
        Ok(())
    })
    .no_fpe()
}

/// Replace the element at `dst` by a copy of the one at `src`, which may be the same.
unsafe fn clone_element(src: *const u8, dst: *mut u8, dtype: &DType) {
    let size = dtype.itemsize();
    let mut copy: SmallVec<[u128; 2]> = SmallVec::from_elem(0, size.div_ceil(16));
    let copy = copy.as_mut_ptr() as *mut u8;
    // Nothing is released before the new element is complete: releasing can run arbitrary
    // code, which may look at the array.
    // SAFETY: both elements are valid according to the caller, and `copy` has their size.
    unsafe {
        std::ptr::copy_nonoverlapping(src, copy, size);
        crate::object::clone_elements(copy, dtype, 1);
        std::ptr::swap_nonoverlapping(copy, dst, size);
        crate::object::release_elements(copy, dtype, 1);
    }
}

/// Replace `count` contiguous elements by zeros and release what they held.
///
/// # Safety
/// `dst` must be writable for that many elements, which are initialised if `dtype` is
/// refcounted.
unsafe fn clear_elements(dst: *mut u8, dtype: &DType, count: usize) {
    let size = dtype.itemsize();
    if !dtype.is_refcounted() {
        // SAFETY: guaranteed by the caller.
        return unsafe { std::ptr::write_bytes(dst, 0, count * size) };
    }
    if dtype.num() == TypeNum::Object {
        for i in 0..count {
            // SAFETY: an object, according to the caller.
            unsafe { ObjectRef::NONE.store(dst.add(i * size)) };
        }
        return;
    }
    for i in 0..count {
        let mut old: SmallVec<[u128; 2]> = SmallVec::from_elem(0, size.div_ceil(16));
        let old = old.as_mut_ptr() as *mut u8;
        // As above, the array is in order again before anything is released.
        // SAFETY: the element is valid according to the caller, and `old` has its size.
        unsafe {
            std::ptr::swap_nonoverlapping(old, dst.add(i * size), size);
            crate::object::release_elements(old, dtype, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::ByteOrder;
    use crate::element::c128;

    #[test]
    fn numeric_levels() {
        let level = |a: DType, b: DType| cast_info(&a, &b).unwrap().unwrap().level;
        assert_eq!(level(DType::I64, DType::LONGLONG), CastLevel::No);
        assert_eq!(
            level(DType::I64, DType::I64.with_byteorder(ByteOrder::Swapped)),
            CastLevel::Equiv
        );
        assert_eq!(level(DType::I32, DType::F64), CastLevel::Safe);
        assert_eq!(level(DType::F64, DType::F16), CastLevel::SameKind);
        assert_eq!(level(DType::F64, DType::I64), CastLevel::Unsafe);
        let c = cast_info(&DType::F64, &DType::I32).unwrap().unwrap();
        assert!(Casting::SameValue.allows(&c) && !Casting::SameKind.allows(&c));
        assert!(
            equiv_types(&DType::I64, &DType::LONGLONG) && !equiv_types(&DType::I64, &DType::U64)
        );
    }

    #[test]
    fn same_value_casts() {
        use crate::array::NdArray;
        let check = |a: &NdArray, to: DType| -> std::result::Result<(), String> {
            let out = NdArray::zeros((), &to).unwrap();
            let k = get_cast(a.dtype(), &to, CastOpts { same_value: true }).unwrap();
            unsafe { k.call(a.data_ptr(), 0, out.data_ptr(), 0, 1) }.map_err(|e| e.to_string())
        };
        let f = NdArray::from_elem::<f64>;
        for (a, to) in [
            (f(1.5), DType::I32),
            (f(f64::NAN), DType::I32),
            (f(1e300), DType::F32),
            (f(0.1), DType::F32),
            (f(1e-300), DType::F32),
            (f(-1.0), DType::U64),
            (f(9223372036854775808.0), DType::I64),
            (NdArray::from_elem((1i64 << 53) + 1), DType::F64),
            (NdArray::from_elem(u64::MAX), DType::F64),
            (NdArray::from_elem(300i64), DType::I8),
            (NdArray::from_elem(70000i64), DType::F16),
            (NdArray::from_elem(c128::new(1.0, 2.0)), DType::F64),
        ] {
            assert!(check(&a, to.clone()).is_err(), "{:?} to {to:?}", a.dtype());
        }
        for (a, to) in [
            (f(f64::NAN), DType::F32),
            (f(f64::INFINITY), DType::F16),
            (f(-0.0), DType::I32),
            (NdArray::from_elem(1u64 << 63), DType::F64),
            (NdArray::from_elem(2i64), DType::BOOL),
            (NdArray::from_elem(c128::new(1.0, 0.0)), DType::F64),
        ] {
            assert_eq!(check(&a, to), Ok(()));
        }
        let e = check(&NdArray::from_elem(c128::new(1.0, 2.0)), DType::F64).unwrap_err();
        assert_eq!(e, "could not cast 'same_value' cdouble to double: imag is not 0");
    }

    #[test]
    fn bools_are_normalised() {
        let bytes = [0u8, 1, 2, 255];
        let mut out = [7u8; 4];
        let k = read_cast::<bool>(&DType::BOOL, CastOpts::default()).unwrap();
        unsafe { k.call(bytes.as_ptr(), 1, out.as_mut_ptr(), 1, 4).unwrap() };
        assert_eq!(out, [0, 1, 1, 1]);
    }
}
