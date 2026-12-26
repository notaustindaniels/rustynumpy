//! `ufunc.at`: unbuffered in-place operations at indexed positions (`ufunc_at`,
//! `trivial_at_loop` in `umath/ufunc_object.c`, `*_indexed` in `umath/loops.c.src`,
//! `PyArray_MapIterArrayCopyIfOverlap` in `multiarray/mapping.c`).

use std::cell::{Cell, RefCell};

use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::real::Real;
use smallvec::SmallVec;

use super::advanced::mapiter::{Companion, MapIter};
use super::advanced::subspace::PairNest;
use super::{Index, IntoIndex, advanced};
use crate::array::NdArray;
use crate::array::overlap::arrays_overlap;
use crate::cast::{CastFlags, CastLoop, CastOpts, get_cast};
use crate::create::{IntoArray, asarray};
use crate::dtype::{DType, TypeNum};
use crate::element::{Element, c64, c128};
use crate::error::{Error, Result};
use crate::strided::NestOrder;
use crate::ufunc::buffer::Access;
use crate::ufunc::{
    Bound, IndexedFn, LoopFlags, LoopFn, UFunc, check_convertible, check_writable, table,
};
use crate::{bail, errstate};

impl UFunc {
    /// `ufunc.at(a, indices, b)`: `a[indices] = ufunc(a[indices], b)`, but an element whose
    /// position occurs several times takes part as often.
    ///
    /// The operation is in the common dtype of `a` and `b`, and its results are converted
    /// back whatever they are. If it fails in the middle, some elements have changed.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_core::ufunc::table::ADD;
    /// let a = NdArray::from_vec(vec![0, 0, 0]);
    /// ADD.at(&a, vec![0, 2, 2], 1)?;
    /// assert_eq!(a.to_vec::<i32>()?, [1, 0, 2]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn at(&self, a: &NdArray, indices: impl IntoIndex, b: impl IntoArray) -> Result<()> {
        self.check_at(true)?;
        self.at_with(a, &indices.into_index(), Some(&asarray(b)?))
    }

    /// `ufunc.at(a, indices)` for a ufunc with one input.
    pub fn at_unary(&self, a: &NdArray, indices: impl IntoIndex) -> Result<()> {
        self.at_with(a, &indices.into_index(), None)
    }

    /// `ufunc.at` for ufuncs with one or two inputs.
    pub fn at_with(&self, a: &NdArray, indices: &[Index], b: Option<&NdArray>) -> Result<()> {
        self.check_at(b.is_some())?;
        let bound = self.bind_at(a.dtype(), b.map(NdArray::dtype))?;
        // NumPy forgets this, and writes to memory that may belong to somebody else.
        a.require_writeable("assignment destination")?;

        // Masks and single integers are copied before anything is written.
        let overlaps = |i: &Index| {
            matches!(i, Index::Array(i) if i.ndim() > 0 && !i.dtype().num().is_bool()
                && arrays_overlap(a, i))
        };
        if b.is_some_and(|b| arrays_overlap(a, b)) || indices.iter().any(overlaps) {
            let copy = a.copy_order(crate::args::Order::K)?;
            run(&bound, &copy, indices, b)?;
            return a.assign(&copy);
        }
        run(&bound, a, indices, b)
    }

    /// Is this a ufunc for which there is `at`, with or without a second operand?
    fn check_at(&self, second: bool) -> Result<()> {
        if let Some(signature) = self.signature() {
            let name = self.name();
            bail!(
                Type,
                "{name}.at does not support ufunc with non-trivial signature: {name} has \
                 signature {signature}."
            );
        }
        if self.nin() > 2 {
            bail!(Value, "Only unary and binary ufuncs supported at this time");
        }
        if self.nout() != 1 {
            bail!(Value, "Only single output ufuncs supported at this time");
        }
        match (self.nin(), second) {
            (2, false) => bail!(Value, "second operand needed for ufunc"),
            (1, true) => bail!(Value, "second operand provided when ufunc is unary"),
            _ => Ok(()),
        }
    }
}

/// The operation for arrays that do not overlap.
fn run(bound: &Bound, a: &NdArray, indices: &[Index], b: Option<&NdArray>) -> Result<()> {
    let map = advanced::walk(a, indices)?;
    map.check_total()?;
    map.check()?;
    let strides = match b {
        None => None,
        Some(b) => {
            let shape = map.full_shape();
            let fits = b.ndim() <= shape.len();
            let strides = map.value_strides(b).filter(|_| fits);
            Some(
                strides
                    .ok_or_else(|| Error::value("array is not broadcastable to correct shape"))?,
            )
        }
    };
    let strides = strides.unwrap_or_else(|| map.full_shape().iter().map(|_| 0).collect());
    let (outer, inner) = strides.split_at(map.shape.len());

    let kernel = Kernel::new(bound, a, b)?;
    // The name of the ufunc if NumPy has a special loop for the operands.
    let special = !kernel.converts()
        && a.ndim() == 1
        && b.is_none_or(|b| b.ndim() <= 1)
        && !map.uses_subspace()
        && map.arrays.len() == 1
        && (bound.def.indexed.is_some() || has_indexed_loop(bound.ufunc, a.dtype().num()));
    let name = if special { bound.ufunc.name() } else { "at" };
    let single = match bound.def.indexed {
        Some(own) if special => Some(own),
        _ if kernel.converts() => None,
        _ => indexed(bound.ufunc, a.dtype().num()),
    };

    fpe::clear();
    let unused = DType::BOOL;
    let (b_ptr, b_dtype) = b.map_or((std::ptr::null_mut(), &unused), |b| (b.data_ptr(), b.dtype()));
    let with = Companion {
        ptr: b_ptr,
        strides: outer,
        // Conversions are up to the kernel.
        aligned: true,
        dtype: b_dtype,
        loop_dtype: b_dtype,
        access: Access::Read,
    };
    // SAFETY: the positions are within bounds, the second operand was broadcast to them, and
    // it does not overlap with `a`.
    unsafe { walk(&map, with, inner, &kernel, single)? };
    if let Some(error) = kernel.failed.take() {
        return Err(error);
    }
    // The special loops report what the others do not: comparisons with NaNs.
    if kernel.quiet && !special {
        return Ok(());
    }
    errstate::report(name, fpe::take())
}

unsafe fn walk(
    map: &MapIter,
    with: Companion,
    inner: &[isize],
    kernel: &Kernel,
    single: Option<IndexedFn>,
) -> Result<()> {
    let base = map.base;
    // Loops for objects can run code that changes the positions.
    let check = single.is_none();
    // SAFETY (all blocks): passed on to the caller.
    let Some(sub) = map.subspace.as_ref().filter(|_| map.uses_subspace()) else {
        return unsafe {
            map.run(Some(with), NestOrder::C, check, |s| {
                if let Some(single) = single {
                    single(base, s.offsets, s.ptr, s.step);
                    return Ok(());
                }
                for (k, &offset) in s.offsets.iter().enumerate() {
                    let b = s.ptr.wrapping_offset(k as isize * s.step);
                    kernel.apply([base.wrapping_offset(offset), b], [0, 0], 1)?;
                }
                Ok(())
            })
        };
    };
    if map.shape.contains(&0) || sub.size() == 0 {
        return Ok(());
    }
    let ops = [(base, &sub.strides[..]), (with.ptr, inner)];
    let nest = PairNest::new(&sub.shape, ops, NestOrder::C);
    unsafe {
        map.run(Some(with), NestOrder::C, check, |s| {
            for (k, &offset) in s.offsets.iter().enumerate() {
                let b = s.ptr.wrapping_offset(k as isize * s.step);
                nest.run([base.wrapping_offset(offset), b], |p, st, n| kernel.apply(p, st, n))?;
            }
            Ok(())
        })
    }
}

/// The loop of a ufunc, with buffers for elements of other dtypes.
struct Kernel<'a> {
    bound: &'a Bound<'a>,
    func: LoopFn,
    buffers: SmallVec<[Option<Buffer>; 3]>,
    /// No floating point errors are possible.
    quiet: bool,
    /// The operation goes on after an error, as NumPy does for powers of integers: the first
    /// one is kept in `failed`.
    goes_on: bool,
    failed: RefCell<Option<Error>>,
}

/// An element on its way between an operand and the loop.
struct Buffer {
    element: NdArray,
    cast: CastLoop,
}

impl<'a> Kernel<'a> {
    fn new(bound: &'a Bound<'a>, a: &NdArray, b: Option<&NdArray>) -> Result<Kernel<'a>> {
        let mut quiet = bound.has(LoopFlags::NO_FPE);
        let mut buffer = |array: &NdArray, i: usize, output: bool| -> Result<Option<Buffer>> {
            let dtype = &bound.dtypes[i];
            if array.dtype().is_same(dtype) && array.is_aligned() {
                return Ok(None);
            }
            if output {
                check_writable(i, array, dtype)?;
            } else {
                check_convertible(i, array, dtype, false)?;
            }
            let (from, to) = if output { (dtype, array.dtype()) } else { (array.dtype(), dtype) };
            let cast = get_cast(from, to, CastOpts::default())?;
            quiet &= cast.flags.contains(CastFlags::NO_FPE);
            Ok(Some(Buffer { element: NdArray::zeros([1], dtype)?, cast }))
        };
        let mut buffers = SmallVec::new();
        buffers.push(buffer(a, 0, false)?);
        if let Some(b) = b {
            buffers.push(buffer(b, 1, false)?);
        }
        buffers.push(buffer(a, bound.dtypes.len() - 1, true)?);
        let goes_on =
            std::ptr::eq(bound.ufunc, &*table::POWER) && bound.dtypes[0].num().is_integer();
        let (func, failed) = (bound.kernel()?, RefCell::new(None));
        Ok(Kernel { bound, func, buffers, quiet, goes_on, failed })
    }

    fn converts(&self) -> bool {
        self.buffers.iter().any(Option::is_some)
    }

    /// Replace `n` elements at `ptrs[0]`. The other operand is at `ptrs[1]`.
    ///
    /// # Safety
    /// The operands must be valid elements.
    #[inline]
    unsafe fn apply(&self, ptrs: [*mut u8; 2], steps: [isize; 2], n: usize) -> Result<()> {
        if !self.converts() {
            // One by one, because loops may round differently for many elements at a time.
            for i in 0..n as isize {
                let [a, b] = [0, 1].map(|k| ptrs[k].wrapping_offset(i * steps[k]));
                // SAFETY: passed on to the caller.
                unsafe {
                    if self.buffers.len() == 2 {
                        self.call(&[a, a], &[0; 2])?;
                    } else {
                        self.call(&[a, b, a], &[0; 3])?;
                    }
                }
            }
            return Ok(());
        }
        for i in 0..n as isize {
            let at = |k: usize| ptrs[k].wrapping_offset(i * steps[k]);
            let mut args: SmallVec<[*mut u8; 3]> = SmallVec::new();
            // SAFETY: as above, and buffers have room for an element.
            unsafe {
                for (k, buffer) in self.buffers.iter().enumerate() {
                    let output = k == self.buffers.len() - 1;
                    let element = at(if output { 0 } else { k });
                    args.push(match buffer {
                        None => element,
                        Some(Buffer { element: held, cast }) => {
                            if !output {
                                cast.call(element, 0, held.data_ptr(), 0, 1)?;
                            }
                            held.data_ptr()
                        }
                    });
                }
                let done = self.call(&args, &[0; 3][..args.len()])?;
                if done && let Some(Some(Buffer { element: held, cast })) = self.buffers.last() {
                    cast.call(held.data_ptr(), 0, at(0), 0, 1)?;
                }
            }
        }
        Ok(())
    }

    /// Compute one element. `false` if there is no result because of an error that is
    /// reported later.
    #[inline]
    unsafe fn call(&self, args: &[*mut u8], steps: &[isize]) -> Result<bool> {
        // SAFETY: passed on to the caller.
        match unsafe { (self.func)(&self.bound.ctx(), args, &[1], steps) } {
            Ok(()) => Ok(true),
            Err(error) if self.goes_on => {
                self.failed.borrow_mut().get_or_insert(error);
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }
}

/// Is there a loop for index arrays in NumPy (`indexed=` in `generate_umath.py`)? It
/// reports floating point errors under the name of the ufunc.
fn has_indexed_loop(ufunc: &UFunc, num: TypeNum) -> bool {
    let is = |others: &[&'static UFunc]| others.iter().any(|&u| std::ptr::eq(ufunc, u));
    let float = num.is_float();
    if is(&[&table::ADD, &table::SUBTRACT, &table::MULTIPLY]) {
        num.is_integer() || float || num.is_complex()
    } else if is(&[&table::DIVIDE]) {
        float
    } else {
        (num.is_integer() || float)
            && is(&[
                &table::FLOOR_DIVIDE,
                &table::MAXIMUM,
                &table::MINIMUM,
                &table::FMAX,
                &table::FMIN,
            ])
    }
}

/// Arithmetic of the loops below.
trait Number: Element {
    fn add(self, other: Self) -> Self;
    fn subtract(self, other: Self) -> Self;
    fn multiply(self, other: Self) -> Self;
}

/// Numbers that can be compared.
trait Ordered: Number {
    /// Is the number a NaN that raises a floating point error when it is used? `None` for
    /// types without NaNs.
    const SIGNALS: Option<fn(Self) -> bool>;
    fn maximum(self, other: Self) -> Self;
    fn minimum(self, other: Self) -> Self;
    fn fmax(self, other: Self) -> Self;
    fn fmin(self, other: Self) -> Self;
}

macro_rules! integers {
    ($($t:ident)*) => {$(
        impl Number for $t {
            #[inline(always)]
            fn add(self, other: $t) -> $t {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn subtract(self, other: $t) -> $t {
                self.wrapping_sub(other)
            }
            #[inline(always)]
            fn multiply(self, other: $t) -> $t {
                self.wrapping_mul(other)
            }
        }
        impl Ordered for $t {
            const SIGNALS: Option<fn($t) -> bool> = None;
            #[inline(always)]
            fn maximum(self, other: $t) -> $t {
                self.max(other)
            }
            #[inline(always)]
            fn minimum(self, other: $t) -> $t {
                self.min(other)
            }
            #[inline(always)]
            fn fmax(self, other: $t) -> $t {
                self.max(other)
            }
            #[inline(always)]
            fn fmin(self, other: $t) -> $t {
                self.min(other)
            }
        }
    )*};
}
integers! { i8 u8 i16 u16 i32 u32 i64 u64 }

macro_rules! floats {
    ($($t:ident)*) => {$(
        impl Number for $t {
            #[inline(always)]
            fn add(self, other: $t) -> $t {
                self + other
            }
            #[inline(always)]
            fn subtract(self, other: $t) -> $t {
                self - other
            }
            #[inline(always)]
            fn multiply(self, other: $t) -> $t {
                self * other
            }
        }
    )*};
}
floats! { f32 f64 c64 c128 }

/// Unlike the loops for arrays without indices, those of NumPy report NaNs here.
#[inline(always)]
fn note_nan<T: PartialOrd>(x: T, y: T) {
    if x.partial_cmp(&y).is_none() {
        fpe::raise(FpFlags::INVALID);
    }
}

macro_rules! ordered_floats {
    ($($t:ident)*) => {$(
        impl Ordered for $t {
            const SIGNALS: Option<fn($t) -> bool> = Some(|x| {
                const QUIET: u32 = $t::MANTISSA_DIGITS - 2;
                x.is_nan() && x.to_bits() >> QUIET & 1 == 0
            });
            #[inline(always)]
            fn maximum(self, other: $t) -> $t {
                note_nan(self, other);
                Real::maximum(self, other)
            }
            #[inline(always)]
            fn minimum(self, other: $t) -> $t {
                note_nan(self, other);
                Real::minimum(self, other)
            }
            #[inline(always)]
            fn fmax(self, other: $t) -> $t {
                Real::fmax(self, other)
            }
            #[inline(always)]
            fn fmin(self, other: $t) -> $t {
                Real::fmin(self, other)
            }
        }
    )*};
}
ordered_floats! { f32 f64 }

/// Replace elements by the result of `f`, one after the other.
#[inline(always)]
unsafe fn each<T: Element>(
    base: *mut u8,
    offsets: &[isize],
    b: *const u8,
    step: isize,
    f: impl Fn(T, T) -> T,
) {
    for (k, &offset) in offsets.iter().enumerate() {
        // SAFETY: valid according to the caller.
        unsafe {
            let a = base.wrapping_offset(offset);
            let b = b.wrapping_offset(k as isize * step);
            T::write(a, f(T::read(a), T::read(b)));
        }
    }
}

/// [`each`] for `fmax` and `fmin`, which ignore NaNs, but not signalling ones: these become
/// the result. The compiler may compare NaNs in a way that is an error, which does not count.
#[inline(always)]
unsafe fn each_number<T: Ordered>(
    base: *mut u8,
    offsets: &[isize],
    b: *const u8,
    step: isize,
    f: impl Fn(T, T) -> T,
) {
    // SAFETY (all blocks): passed on to the caller.
    let Some(signals) = T::SIGNALS else {
        return unsafe { each(base, offsets, b, step, f) };
    };
    let invalid = Cell::new(false);
    let pick = |x: T, y: T| {
        if signals(x) || signals(y) {
            invalid.set(true);
            return x.add(y);
        }
        f(x, y)
    };
    fpe::with(|| unsafe { each(base, offsets, b, step, pick) });
    if invalid.get() {
        fpe::raise(FpFlags::INVALID);
    }
}

macro_rules! loops {
    ($bound:ident, $T:ident, $each:ident: $($ufunc:ident $f:ident),*) => {{
        $(if std::ptr::eq($bound, &*table::$ufunc) {
            // SAFETY: passed on to the caller.
            return Some(|a, offsets, b, step| unsafe {
                $each::<$T>(a, offsets, b, step, |x, y| x.$f(y))
            });
        })*
    }};
}

/// A loop for the most frequent operations. It does the same as that of the ufunc.
fn indexed(ufunc: &UFunc, num: TypeNum) -> Option<IndexedFn> {
    fn of_number<T: Number>(ufunc: &UFunc) -> Option<IndexedFn> {
        loops!(ufunc, T, each: ADD add, SUBTRACT subtract, MULTIPLY multiply);
        None
    }
    fn of_ordered<T: Ordered>(ufunc: &UFunc) -> Option<IndexedFn> {
        loops!(ufunc, T, each: MAXIMUM maximum, MINIMUM minimum);
        loops!(ufunc, T, each_number: FMAX fmax, FMIN fmin);
        of_number::<T>(ufunc)
    }
    fn of_float<T: Ordered + std::ops::Div<Output = T>>(ufunc: &UFunc) -> Option<IndexedFn> {
        loops!(ufunc, T, each: DIVIDE div);
        of_ordered::<T>(ufunc)
    }
    match num {
        TypeNum::Float => of_float::<f32>(ufunc),
        TypeNum::Double | TypeNum::LongDouble => of_float::<f64>(ufunc),
        TypeNum::CFloat => of_number::<c64>(ufunc),
        TypeNum::CDouble | TypeNum::CLongDouble => of_number::<c128>(ufunc),
        _ => crate::with_integer_type!(num, T => of_ordered::<T>(ufunc), _ => None),
    }
}
