//! Inner loops that add products of elements to the result (`einsum_sumprod.c.src`).
//!
//! The order of the additions is that of NumPy, so results are the same to the last bit.
//! NumPy sums `f32` and `f64` with vectors of 16 bytes if they are contiguous, and the
//! other types in groups of four.

use super::{Pointers, advance};
use crate::dtype::TypeNum;
use crate::error::Result;
use crate::math::{c64, c128, f16};
use crate::object::{self, ObjBinary, ObjPtr, ObjectVTable};
use std::ops::{Add, Mul};
use std::slice;

/// Adds the products of `count` elements of all operands to elements of the result.
///
/// The arguments are pointers to the first elements, the last one that of the result, and
/// the distances between elements in bytes. The elements are aligned and in native byte
/// order. The result must not overlap the operands. The number of operands must be the one
/// that the kernel was asked for with.
pub(super) type Kernel =
    unsafe fn(pointers: &[*mut u8], strides: &[isize], count: usize) -> Result<()>;

/// The best kernel for operands and a result of type `num` with the given strides
/// (`get_sum_of_products_function`). Dates, strings and structures have none.
pub(super) fn find(num: TypeNum, strides: &[isize]) -> Option<Kernel> {
    use TypeNum::*;
    let nop = strides.len() - 1;
    Some(match num {
        Bool => elementwise::<Truth>(nop, strides),
        Byte | UByte => real::<u8>(nop, strides),
        Short | UShort => real::<u16>(nop, strides),
        Int | UInt => real::<u32>(nop, strides),
        Long | ULong if size_of::<std::ffi::c_long>() == 4 => real::<u32>(nop, strides),
        Long | ULong | LongLong | ULongLong => real::<u64>(nop, strides),
        Half => real::<f16>(nop, strides),
        Float => real::<f32>(nop, strides),
        LongDouble => real::<rnp_math::LongDouble>(nop, strides),
        Double => real::<f64>(nop, strides),
        CFloat => complex::<c64>(nop, strides),
        CLongDouble => complex::<rnp_math::CLongDouble>(nop, strides),
        CDouble => complex::<c128>(nop, strides),
        Object => objects,
        String | Unicode | Void | Datetime | Timedelta | VString | User(_) => return None,
    })
}

fn real<T: Term>(nop: usize, strides: &[isize]) -> Kernel {
    let size = size_of::<T>() as isize;
    match *strides {
        [a, 0] if a == size => return sum::<T>,
        [a, b, out] if out == 0 || out == size => match (a, b, out) {
            (0, b, 0) if b == size => return scaled_sum::<T, 0, 1>,
            (a, 0, 0) if a == size => return scaled_sum::<T, 1, 0>,
            (0, b, _) if b == size => return add_scaled::<T, 0, 1>,
            (a, 0, _) if a == size => return add_scaled::<T, 1, 0>,
            (a, b, 0) if a == size && b == size => return dot::<T>,
            _ => {}
        },
        _ => {}
    }
    elementwise::<T>(nop, strides)
}

fn complex<T: Term>(nop: usize, strides: &[isize]) -> Kernel {
    match *strides {
        [a, 0] if a == size_of::<T>() as isize => sum::<T>,
        _ => elementwise::<T>(nop, strides),
    }
}

/// The kernels that deal with one element after the other.
fn elementwise<T: Term>(nop: usize, strides: &[isize]) -> Kernel {
    let size = size_of::<T>() as isize;
    let is_reduction = strides[nop] == 0;
    let is_contiguous = strides.iter().all(|&stride| stride == size);
    match (nop, is_reduction, is_contiguous) {
        (1, true, _) => reduce::<T, 1>,
        (2, true, _) => reduce::<T, 2>,
        (3, true, _) => reduce::<T, 3>,
        (_, true, _) => reduce_any::<T>,
        (1, _, true) => contiguous::<T, 1>,
        (2, _, true) => contiguous::<T, 2>,
        (3, _, true) => contiguous::<T, 3>,
        (1, ..) => strided::<T, 1>,
        (2, ..) => strided::<T, 2>,
        (3, ..) => strided::<T, 3>,
        _ => strided_any::<T>,
    }
}

/// An element type.
trait Term: Copy + 'static {
    /// The type that it is computed with. Integers wrap around.
    type Sum: Copy + Add<Output = Self::Sum> + Mul<Output = Self::Sum>;
    const ZERO: Self::Sum;

    fn widen(self) -> Self::Sum;
    fn narrow(sum: Self::Sum) -> Self;

    /// The sum of the elements.
    #[inline(always)]
    fn sum(mut elements: &[Self]) -> Self::Sum {
        let mut sum = Self::ZERO;
        // The last four are left to the loop below, as in NumPy.
        while let [a, b, c, d, rest @ ..] = elements
            && !rest.is_empty()
        {
            sum = sum + ((a.widen() + b.widen()) + (c.widen() + d.widen()));
            elements = rest;
        }
        for &element in elements {
            sum = sum + element.widen();
        }
        sum
    }

    /// The sum of the products of the elements.
    #[inline(always)]
    fn dot(a: &[Self], b: &[Self]) -> Self::Sum {
        let mut sum = Self::ZERO;
        let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
        for (a, b) in a.iter().zip(b) {
            let [p, q, r, s] = std::array::from_fn(|i| a[i].widen() * b[i].widen());
            sum = sum + (p + q + r + s);
        }
        for (a, b) in a_rest.iter().zip(b_rest) {
            sum = sum + a.widen() * b.widen();
        }
        sum
    }
}

/// Integers that wrap around. The bits of sums and products do not depend on the sign.
#[derive(Clone, Copy)]
struct Wrapping<T>(T);

macro_rules! integers {
    ($($T:ty)*) => { $(
        impl Add for Wrapping<$T> {
            type Output = Self;
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                Wrapping(self.0.wrapping_add(other.0))
            }
        }

        impl Mul for Wrapping<$T> {
            type Output = Self;
            #[inline(always)]
            fn mul(self, other: Self) -> Self {
                Wrapping(self.0.wrapping_mul(other.0))
            }
        }

        impl Term for $T {
            type Sum = Wrapping<$T>;
            const ZERO: Self::Sum = Wrapping(0);

            #[inline(always)]
            fn widen(self) -> Self::Sum {
                Wrapping(self)
            }

            #[inline(always)]
            fn narrow(sum: Self::Sum) -> Self {
                sum.0
            }
        }
    )* };
}

integers!(u8 u16 u32 u64);

impl Term for f16 {
    type Sum = f32;
    const ZERO: f32 = 0.0;

    #[inline(always)]
    fn widen(self) -> f32 {
        self.to_f32()
    }

    #[inline(always)]
    fn narrow(sum: f32) -> f16 {
        f16::from_f32(sum)
    }
}

/// Real numbers for which NumPy uses vectors, with the number that fits into one.
macro_rules! vectorised {
    ($($T:ty, $LANES:literal, $sum:expr;)*) => { $(
        impl Term for $T {
            type Sum = $T;
            const ZERO: $T = 0.0;

            #[inline(always)]
            fn widen(self) -> $T {
                self
            }

            #[inline(always)]
            fn narrow(sum: $T) -> $T {
                sum
            }

            #[inline(always)]
            fn sum(elements: &[$T]) -> $T {
                const N: usize = $LANES;
                let mut sums = [0.0; N];
                let (blocks, rest) = elements.as_chunks::<{ 4 * N }>();
                for block in blocks {
                    for i in 0..N {
                        let first = block[i] + block[N + i];
                        let second = block[2 * N + i] + block[3 * N + i];
                        sums[i] = (first + second) + sums[i];
                    }
                }
                for part in rest.chunks(N) {
                    // The missing elements of the last vector count as zeros.
                    for (sum, element) in sums.iter_mut().zip(part) {
                        *sum = element + *sum;
                    }
                }
                $sum(sums)
            }

            #[inline(always)]
            fn dot(a: &[$T], b: &[$T]) -> $T {
                const N: usize = $LANES;
                let mut sums = [0.0; N];
                let (a_blocks, a_rest) = a.as_chunks::<{ 4 * N }>();
                let (b_blocks, b_rest) = b.as_chunks::<{ 4 * N }>();
                for (a, b) in a_blocks.iter().zip(b_blocks) {
                    for row in (0..4).rev() {
                        for i in 0..N {
                            sums[i] = a[row * N + i] * b[row * N + i] + sums[i];
                        }
                    }
                }
                for (a, b) in a_rest.chunks(N).zip(b_rest.chunks(N)) {
                    for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
                        *sum = a * b + *sum;
                    }
                }
                $sum(sums)
            }
        }
    )* };
}

vectorised! {
    f32, 4, |[a, b, c, d]: [f32; 4]| (a + b) + (c + d);
    f64, 2, |[a, b]: [f64; 2]| a + b;
}

macro_rules! complex {
    ($($T:ty, $re:ty;)*) => { $(
        impl Term for $T {
            type Sum = ComplexSum<$re>;
            const ZERO: Self::Sum = ComplexSum { re: <$re as rnp_math::Float>::ZERO, im: <$re as rnp_math::Float>::ZERO };

            #[inline(always)]
            fn widen(self) -> Self::Sum {
                ComplexSum { re: self.re, im: self.im }
            }

            #[inline(always)]
            fn narrow(sum: Self::Sum) -> Self {
                <$T>::new(sum.re, sum.im)
            }
        }

        impl Add for ComplexSum<$re> {
            type Output = Self;
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                ComplexSum { re: self.re + other.re, im: self.im + other.im }
            }
        }

        impl Mul for ComplexSum<$re> {
            type Output = Self;
            #[inline(always)]
            fn mul(self, other: Self) -> Self {
                ComplexSum {
                    re: self.re * other.re - self.im * other.im,
                    im: self.re * other.im + self.im * other.re,
                }
            }
        }
    )* };
}

/// A complex number, with products as the textbook has them: infinities get no special
/// treatment.
#[derive(Clone, Copy)]
struct ComplexSum<T> {
    re: T,
    im: T,
}

complex! {
    c64, f32;
    c128, f64;
}

rnp_math::extended_only! {
    complex! { rnp_math::CLongDouble, rnp_math::LongDouble; }

    impl Term for rnp_math::LongDouble {
        type Sum=Self;
        const ZERO:Self=<Self as rnp_math::Float>::ZERO;
        fn widen(self)->Self {self}
        fn narrow(sum:Self)->Self {sum}
    }
}

/// An element of dtype bool. Any other byte than 0 is true.
#[derive(Clone, Copy)]
struct Truth(u8);

/// Sums of truth values are true if one of the terms is, products if all factors are.
#[derive(Clone, Copy)]
struct Any(bool);

#[allow(clippy::suspicious_arithmetic_impl)]
impl Add for Any {
    type Output = Any;
    #[inline(always)]
    fn add(self, other: Any) -> Any {
        Any(self.0 | other.0)
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Mul for Any {
    type Output = Any;
    #[inline(always)]
    fn mul(self, other: Any) -> Any {
        Any(self.0 & other.0)
    }
}

impl Term for Truth {
    type Sum = Any;
    const ZERO: Any = Any(false);

    #[inline(always)]
    fn widen(self) -> Any {
        Any(self.0 != 0)
    }

    #[inline(always)]
    fn narrow(sum: Any) -> Truth {
        Truth(sum.0.into())
    }
}

/// The elements behind a pointer, for a contiguous operand.
///
/// # Safety
/// There must be `count` valid, aligned elements, which nothing writes to meanwhile.
#[inline(always)]
unsafe fn elements<'a, T>(pointer: *mut u8, count: usize) -> &'a [T] {
    if count == 0 {
        return &[];
    }
    // SAFETY: guaranteed by the caller.
    unsafe { slice::from_raw_parts(pointer.cast(), count) }
}

/// Adds `sum` to the element at `out`.
#[inline(always)]
unsafe fn add_to<T: Term>(out: *mut u8, sum: T::Sum) {
    let out = out.cast::<T>();
    // SAFETY: the caller passes a pointer to an element of the result.
    unsafe { out.write(T::narrow(sum + out.read().widen())) }
}

/// The product of the elements that the pointers point to.
#[inline(always)]
unsafe fn product<T: Term>(factors: &[*mut u8]) -> T::Sum {
    // SAFETY: the caller passes pointers to elements.
    let element = |pointer: &*mut u8| unsafe { pointer.cast::<T>().read().widen() };
    let mut product = element(&factors[0]);
    for factor in &factors[1..] {
        product = product * element(factor);
    }
    product
}

/// `out += a[0] + a[1] + …`
unsafe fn sum<T: Term>(pointers: &[*mut u8], _strides: &[isize], count: usize) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    unsafe { add_to::<T>(pointers[1], T::sum(elements(pointers[0], count))) };
    Ok(())
}

/// `out += scale * (a[0] + a[1] + …)`, where the arguments are the numbers of the operands.
unsafe fn scaled_sum<T: Term, const SCALE: usize, const A: usize>(
    pointers: &[*mut u8],
    _strides: &[isize],
    count: usize,
) -> Result<()> {
    // SAFETY: guaranteed by the caller. There is at least one element.
    unsafe {
        let scale = pointers[SCALE].cast::<T>().read().widen();
        add_to::<T>(pointers[2], scale * T::sum(elements(pointers[A], count)));
    }
    Ok(())
}

/// `out[i] += scale * a[i]`
unsafe fn add_scaled<T: Term, const SCALE: usize, const A: usize>(
    pointers: &[*mut u8],
    _strides: &[isize],
    count: usize,
) -> Result<()> {
    // SAFETY: guaranteed by the caller. The result does not overlap the operands.
    let (scale, a, out) = unsafe {
        (
            pointers[SCALE].cast::<T>().read().widen(),
            elements::<T>(pointers[A], count),
            result::<T>(pointers[2], count),
        )
    };
    for (out, a) in out.iter_mut().zip(a) {
        *out = T::narrow(scale * a.widen() + out.widen());
    }
    Ok(())
}

/// The elements of a contiguous result.
///
/// # Safety
/// As for [`elements`], and nothing else may access them.
#[inline(always)]
unsafe fn result<'a, T>(pointer: *mut u8, count: usize) -> &'a mut [T] {
    if count == 0 {
        return &mut [];
    }
    // SAFETY: guaranteed by the caller.
    unsafe { slice::from_raw_parts_mut(pointer.cast(), count) }
}

/// `out += a[0] * b[0] + a[1] * b[1] + …`
unsafe fn dot<T: Term>(pointers: &[*mut u8], _strides: &[isize], count: usize) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let (a, b) = (elements(pointers[0], count), elements(pointers[1], count));
        add_to::<T>(pointers[2], T::dot(a, b));
    }
    Ok(())
}

/// `out[i] += a[i] * b[i] * …` for contiguous arrays.
unsafe fn contiguous<T: Term, const N: usize>(
    pointers: &[*mut u8],
    _strides: &[isize],
    count: usize,
) -> Result<()> {
    // SAFETY: guaranteed by the caller. The result does not overlap the operands.
    let (operands, out): ([&[T]; N], _) = unsafe {
        (
            std::array::from_fn(|i| elements(pointers[i], count)),
            result::<T>(pointers[N], count),
        )
    };
    // Knowing that the lengths are the same, the compiler can use vectors.
    let operands = operands.map(|operand| &operand[..out.len()]);
    for i in 0..out.len() {
        let mut product = operands[0][i].widen();
        for operand in &operands[1..] {
            product = product * operand[i].widen();
        }
        out[i] = T::narrow(product + out[i].widen());
    }
    Ok(())
}

/// `out[i] += a[i] * b[i] * …`
unsafe fn strided<T: Term, const N: usize>(
    pointers: &[*mut u8],
    strides: &[isize],
    count: usize,
) -> Result<()> {
    let mut factors: [*mut u8; N] = std::array::from_fn(|i| pointers[i]);
    let steps: [isize; N] = std::array::from_fn(|i| strides[i]);
    let (mut out, out_step) = (pointers[N], strides[N]);
    for _ in 0..count {
        // SAFETY: guaranteed by the caller.
        unsafe { add_to::<T>(out, product::<T>(&factors)) };
        advance(&mut factors, &steps);
        out = out.wrapping_offset(out_step);
    }
    Ok(())
}

/// [`strided`] for more operands.
unsafe fn strided_any<T: Term>(
    pointers: &[*mut u8],
    strides: &[isize],
    count: usize,
) -> Result<()> {
    let mut pointers = Pointers::from_slice(pointers);
    let nop = pointers.len() - 1;
    for _ in 0..count {
        // SAFETY: guaranteed by the caller.
        unsafe { add_to::<T>(pointers[nop], product::<T>(&pointers[..nop])) };
        advance(&mut pointers, strides);
    }
    Ok(())
}

/// `out += a[0] * b[0] * … + a[1] * b[1] * … + …`
unsafe fn reduce<T: Term, const N: usize>(
    pointers: &[*mut u8],
    strides: &[isize],
    count: usize,
) -> Result<()> {
    let mut factors: [*mut u8; N] = std::array::from_fn(|i| pointers[i]);
    let steps: [isize; N] = std::array::from_fn(|i| strides[i]);
    let mut sum = T::ZERO;
    for _ in 0..count {
        // SAFETY: guaranteed by the caller.
        sum = sum + unsafe { product::<T>(&factors) };
        advance(&mut factors, &steps);
    }
    // SAFETY: as above.
    unsafe { add_to::<T>(pointers[N], sum) };
    Ok(())
}

/// [`reduce`] for more operands.
unsafe fn reduce_any<T: Term>(pointers: &[*mut u8], strides: &[isize], count: usize) -> Result<()> {
    let mut factors = Pointers::from_slice(pointers);
    let out = factors.pop().expect("pointer to the result");
    let mut sum = T::ZERO;
    for _ in 0..count {
        // SAFETY: guaranteed by the caller.
        sum = sum + unsafe { product::<T>(&factors) };
        advance(&mut factors, strides);
    }
    // SAFETY: as above.
    unsafe { add_to::<T>(out, sum) };
    Ok(())
}

/// The kernel for objects, with the operators of the host. Null means `None`.
unsafe fn objects(pointers: &[*mut u8], strides: &[isize], count: usize) -> Result<()> {
    let vtable = object::vtable()?;
    let none = Owned {
        // SAFETY: we may use the host while the kernel runs.
        object: unsafe { (vtable.none)() },
        vtable,
    };
    let mut pointers = Pointers::from_slice(pointers);
    let nop = pointers.len() - 1;
    for _ in 0..count {
        // SAFETY: the pointers are those of elements, which hold valid objects or null.
        unsafe {
            let element = |i: usize| match pointers[i].cast::<ObjPtr>().read() {
                object if object.is_null() => none.object,
                object => object,
            };
            let mut product = Owned::share(element(0), vtable);
            for i in 1..nop {
                product = Owned {
                    object: (vtable.binary)(ObjBinary::Multiply, product.object, element(i))?,
                    vtable,
                };
            }
            let out = pointers[nop].cast::<ObjPtr>();
            let sum = (vtable.binary)(ObjBinary::Add, out.read(), product.object)?;
            let previous = out.replace(sum);
            if !previous.is_null() {
                (vtable.decref)(previous);
            }
        }
        advance(&mut pointers, strides);
    }
    Ok(())
}

/// A reference to an object of the host.
struct Owned {
    object: ObjPtr,
    vtable: &'static ObjectVTable,
}

impl Owned {
    /// # Safety
    /// The object must be valid, and the host available as long as this lives.
    unsafe fn share(object: ObjPtr, vtable: &'static ObjectVTable) -> Owned {
        // SAFETY: guaranteed by the caller.
        unsafe { (vtable.incref)(object) };
        Owned { object, vtable }
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: this owns a reference, and the host is available.
        unsafe { (self.vtable.decref)(self.object) }
    }
}
