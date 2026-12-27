//! Inner products of strided vectors: `@name@_dot` in `arraytypes.c.src`, and its
//! variant `@name@_dotc` in `matmul.c.src`, which conjugates the first vector.
//!
//! `np.dot`, `np.inner`, `np.correlate` and `np.vecdot` are built on these.

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(super) mod apple;
#[cfg(any(test, all(target_arch = "x86_64", target_os = "linux")))]
mod skylakex;

use super::drive::Column;
use super::isa::{self, Body};
use super::matmul::generic::{self, Term};
use super::object;
use crate::dtype::TypeNum;
use crate::error::Result;
use crate::linalg_kernels::{Scalar, blas};
use crate::math::fpstatus::{self, FpFlags};
use crate::math::{Complex, Float, c64, c128, cmath, f16};
use std::marker::PhantomData;

/// Writes the inner product of two vectors of `n` elements to `out` (`PyArray_DotFunc`).
///
/// `a` and `b` point to the first elements, `sa` and `sb` are the distances between
/// elements in bytes. All three operands are aligned, in native byte order and of the
/// same type, and `out` overlaps neither vector. For objects, `out` must hold a reference
/// or null, which is replaced; the product of no objects at all is null.
pub type DotFn = unsafe fn(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) -> Result<()>;

/// The inner product for a type, without conjugation (`PyArray_ArrFuncs.dotfunc`).
/// Strings, structured types and `datetime64` have none.
pub fn dot(num: TypeNum) -> Option<DotFn> {
    use TypeNum::*;
    Some(match num {
        Bool => isa::avx512_dot(Dot::<generic::Bool>::NEW),
        Byte | UByte => isa::avx512_dot(Dot::<u8>::NEW),
        Short | UShort => isa::avx512_dot(Dot::<u16>::NEW),
        Int | UInt => isa::avx512_dot(Dot::<u32>::NEW),
        Long | ULong if size_of::<std::ffi::c_long>() == 4 => isa::avx512_dot(Dot::<u32>::NEW),
        Long | ULong | LongLong | ULongLong | Timedelta => isa::avx512_dot(Dot::<u64>::NEW),
        Half => isa::avx512_dot(Dot::<f16>::NEW),
        Float => blas_dot::<f32, false>,
        LongDouble if rnp_math::NATIVE_EXTENDED => {
            isa::avx512_dot(Dot::<rnp_math::LongDouble>::NEW)
        }
        Double | LongDouble => blas_dot::<f64, false>,
        CFloat => blas_dot::<c64, false>,
        CLongDouble if rnp_math::NATIVE_EXTENDED => {
            isa::avx512_dot(Dot::<rnp_math::CLongDouble>::NEW)
        }
        CDouble | CLongDouble => blas_dot::<c128, false>,
        Object => object::dot,
        String | Unicode | Void | Datetime | VString => return None,
        User(user) => return user.class().functions().dot,
    })
}

/// The inner product of the conjugate of the first vector with the second one, as
/// `np.vecdot` computes it. The same as [`dot`] for real types.
pub fn dotc(num: TypeNum) -> Option<DotFn> {
    match num {
        TypeNum::CFloat => Some(blas_dot::<c64, true>),
        TypeNum::CLongDouble if rnp_math::NATIVE_EXTENDED => Some(extended_dotc),
        TypeNum::CDouble | TypeNum::CLongDouble => Some(blas_dot::<c128, true>),
        TypeNum::Object => Some(object::dotc),
        _ => dot(num),
    }
}

/// # Safety
/// As for a [DotFn] of native complex long doubles.
unsafe fn extended_dotc(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) -> Result<()> {
    // SAFETY: as required by the caller.
    unsafe { crate::products::conjugate_products::<rnp_math::LongDouble>(a, sa, b, sb, out, n) };
    Ok(())
}

/// The loop behind the functions for the types that BLAS does not know. Its operands are
/// the two vectors and the result.
struct Dot<T>(PhantomData<T>);

impl<T> Dot<T> {
    const NEW: Self = Dot(PhantomData);
}

impl<T> Clone for Dot<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Dot<T> {}

impl<T: Term> Body for Dot<T> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        let n = dims[0] as usize;
        // SAFETY: forwarded from the caller.
        unsafe {
            let a = Column::<T>::new(args[0], steps[0], n);
            let b = Column::<T>::new(args[1], steps[1], n);
            args[2].cast::<T>().write(T::narrow(sum_of_products(a, b)));
        }
    }
}

/// The sum of `a[i] * b[i]`, from the first to the last term.
#[inline(always)]
fn sum_of_products<T: Term>(a: Column<T>, b: Column<T>) -> T::Sum {
    if let (Some(a), Some(b)) = (a.as_slice(), b.as_slice()) {
        return generic::dot(a, b);
    }
    let mut sum = T::ZERO;
    for i in 0..a.len() {
        sum = T::add_one_product(sum, a.get(i).widen(), b.get(i).widen());
        if T::is_final(sum) {
            break;
        }
    }
    sum
}

/// The sum of `conj(a[i]) * b[i]`, which is computed in double precision.
fn sum_of_conjugate_products<T: Scalar>(a: Column<T>, b: Column<T>) -> T {
    let (mut re, mut im) = (0.0, 0.0);
    for i in 0..a.len() {
        let (a, b) = (a.get(i).conj(), b.get(i));
        let product = cmath::multiply(Complex::new(a.re(), a.im()), Complex::new(b.re(), b.im()));
        re += product.re.to_f64();
        im += product.im.to_f64();
    }
    T::new(Float::from_f64(re), Float::from_f64(im))
}

/// Calls a function of BLAS, and hides the flag `invalid` if the result has no NaN.
///
/// To make full use of vectors, those for complex numbers compute sums and products that
/// are not part of the result, and infinities may meet there. If the flag belongs to the
/// result, there is a NaN in it, because every term is part of a sum.
#[inline(always)]
pub(crate) fn without_stray_flags<T: Scalar, R>(
    compute: impl FnOnce() -> R,
    has_nan: impl FnOnce(&R) -> bool,
) -> R {
    if !T::COMPLEX {
        return compute();
    }
    let before = fpstatus::take();
    let result = compute();
    let mut raised = fpstatus::take_barrier(&result);
    if raised.contains(FpFlags::INVALID) && !has_nan(&result) {
        raised = FpFlags(raised.0 & !FpFlags::INVALID.0);
    }
    fpstatus::raise(before | raised);
    result
}

/// The inner product of vectors, or that with the conjugate of the first one, as
/// the platform BLAS computes it. The distances are counted in elements.
///
/// It puts a complex number together with `re + im * I`. That is a product of complex
/// numbers, so an infinite imaginary part makes the real part NaN.
///
/// # Safety
/// Both vectors must have `n` elements that are readable.
pub(crate) unsafe fn vector_product<T: Scalar>(
    n: usize,
    a: *const T,
    sa: isize,
    b: *const T,
    sb: isize,
    conjugate: bool,
) -> T {
    let compute = || {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        if !T::COMPLEX && size_of::<T>() == 8 {
            // SAFETY: f64 is the only real 8-byte Scalar. Each vector
            // contains n readable entries at the given stride.
            if sa != 1 || sb != 1 {
                let sum = unsafe { apple::strided(n, a.cast(), sa, b.cast(), sb) };
                return T::from_real(T::Real::from_f64(sum));
            }
            if n >= 4 {
                let sum = unsafe { apple::dot(n, a.cast(), b.cast()) };
                return T::from_real(T::Real::from_f64(sum));
            }
        }
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if !T::COMPLEX
            && size_of::<T>() == 8
            && sa == 1
            && sb == 1
            && crate::math::simd::level() == crate::math::simd::Level::X86V4
        {
            // SAFETY: X86V4 includes AVX-512F and FMA. The sealed
            // Scalar types include just one real with this size, f64.
            // Both pointers advance by one such entry at a time.
            let sum = unsafe { skylakex::dot(n, a.cast(), b.cast()) };
            return T::from_real(T::Real::from_f64(sum));
        }
        // SAFETY: guaranteed by the caller.
        let sums = unsafe { blas::dot(n, a, sa, b, sb, conjugate) };
        if !T::COMPLEX {
            return sums;
        }
        T::new(sums.re() + sums.im() * T::Real::ZERO, sums.im())
    };
    without_stray_flags::<T, _>(compute, |value| value.has_nan())
}

/// The inner product as computed by BLAS, which NumPy uses unless the vectors have
/// unusual strides.
///
/// # Safety
/// See [`DotFn`].
pub(super) unsafe fn blas_dot<T: Scalar + Term<Sum = T>, const CONJUGATE: bool>(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) -> Result<()> {
    let size = size_of::<T>() as isize;
    let suits_blas = |stride: isize| stride > 0 && stride % size == 0;
    // SAFETY: forwarded from the caller.
    unsafe {
        let value = if suits_blas(sa) && suits_blas(sb) {
            vector_product::<T>(n, a.cast(), sa / size, b.cast(), sb / size, CONJUGATE)
        } else {
            let (a, b) = (Column::new(a, sa, n), Column::new(b, sb, n));
            if CONJUGATE {
                sum_of_conjugate_products(a, b)
            } else {
                sum_of_products(a, b)
            }
        };
        out.cast::<T>().write(value);
    }
    Ok(())
}
