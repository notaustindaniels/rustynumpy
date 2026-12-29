//! The vector types that the kernels are generic over.
//!
//! NumPy uses its `npyv` macros and Highway for this purpose. Only the operations that
//! the kernels need are here.
//!
//! All methods are `#[inline(always)]` so that they end up in the function that uses
//! them. That function has to enable the instructions of the vector type with
//! `#[target_feature]`. Closures would break the chain: a closure that is not inlined
//! is compiled without these instructions. They work even so, but slowly.

use super::tables;
use crate::Float;

/// The largest [`Vector::LANES`] of all types.
pub(super) const MAX_LANES: usize = 16;

/// Copies `len` elements between addresses that need not be aligned.
///
/// # Safety
///
/// `src` must be valid for reading them and `dst` for writing them, and the two must not
/// overlap.
#[inline(always)]
pub(super) unsafe fn copy_unaligned<T: Copy>(src: *const T, dst: *mut T, len: usize) {
    // SAFETY: guaranteed by the caller. Bytes are always aligned.
    unsafe {
        src.cast::<u8>()
            .copy_to_nonoverlapping(dst.cast(), len * size_of::<T>())
    }
}

/// A vector of floating point numbers.
///
/// # Safety
///
/// The methods may only be called if the CPU supports the instruction set that the
/// type belongs to. For brevity this is not repeated for each of them. The comparisons
/// are quiet: they do not raise `invalid` for NaN.
pub(super) trait Vector: Copy {
    /// The type of a lane.
    type Scalar: Float;
    /// Integers in lanes of the same width.
    type Int: Copy;
    /// One truth value per lane.
    type Mask: Copy;
    /// The number of lanes.
    const LANES: usize;

    unsafe fn splat(x: Self::Scalar) -> Self;
    /// Loads [`Self::LANES`] numbers from an address without any alignment.
    unsafe fn load(p: *const Self::Scalar) -> Self;
    /// Loads [`Self::LANES`] pairs of numbers and returns the first and the second ones.
    unsafe fn load_pairs(p: *const Self::Scalar) -> (Self, Self);
    /// Stores [`Self::LANES`] numbers at an address without any alignment.
    unsafe fn store(self, p: *mut Self::Scalar);

    unsafe fn add(self, b: Self) -> Self;
    unsafe fn sub(self, b: Self) -> Self;
    unsafe fn mul(self, b: Self) -> Self;
    unsafe fn div(self, b: Self) -> Self;
    /// `self * b + c`, rounded once.
    unsafe fn mul_add(self, b: Self, c: Self) -> Self;
    unsafe fn sqrt(self) -> Self;
    unsafe fn abs(self) -> Self;
    /// The magnitude of `self` with the sign of `sign`.
    unsafe fn copysign(self, sign: Self) -> Self;
    /// The smaller one. Any of the two if there is a NaN.
    unsafe fn min(self, b: Self) -> Self;
    /// The larger one. Any of the two if there is a NaN.
    unsafe fn max(self, b: Self) -> Self;

    unsafe fn lt(self, b: Self) -> Self::Mask;
    unsafe fn le(self, b: Self) -> Self::Mask;
    unsafe fn eq(self, b: Self) -> Self::Mask;
    unsafe fn is_nan(self) -> Self::Mask;
    /// For a pair of NaNs, quiet the first signaling NaN or take the
    /// first quiet one, as in Arm's FMAX. Other lanes are unspecified.
    #[cfg(target_arch = "aarch64")]
    unsafe fn quiet_nan_pair(self, b: Self) -> Self;
    /// Like [`Self::is_nan`], but with AVX-512 even a signaling NaN does not raise
    /// `invalid`.
    #[inline(always)]
    unsafe fn is_nan_silent(self) -> Self::Mask {
        // SAFETY: guaranteed by the caller.
        unsafe { self.is_nan() }
    }
    /// Lanes of `yes` where the mask is set, lanes of `no` elsewhere.
    unsafe fn select(mask: Self::Mask, yes: Self, no: Self) -> Self;

    /// A mask without any lane.
    unsafe fn none() -> Self::Mask;
    unsafe fn or(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// `a & !b`.
    unsafe fn and_not(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// One bit per lane, the lowest for the first lane.
    unsafe fn mask_bits(mask: Self::Mask) -> u32;
}

/// Bit manipulation in `f32` lanes.
///
/// # Safety
///
/// As for [`Vector`].
pub(super) trait VectorF32: Vector<Scalar = f32> {
    unsafe fn bits(self) -> Self::Int;
    unsafe fn from_bits(bits: Self::Int) -> Self;
    /// Converts to integers, which the numbers must be already.
    unsafe fn to_int(self) -> Self::Int;
    unsafe fn from_int(x: Self::Int) -> Self;
    unsafe fn int_splat(x: i32) -> Self::Int;
    unsafe fn int_add(a: Self::Int, b: Self::Int) -> Self::Int;
    unsafe fn int_and(a: Self::Int, b: Self::Int) -> Self::Int;
    unsafe fn int_or(a: Self::Int, b: Self::Int) -> Self::Int;
    unsafe fn shift_left<const N: u32>(x: Self::Int) -> Self::Int;
    unsafe fn shift_right<const N: u32>(x: Self::Int) -> Self::Int;
    /// The lanes that are zero.
    unsafe fn is_zero(x: Self::Int) -> Self::Mask;

    /// `self * 2**exponent` for normal numbers whose exponent stays in range.
    #[inline(always)]
    unsafe fn add_exponent(self, exponent: Self) -> Self {
        // SAFETY: guaranteed by the caller.
        unsafe {
            Self::from_bits(Self::int_add(
                self.bits(),
                Self::shift_left::<23>(exponent.to_int()),
            ))
        }
    }

    /// `self * 2**exponent`, rounded once. `self` must be in `[0.5, 2]` and the exponent
    /// an integer in `[-150, 128]`.
    #[inline(always)]
    unsafe fn scale(self, exponent: Self) -> Self {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let min_exponent = Self::splat(-125.0);
            let subnormal = exponent.le(min_exponent);
            if Self::mask_bits(subnormal) == 0 {
                return self.add_exponent(exponent);
            }
            // The exponent field cannot represent the result. Scale in two steps and
            // let the second one, a division, do the rounding.
            let clamped = exponent.max(min_exponent);
            let divisor = Self::splat(1.0).add_exponent(clamped.sub(exponent));
            let x = self.add_exponent(clamped);
            Self::select(subnormal, x.div(divisor), x)
        }
    }

    /// Splits positive numbers into a significand in `[0.5, 1)` and an exponent. Other
    /// numbers give arbitrary values, but raise no flags.
    #[inline(always)]
    unsafe fn split(self) -> (Self, Self) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            // The bits of a subnormal number, read as an integer, are the number times
            // 2**149. That is a normal number. (A multiplication would have to be kept
            // away from large numbers, which the compiler undoes: it knows that the
            // product is not used for them, and does not care about the overflow.)
            let subnormal = self.lt(Self::splat(f32::MIN_POSITIVE));
            let bits = Self::select(subnormal, Self::from_int(self.bits()), self).bits();

            let exponent = Self::from_int(Self::int_add(
                Self::shift_right::<23>(bits),
                Self::int_splat(-126),
            ));
            let exponent = Self::select(subnormal, exponent.sub(Self::splat(149.0)), exponent);
            let significand = Self::from_bits(Self::int_or(
                Self::int_and(bits, Self::int_splat(0x007f_ffff)),
                Self::int_splat(126 << 23),
            ));
            (significand, exponent)
        }
    }
}

/// Table lookup for `tanh`.
///
/// # Safety
///
/// As for [`Vector`].
pub(super) trait TanhVector: Vector {
    /// The columns of the table: the offset, the coefficients and possibly padding.
    type Row: AsRef<[Self]>;
    /// The length of a row without the padding.
    const TERMS: usize;
    /// Where the second interval begins.
    const FIRST: Self::Scalar;
    /// Where the last interval begins, in which the result is 1.
    const LAST: Self::Scalar;

    /// Finds the rows of the table for numbers between [`Self::FIRST`] and
    /// [`Self::LAST`] and returns them column by column.
    unsafe fn tanh_row(self) -> Self::Row;
}

/// Vectors of pairs, for complex numbers.
///
/// # Safety
///
/// As for [`Vector`].
#[cfg(target_arch = "x86_64")]
pub(super) trait PairVector: Vector {
    /// The product of complex numbers.
    ///
    /// The real part is `a.re * b.re - a.im * b.im` and the imaginary part
    /// `a.re * b.im + a.im * b.re`. The second product is rounded, the first is not.
    unsafe fn complex_mul(self, b: Self) -> Self;
}

/// Vectors made of arrays, in the hope that the compiler finds instructions for them.
///
/// They work on any CPU, but kernels with `mul_add` are only fast if that is a single
/// instruction, as on AArch64. Without it NumPy uses the C library instead.
pub(super) mod portable {
    use super::*;
    use core::array::from_fn;

    /// A vector of `N` lanes.
    #[derive(Clone, Copy)]
    pub(crate) struct Lanes<T, const N: usize>([T; N]);

    macro_rules! implement_vector {
        ($float:ident, $int:ident, $bits:ident) => {
            impl<const N: usize> Vector for Lanes<$float, N> {
                type Scalar = $float;
                type Int = [$int; N];
                type Mask = [bool; N];
                const LANES: usize = N;

                #[inline(always)]
                unsafe fn splat(x: $float) -> Self {
                    Lanes([x; N])
                }
                #[inline(always)]
                unsafe fn load(p: *const $float) -> Self {
                    // SAFETY: the caller guarantees N readable elements.
                    unsafe { Lanes(p.cast::<[$float; N]>().read_unaligned()) }
                }
                #[inline(always)]
                unsafe fn load_pairs(p: *const $float) -> (Self, Self) {
                    // SAFETY: the caller guarantees 2 * N readable elements.
                    let pairs = unsafe { p.cast::<[[$float; 2]; N]>().read_unaligned() };
                    (
                        Lanes(pairs.map(|pair| pair[0])),
                        Lanes(pairs.map(|pair| pair[1])),
                    )
                }
                #[inline(always)]
                unsafe fn store(self, p: *mut $float) {
                    // SAFETY: the caller guarantees N writable elements.
                    unsafe { p.cast::<[$float; N]>().write_unaligned(self.0) }
                }
                #[inline(always)]
                unsafe fn add(self, b: Self) -> Self {
                    Lanes(from_fn(|i| self.0[i] + b.0[i]))
                }
                #[inline(always)]
                unsafe fn sub(self, b: Self) -> Self {
                    Lanes(from_fn(|i| self.0[i] - b.0[i]))
                }
                #[inline(always)]
                unsafe fn mul(self, b: Self) -> Self {
                    Lanes(from_fn(|i| self.0[i] * b.0[i]))
                }
                #[inline(always)]
                unsafe fn div(self, b: Self) -> Self {
                    Lanes(from_fn(|i| self.0[i] / b.0[i]))
                }
                #[inline(always)]
                unsafe fn mul_add(self, b: Self, c: Self) -> Self {
                    Lanes(from_fn(|i| self.0[i].mul_add(b.0[i], c.0[i])))
                }
                #[inline(always)]
                unsafe fn sqrt(self) -> Self {
                    Lanes(self.0.map(|x| x.sqrt()))
                }
                #[inline(always)]
                unsafe fn abs(self) -> Self {
                    Lanes(self.0.map(|x| x.abs()))
                }
                #[inline(always)]
                unsafe fn copysign(self, sign: Self) -> Self {
                    Lanes(from_fn(|i| self.0[i].copysign(sign.0[i])))
                }
                #[inline(always)]
                unsafe fn min(self, b: Self) -> Self {
                    Lanes(from_fn(|i| {
                        if self.0[i] < b.0[i] {
                            self.0[i]
                        } else {
                            b.0[i]
                        }
                    }))
                }
                #[inline(always)]
                unsafe fn max(self, b: Self) -> Self {
                    Lanes(from_fn(|i| {
                        if self.0[i] > b.0[i] {
                            self.0[i]
                        } else {
                            b.0[i]
                        }
                    }))
                }
                #[inline(always)]
                unsafe fn lt(self, b: Self) -> [bool; N] {
                    from_fn(|i| self.0[i] < b.0[i])
                }
                #[inline(always)]
                unsafe fn le(self, b: Self) -> [bool; N] {
                    from_fn(|i| self.0[i] <= b.0[i])
                }
                #[inline(always)]
                unsafe fn eq(self, b: Self) -> [bool; N] {
                    from_fn(|i| self.0[i] == b.0[i])
                }
                #[inline(always)]
                unsafe fn is_nan(self) -> [bool; N] {
                    self.0.map(|x| x.is_nan())
                }
                #[cfg(target_arch = "aarch64")]
                #[inline(always)]
                unsafe fn quiet_nan_pair(self, b: Self) -> Self {
                    let quiet: $bits = 1 << ($float::MANTISSA_DIGITS - 2);
                    Lanes(from_fn(|i| {
                        let x = self.0[i].to_bits();
                        let y = b.0[i].to_bits();
                        let bits = if x & quiet != 0 && y & quiet == 0 {
                            y
                        } else {
                            x
                        };
                        $float::from_bits(bits | quiet)
                    }))
                }
                #[inline(always)]
                unsafe fn select(mask: [bool; N], yes: Self, no: Self) -> Self {
                    Lanes(from_fn(|i| if mask[i] { yes.0[i] } else { no.0[i] }))
                }
                #[inline(always)]
                unsafe fn none() -> [bool; N] {
                    [false; N]
                }
                #[inline(always)]
                unsafe fn or(a: [bool; N], b: [bool; N]) -> [bool; N] {
                    from_fn(|i| a[i] | b[i])
                }
                #[inline(always)]
                unsafe fn and_not(a: [bool; N], b: [bool; N]) -> [bool; N] {
                    from_fn(|i| a[i] & !b[i])
                }
                #[inline(always)]
                unsafe fn mask_bits(mask: [bool; N]) -> u32 {
                    (0..N).fold(0, |bits, i| bits | (mask[i] as u32) << i)
                }
            }
        };
    }
    implement_vector!(f32, i32, u32);
    implement_vector!(f64, i64, u64);

    impl<const N: usize> VectorF32 for Lanes<f32, N> {
        #[inline(always)]
        unsafe fn bits(self) -> [i32; N] {
            self.0.map(|x| x.to_bits() as i32)
        }
        #[inline(always)]
        unsafe fn from_bits(bits: [i32; N]) -> Self {
            Lanes(bits.map(|x| f32::from_bits(x as u32)))
        }
        #[inline(always)]
        unsafe fn to_int(self) -> [i32; N] {
            self.0.map(|x| x as i32)
        }
        #[inline(always)]
        unsafe fn from_int(x: [i32; N]) -> Self {
            Lanes(x.map(|x| x as f32))
        }
        #[inline(always)]
        unsafe fn int_splat(x: i32) -> [i32; N] {
            [x; N]
        }
        #[inline(always)]
        unsafe fn int_add(a: [i32; N], b: [i32; N]) -> [i32; N] {
            from_fn(|i| a[i].wrapping_add(b[i]))
        }
        #[inline(always)]
        unsafe fn int_and(a: [i32; N], b: [i32; N]) -> [i32; N] {
            from_fn(|i| a[i] & b[i])
        }
        #[inline(always)]
        unsafe fn int_or(a: [i32; N], b: [i32; N]) -> [i32; N] {
            from_fn(|i| a[i] | b[i])
        }
        #[inline(always)]
        unsafe fn shift_left<const S: u32>(x: [i32; N]) -> [i32; N] {
            x.map(|x| x << S)
        }
        #[inline(always)]
        unsafe fn shift_right<const S: u32>(x: [i32; N]) -> [i32; N] {
            x.map(|x| ((x as u32) >> S) as i32)
        }
        #[inline(always)]
        unsafe fn is_zero(x: [i32; N]) -> [bool; N] {
            x.map(|x| x == 0)
        }
    }

    impl<const N: usize> TanhVector for Lanes<f32, N> {
        type Row = [Self; 8];
        const TERMS: usize = 8;
        const FIRST: f32 = 0.046875;
        const LAST: f32 = 10.0;
        #[inline(always)]
        unsafe fn tanh_row(self) -> [Self; 8] {
            let rows: [&[f32; 8]; N] = from_fn(|i| {
                let index = (self.0[i].to_bits() - Self::FIRST.to_bits()) >> 21;
                &tables::TANH_F32.0[index as usize]
            });
            from_fn(|term| Lanes(from_fn(|i| rows[i][term])))
        }
    }

    impl<const N: usize> TanhVector for Lanes<f64, N> {
        type Row = [Self; 20];
        const TERMS: usize = 18;
        const FIRST: f64 = 0.125;
        const LAST: f64 = 24.0;
        #[inline(always)]
        unsafe fn tanh_row(self) -> [Self; 20] {
            let rows: [&[f64; 20]; N] = from_fn(|i| {
                let index = (self.0[i].to_bits() - Self::FIRST.to_bits()) >> 51;
                &tables::TANH_F64.0[index as usize]
            });
            from_fn(|term| Lanes(from_fn(|i| rows[i][term])))
        }
    }
}

/// AVX2 with fused multiply-add, and AVX-512.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use core::arch::x86_64::*;

    // SAFETY of all the blocks in this module: the caller guarantees that the CPU has the
    // instructions, and that the pointers it passes are valid.

    /// Implements [`Vector`] for a type of the AVX family by naming the intrinsics.
    macro_rules! implement_vector {
        (
            $vector:ident, $scalar:ident x $lanes:literal, $int:ident,
            splat: $splat:ident, load: $load:ident, store: $store:ident, add: $add:ident,
            sub: $sub:ident, mul: $mul:ident, div: $div:ident, mul_add: $fmadd:ident,
            sqrt: $sqrt:ident, min: $min:ident, max: $max:ident,
            { $($rest:item)* }
        ) => {
            impl Vector for $vector {
                type Scalar = $scalar;
                type Int = $int;
                const LANES: usize = $lanes;
                #[inline(always)]
                unsafe fn splat(x: $scalar) -> Self {
                    unsafe { $splat(x) }
                }
                #[inline(always)]
                unsafe fn load(p: *const $scalar) -> Self {
                    unsafe { $load(p) }
                }
                #[inline(always)]
                unsafe fn store(self, p: *mut $scalar) {
                    unsafe { $store(p, self) }
                }
                #[inline(always)]
                unsafe fn add(self, b: Self) -> Self {
                    unsafe { $add(self, b) }
                }
                #[inline(always)]
                unsafe fn sub(self, b: Self) -> Self {
                    unsafe { $sub(self, b) }
                }
                #[inline(always)]
                unsafe fn mul(self, b: Self) -> Self {
                    unsafe { $mul(self, b) }
                }
                #[inline(always)]
                unsafe fn div(self, b: Self) -> Self {
                    unsafe { $div(self, b) }
                }
                #[inline(always)]
                unsafe fn mul_add(self, b: Self, c: Self) -> Self {
                    unsafe { $fmadd(self, b, c) }
                }
                #[inline(always)]
                unsafe fn sqrt(self) -> Self {
                    unsafe { $sqrt(self) }
                }
                #[inline(always)]
                unsafe fn min(self, b: Self) -> Self {
                    unsafe { $min(self, b) }
                }
                #[inline(always)]
                unsafe fn max(self, b: Self) -> Self {
                    unsafe { $max(self, b) }
                }
                $($rest)*
            }
        };
    }

    /// The parts of [`Vector`] that differ between AVX2 and AVX-512, for AVX2.
    macro_rules! implement_avx2 {
        (
            $vector:ident, $scalar:ident x $lanes:literal, $names:tt,
            and: $and:ident, andnot: $andnot:ident, or: $or:ident, cmp: $cmp:ident,
            blend: $blend:ident, zero: $zero:ident, movemask: $movemask:ident,
            permute_halves: $permute_halves:ident,
            shuffle: $shuffle:ident($first:literal, $second:literal)
        ) => {
            implement_avx2! { @ $names $vector, $scalar x $lanes, {
                type Mask = $vector;
                #[inline(always)]
                unsafe fn load_pairs(p: *const $scalar) -> (Self, Self) {
                    unsafe {
                        let (low, high) = (Self::load(p), Self::load(p.add($lanes)));
                        // The shuffles work within the halves, so arrange those first.
                        let a = $permute_halves::<0x20>(low, high);
                        let b = $permute_halves::<0x31>(low, high);
                        ($shuffle::<$first>(a, b), $shuffle::<$second>(a, b))
                    }
                }
                #[inline(always)]
                unsafe fn abs(self) -> Self {
                    unsafe { $andnot(Self::splat(-0.0), self) }
                }
                #[inline(always)]
                unsafe fn copysign(self, sign: Self) -> Self {
                    unsafe { $or(self.abs(), $and(Self::splat(-0.0), sign)) }
                }
                #[inline(always)]
                unsafe fn lt(self, b: Self) -> $vector {
                    unsafe { $cmp::<_CMP_LT_OQ>(self, b) }
                }
                #[inline(always)]
                unsafe fn le(self, b: Self) -> $vector {
                    unsafe { $cmp::<_CMP_LE_OQ>(self, b) }
                }
                #[inline(always)]
                unsafe fn eq(self, b: Self) -> $vector {
                    unsafe { $cmp::<_CMP_EQ_OQ>(self, b) }
                }
                #[inline(always)]
                unsafe fn is_nan(self) -> $vector {
                    unsafe { $cmp::<_CMP_UNORD_Q>(self, self) }
                }
                #[inline(always)]
                unsafe fn select(mask: $vector, yes: Self, no: Self) -> Self {
                    unsafe { $blend(no, yes, mask) }
                }
                #[inline(always)]
                unsafe fn none() -> $vector {
                    unsafe { $zero() }
                }
                #[inline(always)]
                unsafe fn or(a: $vector, b: $vector) -> $vector {
                    unsafe { $or(a, b) }
                }
                #[inline(always)]
                unsafe fn and_not(a: $vector, b: $vector) -> $vector {
                    unsafe { $andnot(b, a) }
                }
                #[inline(always)]
                unsafe fn mask_bits(mask: $vector) -> u32 {
                    unsafe { $movemask(mask) as u32 }
                }
            } }
        };
        (@ { $($names:tt)* } $vector:ident, $scalar:ident x $lanes:literal, $rest:tt) => {
            implement_vector! { $vector, $scalar x $lanes, __m256i, $($names)*, $rest }
        };
    }

    implement_avx2! {
        __m256, f32 x 8,
        {
            splat: _mm256_set1_ps, load: _mm256_loadu_ps, store: _mm256_storeu_ps,
            add: _mm256_add_ps, sub: _mm256_sub_ps, mul: _mm256_mul_ps, div: _mm256_div_ps,
            mul_add: _mm256_fmadd_ps, sqrt: _mm256_sqrt_ps, min: _mm256_min_ps,
            max: _mm256_max_ps
        },
        and: _mm256_and_ps, andnot: _mm256_andnot_ps, or: _mm256_or_ps, cmp: _mm256_cmp_ps,
        blend: _mm256_blendv_ps, zero: _mm256_setzero_ps, movemask: _mm256_movemask_ps,
        permute_halves: _mm256_permute2f128_ps,
        shuffle: _mm256_shuffle_ps(0b10_00_10_00, 0b11_01_11_01)
    }

    implement_avx2! {
        __m256d, f64 x 4,
        {
            splat: _mm256_set1_pd, load: _mm256_loadu_pd, store: _mm256_storeu_pd,
            add: _mm256_add_pd, sub: _mm256_sub_pd, mul: _mm256_mul_pd, div: _mm256_div_pd,
            mul_add: _mm256_fmadd_pd, sqrt: _mm256_sqrt_pd, min: _mm256_min_pd,
            max: _mm256_max_pd
        },
        and: _mm256_and_pd, andnot: _mm256_andnot_pd, or: _mm256_or_pd, cmp: _mm256_cmp_pd,
        blend: _mm256_blendv_pd, zero: _mm256_setzero_pd, movemask: _mm256_movemask_pd,
        permute_halves: _mm256_permute2f128_pd,
        shuffle: _mm256_shuffle_pd(0b0000, 0b1111)
    }

    /// The parts of [`Vector`] that differ between AVX2 and AVX-512, for AVX-512.
    macro_rules! implement_avx512 {
        (
            $vector:ident, $scalar:ident x $lanes:literal, $mask:ident, $names:tt,
            andnot: $andnot:ident, and: $and:ident, or: $or:ident, cmp: $cmp:ident,
            blend: $blend:ident, permute: $permute:ident, indices: $index:ident,
            fpclass: $fpclass:ident
        ) => {
            implement_avx512! { @ $names $vector, $scalar x $lanes, {
                type Mask = $mask;
                #[inline(always)]
                unsafe fn is_nan_silent(self) -> $mask {
                    // Quiet or signaling NaN.
                    unsafe { $fpclass::<0x81>(self) }
                }
                #[inline(always)]
                unsafe fn load_pairs(p: *const $scalar) -> (Self, Self) {
                    const EVEN: [$index; $lanes] = {
                        let mut index = [0; $lanes];
                        let mut i = 0;
                        while i < $lanes {
                            index[i] = 2 * i as $index;
                            i += 1;
                        }
                        index
                    };
                    unsafe {
                        let (low, high) = (Self::load(p), Self::load(p.add($lanes)));
                        let even = _mm512_loadu_si512(EVEN.as_ptr().cast());
                        let odd = _mm512_or_si512(
                            even,
                            _mm512_loadu_si512([1 as $index; $lanes].as_ptr().cast()),
                        );
                        ($permute(low, even, high), $permute(low, odd, high))
                    }
                }
                #[inline(always)]
                unsafe fn abs(self) -> Self {
                    unsafe { $andnot(Self::splat(-0.0), self) }
                }
                #[inline(always)]
                unsafe fn copysign(self, sign: Self) -> Self {
                    unsafe { $or(self.abs(), $and(Self::splat(-0.0), sign)) }
                }
                #[inline(always)]
                unsafe fn lt(self, b: Self) -> $mask {
                    unsafe { $cmp::<_CMP_LT_OQ>(self, b) }
                }
                #[inline(always)]
                unsafe fn le(self, b: Self) -> $mask {
                    unsafe { $cmp::<_CMP_LE_OQ>(self, b) }
                }
                #[inline(always)]
                unsafe fn eq(self, b: Self) -> $mask {
                    unsafe { $cmp::<_CMP_EQ_OQ>(self, b) }
                }
                #[inline(always)]
                unsafe fn is_nan(self) -> $mask {
                    unsafe { $cmp::<_CMP_UNORD_Q>(self, self) }
                }
                #[inline(always)]
                unsafe fn select(mask: $mask, yes: Self, no: Self) -> Self {
                    unsafe { $blend(mask, no, yes) }
                }
                #[inline(always)]
                unsafe fn none() -> $mask {
                    0
                }
                #[inline(always)]
                unsafe fn or(a: $mask, b: $mask) -> $mask {
                    a | b
                }
                #[inline(always)]
                unsafe fn and_not(a: $mask, b: $mask) -> $mask {
                    a & !b
                }
                #[inline(always)]
                unsafe fn mask_bits(mask: $mask) -> u32 {
                    mask as u32
                }
            } }
        };
        (@ { $($names:tt)* } $vector:ident, $scalar:ident x $lanes:literal, $rest:tt) => {
            implement_vector! { $vector, $scalar x $lanes, __m512i, $($names)*, $rest }
        };
    }

    implement_avx512! {
        __m512, f32 x 16, __mmask16,
        {
            splat: _mm512_set1_ps, load: _mm512_loadu_ps, store: _mm512_storeu_ps,
            add: _mm512_add_ps, sub: _mm512_sub_ps, mul: _mm512_mul_ps, div: _mm512_div_ps,
            mul_add: _mm512_fmadd_ps, sqrt: _mm512_sqrt_ps, min: _mm512_min_ps,
            max: _mm512_max_ps
        },
        andnot: _mm512_andnot_ps, and: _mm512_and_ps, or: _mm512_or_ps,
        cmp: _mm512_cmp_ps_mask, blend: _mm512_mask_blend_ps,
        permute: _mm512_permutex2var_ps, indices: i32, fpclass: _mm512_fpclass_ps_mask
    }

    implement_avx512! {
        __m512d, f64 x 8, __mmask8,
        {
            splat: _mm512_set1_pd, load: _mm512_loadu_pd, store: _mm512_storeu_pd,
            add: _mm512_add_pd, sub: _mm512_sub_pd, mul: _mm512_mul_pd, div: _mm512_div_pd,
            mul_add: _mm512_fmadd_pd, sqrt: _mm512_sqrt_pd, min: _mm512_min_pd,
            max: _mm512_max_pd
        },
        andnot: _mm512_andnot_pd, and: _mm512_and_pd, or: _mm512_or_pd,
        cmp: _mm512_cmp_pd_mask, blend: _mm512_mask_blend_pd,
        permute: _mm512_permutex2var_pd, indices: i64, fpclass: _mm512_fpclass_pd_mask
    }

    impl VectorF32 for __m256 {
        #[inline(always)]
        unsafe fn bits(self) -> __m256i {
            unsafe { _mm256_castps_si256(self) }
        }
        #[inline(always)]
        unsafe fn from_bits(bits: __m256i) -> Self {
            unsafe { _mm256_castsi256_ps(bits) }
        }
        #[inline(always)]
        unsafe fn to_int(self) -> __m256i {
            unsafe { _mm256_cvtps_epi32(self) }
        }
        #[inline(always)]
        unsafe fn from_int(x: __m256i) -> Self {
            unsafe { _mm256_cvtepi32_ps(x) }
        }
        #[inline(always)]
        unsafe fn int_splat(x: i32) -> __m256i {
            unsafe { _mm256_set1_epi32(x) }
        }
        #[inline(always)]
        unsafe fn int_add(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_add_epi32(a, b) }
        }
        #[inline(always)]
        unsafe fn int_and(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_and_si256(a, b) }
        }
        #[inline(always)]
        unsafe fn int_or(a: __m256i, b: __m256i) -> __m256i {
            unsafe { _mm256_or_si256(a, b) }
        }
        #[inline(always)]
        unsafe fn shift_left<const N: u32>(x: __m256i) -> __m256i {
            unsafe { _mm256_sll_epi32(x, _mm_cvtsi32_si128(N as i32)) }
        }
        #[inline(always)]
        unsafe fn shift_right<const N: u32>(x: __m256i) -> __m256i {
            unsafe { _mm256_srl_epi32(x, _mm_cvtsi32_si128(N as i32)) }
        }
        #[inline(always)]
        unsafe fn is_zero(x: __m256i) -> __m256 {
            unsafe { _mm256_castsi256_ps(_mm256_cmpeq_epi32(x, _mm256_setzero_si256())) }
        }
    }

    impl VectorF32 for __m512 {
        #[inline(always)]
        unsafe fn bits(self) -> __m512i {
            unsafe { _mm512_castps_si512(self) }
        }
        #[inline(always)]
        unsafe fn from_bits(bits: __m512i) -> Self {
            unsafe { _mm512_castsi512_ps(bits) }
        }
        #[inline(always)]
        unsafe fn to_int(self) -> __m512i {
            unsafe { _mm512_cvtps_epi32(self) }
        }
        #[inline(always)]
        unsafe fn from_int(x: __m512i) -> Self {
            unsafe { _mm512_cvtepi32_ps(x) }
        }
        #[inline(always)]
        unsafe fn int_splat(x: i32) -> __m512i {
            unsafe { _mm512_set1_epi32(x) }
        }
        #[inline(always)]
        unsafe fn int_add(a: __m512i, b: __m512i) -> __m512i {
            unsafe { _mm512_add_epi32(a, b) }
        }
        #[inline(always)]
        unsafe fn int_and(a: __m512i, b: __m512i) -> __m512i {
            unsafe { _mm512_and_si512(a, b) }
        }
        #[inline(always)]
        unsafe fn int_or(a: __m512i, b: __m512i) -> __m512i {
            unsafe { _mm512_or_si512(a, b) }
        }
        #[inline(always)]
        unsafe fn shift_left<const N: u32>(x: __m512i) -> __m512i {
            unsafe { _mm512_slli_epi32::<N>(x) }
        }
        #[inline(always)]
        unsafe fn shift_right<const N: u32>(x: __m512i) -> __m512i {
            unsafe { _mm512_srli_epi32::<N>(x) }
        }
        #[inline(always)]
        unsafe fn is_zero(x: __m512i) -> __mmask16 {
            unsafe { _mm512_testn_epi32_mask(x, x) }
        }
        #[inline(always)]
        unsafe fn scale(self, exponent: Self) -> Self {
            unsafe { _mm512_scalef_ps(self, exponent) }
        }
        #[inline(always)]
        unsafe fn split(self) -> (Self, Self) {
            unsafe {
                let significand = _mm512_getmant_ps::<_MM_MANT_NORM_P5_1, _MM_MANT_SIGN_SRC>(self);
                (
                    significand,
                    _mm512_add_ps(_mm512_getexp_ps(self), _mm512_set1_ps(1.0)),
                )
            }
        }
    }

    impl TanhVector for __m256 {
        type Row = [Self; 8];
        const TERMS: usize = 8;
        const FIRST: f32 = 0.046875;
        const LAST: f32 = 10.0;
        #[inline(always)]
        unsafe fn tanh_row(self) -> [Self; 8] {
            unsafe {
                let first = _mm256_set1_epi32(Self::FIRST.to_bits() as i32);
                let index = _mm256_srli_epi32::<21>(_mm256_sub_epi32(self.bits(), first));
                let mut indices = [0u32; 8];
                _mm256_storeu_si256(indices.as_mut_ptr().cast(), index);
                // Load the rows and transpose them. That takes far fewer instructions
                // than looking up each column by itself.
                let mut r = [_mm256_setzero_ps(); 8];
                for lane in 0..8 {
                    let row = tables::TANH_F32.0.get_unchecked(indices[lane] as usize);
                    r[lane] = _mm256_load_ps(row.as_ptr());
                }
                let a0 = _mm256_unpacklo_ps(r[0], r[1]);
                let a1 = _mm256_unpackhi_ps(r[0], r[1]);
                let a2 = _mm256_unpacklo_ps(r[2], r[3]);
                let a3 = _mm256_unpackhi_ps(r[2], r[3]);
                let a4 = _mm256_unpacklo_ps(r[4], r[5]);
                let a5 = _mm256_unpackhi_ps(r[4], r[5]);
                let a6 = _mm256_unpacklo_ps(r[6], r[7]);
                let a7 = _mm256_unpackhi_ps(r[6], r[7]);
                const LOW: i32 = 0b01_00_01_00;
                const HIGH: i32 = 0b11_10_11_10;
                let b0 = _mm256_shuffle_ps::<LOW>(a0, a2);
                let b1 = _mm256_shuffle_ps::<HIGH>(a0, a2);
                let b2 = _mm256_shuffle_ps::<LOW>(a1, a3);
                let b3 = _mm256_shuffle_ps::<HIGH>(a1, a3);
                let b4 = _mm256_shuffle_ps::<LOW>(a4, a6);
                let b5 = _mm256_shuffle_ps::<HIGH>(a4, a6);
                let b6 = _mm256_shuffle_ps::<LOW>(a5, a7);
                let b7 = _mm256_shuffle_ps::<HIGH>(a5, a7);
                [
                    _mm256_permute2f128_ps::<0x20>(b0, b4),
                    _mm256_permute2f128_ps::<0x20>(b1, b5),
                    _mm256_permute2f128_ps::<0x20>(b2, b6),
                    _mm256_permute2f128_ps::<0x20>(b3, b7),
                    _mm256_permute2f128_ps::<0x31>(b0, b4),
                    _mm256_permute2f128_ps::<0x31>(b1, b5),
                    _mm256_permute2f128_ps::<0x31>(b2, b6),
                    _mm256_permute2f128_ps::<0x31>(b3, b7),
                ]
            }
        }
    }

    impl TanhVector for __m256d {
        type Row = [Self; 20];
        const TERMS: usize = 18;
        const FIRST: f64 = 0.125;
        const LAST: f64 = 24.0;
        #[inline(always)]
        unsafe fn tanh_row(self) -> [Self; 20] {
            unsafe {
                let first = _mm256_set1_epi64x(Self::FIRST.to_bits() as i64);
                let index =
                    _mm256_srli_epi64::<51>(_mm256_sub_epi64(_mm256_castpd_si256(self), first));
                let mut indices = [0u64; 4];
                _mm256_storeu_si256(indices.as_mut_ptr().cast(), index);
                let rows = indices.map(|i| tables::TANH_F64.0.get_unchecked(i as usize).as_ptr());
                let mut row = [_mm256_setzero_pd(); 20];
                for i in (0..20).step_by(4) {
                    let r0 = _mm256_load_pd(rows[0].add(i));
                    let r1 = _mm256_load_pd(rows[1].add(i));
                    let r2 = _mm256_load_pd(rows[2].add(i));
                    let r3 = _mm256_load_pd(rows[3].add(i));
                    let (a0, a1) = (_mm256_unpacklo_pd(r0, r1), _mm256_unpackhi_pd(r0, r1));
                    let (a2, a3) = (_mm256_unpacklo_pd(r2, r3), _mm256_unpackhi_pd(r2, r3));
                    row[i] = _mm256_permute2f128_pd::<0x20>(a0, a2);
                    row[i + 1] = _mm256_permute2f128_pd::<0x20>(a1, a3);
                    row[i + 2] = _mm256_permute2f128_pd::<0x31>(a0, a2);
                    row[i + 3] = _mm256_permute2f128_pd::<0x31>(a1, a3);
                }
                row
            }
        }
    }

    impl TanhVector for __m512 {
        type Row = [Self; 8];
        const TERMS: usize = 8;
        const FIRST: f32 = <__m256 as TanhVector>::FIRST;
        const LAST: f32 = <__m256 as TanhVector>::LAST;
        #[inline(always)]
        unsafe fn tanh_row(self) -> [Self; 8] {
            unsafe {
                let first = _mm512_set1_epi32(Self::FIRST.to_bits() as i32);
                let index = _mm512_srli_epi32::<21>(_mm512_sub_epi32(self.bits(), first));
                let mut row = [_mm512_setzero_ps(); 8];
                for term in 0..8 {
                    let column = tables::TANH_F32_COLUMNS.0[term].as_ptr();
                    let (low, high) = (_mm512_load_ps(column), _mm512_load_ps(column.add(16)));
                    row[term] = _mm512_permutex2var_ps(low, index, high);
                }
                row
            }
        }
    }

    impl TanhVector for __m512d {
        type Row = [Self; 20];
        const TERMS: usize = 18;
        const FIRST: f64 = <__m256d as TanhVector>::FIRST;
        const LAST: f64 = <__m256d as TanhVector>::LAST;
        #[inline(always)]
        unsafe fn tanh_row(self) -> [Self; 20] {
            unsafe {
                let first = _mm512_set1_epi64(Self::FIRST.to_bits() as i64);
                let index =
                    _mm512_srli_epi64::<51>(_mm512_sub_epi64(_mm512_castpd_si512(self), first));
                let mut row = [_mm512_setzero_pd(); 20];
                for term in 0..20 {
                    let column = tables::TANH_F64_COLUMNS.0[term].as_ptr();
                    let (low, high) = (_mm512_load_pd(column), _mm512_load_pd(column.add(8)));
                    row[term] = _mm512_permutex2var_pd(low, index, high);
                }
                row
            }
        }
    }

    impl PairVector for __m256 {
        #[inline(always)]
        unsafe fn complex_mul(self, b: Self) -> Self {
            unsafe {
                let (re, im) = (_mm256_moveldup_ps(self), _mm256_movehdup_ps(self));
                let swapped = _mm256_permute_ps::<0b10_11_00_01>(b);
                _mm256_fmaddsub_ps(re, b, _mm256_mul_ps(im, swapped))
            }
        }
    }

    impl PairVector for __m256d {
        #[inline(always)]
        unsafe fn complex_mul(self, b: Self) -> Self {
            unsafe {
                let (re, im) = (_mm256_movedup_pd(self), _mm256_permute_pd::<0b1111>(self));
                let swapped = _mm256_permute_pd::<0b0101>(b);
                _mm256_fmaddsub_pd(re, b, _mm256_mul_pd(im, swapped))
            }
        }
    }
}
