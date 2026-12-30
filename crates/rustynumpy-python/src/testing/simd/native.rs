//! Full-width arithmetic. Never cast a Python allocation to an aligned
//! register. Each load and store operates on an owned 64-byte snapshot.

use super::vector::{Kind, Register};
use super::{Op as O, Target};
use Kind::*;

// The intrinsic determines the input and output types. All are plain
// vectors of the target width. Call in the target-feature function so
// the platform ABI never has to pass a wide vector across that boundary.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! binary {
    ($a:ident, $b:ident, $fn:ident) => {{
        let mut result = Register::ZERO;
        let x = std::ptr::read_unaligned($a.0.as_ptr().cast());
        let y = std::ptr::read_unaligned($b.0.as_ptr().cast());
        std::ptr::write_unaligned(result.0.as_mut_ptr().cast(), $fn(x, y));
        result
    }};
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    // Multiply the low bytes in place and move the high bytes down
    // before multiplying. Only the low eight bits of each product matter.
    macro_rules! bytes {
        ($name:ident, $ty:ident, $isa:literal, $mul:ident, $right:ident, $left:ident,
         $and:ident, $or:ident, $set:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(x: $ty, y: $ty) -> $ty {
                let lo = $and($mul(x, y), $set(255));
                let hi = $mul($right::<8>(x), $right::<8>(y));
                $or(lo, $left::<8>(hi))
            }
        };
    }
    bytes!(
        mul8_sse,
        __m128i,
        "sse2",
        _mm_mullo_epi16,
        _mm_srli_epi16,
        _mm_slli_epi16,
        _mm_and_si128,
        _mm_or_si128,
        _mm_set1_epi16
    );
    bytes!(
        mul8_avx,
        __m256i,
        "avx2",
        _mm256_mullo_epi16,
        _mm256_srli_epi16,
        _mm256_slli_epi16,
        _mm256_and_si256,
        _mm256_or_si256,
        _mm256_set1_epi16
    );
    bytes!(
        mul8_avx512,
        __m512i,
        "avx512f,avx512bw",
        _mm512_mullo_epi16,
        _mm512_srli_epi16,
        _mm512_slli_epi16,
        _mm512_and_si512,
        _mm512_or_si512,
        _mm512_set1_epi16
    );

    #[target_feature(enable = "sse2")]
    pub(super) fn mul32_sse(x: __m128i, y: __m128i) -> __m128i {
        let even = _mm_mul_epu32(x, y);
        let odd = _mm_mul_epu32(_mm_srli_si128::<4>(x), _mm_srli_si128::<4>(y));
        _mm_unpacklo_epi32(
            _mm_shuffle_epi32::<0x88>(even),
            _mm_shuffle_epi32::<0x88>(odd),
        )
    }
}

// Use the alternating instruction when available. Lowering a scalar
// subtraction to an addition with a sign flip changes the sign of a
// NaN in the second operand.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse3")]
fn addsub(k: Kind, a: Register, b: Register) -> Register {
    use std::arch::x86_64::*;
    // SAFETY: each input and the result hold a 16-byte SSE register.
    unsafe {
        match k {
            F32 => binary!(a, b, _mm_addsub_ps),
            F64 => binary!(a, b, _mm_addsub_pd),
            _ => unreachable!("floating-point intrinsic"),
        }
    }
}

// Keep the four implementations side by side, with the compiler checking
// the signatures of the corresponding platform intrinsics.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! kernel {
    ($name:ident, $isa:literal, $arch:ident, $($pattern:pat => $func:ident,)*) => {
        #[target_feature(enable=$isa)]
        fn $name(op: O, k: Kind, a: Register, b: Register) -> Register {
            use std::arch::$arch::*;
            #[cfg(target_arch="x86_64")]
            use x86::*;
            // SAFETY: every instruction listed below takes two plain vectors
            // and returns one of the same width, at most 64 bytes.
            unsafe {
                match (op,k) {
                    $($pattern => binary!(a,b,$func),)*
                    _ => unreachable!("invalid arithmetic operation"),
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! arithmetic {
    ($($pattern:pat => [$sse:ident,$avx:ident,$wide:ident,$arm:ident],)*) => {
        #[cfg(target_arch="x86_64")]
        kernel!(sse2,"sse2",x86_64,$($pattern => $sse,)*);
        #[cfg(target_arch="x86_64")]
        kernel!(avx2,"avx2",x86_64,$($pattern => $avx,)*);
        #[cfg(target_arch="x86_64")]
        kernel!(avx512,"avx512f,avx512bw",x86_64,$($pattern => $wide,)*);
        #[cfg(target_arch="aarch64")]
        kernel!(neon,"neon",aarch64,$($pattern => $arm,)*);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
arithmetic! {
    (O::add, U8 | S8) => [_mm_add_epi8, _mm256_add_epi8, _mm512_add_epi8, vaddq_u8],
    (O::add, U16 | S16) => [_mm_add_epi16, _mm256_add_epi16, _mm512_add_epi16, vaddq_u16],
    (O::add, U32 | S32) => [_mm_add_epi32, _mm256_add_epi32, _mm512_add_epi32, vaddq_u32],
    (O::add, U64 | S64) => [_mm_add_epi64, _mm256_add_epi64, _mm512_add_epi64, vaddq_u64],
    (O::add, F32) => [_mm_add_ps, _mm256_add_ps, _mm512_add_ps, vaddq_f32],
    (O::add, F64) => [_mm_add_pd, _mm256_add_pd, _mm512_add_pd, vaddq_f64],
    (O::sub, U8 | S8) => [_mm_sub_epi8, _mm256_sub_epi8, _mm512_sub_epi8, vsubq_u8],
    (O::sub, U16 | S16) => [_mm_sub_epi16, _mm256_sub_epi16, _mm512_sub_epi16, vsubq_u16],
    (O::sub, U32 | S32) => [_mm_sub_epi32, _mm256_sub_epi32, _mm512_sub_epi32, vsubq_u32],
    (O::sub, U64 | S64) => [_mm_sub_epi64, _mm256_sub_epi64, _mm512_sub_epi64, vsubq_u64],
    (O::sub, F32) => [_mm_sub_ps, _mm256_sub_ps, _mm512_sub_ps, vsubq_f32],
    (O::sub, F64) => [_mm_sub_pd, _mm256_sub_pd, _mm512_sub_pd, vsubq_f64],
    (O::mul, U8 | S8) => [mul8_sse, mul8_avx, mul8_avx512, vmulq_u8],
    (O::mul, U16 | S16) => [_mm_mullo_epi16, _mm256_mullo_epi16, _mm512_mullo_epi16, vmulq_u16],
    (O::mul, U32 | S32) => [mul32_sse, _mm256_mullo_epi32, _mm512_mullo_epi32, vmulq_u32],
    (O::mul, F32) => [_mm_mul_ps, _mm256_mul_ps, _mm512_mul_ps, vmulq_f32],
    (O::mul, F64) => [_mm_mul_pd, _mm256_mul_pd, _mm512_mul_pd, vmulq_f64],
    (O::div, F32) => [_mm_div_ps, _mm256_div_ps, _mm512_div_ps, vdivq_f32],
    (O::div, F64) => [_mm_div_pd, _mm256_div_pd, _mm512_div_pd, vdivq_f64],
    (O::adds, U8) => [_mm_adds_epu8, _mm256_adds_epu8, _mm512_adds_epu8, vqaddq_u8],
    (O::adds, U16) => [_mm_adds_epu16, _mm256_adds_epu16, _mm512_adds_epu16, vqaddq_u16],
    (O::adds, S8) => [_mm_adds_epi8, _mm256_adds_epi8, _mm512_adds_epi8, vqaddq_s8],
    (O::adds, S16) => [_mm_adds_epi16, _mm256_adds_epi16, _mm512_adds_epi16, vqaddq_s16],
    (O::subs, U8) => [_mm_subs_epu8, _mm256_subs_epu8, _mm512_subs_epu8, vqsubq_u8],
    (O::subs, U16) => [_mm_subs_epu16, _mm256_subs_epu16, _mm512_subs_epu16, vqsubq_u16],
    (O::subs, S8) => [_mm_subs_epi8, _mm256_subs_epi8, _mm512_subs_epi8, vqsubq_s8],
    (O::subs, S16) => [_mm_subs_epi16, _mm256_subs_epi16, _mm512_subs_epi16, vqsubq_s16],
}

#[cfg(target_arch = "x86_64")]
impl Register {
    // LLVM may commute an add or multiply, including the multiply in
    // FMA. Keep the wheel's choice of payload when both operands are
    // NaNs. The hardware still performs the operation to set its flags.
    fn prefer_nan(mut self, k: Kind, width: usize, first: Self) -> Self {
        for i in 0..width / k.bytes() {
            let bits = first.get(k, i);
            if k.nan(bits) {
                self.set(k, i, bits | k.quiet_bit());
            }
        }
        self
    }
}

#[cfg(target_arch = "aarch64")]
impl Kind {
    // NEON prefers a signaling input over a quiet NaN, breaking ties
    // in instruction operand order. LLVM can commute the operands of
    // floating-point adds and multiplies, including those inside FMA.
    fn neon_nan<const N: usize>(self, operands: [u64; N]) -> u64 {
        let first = operands
            .iter()
            .find(|&&x| self.signaling(x))
            .or_else(|| operands.iter().find(|&&x| self.nan(x)))
            .expect("at least one NaN");
        *first | self.quiet_bit()
    }
}

impl Target {
    pub(super) fn arithmetic(&self, op: O, k: Kind, a: Register, b: Register) -> Register {
        let result = self.binary(op, k, a, b);
        #[cfg(target_arch = "x86_64")]
        if k.is_float() && matches!(op, O::add | O::mul) {
            let first = if cfg!(target_os = "linux") { b } else { a };
            return result.prefer_nan(k, self.width, first);
        }
        #[cfg(target_arch = "aarch64")]
        if k.is_float() && matches!(op, O::add | O::mul) {
            let mut value = result;
            for i in 0..self.width / k.bytes() {
                let (x, y) = (a.get(k, i), b.get(k, i));
                if k.nan(x) && k.nan(y) {
                    value.set(k, i, k.neon_nan([x, y]));
                }
            }
            return value;
        }
        result
    }

    fn binary(&self, op: O, k: Kind, a: Register, b: Register) -> Register {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is baseline on x86-64. import() exposes the
        // wider targets only after the CPU and OS feature checks.
        unsafe {
            match self.width {
                16 => sse2(op, k, a, b),
                32 => avx2(op, k, a, b),
                64 => avx512(op, k, a, b),
                _ => unreachable!("target width"),
            }
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: Advanced SIMD is part of the AArch64 baseline.
        unsafe {
            neon(op, k, a, b)
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Register::from_fn(self.width, k, |i| {
            let (x, y) = (a.get(k, i), b.get(k, i));
            macro_rules! compute {
                ($x:expr,$y:expr) => {{
                    let (x, y) = ($x, $y);
                    match op {
                        O::add => x + y,
                        O::sub => x - y,
                        O::mul => x * y,
                        O::div => x / y,
                        _ => unreachable!(),
                    }
                    .to_bits()
                }};
            }
            match k {
                F32 => u64::from(compute!(f32::from_bits(x as u32), f32::from_bits(y as u32))),
                F64 => compute!(f64::from_bits(x), f64::from_bits(y)),
                _ => match op {
                    O::add => x.wrapping_add(y),
                    O::sub => x.wrapping_sub(y),
                    O::mul => x.wrapping_mul(y),
                    O::adds | O::subs => {
                        let signed = k.signed();
                        let low = if signed { -(1i64 << (k.bits() - 1)) } else { 0 };
                        let high = low + k.mask() as i64;
                        let widen = |x| if signed { k.sign_extend(x) } else { x as i64 };
                        let rhs = if op == O::adds { widen(y) } else { -widen(y) };
                        (widen(x) + rhs).clamp(low, high) as u64
                    }
                    _ => unreachable!(),
                },
            }
        })
    }

    pub(super) fn cleanup(&self) {
        #[cfg(target_arch = "x86_64")]
        if self.width >= 32 {
            // SAFETY: both wide x86 targets have AVX.
            unsafe { std::arch::x86_64::_mm256_zeroupper() }
        }
    }
}

// Negating a NaN by toggling its sign bit is observable. Use the
// actual fused instructions for subtraction and negated products.
#[cfg(target_arch = "x86_64")]
macro_rules! fused {
    ($name:ident, $isa:literal, $($pattern:pat => $op:ident,)*) => {
        #[target_feature(enable=$isa)]
        fn $name(op: O, k: Kind, a: Register, b: Register, c: Register) -> Register {
            use std::arch::x86_64::*;
            let mut result = Register::ZERO;
            // SAFETY: the three inputs and result are plain vectors of
            // the same width, at most 64 bytes.
            unsafe {
                match (op,k) {
                    $($pattern => std::ptr::write_unaligned(
                        result.0.as_mut_ptr().cast(),
                        $op(
                            std::ptr::read_unaligned(a.0.as_ptr().cast()),
                            std::ptr::read_unaligned(b.0.as_ptr().cast()),
                            std::ptr::read_unaligned(c.0.as_ptr().cast()),
                        ),
                    ),)*
                    _ => unreachable!("fused operation"),
                }
            }
            result
        }
    };
}

#[cfg(target_arch = "x86_64")]
fused!(fma256, "avx2,fma",
    (O::muladd,F32) => _mm256_fmadd_ps,
    (O::muladd,F64) => _mm256_fmadd_pd,
    (O::mulsub,F32) => _mm256_fmsub_ps,
    (O::mulsub,F64) => _mm256_fmsub_pd,
    (O::nmuladd,F32) => _mm256_fnmadd_ps,
    (O::nmuladd,F64) => _mm256_fnmadd_pd,
    (O::nmulsub,F32) => _mm256_fnmsub_ps,
    (O::nmulsub,F64) => _mm256_fnmsub_pd,
    (O::muladdsub,F32) => _mm256_fmaddsub_ps,
    (O::muladdsub,F64) => _mm256_fmaddsub_pd,
);

#[cfg(target_arch = "x86_64")]
fused!(fma512, "avx512f",
    (O::muladd,F32) => _mm512_fmadd_ps,
    (O::muladd,F64) => _mm512_fmadd_pd,
    (O::mulsub,F32) => _mm512_fmsub_ps,
    (O::mulsub,F64) => _mm512_fmsub_pd,
    (O::nmuladd,F32) => _mm512_fnmadd_ps,
    (O::nmuladd,F64) => _mm512_fnmadd_pd,
    (O::nmulsub,F32) => _mm512_fnmsub_ps,
    (O::nmulsub,F64) => _mm512_fnmsub_pd,
    (O::muladdsub,F32) => _mm512_fmaddsub_ps,
    (O::muladdsub,F64) => _mm512_fmaddsub_pd,
);

#[cfg(target_arch = "aarch64")]
macro_rules! neon_fused {
    ($name:ident, $k:ident, $add:ident, $sub:ident) => {
        // Keep the four operations separate. Speculating a second
        // instruction with a different width or sign can set spurious
        // floating-point exception flags.
        #[inline(never)]
        #[target_feature(enable = "neon")]
        fn $name<const SUB: bool>(op: O, a: Register, b: Register, mut c: Register) -> Register {
            use std::arch::aarch64::*;
            let k = $k;
            for i in 0..16 / k.bytes() {
                if matches!(op, O::mulsub | O::nmulsub) || (op == O::muladdsub && i % 2 == 0) {
                    c.set(k, i, c.get(k, i) ^ (1 << (k.bits() - 1)));
                }
            }
            let mut result = Register::ZERO;
            // SAFETY: every register holds at least the 16 bytes needed
            // by the NEON operation. All bit patterns are valid.
            unsafe {
                let x = std::ptr::read_unaligned(a.0.as_ptr().cast());
                let y = std::ptr::read_unaligned(b.0.as_ptr().cast());
                let z = std::ptr::read_unaligned(c.0.as_ptr().cast());
                // The Linux and Apple wheels use opposite orders for
                // the multiplicands. FMLS flips the sign of the first
                // one, which matters even for a single NaN.
                let (x, y) = if cfg!(target_os = "linux") {
                    (y, x)
                } else {
                    (x, y)
                };
                let value = if SUB { $sub(z, x, y) } else { $add(z, x, y) };
                std::ptr::write_unaligned(result.0.as_mut_ptr().cast(), value);
            }
            // Preserve the hardware flags. The wheel gives priority to
            // the accumulator, then the multiplicands in instruction
            // order. FMLS also negates the first multiplicand.
            for i in 0..16 / k.bytes() {
                let (x, y) = (a.get(k, i), b.get(k, i));
                if k.nan(x) || k.nan(y) {
                    let (mut first, second) = if cfg!(target_os = "linux") {
                        (x, y)
                    } else {
                        (y, x)
                    };
                    if SUB {
                        first ^= 1 << (k.bits() - 1);
                    }
                    result.set(k, i, k.neon_nan([c.get(k, i), first, second]));
                }
            }
            result
        }
    };
}
#[cfg(target_arch = "aarch64")]
neon_fused!(fma32, F32, vfmaq_f32, vfmsq_f32);
#[cfg(target_arch = "aarch64")]
neon_fused!(fma64, F64, vfmaq_f64, vfmsq_f64);

impl Target {
    pub(super) fn multiply_add(
        &self,
        op: O,
        k: Kind,
        a: Register,
        b: Register,
        c: Register,
    ) -> Register {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the wide targets require FMA3 and AVX-512F respectively.
        if self.width > 16 {
            let value = unsafe {
                match self.width {
                    32 => fma256(op, k, a, b, c),
                    64 => fma512(op, k, a, b, c),
                    _ => unreachable!("target width"),
                }
            };
            return value
                .prefer_nan(k, self.width, b)
                .prefer_nan(k, self.width, a);
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: baseline NEON supports fused multiply and add.
        unsafe {
            match (k, matches!(op, O::nmuladd | O::nmulsub)) {
                (F32, true) => fma32::<true>(op, a, b, c),
                (F32, false) => fma32::<false>(op, a, b, c),
                (F64, true) => fma64::<true>(op, a, b, c),
                (F64, false) => fma64::<false>(op, a, b, c),
                _ => unreachable!("floating-point intrinsic"),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            // The baseline has two rounding steps. Keep each operand
            // in its original position for NaNs and signed zero.
            let first = if op == O::nmulsub {
                Register::from_fn(self.width, k, |i| a.get(k, i) ^ (1 << (k.bits() - 1)))
            } else {
                a
            };
            let product = self.binary(O::mul, k, first, b);
            #[cfg(target_arch = "x86_64")]
            let product = {
                let operand = if cfg!(target_os = "linux") && op != O::nmulsub {
                    b
                } else {
                    first
                };
                product.prefer_nan(k, self.width, operand)
            };
            match op {
                O::muladd => {
                    let result = self.binary(O::add, k, product, c);
                    #[cfg(target_arch = "x86_64")]
                    let result = result.prefer_nan(k, self.width, product);
                    result
                }
                O::mulsub | O::nmulsub => self.binary(O::sub, k, product, c),
                O::nmuladd => self.binary(O::sub, k, c, product),
                #[cfg(target_arch = "x86_64")]
                O::muladdsub if std::arch::is_x86_feature_detected!("sse3") => {
                    // SAFETY: SSE3 was checked above. This is the baseline width.
                    unsafe { addsub(k, product, c) }
                }
                O::muladdsub => Register::from_fn(self.width, k, |i| {
                    let (x, y) = (product.get(k, i), c.get(k, i));
                    if k == F32 {
                        let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                        u64::from(if i % 2 == 0 { x - y } else { x + y }.to_bits())
                    } else {
                        let (x, y) = (f64::from_bits(x), f64::from_bits(y));
                        if i % 2 == 0 { x - y } else { x + y }.to_bits()
                    }
                }),
                _ => unreachable!("fused operation"),
            }
        }
    }
}
