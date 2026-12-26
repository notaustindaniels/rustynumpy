//! Uniform integers on a closed interval.
//!
//! Ported from the bounded generators of
//! `numpy/random/src/distributions/distributions.c` and from
//! `numpy/random/_bounded_integers.pyx.in`.
//!
//! Two algorithms are available: Lemire's multiplication method
//! (<https://arxiv.org/abs/1805.10941>), which `Generator` uses, and rejection
//! after masking, which `RandomState` uses. Types narrower than 32 bits cut
//! several values from one 32-bit draw.

use std::fmt::Debug;

use crate::bitgen::BitGen;
use crate::error::{RandomError, Result};

/// The unused bits of a 32-bit draw, for types narrower than 32 bits.
///
/// NumPy keeps them within one call of `integers` or `randint` and starts every
/// call with an empty buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitBuffer {
    /// The last draw, shifted so that the last value handed out is at the low
    /// end (`buf`).
    pub bits: u32,
    /// Number of further values it holds (`bcnt`).
    pub remaining: i32,
}

/// The smallest bit mask that covers `max`.
#[inline]
pub(crate) fn gen_mask(max: u64) -> u64 {
    u64::MAX.checked_shr(max.leading_zeros()).unwrap_or(0)
}

/// Uniform on `[0, max]`, by masking and rejection (`random_interval`).
///
/// This is what `shuffle` and `permutation` draw their indices with. It uses
/// 32-bit draws if `max` fits 32 bits.
#[inline]
pub fn random_interval<B: BitGen + ?Sized>(bitgen: &mut B, max: u64) -> u64 {
    if max == 0 {
        return 0;
    }
    let mask = gen_mask(max);
    if let Ok(max) = u32::try_from(max) {
        masked_u32(bitgen, max, mask as u32) as u64
    } else {
        masked_u64(bitgen, max, mask)
    }
}

#[inline]
fn masked_u32<B: BitGen + ?Sized>(bitgen: &mut B, rng: u32, mask: u32) -> u32 {
    loop {
        let value = bitgen.next_u32() & mask;
        if value <= rng {
            return value;
        }
    }
}

#[inline]
fn masked_u64<B: BitGen + ?Sized>(bitgen: &mut B, rng: u64, mask: u64) -> u64 {
    loop {
        let value = bitgen.next_u64() & mask;
        if value <= rng {
            return value;
        }
    }
}

/// Defines Lemire's method for one width. `$next` yields a uniform `$t`, and
/// `$wide` is twice as wide.
macro_rules! lemire {
    ($name:ident, $t:ty, $wide:ty, |$bitgen:ident, $buffer:ident| $next:expr) => {
        /// `rng` must not be the maximum of the type.
        #[inline]
        fn $name<B: BitGen + ?Sized>($bitgen: &mut B, rng: $t, $buffer: &mut BitBuffer) -> $t {
            let rng_excl = rng.wrapping_add(1);
            // Generate a scaled random number.
            let mut m = $next as $wide * rng_excl as $wide;
            // Rejection sampling removes any bias.
            let mut leftover = m as $t;
            if leftover < rng_excl {
                // `rng_excl` is a simple upper bound for `threshold`.
                let threshold = (<$t>::MAX - rng) % rng_excl;
                while leftover < threshold {
                    m = $next as $wide * rng_excl as $wide;
                    leftover = m as $t;
                }
            }
            (m >> <$t>::BITS) as $t
        }
    };
}

lemire!(lemire_u64, u64, u128, |bitgen, _buffer| bitgen.next_u64());
lemire!(lemire_u32, u32, u64, |bitgen, _buffer| bitgen.next_u32());
lemire!(lemire_u16, u16, u32, |bitgen, buffer| buffered_u16(
    bitgen, buffer
));
lemire!(lemire_u8, u8, u16, |bitgen, buffer| buffered_u8(
    bitgen, buffer
));

/// Shifts the next value of `BITS` bits to the low end of the buffer.
#[inline]
fn refill<const BITS: u32, B: BitGen + ?Sized>(bitgen: &mut B, buffer: &mut BitBuffer) -> u32 {
    if buffer.remaining == 0 {
        buffer.bits = bitgen.next_u32();
        buffer.remaining = (32 / BITS) as i32 - 1;
    } else {
        buffer.bits >>= BITS;
        buffer.remaining = buffer.remaining.wrapping_sub(1);
    }
    buffer.bits
}

#[inline]
fn buffered_u16<B: BitGen + ?Sized>(bitgen: &mut B, buffer: &mut BitBuffer) -> u16 {
    refill::<16, B>(bitgen, buffer) as u16
}

#[inline]
fn buffered_u8<B: BitGen + ?Sized>(bitgen: &mut B, buffer: &mut BitBuffer) -> u8 {
    refill::<8, B>(bitgen, buffer) as u8
}

/// Uniform on `[off, off + rng]`, wrapping around (`random_bounded_uint64`).
///
/// Uses 32-bit draws if `rng` fits 32 bits. `use_masked` selects masked
/// rejection over Lemire's method.
#[inline]
pub fn random_bounded_uint64<B: BitGen + ?Sized>(
    bitgen: &mut B,
    off: u64,
    rng: u64,
    use_masked: bool,
) -> u64 {
    let no_buffer = &mut BitBuffer::default();
    let offset = if rng == 0 {
        0
    } else if rng <= 0xFFFFFFFF {
        random_offset_u32(bitgen, rng as u32, use_masked) as u64
    } else if rng == u64::MAX {
        // Lemire's method does not support the full range.
        bitgen.next_u64()
    } else if use_masked {
        masked_u64(bitgen, rng, gen_mask(rng))
    } else {
        lemire_u64(bitgen, rng, no_buffer)
    };
    off.wrapping_add(offset)
}

#[inline]
fn random_offset_u32<B: BitGen + ?Sized>(bitgen: &mut B, rng: u32, use_masked: bool) -> u32 {
    if rng == 0 {
        0
    } else if rng == u32::MAX {
        bitgen.next_u32()
    } else if use_masked {
        masked_u32(bitgen, rng, gen_mask(rng as u64) as u32)
    } else {
        lemire_u32(bitgen, rng, &mut BitBuffer::default())
    }
}

mod sealed {
    use super::{BitBuffer, BitGen};

    /// The unsigned counterpart of an integer type, in which NumPy draws.
    pub trait Draw: Sized {
        type Unsigned: Copy;

        /// Offset and range, the arguments of NumPy's C functions.
        fn split(low: Self, high: Self) -> (Self::Unsigned, Self::Unsigned);

        fn draw<B: BitGen + ?Sized>(
            bitgen: &mut B,
            off: Self::Unsigned,
            rng: Self::Unsigned,
            use_masked: bool,
            buffer: &mut BitBuffer,
        ) -> Self;

        fn fill<B: BitGen + ?Sized>(
            bitgen: &mut B,
            off: Self::Unsigned,
            rng: Self::Unsigned,
            use_masked: bool,
            out: &mut [Self],
        );

        fn to_i128(self) -> i128;

        /// The value must be in range.
        fn from_i128(value: i128) -> Self;
    }
}

use sealed::Draw;

/// The types that `Generator.integers` and `RandomState.randint` can produce:
/// all integers up to 64 bits and `bool`.
///
/// `isize` and `usize` behave like the fixed-width type of the same size.
pub trait BoundedInt: Copy + PartialOrd + Debug + Draw + 'static {
    /// The name of the dtype as it appears in error messages.
    const NAME: &'static str;
    /// The smallest value.
    const MIN: Self;
    /// The largest value.
    const MAX: Self;
}

macro_rules! bounded_ints {
    ($($t:ty, $unsigned:ty, $name:literal, $draw:ident;)*) => {$(
        impl BoundedInt for $t {
            const NAME: &'static str = $name;
            const MIN: $t = <$t>::MIN;
            const MAX: $t = <$t>::MAX;
        }

        impl Draw for $t {
            type Unsigned = $unsigned;

            #[inline]
            fn split(low: $t, high: $t) -> ($unsigned, $unsigned) {
                (low as $unsigned, high.wrapping_sub(low) as $unsigned)
            }

            #[inline]
            fn draw<B: BitGen + ?Sized>(
                bitgen: &mut B,
                off: $unsigned,
                rng: $unsigned,
                use_masked: bool,
                buffer: &mut BitBuffer,
            ) -> $t {
                $draw(bitgen, off as _, rng as _, use_masked, buffer) as $t
            }

            fn fill<B: BitGen + ?Sized>(
                bitgen: &mut B,
                off: $unsigned,
                rng: $unsigned,
                use_masked: bool,
                out: &mut [$t],
            ) {
                let mut buffer = BitBuffer::default();
                // Constant arguments let the compiler drop the untaken cases
                // from the loops.
                if rng == 0 {
                    out.fill(off as $t);
                } else if use_masked {
                    for x in out {
                        *x = Self::draw(bitgen, off, rng, true, &mut buffer);
                    }
                } else {
                    for x in out {
                        *x = Self::draw(bitgen, off, rng, false, &mut buffer);
                    }
                }
            }

            #[inline]
            fn to_i128(self) -> i128 {
                self as i128
            }

            #[inline]
            fn from_i128(value: i128) -> $t {
                value as $t
            }
        }
    )*};
}

bounded_ints! {
    i8, u8, "int8", draw_u8;
    u8, u8, "uint8", draw_u8;
    i16, u16, "int16", draw_u16;
    u16, u16, "uint16", draw_u16;
    i32, u32, "int32", draw_u32;
    u32, u32, "uint32", draw_u32;
    i64, u64, "int64", draw_u64;
    u64, u64, "uint64", draw_u64;
}

#[cfg(target_pointer_width = "64")]
bounded_ints! {
    isize, u64, "int64", draw_u64;
    usize, u64, "uint64", draw_u64;
}

#[cfg(target_pointer_width = "32")]
bounded_ints! {
    isize, u32, "int32", draw_u32;
    usize, u32, "uint32", draw_u32;
}

#[inline]
fn draw_u64<B: BitGen + ?Sized>(
    bitgen: &mut B,
    off: u64,
    rng: u64,
    use_masked: bool,
    _buffer: &mut BitBuffer,
) -> u64 {
    random_bounded_uint64(bitgen, off, rng, use_masked)
}

#[inline]
fn draw_u32<B: BitGen + ?Sized>(
    bitgen: &mut B,
    off: u32,
    rng: u32,
    use_masked: bool,
    _buffer: &mut BitBuffer,
) -> u32 {
    off.wrapping_add(random_offset_u32(bitgen, rng, use_masked))
}

macro_rules! draw_narrow {
    ($name:ident, $t:ty, $next:ident, $lemire:ident) => {
        #[inline]
        fn $name<B: BitGen + ?Sized>(
            bitgen: &mut B,
            off: $t,
            rng: $t,
            use_masked: bool,
            buffer: &mut BitBuffer,
        ) -> $t {
            let offset = if rng == 0 {
                0
            } else if rng == <$t>::MAX {
                $next(bitgen, buffer)
            } else if use_masked {
                let mask = gen_mask(rng as u64) as $t;
                loop {
                    let value = $next(bitgen, buffer) & mask;
                    if value <= rng {
                        break value;
                    }
                }
            } else {
                $lemire(bitgen, rng, buffer)
            };
            off.wrapping_add(offset)
        }
    };
}

draw_narrow!(draw_u16, u16, buffered_u16, lemire_u16);
draw_narrow!(draw_u8, u8, buffered_u8, lemire_u8);

impl BoundedInt for bool {
    const NAME: &'static str = "bool";
    const MIN: bool = false;
    const MAX: bool = true;
}

impl Draw for bool {
    type Unsigned = bool;

    #[inline]
    fn split(low: bool, high: bool) -> (bool, bool) {
        (low, high != low)
    }

    #[inline]
    fn draw<B: BitGen + ?Sized>(
        bitgen: &mut B,
        off: bool,
        rng: bool,
        _use_masked: bool,
        buffer: &mut BitBuffer,
    ) -> bool {
        if rng {
            refill::<1, B>(bitgen, buffer) & 1 != 0
        } else {
            off
        }
    }

    fn fill<B: BitGen + ?Sized>(
        bitgen: &mut B,
        off: bool,
        rng: bool,
        use_masked: bool,
        out: &mut [bool],
    ) {
        let mut buffer = BitBuffer::default();
        for x in out {
            *x = bool::draw(bitgen, off, rng, use_masked, &mut buffer);
        }
    }

    #[inline]
    fn to_i128(self) -> i128 {
        self as i128
    }

    #[inline]
    fn from_i128(value: i128) -> bool {
        value != 0
    }
}

/// The value as an `i128`, the type of the bounds that
/// [`check_integer_bounds`] takes.
pub fn to_i128<T: BoundedInt>(value: T) -> i128 {
    value.to_i128()
}

/// Draws one integer, uniform on `low..=high`.
///
/// Pass the same `buffer` for all elements of one output array. `use_masked`
/// selects masked rejection (`RandomState`) over Lemire's method (`Generator`).
/// If `low > high`, the interval wraps around the range of the type.
#[inline]
pub fn random_bounded<T: BoundedInt, B: BitGen + ?Sized>(
    bitgen: &mut B,
    low: T,
    high: T,
    use_masked: bool,
    buffer: &mut BitBuffer,
) -> T {
    let (off, rng) = T::split(low, high);
    T::draw(bitgen, off, rng, use_masked, buffer)
}

/// Fills `out` with integers uniform on `low..=high`
/// (`random_bounded_*_fill`). See [`random_bounded`] for the parameters.
pub fn random_bounded_fill<T: BoundedInt, B: BitGen + ?Sized>(
    bitgen: &mut B,
    low: T,
    high: T,
    use_masked: bool,
    out: &mut [T],
) {
    let (off, rng) = T::split(low, high);
    T::fill(bitgen, off, rng, use_masked, out);
}

/// Fills `out` with integers whose inclusive bounds differ from element to
/// element, as `integers` does for array arguments. Stops at the end of the
/// shorter of `bounds` and `out`.
pub fn random_bounded_broadcast<T: BoundedInt, B: BitGen + ?Sized>(
    bitgen: &mut B,
    bounds: impl IntoIterator<Item = (T, T)>,
    use_masked: bool,
    out: &mut [T],
) {
    let mut buffer = BitBuffer::default();
    for (x, (low, high)) in out.iter_mut().zip(bounds) {
        *x = random_bounded(bitgen, low, high, use_masked, &mut buffer);
    }
}

/// The error for an empty interval (`format_bounds_error`).
///
/// `closed` tells whether the upper bound is inclusive. NumPy blames `high`
/// alone if `low_is_zero`, that is, if all lower bounds are zero, because this
/// is the default.
pub fn empty_interval_error(closed: bool, low_is_zero: bool) -> RandomError {
    RandomError::value(match (low_is_zero, closed) {
        (true, true) => "high < 0",
        (true, false) => "high <= 0",
        (false, true) => "low > high",
        (false, false) => "low >= high",
    })
}

/// Checks the scalar bounds of `integers` and `randint` for the type `T` and
/// returns them as inclusive bounds.
///
/// `closed` tells whether `high` is inclusive. Clamp larger Python integers to
/// the range of `i128`; they are out of bounds for every type anyway.
pub fn check_integer_bounds<T: BoundedInt>(low: i128, high: i128, closed: bool) -> Result<(T, T)> {
    let high = high.saturating_sub(!closed as i128);
    if low < T::MIN.to_i128() {
        return Err(RandomError::value(format!(
            "low is out of bounds for {}",
            T::NAME
        )));
    }
    if high > T::MAX.to_i128() {
        return Err(RandomError::value(format!(
            "high is out of bounds for {}",
            T::NAME
        )));
    }
    if low > high {
        return Err(empty_interval_error(closed, low == 0));
    }
    // Both are in range now.
    Ok((T::from_i128(low), T::from_i128(high)))
}

/// Checks array bounds of `integers` and `randint` for the type `T`.
///
/// `low` and `high` yield the elements of either array, and `pairs` those of
/// both after broadcasting. `closed` tells whether `high` is inclusive. After
/// success, `low` and `high - !closed` fit `T`, as [`random_bounded_broadcast`]
/// needs them.
pub fn check_integer_bounds_broadcast<T: BoundedInt>(
    low: impl IntoIterator<Item = i128>,
    high: impl IntoIterator<Item = i128>,
    pairs: impl IntoIterator<Item = (i128, i128)>,
    closed: bool,
) -> Result<()> {
    let (min, max) = (T::MIN.to_i128(), T::MAX.to_i128());
    let open = !closed as i128;
    // NumPy has separate code for 64-bit types, which finds some errors in a
    // different order.
    let wide = size_of::<T>() == 8;
    let out_of_bounds =
        |name| RandomError::value(format!("{name} is out of bounds for {}", T::NAME));

    let mut low_is_zero = true;
    for low in low {
        if low < min || (wide && low > max) {
            return Err(out_of_bounds("low"));
        }
        low_is_zero &= low == 0;
    }
    for high in high {
        let last = high.saturating_sub(open);
        if last > max {
            return Err(out_of_bounds("high"));
        }
        if wide && last < min {
            return Err(empty_interval_error(closed, low_is_zero));
        }
    }
    if pairs
        .into_iter()
        .any(|(low, high)| low > high.saturating_sub(open))
    {
        return Err(empty_interval_error(closed, low_is_zero));
    }
    Ok(())
}

/// Fills `out` with random bytes, as `Generator.bytes` and `RandomState.bytes`
/// do: the bytes of 32-bit draws, lowest first.
///
/// An empty output still consumes one draw, as in NumPy.
pub fn random_bytes<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [u8]) {
    if out.is_empty() {
        bitgen.next_u32();
    }
    let (chunks, rest) = out.as_chunks_mut::<4>();
    for chunk in chunks {
        *chunk = bitgen.next_u32().to_le_bytes();
    }
    if !rest.is_empty() {
        let bytes = bitgen.next_u32().to_le_bytes();
        rest.copy_from_slice(&bytes[..rest.len()]);
    }
}
