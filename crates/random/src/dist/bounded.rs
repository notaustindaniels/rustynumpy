//! Uniform integers from a range (`distributions.c`, `_bounded_integers.pyx.in`).

use crate::BitSource;

/// Smallest `2**k - 1` that is not below `max`.
#[inline]
fn bit_mask(max: u64) -> u64 {
    match max {
        0 => 0,
        _ => u64::MAX >> max.leading_zeros(),
    }
}

/// Uniform integer in `[0, max]` by masked rejection (`random_interval`).
///
/// `RandomState` shuffles with this function, and so does the byte-wise path of
/// `Generator.shuffle`.
#[inline]
pub fn interval<B: BitSource + ?Sized>(bits: &mut B, max: u64) -> u64 {
    let mask = bit_mask(max);
    if max == 0 {
        0
    } else if max <= u32::MAX as u64 {
        loop {
            let value = bits.next_u32() as u64 & mask;
            if value <= max {
                return value;
            }
        }
    } else {
        masked_u64(bits, max, mask)
    }
}

#[inline]
fn masked_u64<B: BitSource + ?Sized>(bits: &mut B, rng: u64, mask: u64) -> u64 {
    loop {
        let value = bits.next_u64() & mask;
        if value <= rng {
            return value;
        }
    }
}

/// D. Lemire, "Fast random integer generation in an interval": <https://arxiv.org/abs/1805.10941>.
/// `rng` must be below `u64::MAX`.
#[inline]
fn lemire_u64<B: BitSource + ?Sized>(bits: &mut B, rng: u64) -> u64 {
    let span = rng + 1;
    let mut m = bits.next_u64() as u128 * span as u128;
    if (m as u64) < span {
        let threshold = (u64::MAX - rng) % span;
        while (m as u64) < threshold {
            m = bits.next_u64() as u128 * span as u128;
        }
    }
    (m >> 64) as u64
}

/// Random bits left over from the last 32-bit draw.
///
/// `u8`, `u16` and `bool` variates take 8, 16 and 1 bits at a time from one 32-bit draw.
/// A sequence of [`bounded`] draws that belong to one array shares a buffer that starts
/// empty; what remains at the end is thrown away.
#[derive(Clone, Debug, Default)]
pub struct BoundedBuffer {
    word: u32,
    left: u32,
}

impl BoundedBuffer {
    /// An empty buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// The next `WIDTH` bits, at the low end; the bits above are not cleared.
    #[inline]
    fn next<const WIDTH: u32, B: BitSource + ?Sized>(&mut self, bits: &mut B) -> u32 {
        if self.left == 0 {
            self.word = bits.next_u32();
            self.left = 32 / WIDTH - 1;
        } else {
            self.word >>= WIDTH;
            self.left -= 1;
        }
        self.word
    }
}

/// How a uniform integer of at most 32 bits is made from random words of `WIDTH` bits.
#[derive(Clone, Copy)]
enum Method {
    /// The range is a single number: no draw.
    Constant,
    /// The range is everything that fits.
    Full,
    Masked(u32),
    Lemire,
}

impl Method {
    fn choose<const WIDTH: u32>(rng: u32, masked: bool) -> Self {
        if rng == 0 {
            Method::Constant
        } else if rng == u32::MAX >> (32 - WIDTH) {
            Method::Full
        } else if masked {
            Method::Masked(bit_mask(rng as u64) as u32)
        } else {
            Method::Lemire
        }
    }

    /// `next` yields words whose low `WIDTH` bits are random.
    #[inline]
    fn draw<const WIDTH: u32>(self, rng: u32, mut next: impl FnMut() -> u32) -> u32 {
        let full = u32::MAX >> (32 - WIDTH);
        match self {
            Method::Constant => 0,
            Method::Full => next() & full,
            Method::Masked(mask) => loop {
                let value = next() & mask;
                if value <= rng {
                    return value;
                }
            },
            Method::Lemire => {
                let span = rng + 1;
                let mut m = (next() & full) as u64 * span as u64;
                if (m as u32 & full) < span {
                    let threshold = (full - rng) % span;
                    while (m as u32 & full) < threshold {
                        m = (next() & full) as u64 * span as u64;
                    }
                }
                (m >> WIDTH) as u32
            }
        }
    }
}

mod sealed {
    use super::{BitSource, BoundedBuffer};

    /// Kernels on the unsigned type of the same size: values are `off + [0, rng]`, wrapping.
    pub trait Kernel: Sized {
        fn draw<B: BitSource + ?Sized>(
            bits: &mut B,
            buffer: &mut BoundedBuffer,
            low: Self,
            high: Self,
            masked: bool,
        ) -> Self;
        fn fill<B: BitSource + ?Sized>(
            bits: &mut B,
            low: Self,
            high: Self,
            masked: bool,
            out: &mut [Self],
        );
    }
}
use sealed::Kernel;

/// The dtypes of `Generator.integers` and `RandomState.randint`: `bool` and the
/// fixed-size integers.
pub trait BoundedInt: Copy + Kernel {}

/// One uniform integer in `[low, high]`, both ends included.
///
/// `masked` selects masked rejection (`RandomState`) instead of Lemire's method
/// (`Generator`). Use one `buffer` for all elements of an array; 32-bit and 64-bit
/// types leave it alone. This is the element function of NumPy's broadcasting path.
/// `low > high` is allowed and stands for a range that wraps around.
#[inline]
pub fn bounded<T: BoundedInt, B: BitSource + ?Sized>(
    bits: &mut B,
    buffer: &mut BoundedBuffer,
    low: T,
    high: T,
    masked: bool,
) -> T {
    T::draw(bits, buffer, low, high, masked)
}

/// Fill `out` with uniform integers in `[low, high]`; the same stream as [`bounded`]
/// with a new buffer.
pub fn bounded_fill<T: BoundedInt, B: BitSource + ?Sized>(
    bits: &mut B,
    low: T,
    high: T,
    masked: bool,
    out: &mut [T],
) {
    T::fill(bits, low, high, masked, out);
}

/// Uniform integer in `[off, off + rng]`, wrapping (`random_bounded_uint64`).
/// Ranges below `2**32` take 32-bit draws.
#[inline]
pub fn bounded_u64<B: BitSource + ?Sized>(bits: &mut B, off: u64, rng: u64, masked: bool) -> u64 {
    off.wrapping_add(if rng <= u32::MAX as u64 {
        let method = Method::choose::<32>(rng as u32, masked);
        method.draw::<32>(rng as u32, || bits.next_u32()) as u64
    } else if rng == u64::MAX {
        bits.next_u64()
    } else if masked {
        masked_u64(bits, rng, bit_mask(rng))
    } else {
        lemire_u64(bits, rng)
    })
}

macro_rules! kernel_64 {
    ($($t:ty),*) => {$(
        impl BoundedInt for $t {}
        impl Kernel for $t {
            #[inline]
            fn draw<B: BitSource + ?Sized>(
                bits: &mut B,
                _buffer: &mut BoundedBuffer,
                low: Self,
                high: Self,
                masked: bool,
            ) -> Self {
                bounded_u64(bits, low as u64, high.wrapping_sub(low) as u64, masked) as $t
            }
            fn fill<B: BitSource + ?Sized>(
                bits: &mut B,
                low: Self,
                high: Self,
                masked: bool,
                out: &mut [Self],
            ) {
                fill_64(bits, low as u64, high.wrapping_sub(low) as u64, masked, out, |v| v as $t);
            }
        }
    )*};
}
kernel_64!(u64, i64);

fn fill_64<T, B: BitSource + ?Sized>(
    bits: &mut B,
    off: u64,
    rng: u64,
    masked: bool,
    out: &mut [T],
    convert: impl Fn(u64) -> T + Copy,
) {
    if rng <= u32::MAX as u64 {
        let off = |v: u32| convert(off.wrapping_add(v as u64));
        fill_small::<32, T>(rng as u32, masked, out, || bits.next_u32(), off);
    } else if rng == u64::MAX {
        out.iter_mut().for_each(|x| *x = convert(off.wrapping_add(bits.next_u64())));
    } else if masked {
        let mask = bit_mask(rng);
        out.iter_mut().for_each(|x| *x = convert(off.wrapping_add(masked_u64(bits, rng, mask))));
    } else {
        out.iter_mut().for_each(|x| *x = convert(off.wrapping_add(lemire_u64(bits, rng))));
    }
}

/// One loop per method, so that the choice is not made again for every element.
#[inline]
fn fill_small<const WIDTH: u32, T>(
    rng: u32,
    masked: bool,
    out: &mut [T],
    mut next: impl FnMut() -> u32,
    convert: impl Fn(u32) -> T,
) {
    let method = Method::choose::<WIDTH>(rng, masked);
    let mut run = |method: Method| {
        out.iter_mut().for_each(|x| *x = convert(method.draw::<WIDTH>(rng, &mut next)));
    };
    match method {
        Method::Constant => run(Method::Constant),
        Method::Full => run(Method::Full),
        Method::Masked(mask) => run(Method::Masked(mask)),
        Method::Lemire => run(Method::Lemire),
    }
}

macro_rules! kernel_small {
    ($($t:ty, $unsigned:ty, $next:expr;)*) => {$(
        impl BoundedInt for $t {}
        impl Kernel for $t {
            #[inline]
            fn draw<B: BitSource + ?Sized>(
                bits: &mut B,
                buffer: &mut BoundedBuffer,
                low: Self,
                high: Self,
                masked: bool,
            ) -> Self {
                const WIDTH: u32 = <$t>::BITS;
                let rng = high.wrapping_sub(low) as $unsigned as u32;
                let method = Method::choose::<WIDTH>(rng, masked);
                low.wrapping_add(method.draw::<WIDTH>(rng, || $next(&mut *bits, buffer)) as $t)
            }
            fn fill<B: BitSource + ?Sized>(
                bits: &mut B,
                low: Self,
                high: Self,
                masked: bool,
                out: &mut [Self],
            ) {
                const WIDTH: u32 = <$t>::BITS;
                let rng = high.wrapping_sub(low) as $unsigned as u32;
                let mut buffer = BoundedBuffer::new();
                let next = || $next(&mut *bits, &mut buffer);
                fill_small::<WIDTH, _>(rng, masked, out, next, |v| low.wrapping_add(v as $t));
            }
        }
    )*};
}
kernel_small! {
    u32, u32, direct;
    i32, u32, direct;
    u16, u16, buffered::<16, B>;
    i16, u16, buffered::<16, B>;
    u8, u8, buffered::<8, B>;
    i8, u8, buffered::<8, B>;
}

#[inline]
fn direct<B: BitSource + ?Sized>(bits: &mut B, _buffer: &mut BoundedBuffer) -> u32 {
    bits.next_u32()
}

#[inline]
fn buffered<const WIDTH: u32, B: BitSource + ?Sized>(
    bits: &mut B,
    buffer: &mut BoundedBuffer,
) -> u32 {
    buffer.next::<WIDTH, B>(bits)
}

impl BoundedInt for bool {}
impl Kernel for bool {
    #[inline]
    fn draw<B: BitSource + ?Sized>(
        bits: &mut B,
        buffer: &mut BoundedBuffer,
        low: Self,
        high: Self,
        _masked: bool,
    ) -> Self {
        // One random bit; there is nothing to reject.
        if low == high { low } else { buffer.next::<1, B>(bits) & 1 != 0 }
    }
    fn fill<B: BitSource + ?Sized>(
        bits: &mut B,
        low: Self,
        high: Self,
        masked: bool,
        out: &mut [Self],
    ) {
        let mut buffer = BoundedBuffer::new();
        out.iter_mut().for_each(|x| *x = Self::draw(bits, &mut buffer, low, high, masked));
    }
}
