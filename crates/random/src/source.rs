//! The interface between bit generators and distributions.

/// A stream of random bits: NumPy's C struct `bitgen_t`.
///
/// Generators differ in how these four functions share the underlying stream (PCG64
/// hands out one 64-bit draw as two 32-bit ones, MT19937 combines two 32-bit
/// draws into a `u64` or a double), so distributions must call exactly the one that
/// NumPy's C code calls.
pub trait BitSource {
    /// `next_uint64`
    fn next_u64(&mut self) -> u64;
    /// `next_uint32`
    fn next_u32(&mut self) -> u32;
    /// `next_double`: uniform in `[0, 1)` with 53 random bits.
    fn next_double(&mut self) -> f64;
    /// `next_raw`: the next native output, without conversion.
    fn next_raw(&mut self) -> u64;
}
