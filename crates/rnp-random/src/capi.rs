//! Standalone libnpyrandom. These are C calls, with no Python interpreter
//! or lock required. The caller supplies a live bitgen_t, serializes access
//! to its state and provides nonoverlapping arrays of the declared lengths.
//! Parameter validation, as in NumPy, belongs to the distribution wrapper.

use crate::bounded::{self, BitBuffer};
use crate::distributions::{self as dist, BinomialCache};
use crate::{BitGen, NextDoubleFn, NextUint32Fn, NextUint64Fn};
use std::ffi::c_void;

// C extension linkers do not read Cargo's dependency metadata. Include
// rustc's native-static-libs in the COFF object that exports the C functions.
// The build script selects one codegen unit for Windows archives.
#[cfg(target_env = "msvc")]
mod windows {
    const LIBS: &[u8] = b" /DEFAULTLIB:kernel32.lib /DEFAULTLIB:ntdll.lib /DEFAULTLIB:userenv.lib /DEFAULTLIB:ws2_32.lib /DEFAULTLIB:dbghelp.lib /DEFAULTLIB:synchronization.lib ";
    // SAFETY: this section contains only space-delimited linker options.
    #[used]
    #[unsafe(link_section = ".drectve")]
    static LINK: [u8; LIBS.len()] = *LIBS.first_chunk().unwrap();
}

#[repr(C)]
struct BitGenerator {
    state: *mut c_void,
    next_uint64: NextUint64Fn,
    next_uint32: NextUint32Fn,
    next_double: NextDoubleFn,
    next_raw: NextUint64Fn,
}

// C callers can initialize just the callbacks their distribution uses. Do
// not construct a Rust reference to the whole struct or copy unused fields.
struct Source(*const BitGenerator);

impl BitGen for Source {
    fn next_u64(&mut self) -> u64 {
        // SAFETY: the caller supplied a live state and the required callback.
        unsafe { ((*self.0).next_uint64)((*self.0).state) }
    }
    fn next_u32(&mut self) -> u32 {
        // SAFETY: as above.
        unsafe { ((*self.0).next_uint32)((*self.0).state) }
    }
    fn next_f64(&mut self) -> f64 {
        // SAFETY: as above.
        unsafe { ((*self.0).next_double)((*self.0).state) }
    }
    fn next_raw(&mut self) -> u64 {
        // SAFETY: as above.
        unsafe { ((*self.0).next_raw)((*self.0).state) }
    }
}

macro_rules! draw {
    ($($module:ident::$name:ident($($arg:ident : $t:ty),*) -> $ret:ty;)*) => {$(
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(state: *const BitGenerator, $($arg: $t),*) -> $ret {
            $module::$name(&mut Source(state), $($arg),*)
        }
    )*}
}

use crate::hypergeometric;
draw! {
    dist::random_standard_uniform() -> f64;
    dist::random_standard_uniform_f() -> f32;
    dist::random_positive_int64() -> i64;
    dist::random_positive_int32() -> i32;
    dist::random_positive_int() -> i64;
    dist::random_uint() -> u64;
    dist::random_standard_exponential() -> f64;
    dist::random_standard_exponential_f() -> f32;
    dist::random_standard_normal() -> f64;
    dist::random_standard_normal_f() -> f32;
    dist::random_standard_gamma(shape: f64) -> f64;
    dist::random_standard_gamma_f(shape: f32) -> f32;
    dist::random_normal(loc: f64, scale: f64) -> f64;
    dist::random_gamma(shape: f64, scale: f64) -> f64;
    dist::random_gamma_f(shape: f32, scale: f32) -> f32;
    dist::random_exponential(scale: f64) -> f64;
    dist::random_beta(a: f64, b: f64) -> f64;
    dist::random_chisquare(df: f64) -> f64;
    dist::random_f(dfnum: f64, dfden: f64) -> f64;
    dist::random_standard_cauchy() -> f64;
    dist::random_pareto(a: f64) -> f64;
    dist::random_weibull(a: f64) -> f64;
    dist::random_power(a: f64) -> f64;
    dist::random_laplace(loc: f64, scale: f64) -> f64;
    dist::random_gumbel(loc: f64, scale: f64) -> f64;
    dist::random_logistic(loc: f64, scale: f64) -> f64;
    dist::random_lognormal(mean: f64, sigma: f64) -> f64;
    dist::random_rayleigh(mode: f64) -> f64;
    dist::random_standard_t(df: f64) -> f64;
    dist::random_noncentral_chisquare(df: f64, nonc: f64) -> f64;
    dist::random_noncentral_f(dfnum: f64, dfden: f64, nonc: f64) -> f64;
    dist::random_wald(mean: f64, scale: f64) -> f64;
    dist::random_vonmises(mu: f64, kappa: f64) -> f64;
    dist::random_triangular(left: f64, mode: f64, right: f64) -> f64;
    dist::random_poisson(lam: f64) -> i64;
    dist::random_negative_binomial(n: f64, p: f64) -> i64;
    dist::random_logseries(p: f64) -> i64;
    dist::random_geometric(p: f64) -> i64;
    dist::random_geometric_search(p: f64) -> i64;
    dist::random_geometric_inversion(p: f64) -> i64;
    dist::random_zipf(a: f64) -> i64;
    hypergeometric::random_hypergeometric(good: i64, bad: i64, sample: i64) -> i64;
    bounded::random_interval(max: u64) -> u64;
}

// The Rust generator promises portable uniform streams. This C entry
// follows the target library's rounding of the affine transformation.
#[unsafe(no_mangle)]
unsafe extern "C" fn random_uniform(state: *const BitGenerator, lower: f64, range: f64) -> f64 {
    crate::cmath::mul_add(range, Source(state).next_f64(), lower)
}

#[unsafe(no_mangle)]
extern "C" fn logfactorial(k: i64) -> f64 {
    crate::logfactorial(k)
}

#[unsafe(no_mangle)]
extern "C" fn random_loggam(x: f64) -> f64 {
    dist::random_loggam(x)
}

/// C output storage may be uninitialized. T is a numeric type with a
/// valid all-zero representation. The caller owns len writable elements.
unsafe fn output<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        return &mut [];
    }
    // SAFETY: the zero fill makes all elements valid before borrowing them.
    unsafe {
        ptr.write_bytes(0, len);
        std::slice::from_raw_parts_mut(ptr, len)
    }
}

macro_rules! fill {
    ($($name:ident: $t:ty;)*) => {$(
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(state: *const BitGenerator, n: isize, result: *mut $t) {
            // SAFETY: the caller provided space for n values.
            dist::$name(&mut Source(state), unsafe { output(result, n.max(0) as usize) });
        }
    )*}
}

fill! {
    random_standard_uniform_fill: f64;
    random_standard_uniform_fill_f: f32;
    random_standard_normal_fill: f64;
    random_standard_normal_fill_f: f32;
    random_standard_exponential_fill: f64;
    random_standard_exponential_fill_f: f32;
    random_standard_exponential_inv_fill: f64;
    random_standard_exponential_inv_fill_f: f32;
}

// The C convention permits an otherwise uninitialized cache when the
// has_binomial field is zero.
unsafe fn cache<'a>(ptr: *mut BinomialCache) -> &'a mut BinomialCache {
    // SAFETY: exclusive caller-owned cache, at least its first field is set.
    unsafe {
        if (*ptr).has_binomial == 0 {
            ptr.write(BinomialCache::default());
        }
        &mut *ptr
    }
}

macro_rules! binomial {
    ($name:ident($a:ty, $b:ty)) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(
            state: *const BitGenerator,
            a: $a,
            b: $b,
            bin: *mut BinomialCache,
        ) -> i64 {
            // SAFETY: initialized or marked unused by the caller.
            dist::$name(&mut Source(state), a, b, unsafe { cache(bin) })
        }
    };
}
binomial!(random_binomial(f64, i64));
binomial!(random_binomial_btpe(i64, f64));
binomial!(random_binomial_inversion(i64, f64));

#[unsafe(no_mangle)]
unsafe extern "C" fn random_multinomial(
    state: *const BitGenerator,
    n: i64,
    result: *mut i64,
    p: *const f64,
    count: isize,
    bin: *mut BinomialCache,
) {
    if count <= 0 {
        return;
    }
    let len = count as usize;
    // SAFETY: arrays of count outcomes and probabilities, and a private cache.
    unsafe {
        dist::random_multinomial(
            &mut Source(state),
            n,
            output(result, len),
            std::slice::from_raw_parts(p, len),
            cache(bin),
        );
    }
}

macro_rules! multivariate {
    ($name:ident, $ret:ty, $ok:expr, $failed:expr, $convert:expr) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(
            state: *const BitGenerator,
            _total: i64,
            count: usize,
            colors: *const i64,
            sample: i64,
            rows: usize,
            result: *mut i64,
        ) -> $ret {
            if rows == 0 || count == 0 {
                return $ok;
            }
            let Some(len) = rows.checked_mul(count) else {
                return $failed;
            };
            // SAFETY: caller supplies count colors and rows * count writable integers.
            unsafe {
                ($convert)(crate::$name(
                    &mut Source(state),
                    std::slice::from_raw_parts(colors, count),
                    sample,
                    output(result, len),
                ))
            }
        }
    };
}
multivariate!(
    random_multivariate_hypergeometric_count,
    i32,
    0,
    -1,
    |r: crate::Result<()>| if r.is_ok() { 0 } else { -1 }
);
multivariate!(
    random_multivariate_hypergeometric_marginals,
    (),
    Default::default(),
    Default::default(),
    |()| ()
);

#[unsafe(no_mangle)]
unsafe extern "C" fn random_bounded_uint64(
    state: *const BitGenerator,
    off: u64,
    range: u64,
    mask: u64,
    masked: bool,
) -> u64 {
    if masked && range != 0 && range != u64::MAX && range != u32::MAX as u64 {
        let mut source = Source(state);
        loop {
            let word = if range <= u32::MAX as u64 {
                source.next_u32() as u64
            } else {
                source.next_u64()
            };
            let value = word & mask;
            if value <= range {
                return off.wrapping_add(value);
            }
        }
    }
    bounded::random_bounded_uint64(&mut Source(state), off, range, masked)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn random_buffered_bounded_uint32(
    state: *const BitGenerator,
    off: u32,
    range: u32,
    mask: u32,
    masked: bool,
    _count: *mut i32,
    _bits: *mut u32,
) -> u32 {
    if masked && range != 0 && range != u32::MAX {
        let mut source = Source(state);
        loop {
            let value = source.next_u32() & mask;
            if value <= range {
                return off.wrapping_add(value);
            }
        }
    }
    bounded::random_bounded(
        &mut Source(state),
        off,
        off.wrapping_add(range),
        masked,
        &mut BitBuffer::default(),
    )
}

macro_rules! buffered {
    ($name:ident, $t:ty) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(
            state: *const BitGenerator,
            off: $t,
            range: $t,
            mask: $t,
            masked: bool,
            count: *mut i32,
            bits: *mut u32,
        ) -> $t {
            let high = off.wrapping_add(range);
            if high == off {
                return off;
            }
            // SAFETY: only the count is initialized when the buffer is empty.
            unsafe {
                let mut buffer = BitBuffer {
                    remaining: *count,
                    bits: if *count > 0 { *bits } else { 0 },
                };
                let value = if masked && range != <$t>::MAX {
                    loop {
                        let value = bounded::random_bounded(
                            &mut Source(state),
                            0,
                            <$t>::MAX,
                            false,
                            &mut buffer,
                        ) & mask;
                        if value <= range {
                            break off.wrapping_add(value);
                        }
                    }
                } else {
                    bounded::random_bounded(&mut Source(state), off, high, masked, &mut buffer)
                };
                *count = buffer.remaining;
                *bits = buffer.bits;
                value
            }
        }
    };
}

buffered!(random_buffered_bounded_uint16, u16);
buffered!(random_buffered_bounded_uint8, u8);

// npy_bool is an unsigned char, so even unused parameters can be > 1.
#[unsafe(no_mangle)]
unsafe extern "C" fn random_buffered_bounded_bool(
    state: *const BitGenerator,
    off: u8,
    range: u8,
    _mask: u8,
    _masked: bool,
    count: *mut i32,
    bits: *mut u32,
) -> u8 {
    if range == 0 {
        return off;
    }
    // SAFETY: count is initialized by the caller, bits when count is positive.
    unsafe {
        let mut buffer = BitBuffer {
            remaining: *count,
            bits: if *count > 0 { *bits } else { 0 },
        };
        let value = bounded::random_bounded(&mut Source(state), false, true, false, &mut buffer);
        *count = buffer.remaining;
        *bits = buffer.bits;
        u8::from(value)
    }
}

macro_rules! bounded_fill {
    ($name:ident, $t:ty, $end:expr) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(
            state: *const BitGenerator,
            off: $t,
            range: $t,
            n: isize,
            masked: bool,
            result: *mut $t,
        ) {
            // SAFETY: the caller provided space for n numeric values.
            let values = unsafe { output(result, n.max(0) as usize) };
            bounded::random_bounded_fill(
                &mut Source(state),
                off,
                ($end)(off, range),
                masked,
                values,
            );
        }
    };
}
bounded_fill!(random_bounded_uint64_fill, u64, u64::wrapping_add);
bounded_fill!(random_bounded_uint32_fill, u32, u32::wrapping_add);
bounded_fill!(random_bounded_uint16_fill, u16, u16::wrapping_add);
bounded_fill!(random_bounded_uint8_fill, u8, u8::wrapping_add);
#[unsafe(no_mangle)]
unsafe extern "C" fn random_bounded_bool_fill(
    state: *const BitGenerator,
    off: u8,
    range: u8,
    n: isize,
    masked: bool,
    result: *mut u8,
) {
    // SAFETY: output supplies a zeroed, valid bool slice over n bytes.
    let values = unsafe { output(result.cast::<bool>(), n.max(0) as usize) };
    bounded::random_bounded_fill(
        &mut Source(state),
        off != 0,
        (off != 0) ^ (range != 0),
        masked,
        values,
    );
}
