//! pocketfft kernels against NumPy 2.5.3, bit for bit.
//!
//! The twiddle factors come from the `sin` and `cos` of the C library, like NumPy's. The golden
//! data was recorded with glibc 2.39; a C library that rounds differently can change last bits.

use std::sync::{Arc, PoisonError, RwLock};

use rustynumpy_core::Result;
use rustynumpy_core::error::ErrorKind;
use rustynumpy_fft::pocketfft::loops::{fft_loop, irfft_loop, rfft_loop};
use rustynumpy_fft::pocketfft::twiddle::SinCos2PiByN;
use rustynumpy_fft::pocketfft::util::{
    cost_guess, good_size_cmplx, good_size_real, largest_prime_factor,
};
use rustynumpy_fft::pocketfft::{
    PocketfftC, PocketfftR, Real, complex_plan, real_plan, set_portable_only,
};
use rustynumpy_math::{c64, c128};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Raw, Value};

/// What the tests need to know about `f32` and `f64`.
trait Number: Real + Raw {
    const SINGLE: bool;
    fn uniform(z: u64) -> Self;
    fn times_power_of_two(self, e: i32) -> Self;
    fn distance(self, other: Self) -> f64;
    /// Bits; all NaNs give the same ones.
    fn key(self) -> u64;
    fn put(self, bytes: &mut Vec<u8>);
    fn complex(re: Self, im: Self) -> Self::Complex;
    fn parts(c: &Self::Complex) -> [Self; 2];
}

macro_rules! number {
    ($t:ty, $c:ty, $single:literal, $shift:literal, $scale:literal) => {
        impl Number for $t {
            const SINGLE: bool = $single;
            fn uniform(z: u64) -> $t {
                (z >> $shift) as $t * $scale - 1.0
            }
            fn times_power_of_two(self, e: i32) -> $t {
                self * (2.0 as $t).powi(e)
            }
            fn distance(self, other: $t) -> f64 {
                (self as f64 - other as f64).abs()
            }
            fn key(self) -> u64 {
                (if self.is_nan() { <$t>::NAN.abs() } else { self }).to_bits() as u64
            }
            fn put(self, bytes: &mut Vec<u8>) {
                bytes.extend(self.to_ne_bytes())
            }
            fn complex(re: $t, im: $t) -> $c {
                <$c>::new(re, im)
            }
            fn parts(c: &$c) -> [$t; 2] {
                [c.re, c.im]
            }
        }
    };
}
number!(f32, c64, true, 40, 1.1920928955078125e-7);
number!(f64, c128, false, 11, 2.220446049250313e-16);

/// The generator of `gen_pocketfft.py` (splitmix64).
fn stream<T: Number>(seed: u64, count: usize, wide: bool) -> Vec<T> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            let z = z ^ (z >> 31);
            let x = T::uniform(z);
            if wide { x.times_power_of_two((z & 63) as i32 - 32) } else { x }
        })
        .collect()
}

fn digest<T: Number>(values: &[T]) -> String {
    let hash = values.iter().fold(0xcbf29ce484222325u64, |h, v| {
        let h = (h ^ v.key()).wrapping_mul(0x100000001b3);
        h ^ (h >> 32)
    });
    format!("{hash:016x}")
}

fn number(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

/// Placement of `outer` lines of points, in elements.
struct Layout {
    offset: usize,
    outer: isize,
    inner: isize,
    len: usize,
}

impl Layout {
    fn new(v: &Value) -> Self {
        let stride = |i: usize| v[i].as_i64().unwrap() as isize;
        Layout { offset: number(&v[0]), outer: stride(1), inner: stride(2), len: number(&v[3]) }
    }
}

struct Case<T> {
    name: String,
    func: String,
    n: usize,
    dims: [usize; 3],
    input: Layout,
    output: Layout,
    factors: Vec<T>,
    data: Vec<T>,
    record: Value,
}

impl<T: Number> Case<T> {
    fn new(record: Value) -> Self {
        let func = record["f"].as_str().unwrap().to_string();
        let input = Layout::new(&record["in"]);
        let output = Layout::new(&record["out"]);
        let dims = [number(&record["outer"]), number(&record["nin"]), number(&record["nout"])];
        let parts = if func == "rfft" { input.len } else { 2 * input.len };
        let data = match record.get("x") {
            Some(x) => raw::vec(x),
            None => {
                let seed = record["seed"].as_str().unwrap().parse().unwrap();
                stream(seed, parts, record["kind"] == "w")
            }
        };
        let n = number(&record["n"]);
        let name =
            format!("{func} n={n} {dims:?} in={} out={} {}", record["in"], record["out"], T::CODE);
        let factors = raw::vec(&record["factor"]);
        Case { name, func, n, dims, input, output, factors, data, record }
    }

    fn input_size(&self) -> usize {
        size_of::<T>() * if self.func == "rfft" { 1 } else { 2 }
    }

    fn output_size(&self) -> usize {
        size_of::<T>() * if self.func == "irfft" { 1 } else { 2 }
    }

    unsafe fn run(&self, args: [*mut u8; 3]) -> Result<()> {
        let varying = if self.factors.len() == 1 { 0 } else { size_of::<T>() as isize };
        let (i, o) = (self.input_size() as isize, self.output_size() as isize);
        let steps = [
            self.input.outer * i,
            varying,
            self.output.outer * o,
            self.input.inner * i,
            self.output.inner * o,
        ];
        match self.func.as_str() {
            "fft" => fft_loop::<T>(&args, &self.dims, &steps, true),
            "ifft" => fft_loop::<T>(&args, &self.dims, &steps, false),
            "rfft" => rfft_loop::<T>(&args, &self.dims, &steps, self.n % 2 == 1),
            "irfft" => irfft_loop::<T>(&args, &self.dims, &steps),
            other => panic!("unknown function {other}"),
        }
    }

    /// Run with all operands `shift` bytes away from an aligned address; returns the whole
    /// output buffer.
    fn output(&self, shift: usize) -> Vec<T> {
        let place = |values: &[T], capacity: usize| {
            // 8 bytes more than needed: `u64` storage is aligned for both types.
            let mut store = vec![0u64; capacity * size_of::<T>() / 8 + 2];
            let mut bytes = Vec::new();
            values.iter().for_each(|v| v.put(&mut bytes));
            unsafe {
                let start = store.as_mut_ptr().cast::<u8>().add(shift);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), start, bytes.len());
            }
            store
        };
        let parts = self.output.len * self.output_size() / size_of::<T>();
        let mut input = place(&self.data, self.data.len());
        let mut factors = place(&self.factors, self.factors.len());
        let mut output = place(&vec![seven(); parts], parts);
        let base = |store: &mut Vec<u64>, elements: usize| unsafe {
            store.as_mut_ptr().cast::<u8>().add(shift + elements)
        };
        unsafe {
            let args = [
                base(&mut input, self.input.offset * self.input_size()),
                base(&mut factors, 0),
                base(&mut output, self.output.offset * self.output_size()),
            ];
            self.run(args).unwrap();
            let start = base(&mut output, 0).cast::<T>();
            (0..parts).map(|i| start.add(i).read_unaligned()).collect()
        }
    }

    fn compare(&self, checker: &mut Checker, how: &str, got: &[T]) {
        let ok = match self.record.get("y") {
            Some(y) => {
                let expected = raw::vec::<T>(y);
                checker.check(got.len() == expected.len(), || format!("{}: length", self.name));
                got.iter().zip(&expected).all(|(a, b)| a.key() == b.key())
            }
            None => digest(got) == self.record["hash"].as_str().unwrap(),
        };
        checker.check(ok, || format!("{how}: {}", self.name));
    }
}

/// 7 marks memory that nobody may write.
fn seven<T: Number>() -> T {
    T::of(7.0)
}

/// Held for writing while the switch of `set_portable_only` is on, so that the other tests are
/// sure to run the code for the best instruction set.
static CPU_FEATURES: RwLock<()> = RwLock::new(());

fn replay<T: Number>(checker: &mut Checker, how: &str, shift: usize) {
    let code = Value::from(T::CODE);
    for record in golden_records!("pocketfft").into_iter().filter(|r| r["t"] == code) {
        let case = Case::<T>::new(record);
        case.compare(checker, how, &case.output(shift));
    }
}

#[test]
fn loops_match_numpy() {
    let _features = CPU_FEATURES.read().unwrap_or_else(PoisonError::into_inner);
    let mut checker = Checker::new("aligned operands");
    replay::<f64>(&mut checker, "aligned", 0);
    replay::<f32>(&mut checker, "aligned", 0);
    checker.finish();
}

#[test]
fn loops_accept_unaligned_operands() {
    let _features = CPU_FEATURES.read().unwrap_or_else(PoisonError::into_inner);
    let mut checker = Checker::new("unaligned operands");
    replay::<f64>(&mut checker, "unaligned", 3);
    replay::<f32>(&mut checker, "unaligned", 5);
    checker.finish();
}

#[test]
fn results_do_not_depend_on_cpu_features() {
    let _features = CPU_FEATURES.write().unwrap_or_else(PoisonError::into_inner);
    set_portable_only(true);
    let mut checker = Checker::new("without optional CPU features");
    replay::<f64>(&mut checker, "portable", 0);
    replay::<f32>(&mut checker, "portable", 0);
    set_portable_only(false);
    checker.finish();
}

/// Transform forward and backward again, between blocks of memory that end exactly where the
/// operands do. Meant for Miri, which notices every access outside of them:
/// `cargo +nightly miri test -p rustynumpy-fft --test k_fft round_trips`, with and without
/// `RUSTFLAGS=-Ctarget-feature=+avx2`.
fn round_trip<T: Number>(real: bool, n: usize, outer: usize, transposed: bool, backwards: bool) {
    let half = if real { n / 2 + 1 } else { n };
    let parts = if real { 1 } else { 2 };
    let mut x = stream::<T>(n as u64, parts * n * outer, false);
    let mut spectrum = vec![T::ZERO; 2 * half * outer];
    let mut back = vec![T::ZERO; x.len()];
    let size = size_of::<T>() as isize;
    let lines = |values: &mut Vec<T>, count: usize, parts: usize| {
        let item = parts as isize * size;
        let (mut far, mut near) = (count as isize * item, item);
        if transposed {
            (far, near) = (item, outer as isize * item);
        }
        let mut start = values.as_mut_ptr().cast::<u8>();
        if backwards {
            start = start.wrapping_offset((outer as isize - 1) * far + (count as isize - 1) * near);
            (far, near) = (-far, -near);
        }
        (start, far, near)
    };
    let (mut one, mut scale) = ([T::ONE], [T::ONE / T::of(n as f64)]);
    unsafe {
        let (from, from_far, from_near) = lines(&mut x, n, parts);
        let (mid, mid_far, mid_near) = lines(&mut spectrum, half, 2);
        let (to, to_far, to_near) = lines(&mut back, n, parts);
        let args = [from, one.as_mut_ptr().cast(), mid];
        let steps = [from_far, 0, mid_far, from_near, mid_near];
        let back_args = [mid, scale.as_mut_ptr().cast(), to];
        let back_steps = [mid_far, 0, to_far, mid_near, to_near];
        if real {
            rfft_loop::<T>(&args, &[outer, n, half], &steps, n % 2 == 1).unwrap();
            irfft_loop::<T>(&back_args, &[outer, half, n], &back_steps).unwrap();
        } else {
            fft_loop::<T>(&args, &[outer, n, n], &steps, true).unwrap();
            fft_loop::<T>(&back_args, &[outer, n, n], &back_steps, false).unwrap();
        }
    }
    let tolerance = if T::SINGLE { 2e-6 } else { 1e-14 };
    for (a, b) in x.iter().zip(&back) {
        assert!(a.distance(*b) < tolerance, "n={n} outer={outer}: {a:?} became {b:?}");
    }
}

#[test]
fn round_trips() {
    let _features = CPU_FEATURES.read().unwrap_or_else(PoisonError::into_inner);
    // Every butterfly with zero, few and many columns; 101 (complex) and 211 (both) are done with
    // Bluestein's algorithm. Miri is slow, so that it gets one length of each kind.
    let many = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 22, 24, 26, 27, 34, 40, 49, 52,
        63, 65, 66, 72, 80, 101, 211,
    ];
    let sizes = if cfg!(miri) { &[1, 2, 7, 13, 36, 40, 45, 77, 101][..] } else { &many };
    for &n in sizes {
        // All batch sizes: single transforms, few lanes, all lanes, and what is left over.
        let batches = if cfg!(miri) { &[1, 6, 11][..] } else { &[1, 2, 3, 5, 9, 14] };
        for (turn, &outer) in batches.iter().enumerate() {
            let (transposed, backwards) = ((n + turn) % 2 == 1, (n + turn) % 3 == 0);
            for real in [false, true] {
                round_trip::<f64>(real, n, outer, transposed, backwards);
                round_trip::<f32>(real, n, outer, transposed, backwards);
            }
        }
    }
}

/// One contiguous transform without padding, through the plans.
fn plans<T: Number>(checker: &mut Checker) {
    let code = Value::from(T::CODE);
    for record in golden_records!("pocketfft").into_iter().filter(|r| r["t"] == code) {
        let case = Case::<T>::new(record);
        let (n, dims) = (case.n, case.dims);
        let points = if case.func.starts_with('r') { n } else { dims[1] };
        let whole = dims[0] == 1 && dims[1] == points && case.input.inner == 1;
        let needed = if case.func == "irfft" { n / 2 + 1 } else { n };
        if !whole || dims[1] != needed || case.output.inner != 1 {
            continue;
        }
        let (x, fct) = (&case.data, case.factors[0]);
        let complex = |v: &[T]| v.chunks(2).map(|p| T::complex(p[0], p[1])).collect::<Vec<_>>();
        let flat = |v: &[T::Complex]| v.iter().flat_map(T::parts).collect::<Vec<T>>();
        let got = match case.func.as_str() {
            "fft" | "ifft" => {
                let mut c = complex(x);
                complex_plan(n).unwrap().exec(&mut c, fct, case.func == "fft").unwrap();
                flat(&c)
            }
            "rfft" => {
                let mut c = x.clone();
                real_plan(n).unwrap().exec(&mut c, fct, true).unwrap();
                c.insert(1, T::ZERO);
                if n % 2 == 0 {
                    c.push(T::ZERO);
                }
                c
            }
            _ => {
                let mut c = x.clone();
                c.remove(1);
                c.truncate(n);
                real_plan(n).unwrap().exec(&mut c, fct, false).unwrap();
                c
            }
        };
        case.compare(checker, "plan", &got);
    }
}

#[test]
fn plans_match_numpy() {
    let _features = CPU_FEATURES.read().unwrap_or_else(PoisonError::into_inner);
    let mut checker = Checker::new("plans");
    plans::<f64>(&mut checker);
    plans::<f32>(&mut checker);
    checker.finish();
}

fn in_place<T: Number>(checker: &mut Checker) {
    let code = Value::from(T::CODE);
    for record in golden_records!("pocketfft").into_iter().filter(|r| r["t"] == code) {
        let case = Case::<T>::new(record);
        let same = case.input.inner == case.output.inner && case.input.outer == case.output.outer;
        let gaps = case.input.len != case.dims[0] * case.dims[1];
        if !case.func.ends_with("fft") || case.func.contains("rfft") || !same || gaps {
            continue;
        }
        if case.dims[1] != case.dims[2] {
            continue;
        }
        let mut data = case.data.clone();
        let mut factors = case.factors.clone();
        unsafe {
            let start = data.as_mut_ptr().cast::<u8>().add(case.input.offset * case.input_size());
            case.run([start, factors.as_mut_ptr().cast(), start]).unwrap();
        }
        case.compare(checker, "in place", &data);
    }
}

#[test]
fn complex_loop_works_in_place() {
    let _features = CPU_FEATURES.read().unwrap_or_else(PoisonError::into_inner);
    let mut checker = Checker::new("in place");
    in_place::<f64>(&mut checker);
    in_place::<f32>(&mut checker);
    checker.finish();
}

#[test]
fn twiddle_factors() {
    let mut checker = Checker::new("twiddle factors");
    for record in golden_records!("pocketfft_twiddle") {
        let n = number(&record["n"]);
        let table = SinCos2PiByN::new(n).unwrap();
        let expected = raw::vec::<f64>(&record["w"]);
        for (k, w) in record["k"].as_array().unwrap().iter().zip(expected.chunks(2)) {
            let k = number(k);
            let (re, im) = table.pair::<f64>(k);
            checker.check((re.key(), im.key()) == (w[0].key(), w[1].key()), || {
                format!("n={n} k={k}: ({re:e}, {im:e}) instead of {w:?}")
            });
            let (re, im) = table.pair::<f32>(k);
            checker.check((re, im) == (w[0] as f32, w[1] as f32), || format!("n={n} k={k} f32"));
        }
    }
    checker.finish();
}

/// `n`, largest prime factor, cost and good sizes, printed by the functions of NumPy's copy of
/// `pocketfft_hdronly.h`.
#[rustfmt::skip]
const SIZES: &[(usize, usize, f64, usize, usize)] = &[
    (1, 1, 0.0, 1, 1),
    (2, 2, 4.0, 2, 2),
    (3, 3, 9.0, 3, 3),
    (4, 2, 16.0, 4, 4),
    (5, 5, 25.0, 5, 5),
    (6, 3, 30.0, 6, 6),
    (7, 7, 53.900000000000006, 7, 8),
    (8, 2, 48.0, 8, 8),
    (11, 11, 133.10000000000002, 11, 12),
    (12, 3, 84.0, 12, 12),
    (13, 13, 185.90000000000001, 14, 15),
    (14, 7, 135.80000000000001, 14, 15),
    (17, 17, 317.90000000000003, 18, 18),
    (50, 5, 600.0, 50, 50),
    (59, 59, 3829.1000000000004, 60, 60),
    (97, 97, 10349.9, 98, 100),
    (121, 11, 2928.2000000000003, 121, 125),
    (127, 127, 17741.900000000001, 128, 128),
    (509, 509, 284989.10000000003, 512, 512),
    (1000, 5, 21000.0, 1000, 1000),
    (1009, 1009, 1119889.1000000001, 1024, 1024),
    (2017, 2017, 4475117.9000000004, 2025, 2025),
    (4097, 241, 1162728.6000000001, 4116, 4320),
    (8191, 8191, 73801729.100000009, 8192, 8192),
    (10007, 10007, 110154053.90000001, 10080, 10125),
    (65537, 65537, 4724608205.9000006, 65610, 65610),
    (100003, 100003, 11000660009.9, 100352, 101250),
    (999983, 999983, 1099962600317.9001, 1000000, 1000000),
    (1048576, 2, 41943040.0, 1048576, 1048576),
    (1048577, 61681, 71164614120.600006, 1049760, 1049760),
    (1099511627776, 2, 87960930222080.0, 1099511627776, 1099511627776),
    (1099511627777, 4278255361, 5.1743909784526027e+21, 1099535990784, 1100753141760),
    (600851475143, 6857, 6105732520108138.0, 600859607040, 603979776000),
];

#[test]
fn planning_functions() {
    for &(n, prime, cost, complex, real) in SIZES {
        assert_eq!(largest_prime_factor(n), prime, "{n}");
        assert_eq!(cost_guess(n), cost, "{n}");
        assert_eq!(good_size_cmplx(n), complex, "{n}");
        assert_eq!(good_size_real(n), real, "{n}");
    }
    assert_eq!(largest_prime_factor(0), 1);
    // The definition, by trial.
    let smooth = |primes: &[usize], n: usize| {
        let rest = primes.iter().fold(n, |mut m, p| {
            while m % p == 0 {
                m /= p;
            }
            m
        });
        rest == 1
    };
    for n in 1..3000 {
        let next = |primes: &[usize]| (n..).find(|&m| smooth(primes, m)).unwrap();
        // Up to 12 every length counts as good.
        assert_eq!(good_size_cmplx(n), if n <= 12 { n } else { next(&[2, 3, 5, 7, 11]) });
        assert_eq!(good_size_real(n), if n <= 6 { n } else { next(&[2, 3, 5]) });
    }
}

/// Call a loop for transforms of `nin` input points to `nout` output points.
fn call<T: Number>(func: &str, outer: usize, nin: usize, nout: usize) -> (Result<()>, Vec<T>) {
    let mut x = vec![T::ONE; 2 * outer * nin + 1];
    let mut out = vec![seven::<T>(); 2 * outer * nout + 1];
    let mut factor = [T::ONE];
    let size = size_of::<T>() as isize;
    let (i, o) = match func {
        "irfft" => (2 * size, size),
        "fft" | "ifft" => (2 * size, 2 * size),
        _ => (size, 2 * size),
    };
    let args = [x.as_mut_ptr().cast(), factor.as_mut_ptr().cast(), out.as_mut_ptr().cast()];
    let dims = [outer, nin, nout];
    let steps = [nin as isize * i, 0, nout as isize * o, i, o];
    let result = unsafe {
        match func {
            "fft" => fft_loop::<T>(&args, &dims, &steps, true),
            "ifft" => fft_loop::<T>(&args, &dims, &steps, false),
            "rfft_n_even" => rfft_loop::<T>(&args, &dims, &steps, false),
            "rfft_n_odd" => rfft_loop::<T>(&args, &dims, &steps, true),
            _ => irfft_loop::<T>(&args, &dims, &steps),
        }
    };
    (result, out)
}

/// NumPy fails for single empty transforms, but does nothing if there are enough of them for its
/// vectorised branch: at least 2 in double and 4 in single precision.
fn empty_transforms<T: Number>() {
    let threshold = if T::SINGLE { 4 } else { 2 };
    for func in ["fft", "ifft", "rfft_n_even", "rfft_n_odd", "irfft"] {
        for outer in 1..6 {
            // One point is the spectrum of `2 * 1 - 2` numbers.
            let nout = if func == "rfft_n_even" { 1 } else { 0 };
            let (result, out) = call::<T>(func, outer, 3, nout);
            assert!(out.iter().all(|&v| v == seven()), "{func}");
            if outer < threshold || func == "rfft_n_odd" {
                let error = result.unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Runtime);
                assert_eq!(error.message(), "zero-length FFT requested");
            } else {
                assert!(result.is_ok(), "{func} {outer}");
            }
        }
        // No branch of NumPy survives this one.
        let (result, _) = call::<T>("rfft_n_even", 5, 3, 0);
        assert_eq!(result.unwrap_err().message(), "zero-length FFT requested");
        // Without transforms there is nothing to do.
        assert!(call::<T>(func, 0, 3, 3).0.is_ok());
    }
}

#[test]
fn empty_transforms_fail_like_numpy() {
    empty_transforms::<f64>();
    empty_transforms::<f32>();
}

/// NumPy reads beyond an empty spectrum; here it counts as zeros.
#[test]
fn empty_spectrum_is_zero() {
    for outer in 1..6 {
        let (result, out) = call::<f64>("irfft", outer, 0, 5);
        assert!(result.is_ok());
        assert!(out[..5 * outer].iter().all(|v| v.to_bits() == 0));
        assert_eq!(out[5 * outer], 7.0);
    }
}

#[test]
fn impossible_lengths() {
    for n in [1 << 50, (1 << 58) + 1, usize::MAX / 2, usize::MAX] {
        assert_eq!(PocketfftC::<f64>::new(n).err().unwrap().kind(), ErrorKind::Memory, "{n}");
        assert_eq!(PocketfftR::<f32>::new(n).err().unwrap().kind(), ErrorKind::Memory, "{n}");
        assert_eq!(complex_plan::<f32>(n).err().unwrap().message(), "");
    }
    for error in [PocketfftC::<f32>::new(0).err(), real_plan::<f64>(0).err()] {
        let error = error.unwrap();
        assert_eq!(error.kind(), ErrorKind::Runtime);
        assert_eq!(error.message(), "zero-length FFT requested");
    }
    assert!(SinCos2PiByN::new(0).is_err());
}

#[test]
#[should_panic]
fn plans_reject_other_lengths() {
    let _ = PocketfftR::<f64>::new(8).unwrap().exec(&mut [0.0; 7], 1.0, true);
}

#[test]
fn plans_are_shared_between_threads() {
    let x = stream::<f64>(1, 2 * 720, false);
    let input: Vec<c128> = x.chunks(2).map(|p| c128::new(p[0], p[1])).collect();
    let mut expected = input.clone();
    PocketfftC::new(720).unwrap().exec(&mut expected, 0.5, true).unwrap();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for n in (1..60).chain([720; 40]) {
                    let plan = complex_plan::<f64>(n).unwrap();
                    if n == 720 {
                        let mut c = input.clone();
                        plan.exec(&mut c, 0.5, true).unwrap();
                        assert_eq!(c, expected);
                    }
                }
            });
        }
    });
}

#[test]
fn cache_keeps_recent_small_plans() {
    // Other tests use the cache at the same time, so a single attempt could miss.
    let shared = |n: usize| {
        (0..100).any(|_| {
            Arc::ptr_eq(&real_plan::<f64>(n).unwrap(), &real_plan::<f64>(n).unwrap())
                && Arc::ptr_eq(&complex_plan::<f32>(n).unwrap(), &complex_plan(n).unwrap())
        })
    };
    assert!(shared(777));
    let old = Arc::downgrade(&real_plan::<f64>(777).unwrap());
    for n in 2000..2016 {
        real_plan::<f64>(n).unwrap();
    }
    assert!(old.upgrade().is_none(), "the oldest of 17 plans should be gone");
    let big = real_plan::<f64>(1 << 19).unwrap();
    assert!(!Arc::ptr_eq(&big, &real_plan(1 << 19).unwrap()));
}
