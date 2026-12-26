//! Tests the functions for whole arrays: against NumPy, against tables of correctly
//! rounded results, and against themselves for other lengths and strides.

mod common;

use common::Accuracy::{self, Exact, OtherLibrary, Quiet};
use common::{Element, HAS_GLIBC, Real, Reference, library};
use rnp_math::fpstatus::{self, FpFlags};
use rnp_math::pairwise::{self, PairwiseSum};
use rnp_math::simd::{self, Level};
use rnp_math::{Complex, c64, c128, cmath, f16, real};
use std::hint::black_box;
use std::marker::PhantomData;
use std::sync::{Mutex, PoisonError};

/// Runs a test with every instruction set that the CPU has.
///
/// The choice applies to the whole process, so the tests have to take turns.
fn at_each_level(test: impl Fn(Level)) {
    static TURN: Mutex<()> = Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    for level in [Level::Baseline, Level::X86V3, Level::X86V4] {
        simd::limit_level(level);
        if simd::level() == level {
            test(level);
        }
    }
    simd::limit_level(Level::X86V4);
}

/// A function of one variable: its name, the version for slices, and that for strides.
type Unary<T, R = T> = (
    &'static str,
    fn(&[T], &mut [R]),
    unsafe fn(*const T, isize, *mut R, isize, usize),
);

const F32: [Unary<f32>; 5] = [
    ("exp", simd::exp_f32, simd::exp_f32_strided),
    ("log", simd::log_f32, simd::log_f32_strided),
    ("sin", simd::sin_f32, simd::sin_f32_strided),
    ("cos", simd::cos_f32, simd::cos_f32_strided),
    ("tanh", simd::tanh_f32, simd::tanh_f32_strided),
];
const F64: [Unary<f64>; 5] = [
    ("exp", simd::exp_f64, simd::exp_f64_strided),
    ("log", simd::log_f64, simd::log_f64_strided),
    ("sin", simd::sin_f64, simd::sin_f64_strided),
    ("cos", simd::cos_f64, simd::cos_f64_strided),
    ("tanh", simd::tanh_f64, simd::tanh_f64_strided),
];

/// The functions of complex numbers.
struct ComplexFunctions<T: Real> {
    multiply: fn(&[Complex<T>], &[Complex<T>], &mut [Complex<T>]),
    #[allow(clippy::type_complexity)]
    multiply_strided: unsafe fn(
        *const Complex<T>,
        isize,
        *const Complex<T>,
        isize,
        *mut Complex<T>,
        isize,
        usize,
    ),
    square: Unary<Complex<T>>,
    absolute: Unary<Complex<T>, T>,
}

const C64: ComplexFunctions<f32> = ComplexFunctions {
    multiply: simd::multiply_c64,
    multiply_strided: simd::multiply_c64_strided,
    square: ("square", simd::square_c64, simd::square_c64_strided),
    absolute: ("absolute", simd::absolute_c64, simd::absolute_c64_strided),
};
const C128: ComplexFunctions<f64> = ComplexFunctions {
    multiply: simd::multiply_c128,
    multiply_strided: simd::multiply_c128_strided,
    square: ("square", simd::square_c128, simd::square_c128_strided),
    absolute: ("absolute", simd::absolute_c128, simd::absolute_c128_strided),
};

/// Applies a function for arrays to one element.
fn one<T, R: Default + Copy>(f: impl Fn(&[T], &mut [R]), x: T) -> R {
    let mut y = [R::default()];
    f(&[x], &mut y);
    y[0]
}

/// Compares the functions of one real variable with the reference data.
fn check_unary<T: Real>(r: &mut Reference, functions: &[Unary<T>], accuracy: Accuracy) {
    for &(name, f, _) in functions {
        let key = format!("{name}/{}", T::CODE);
        let x = r.block(&key).column::<T>(0);
        r.check(&key, 1, accuracy, &x, &|x| one(f, x));
    }
}

/// Compares the functions of complex numbers with the reference data from x86-64. `x` are
/// the arguments of `square` and `absolute`, and `pairs` those of `multiply`. The results
/// are in the given columns.
fn check_complex<T: Real>(
    r: &mut Reference,
    f: ComplexFunctions<T>,
    (x, column): (&[Complex<T>], usize),
    (multiply, pairs, products): (&str, &[(Complex<T>, Complex<T>)], usize),
) where
    Complex<T>: Element,
{
    let code = Complex::<T>::CODE;
    // AArch64 raises `invalid` when it computes 0 * inf + NaN in one step.
    let product = if cfg!(target_arch = "aarch64") {
        OtherLibrary(4)
    } else {
        Exact
    };
    r.check(&format!("square/{code}"), column, product, x, &|x| {
        one(f.square.1, x)
    });
    r.check(&format!("absolute/{code}"), column, Quiet, x, &|x| {
        one(f.absolute.1, x)
    });
    r.check(
        &format!("multiply/{multiply}"),
        products,
        product,
        pairs,
        &|(x, y)| one(|x, product| (f.multiply)(x, &[y], product), x),
    );
}

/// Results of NumPy's code for AVX2. That for AVX-512 gives the same, and the C library
/// is not far off.
#[test]
fn same_results_as_numpy_with_avx2() {
    at_each_level(|level| {
        let own = level > Level::Baseline;
        let (accuracy, quiet) = if own {
            (Exact, Quiet)
        } else {
            (library(8), library(8))
        };
        let r = &mut Reference::new(include_bytes!("data/simd.bin"));
        check_unary(r, &F32[..4], accuracy);
        check_unary(r, &F32[4..], quiet);
        check_unary(r, &F64[4..], quiet);

        // Without fused multiply-add the special cases differ too.
        if own || cfg!(target_arch = "aarch64") {
            fn check<T: Real>(r: &mut Reference, f: ComplexFunctions<T>)
            where
                Complex<T>: Element,
            {
                let code = Complex::<T>::CODE.to_string();
                let x: Vec<Complex<T>> = r.block(&format!("square/{code}")).column(0);
                let block = r.block(&format!("multiply/{code}"));
                let pairs: Vec<(Complex<T>, Complex<T>)> =
                    block.column(0).into_iter().zip(block.column(1)).collect();
                check_complex(r, f, (&x, 1), (&code, &pairs, 2));
            }
            check(r, C64);
            check(r, C128);
        }
        r.finish();
    });
}

/// Results of NumPy's code for complex numbers if it may not use AVX2.
#[test]
#[cfg(target_arch = "x86_64")]
fn same_results_as_numpy_without_avx2() {
    at_each_level(|level| {
        if level > Level::Baseline {
            return;
        }
        fn check<T: Real>(r: &mut Reference, f: ComplexFunctions<T>)
        where
            Complex<T>: Element,
        {
            let x: Vec<Complex<T>> = r.combinations(1).concat();
            let pairs: Vec<(Complex<T>, Complex<T>)> = r
                .combinations(2)
                .iter()
                .map(|pair| (pair[0], pair[1]))
                .collect();
            let codes = Complex::<T>::CODE.to_string().repeat(2);
            check_complex(r, f, (&x, 0), (&codes, &pairs, 0));
        }
        let r = &mut Reference::new(include_bytes!("data/ufuncs.bin"));
        check(r, C64);
        check(r, C128);
        r.finish();
    });
}

/// The test of `test_umath_accuracy.py`, with part of its data.
#[test]
fn accurate() {
    let r = Reference::new(include_bytes!("data/accuracy.bin"));

    fn check<T: Real>(r: &Reference, name: &str, tolerance: u64, f: &dyn Fn(T) -> T) {
        let block = r.block(&format!("{name}/{}", T::CODE));
        assert!(block.rows > 0);
        for row in 0..block.rows {
            let (x, expected): (T, T) = (block.get(0, row), block.get(1, row));
            let (y, limit) = (f(x), block.get::<u8>(2, row) as u64);
            let ulps = y.ulps_from(expected);
            assert!(
                ulps <= limit.max(tolerance),
                "{name}({x:e}) = {y:e}, {ulps} ULP from {expected:e}"
            );
        }
    }

    // These call the C library. NumPy only runs its test with glibc.
    let tolerance = if HAS_GLIBC { 0 } else { 8 };
    macro_rules! check_real {
        ($($name:ident)*) => {$(
            check::<f32>(&r, stringify!($name), tolerance, &real::$name);
            check::<f64>(&r, stringify!($name), tolerance, &real::$name);
        )*};
    }
    check_real!(arccos arccosh arcsin arcsinh arctan arctanh cbrt cos cosh exp exp2 expm1 log
        log10 log1p log2 sin sinh tan tanh);
    at_each_level(|_| {
        for (name, f, _) in F32 {
            check::<f32>(&r, name, 0, &|x| one(f, x));
        }
        for (name, f, _) in F64 {
            check::<f64>(&r, name, 0, &|x| one(f, x));
        }
    });
}

/// Elements that are `stride` bytes apart, in memory of their own.
struct Array<T> {
    bytes: Vec<u8>,
    /// The offset of the first element. It is chosen so that they are not all aligned.
    first: usize,
    stride: isize,
    len: usize,
    element: PhantomData<T>,
}

impl<T: Copy> Array<T> {
    fn new(elements: &[T], stride: isize) -> Array<T> {
        let extent = stride.unsigned_abs() * elements.len().saturating_sub(1);
        let mut array = Array::<T> {
            bytes: vec![0xa5; 1 + extent + size_of::<T>()],
            first: 1 + if stride < 0 { extent } else { 0 },
            stride,
            len: elements.len(),
            element: PhantomData,
        };
        for (i, &x) in elements.iter().enumerate() {
            // SAFETY: the element lies in `bytes`.
            unsafe { array.at(i).write_unaligned(x) };
        }
        array
    }

    fn at(&mut self, i: usize) -> *mut T {
        let first = self.bytes.as_mut_ptr().wrapping_add(self.first);
        first.wrapping_offset(i as isize * self.stride).cast()
    }

    fn elements(&mut self) -> Vec<T> {
        // SAFETY: the elements lie in `bytes` and are initialised.
        (0..self.len)
            .map(|i| unsafe { self.at(i).read_unaligned() })
            .collect()
    }
}

/// Numbers of all sorts in a fixed but arbitrary order.
fn numbers<T: Real>(count: usize) -> Vec<T> {
    let mut special = vec![
        T::ZERO,
        T::INFINITY,
        T::NAN,
        T::MAX,
        T::MIN_POSITIVE * T::HALF,
    ];
    special.extend([1.0, 100.0, 104.0, 800.0, 2e5, 1e10].map(T::from_f64));
    let mut state = 1u64;
    let mut random = |below: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % below
    };
    (0..count)
        .map(|_| {
            let x = if random(4) == 0 {
                special[random(special.len())]
            } else {
                T::from_f64(
                    (random(1 << 30) as f64 / (1 << 30) as f64) * 2f64.powi(random(9) as i32 - 3),
                )
            };
            if random(2) == 0 { -x } else { x }
        })
        .collect()
}

fn assert_same<T: Element>(result: &[T], expected: &[T], context: &dyn Fn() -> String) {
    assert_eq!(result.len(), expected.len());
    for (i, (&y, &e)) in result.iter().zip(expected).enumerate() {
        assert!(
            y.same(e),
            "{}: element {i} is {y:?} instead of {e:?}",
            context()
        );
    }
}

const STRIDES: [isize; 5] = [1, 2, 3, -1, -2];

/// The results and the flags for an array must be those for its elements, whatever its
/// length and wherever they are in memory.
///
/// `in_order` computes one element in the way that is expected for the given strides.
fn check_arrangements<T: Element, R: Element + Default>(
    (name, f, strided): Unary<T, R>,
    x: &[T],
    one_by_one: &dyn Fn(isize, isize) -> Option<fn(T) -> R>,
) {
    let level = simd::level();
    let (size, result_size) = (size_of::<T>() as isize, size_of::<R>() as isize);
    let expect = |x: &[T], src_stride: isize, dst_stride: isize| {
        let mut flags = FpFlags::NONE;
        let mut results = vec![];
        for &x in x {
            let (y, raised) = fpstatus::capture(|| match one_by_one(src_stride, dst_stride) {
                Some(scalar) => scalar(x),
                None => one(f, x),
            });
            results.push(y);
            flags |= raised;
        }
        (results, flags)
    };
    for len in (0..=40).chain([63, 64, 65, 127, 128, 129, 300]) {
        let x = &x[len % 7 * 40..][..len];
        let (expected, expected_flags) = expect(x, size, result_size);
        let context = || format!("{name}/{} of {len} elements at {level:?}", T::CODE);
        let mut y = vec![R::default(); len];
        let ((), flags) = fpstatus::capture(|| f(x, &mut y));
        assert_same(&y, &expected, &context);
        assert_eq!(flags, expected_flags, "{}", context());

        for (i, j) in STRIDES
            .iter()
            .flat_map(|i| STRIDES.iter().map(move |j| (i, j)))
        {
            let (src_stride, dst_stride) = (i * size, j * result_size);
            let (expected, expected_flags) = expect(x, src_stride, dst_stride);
            let context = || format!("{} with strides {src_stride}, {dst_stride}", context());
            let mut src = Array::new(x, src_stride);
            let mut dst = Array::new(&y, dst_stride);
            let (from, to) = (src.at(0).cast_const(), dst.at(0));
            let ((), flags) = fpstatus::capture(|| {
                // SAFETY: both arrays have `len` elements.
                unsafe { strided(from, src_stride, to, dst_stride, len) }
            });
            assert_same(&dst.elements(), &expected, &context);
            assert_eq!(flags, expected_flags, "{}", context());
        }
        // One value for all.
        if len > 0 {
            let mut y = vec![R::default(); len];
            // SAFETY: a stride of 0 leads to the first element only.
            unsafe { strided(x.as_ptr(), 0, y.as_mut_ptr(), result_size, len) };
            assert_same(&y, &vec![expected[0]; len], &context);
        }
    }
}

/// The results may replace the arguments, and nothing else may change.
fn check_in_place<T: Element + Default>((name, _, strided): Unary<T>, x: &[T]) {
    for len in [1, 7, 8, 33, 300] {
        for stride in [1, 2, -1].map(|n| n * size_of::<T>() as isize) {
            let x = &x[..len];
            let [mut src, mut dst, mut both] = [0; 3].map(|_| Array::new(x, stride));
            // SAFETY: the arrays have `len` elements.
            unsafe {
                strided(src.at(0), stride, dst.at(0), stride, len);
                strided(both.at(0), stride, both.at(0), stride, len);
            }
            let context = || format!("{name}/{} in place, stride {stride}", T::CODE);
            assert_same(&both.elements(), &dst.elements(), &context);
            // Put the arguments back. Now everything has to be as before.
            for (i, &x) in x.iter().enumerate() {
                // SAFETY: the element lies in the array.
                unsafe { both.at(i).write_unaligned(x) };
            }
            assert!(both.bytes == src.bytes, "{}", context());
        }
    }
}

#[test]
fn arrangement_does_not_matter_for_real_functions() {
    at_each_level(|_| {
        let x = numbers::<f32>(600);
        for f in F32 {
            check_arrangements(f, &x, &|_, _| None);
            check_in_place(f, &x);
        }
        let x = numbers::<f64>(600);
        for f in F64 {
            check_arrangements(f, &x, &|_, _| None);
            check_in_place(f, &x);
        }
    });
}

#[test]
fn complex_functions_for_all_arrangements() {
    /// `np.square` and `np.absolute` use another formula for some strides.
    fn check<T: Real + Default>(
        f: ComplexFunctions<T>,
        multiply: fn(Complex<T>, Complex<T>) -> Complex<T>,
    ) where
        Complex<T>: Element + Default,
    {
        let level = simd::level();
        // AVX2 only has instructions to gather f32, and AVX-512 is not used for products.
        let gathers = level > Level::Baseline && size_of::<T>() == 4;
        let size = size_of::<Complex<T>>() as isize;
        let x: Vec<Complex<T>> = numbers(1200)
            .chunks(2)
            .map(|parts| Complex::new(parts[0], parts[1]))
            .collect();

        check_arrangements(f.square, &x, &|src, dst| {
            let scalar = src != size && dst != size || gathers && src < 0;
            scalar.then_some(cmath::square)
        });
        check_in_place(f.square, &x);
        check_arrangements(f.absolute, &x, &|src, dst| {
            let scalar = match level {
                Level::X86V4 => src < 0 || dst < 0,
                _ => gathers && src < 0,
            };
            scalar.then_some(cmath::absolute)
        });

        let y = &x[300..];
        for len in [0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 63, 64, 65, 200] {
            for strides in 0..STRIDES.len().pow(3) {
                let [i, j, k] =
                    [strides % 5, strides / 5 % 5, strides / 25].map(|i| STRIDES[i] * size);
                let mut a = Array::new(&x[..len], i);
                let mut b = Array::new(&y[..len], j);
                let mut dst = Array::new(&x[..len], k);
                let mut expected_flags = FpFlags::NONE;
                let expected: Vec<Complex<T>> = (0..len)
                    .map(|n| {
                        let (product, flags) = fpstatus::capture(|| {
                            if gathers && (i < 0 || j < 0) {
                                return multiply(x[n], y[n]);
                            }
                            one(|x, product| (f.multiply)(x, &y[n..n + 1], product), x[n])
                        });
                        expected_flags |= flags;
                        product
                    })
                    .collect();
                let (from_a, from_b, to) = (a.at(0), b.at(0), dst.at(0));
                // SAFETY: the arrays have `len` elements.
                let ((), flags) = fpstatus::capture(|| unsafe {
                    (f.multiply_strided)(from_a, i, from_b, j, to, k, len)
                });
                let context = || format!("{len} products at {level:?}, strides {i}, {j}, {k}");
                assert_same(&dst.elements(), &expected, &context);
                assert_eq!(flags, expected_flags, "{}", context());
            }
        }
    }
    at_each_level(|_| {
        check(C64, cmath::multiply);
        check(C128, cmath::multiply);
    });
}

/// Where a result is the argument of a later one, NumPy goes from element to element and
/// uses the formula for scalars.
#[test]
fn complex_functions_with_overlapping_arrays() {
    fn check<T: Real + Default>(f: ComplexFunctions<T>)
    where
        Complex<T>: Element + Default,
    {
        let size = size_of::<Complex<T>>() as isize;
        let x: Vec<Complex<T>> = numbers::<T>(200)
            .chunks(2)
            .map(|parts| Complex::new(parts[0] + T::ONE, parts[1]))
            .filter(|z| z.re.abs() < T::from_f64(100.0) && z.im.abs() < T::from_f64(100.0))
            .take(40)
            .collect();
        let len = x.len() - 1;

        // np.multiply.accumulate(x)
        let mut products = vec![x[0]];
        for &x in &x[1..] {
            products.push(cmath::multiply(products[products.len() - 1], x));
        }
        let mut out = x.clone();
        let p = out.as_mut_ptr();
        // SAFETY: `x` and `out` have `len + 1` elements.
        unsafe { (f.multiply_strided)(p, size, x[1..].as_ptr(), size, p.add(1), size, len) };
        assert_same(&out, &products, &|| "accumulate".into());

        // np.multiply.reduce(x)
        let mut out = x[0];
        let p = &raw mut out;
        // SAFETY: as before, except that there is only one result.
        unsafe { (f.multiply_strided)(p, 0, x[1..].as_ptr(), size, p, 0, len) };
        assert_same(&[out], &products[len..], &|| "reduce".into());

        // np.square(x[:-1], out=x[1:])
        let mut squares = x.clone();
        for i in 0..len {
            squares[i + 1] = cmath::square(squares[i]);
        }
        let mut out = x.clone();
        let p = out.as_mut_ptr();
        // SAFETY: as before.
        unsafe { (f.square.2)(p, size, p.add(1), size, len) };
        assert_same(&out, &squares, &|| "square".into());

        // np.absolute(x[:-1], out=x.real[1:])
        let mut magnitudes = x.clone();
        for i in 0..len {
            magnitudes[i + 1].re = cmath::absolute(magnitudes[i]);
        }
        let mut out = x.clone();
        let p = out.as_mut_ptr();
        // SAFETY: as before. The real part comes first.
        unsafe { (f.absolute.2)(p, size, p.add(1).cast(), size, len) };
        assert_same(&out, &magnitudes, &|| "absolute".into());

        // np.absolute(x, out=x.real) does not count as overlapping: every result only
        // replaces its own argument.
        let magnitudes: Vec<Complex<T>> = x
            .iter()
            .map(|&z| Complex::new(one(f.absolute.1, z), z.im))
            .collect();
        let mut out = x.clone();
        let p = out.as_mut_ptr();
        // SAFETY: as before.
        unsafe { (f.absolute.2)(p, size, p.cast(), size, len + 1) };
        assert_same(&out, &magnitudes, &|| "absolute in place".into());
    }
    at_each_level(|_| {
        check(C64);
        check(C128);
    });
}

/// `test_exp_exceptions`, `test_log_values`, `test_sincos_errors` and others from
/// `test_umath.py`, for every position in a vector.
#[test]
fn flags() {
    fn check<T: Real + Default>(functions: &[Unary<T>], name: &str, x: f64, expected: FpFlags) {
        let f = functions.iter().find(|f| f.0 == name).unwrap().1;
        for len in [1, 2, 16, 35] {
            for i in 0..len {
                let mut src = vec![T::HALF; len];
                src[i] = T::from_f64(x);
                let mut dst = vec![T::ZERO; len];
                let ((), flags) = fpstatus::capture(|| f(&src, &mut dst));
                assert_eq!(flags, expected, "{name}({x}) as element {i} of {len}");
            }
        }
    }
    at_each_level(|_| {
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        for (name, x, expected) in [
            ("exp", 1e19, FpFlags::OVERFLOW),
            ("exp", -1e19, FpFlags::UNDERFLOW),
            ("exp", -1000.0, FpFlags::UNDERFLOW),
            ("exp", inf, FpFlags::NONE),
            ("exp", -inf, FpFlags::NONE),
            ("exp", nan, FpFlags::NONE),
            ("exp", 0.0, FpFlags::NONE),
            ("log", 0.0, FpFlags::DIVIDE_BY_ZERO),
            ("log", -0.0, FpFlags::DIVIDE_BY_ZERO),
            ("log", -1.0, FpFlags::INVALID),
            ("log", -inf, FpFlags::INVALID),
            ("log", inf, FpFlags::NONE),
            ("log", nan, FpFlags::NONE),
            ("log", 1.0, FpFlags::NONE),
            ("log", 1e-40, FpFlags::NONE),
            ("sin", inf, FpFlags::INVALID),
            ("sin", -inf, FpFlags::INVALID),
            ("sin", nan, FpFlags::NONE),
            ("sin", 1e10, FpFlags::NONE),
            ("cos", inf, FpFlags::INVALID),
            ("cos", -inf, FpFlags::INVALID),
            ("cos", nan, FpFlags::NONE),
            ("cos", 1e10, FpFlags::NONE),
            ("tanh", inf, FpFlags::NONE),
            ("tanh", nan, FpFlags::NONE),
            ("tanh", 1e10, FpFlags::NONE),
        ] {
            check(&F32, name, x, expected);
            check(&F64, name, x, expected);
        }
        check(&F32, "exp", 100.0, FpFlags::OVERFLOW);
        check(&F32, "exp", 88.0, FpFlags::NONE);
        check(&F32, "log", f32::MAX as f64, FpFlags::NONE);
        check(&F64, "exp", 800.0, FpFlags::OVERFLOW);
        check(&F64, "exp", 709.0, FpFlags::NONE);
        check(&F64, "log", f64::MAX, FpFlags::NONE);
    });
}

#[test]
#[should_panic(expected = "the arrays differ in length")]
fn lengths_must_agree() {
    simd::exp_f32(&[1.0, 2.0], &mut [0.0]);
}

/// `np.add.reduce`, which starts from zero.
#[test]
fn sums() {
    at_each_level(|_| {
        let r = Reference::new(include_bytes!("data/ufuncs.bin"));

        fn check<E, S: Element>(r: &Reference, element: fn(f64, f64) -> E, finish: fn(E::Sum) -> S)
        where
            E: Element + PairwiseSum,
        {
            let real = |i: i32| ((i * 7919) % 1009 - 500) as f64 / 3.0 * 2f64.powi(i % 7);
            let x: Vec<E> = (0..2000)
                .map(|i| element(real(i), real(1999 - i)))
                .collect();
            let block = r.block(&format!("add.reduce/{}", E::CODE));
            for row in 0..block.rows {
                let n = block.get::<i32>(0, row) as usize;
                let (sum, flags) = fpstatus::capture(|| finish(pairwise::sum(&x[..n])));
                let expected = block.get::<S>(1, row);
                assert!(
                    sum.same(expected),
                    "sum of {n}: {sum:?}, NumPy: {expected:?}"
                );
                assert_eq!(flags, FpFlags::NONE);

                let expected = block.get::<S>(2, row);
                let every_other: Vec<E> = x.iter().copied().step_by(2).take(n).collect();
                assert!(finish(pairwise::sum(&every_other)).same(expected));
                for stride in [1, 2, 3, -1, -5] {
                    let stride = stride * size_of::<E>() as isize;
                    let mut array = Array::new(&every_other, stride);
                    // SAFETY: the array has `n` elements.
                    let sum = unsafe { pairwise::sum_strided::<E>(array.at(0), stride, n) };
                    assert!(
                        finish(sum).same(expected),
                        "sum of {n} with stride {stride}"
                    );
                }
            }
        }
        check::<f16, f16>(&r, |x, _| f16::from_f64(x), |sum| f16::from_f32(0.0 + sum));
        check::<f32, f32>(&r, |x, _| x as f32, |sum| 0.0 + sum);
        check::<f64, f64>(&r, |x, _| x, |sum| 0.0 + sum);
        check::<c64, c64>(
            &r,
            |x, y| c64::new(x as f32, y as f32),
            |sum| c64::ZERO + sum,
        );
        check::<c128, c128>(&r, c128::new, |sum| c128::ZERO + sum);
    });
}

#[test]
fn sums_of_special_values() {
    at_each_level(|_| {
        assert!(pairwise::sum::<f64>(&[]).same(-0.0));
        assert!(pairwise::sum(&[-0.0f32; 20]).same(-0.0));
        assert!(pairwise::sum(&[f16::from_f32(-0.0); 3]).same(-0.0));

        /// The sum and its flags, without letting the compiler work them out.
        fn sum<E: PairwiseSum>(x: &[E]) -> (E::Sum, FpFlags) {
            let x = black_box(x);
            fpstatus::capture(|| pairwise::sum(x))
        }
        // The partial sums are zero. Overflow would come from adding up numbers that do
        // not belong together, which are next to each other in a vector.
        assert_eq!(sum(&[f32::MAX, -f32::MAX].repeat(4)), (0.0, FpFlags::NONE));
        assert_eq!(sum(&[f64::MAX, -f64::MAX].repeat(4)), (0.0, FpFlags::NONE));
        for z in [c128::new(f64::MAX, 0.0), c128::new(0.0, f64::MAX)] {
            assert_eq!(sum(&[z, -z].repeat(2)), (c128::ZERO, FpFlags::NONE));
        }
        assert_eq!(sum(&[f64::MAX; 9]), (f64::INFINITY, FpFlags::OVERFLOW));
        let (sum, flags) = sum(&[f32::INFINITY, f32::NEG_INFINITY]);
        assert!(sum.is_nan() && flags == FpFlags::INVALID);
    });
}
