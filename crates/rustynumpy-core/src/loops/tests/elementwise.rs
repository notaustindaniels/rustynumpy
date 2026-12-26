//! Loops that treat every element on its own, reductions, and `ufunc.at`.

use super::{Array, Digest, Item, Random, at_every_level, call, cases, reported, run};
use crate::loops::{get, indexed};
use crate::math::fpstatus::FpFlags;
use crate::math::int::{self, Int};
use crate::math::simd::{Level, level};
use crate::math::{f16, fpstatus};
use crate::ufunc::LoopFn;
use crate::ufunc::definitions::DEFINITIONS;
use std::ffi::{c_int, c_uint};

const LENGTH: isize = 37;
const REDUCED: isize = 300;

/// The input at index `k` of a ufunc. Exponents are small.
fn operand(
    random: &mut Random,
    name: &str,
    k: usize,
    code: u8,
    len: isize,
    special: bool,
) -> Array {
    let mut exponents = |number: fn(u64) -> u64| {
        let items: Vec<Item> = (0..len)
            .map(|_| Item::from_bits(code, number(random.next() >> 8)))
            .collect();
        Array::new(code, &items)
    };
    match (name, k) {
        ("power", 1) if !b"efdFD".contains(&code) => exponents(|r| r & 7),
        ("ldexp", 1) => exponents(|r| (r % 41).wrapping_sub(20)),
        _ => random.array(code, len as usize, special),
    }
}

/// Calls the loop with operands in several layouts, like `elementwise` in `generate.py`.
fn elementwise(name: &str, types: &str, special: bool) -> String {
    let (inputs, outputs) = types.split_once("->").unwrap();
    let (inputs, outputs) = (inputs.as_bytes(), outputs.as_bytes());
    let mut random = Random::new(&format!("{name} {types} {}", special as u8));
    let mut arrays: Vec<Array> = inputs
        .iter()
        .enumerate()
        .map(|(k, &code)| operand(&mut random, name, k, code, 3 * LENGTH, special))
        .collect();
    let mut digest = Digest::elementwise(name);

    // The starts and strides of the inputs, and the strides of the outputs.
    let mut check = |starts: [isize; 3], strides: [isize; 3], to: [isize; 2]| {
        let mut results: Vec<Array> = outputs
            .iter()
            .map(|&code| Array::zeros(code, 3 * LENGTH as usize))
            .collect();
        let (mut args, mut steps) = (Vec::new(), Vec::new());
        for ((array, start), stride) in arrays.iter_mut().zip(starts).zip(strides) {
            args.push(array.at(start));
            steps.push(stride * array.size);
        }
        for (result, stride) in results.iter_mut().zip(to) {
            args.push(result.at(0));
            steps.push(stride * result.size);
        }
        // SAFETY: the arrays have three times as many items as needed, and the strides
        // are not larger.
        let flags = unsafe { call(name, types, &args, &[LENGTH], &steps) };
        for (result, stride) in results.iter_mut().zip(to) {
            digest.add_items(result, (0..LENGTH).map(|i| i * stride));
        }
        digest.add_flags(flags);
    };
    check([0; 3], [1; 3], [1; 2]);
    check(
        [0, LENGTH - 1, 0],
        [2, -1, 3],
        if outputs == b"?" { [1; 2] } else { [2, 3] },
    );
    if inputs.len() > 1 {
        check([0; 3], [1, 0, 0], [1; 2]);
    }
    if inputs.len() == 2 {
        check([0; 3], [0, 1, 1], [1; 2]);
    }

    if let [code] = outputs
        && inputs == [*code, *code]
    {
        let mut values = operand(&mut random, name, 1, *code, 2 * REDUCED + 1, special);
        for stride in [1, 2] {
            let mut result = Array::zeros(*code, 1);
            // SAFETY: both have an item there.
            unsafe { result.at(0).copy_from(values.at(0), values.size as usize) };
            let args = [result.at(0), values.at(1), result.at(0)];
            let steps = [0, stride * values.size, 0];
            // SAFETY: the column has twice as many items, and the stride is at most 2.
            let flags = unsafe { call(name, types, &args, &[REDUCED], &steps) };
            digest.add_items(&mut result, 0..1);
            digest.add_flags(flags);
        }
    }
    digest.finish()
}

#[test]
fn same_results_as_numpy() {
    at_every_level(|| {
        let mut wrong = Vec::new();
        for case in cases(include_str!("elementwise.txt")) {
            let [name, types, plain, special] = case[..] else {
                panic!("{case:?}")
            };
            for (is_special, expected) in [(false, plain), (true, special)] {
                if elementwise(name, types, is_special) != expected {
                    wrong.push(format!("{name} {types} {is_special}"));
                }
            }
        }
        assert_eq!(wrong, [""; 0]);
    });
}

/// Loops treat blocks of elements at once. This must give the same as one at a time.
#[test]
fn any_length() {
    at_every_level(|| {
        let mut wrong = Vec::new();
        for definition in DEFINITIONS
            .iter()
            .filter(|definition| definition.signature.is_none())
        {
            for types in definition.types.split_whitespace() {
                if types.contains(['M', 'm', 'O', 'g', 'G']) {
                    continue;
                }
                let (inputs, outputs) = types.split_once("->").unwrap();
                let func = get(definition.name, types).unwrap();
                let mut random = Random::new(types);
                let mut arrays: Vec<Array> = inputs
                    .bytes()
                    .enumerate()
                    .map(|(k, code)| operand(&mut random, definition.name, k, code, 130, true))
                    .collect();
                for length in [0, 1, 2, 3, 5, 8, 15, 16, 17, 31, 33, 63, 64, 65, 130] {
                    let blocks = results(func, &mut arrays, outputs, length, length);
                    if blocks != results(func, &mut arrays, outputs, length, 1) {
                        wrong.push(format!("{} {types} {length}", definition.name));
                    }
                }
            }
        }
        assert_eq!(wrong, [""; 0]);
    });
}

/// The hash of the results for contiguous operands, computed in blocks of the same size.
/// It includes the items behind the end, which have to stay as they are.
fn results(func: LoopFn, arrays: &mut [Array], outputs: &str, len: isize, block: isize) -> String {
    let mut results: Vec<Array> = outputs
        .bytes()
        .map(|code| Array::zeros(code, 140))
        .collect();
    let mut start = 0;
    while start < len {
        let mut args = Vec::new();
        let mut steps = Vec::new();
        for array in arrays.iter_mut().chain(&mut results) {
            args.push(array.at(start));
            steps.push(array.size);
        }
        // SAFETY: all arrays have at least `len` items.
        unsafe { run(func, &args, &[block], &steps) }.unwrap();
        start += block;
    }
    let mut digest = Digest::new(false);
    for result in &mut results {
        digest.add_items(result, 0..140);
    }
    digest.finish()
}

#[test]
fn indexed_loops() {
    let digest = |name: &str, code: u8, special: bool| {
        let mut random = Random::new(&format!("at {name} {} {}", code as char, special as u8));
        let mut array = random.array(code, 20, special);
        let mut indices: Vec<isize> = (0..100).map(|_| random.next() as isize).collect();
        for index in &mut indices {
            *index = (*index as usize % 40) as isize - 20;
        }
        let mut values = random.array(code, 100, special);
        let types = format!("{0}{0}->{0}", code as char);
        let kernel = indexed(name, &types).unwrap();
        let args = [array.at(0), indices.as_mut_ptr().cast(), values.at(0)];
        let steps = [array.size, size_of::<isize>() as isize, values.size];
        // SAFETY: there are 100 indices from -20 to 19, and 100 values.
        let ((), flags) = fpstatus::capture(|| unsafe { kernel(&args, &[100, 20], &steps) });
        let mut digest = Digest::elementwise(name);
        digest.add_items(&mut array, 0..20);
        digest.add_flags(reported(name, flags));
        digest.finish()
    };
    let mut wrong = Vec::new();
    for case in cases(include_str!("indexed.txt")) {
        let [name, code, plain, special] = case[..] else {
            panic!("{case:?}")
        };
        for (is_special, expected) in [(false, plain), (true, special)] {
            if digest(name, code.as_bytes()[0], is_special) != expected {
                wrong.push(format!("{name} {code} {is_special}"));
            }
        }
    }
    assert_eq!(wrong, [""; 0]);
    assert!(indexed("add", "OO->O").is_none());
    assert!(indexed("logaddexp", "dd->d").is_none());
}

/// Functions whose last digit depends on the library that computes them.
#[test]
fn inexact_functions() {
    for case in cases(include_str!("functions.txt")) {
        let (name, types) = (case[0], case[1]);
        let numbers: Vec<f64> = case[2..].iter().map(|x| x.parse().unwrap()).collect();
        let codes: Vec<u8> = types
            .bytes()
            .filter(|&code| code.is_ascii_alphabetic())
            .collect();
        let mut arrays: Vec<Array> = Vec::new();
        for (&code, x) in codes.iter().zip(numbers.chunks(2)) {
            let part = code.to_ascii_lowercase();
            let mut item = Item::from_f64(part, x[0]);
            if code != part {
                item = Item::complex(item, Item::from_f64(part, x[1]));
            }
            arrays.push(Array::new(code, &[item]));
        }
        let result = codes.len() - 1;
        arrays[result] = Array::zeros(codes[result], 1);
        let args: Vec<*mut u8> = arrays.iter_mut().map(|array| array.at(0)).collect();
        // SAFETY: every operand has one item.
        unsafe { call(name, types, &args, &[1], &[0; 3]) };
        let item = args[result];
        // SAFETY: as above.
        let ([re, im], epsilon) = unsafe {
            match codes[result] {
                b'e' => ([item.cast::<f16>().read().to_f64(), 0.0], 2f64.powi(-10)),
                b'f' => ([item.cast::<f32>().read() as f64, 0.0], f32::EPSILON as f64),
                b'd' => ([item.cast::<f64>().read(), 0.0], f64::EPSILON),
                b'F' => (
                    item.cast::<[f32; 2]>().read().map(f64::from),
                    f32::EPSILON as f64,
                ),
                _ => (item.cast::<[f64; 2]>().read(), f64::EPSILON),
            }
        };
        let &[.., expected_re, expected_im] = &numbers[..] else {
            panic!("{case:?}")
        };
        let error = (re - expected_re).hypot(im - expected_im);
        let size = expected_re.hypot(expected_im);
        assert!(error <= 4.0 * epsilon * size, "{case:?} gives {re} {im}");
    }
}

/// Divides many numbers by the same one, and compares with divisions of single numbers.
#[test]
fn constant_divisors() {
    fn check<T: Int>(code: char) {
        // Those next to a power of two.
        let powers = (0..T::BITS).map(|bit| T::ONE.wrapping_shl(bit));
        let numbers: Vec<T> = powers
            .flat_map(|x| [x, x.wrapping_neg()])
            .flat_map(|x| [x.wrapping_sub(T::ONE), x, x.wrapping_add(T::ONE)])
            .collect();
        let step = size_of::<T>() as isize;
        let functions: [(&str, fn(T, T) -> T); 2] = [
            ("floor_divide", int::floor_divide),
            ("remainder", int::remainder),
        ];
        for (name, f) in functions {
            let func = get(name, &format!("{code}{code}->{code}")).unwrap();
            for &divisor in &numbers {
                let (expected, expected_flags) = fpstatus::capture(|| {
                    let results = numbers.iter().map(|&x| f(x, divisor));
                    results.collect::<Vec<T>>()
                });
                let mut results = numbers.clone();
                let results_ptr = results.as_mut_ptr().cast();
                let divisor_ptr = (&raw const divisor).cast_mut().cast();
                let args = [results_ptr, divisor_ptr, results_ptr];
                let dims = [numbers.len() as isize];
                // SAFETY: the operands have as many elements.
                let (result, flags) =
                    fpstatus::capture(|| unsafe { run(func, &args, &dims, &[step, 0, step]) });
                result.unwrap();
                assert!(results == expected, "{name} {code} {divisor}");
                assert_eq!(flags, expected_flags, "{name} {code} {divisor}");
            }
        }
    }
    at_every_level(|| {
        check::<i8>('b');
        check::<u8>('B');
        check::<i16>('h');
        check::<u16>('H');
        check::<c_int>('i');
        check::<c_uint>('I');
        check::<i64>('q');
        check::<u64>('Q');
    });
}

/// `np.frexp` reports signalling NaNs and makes them quiet, unless it is NumPy's own code for
/// AVX-512.
#[cfg(target_arch = "x86_64")]
#[test]
fn frexp_of_signalling_nan() {
    at_every_level(|| {
        let cases = [
            ("f->fi", 0x7fa0_0000, 0x7fe0_0000),
            ("d->di", 0x7ff4_0000_0000_0000, 0x7ffc_0000_0000_0000),
        ];
        for (types, signalling, quiet) in cases {
            let code = types.as_bytes()[0];
            let mut array = Array::new(code, &[Item::from_bits(code, signalling); 20]);
            let (mut mantissas, mut exponents) = (Array::zeros(code, 20), Array::zeros(b'i', 20));
            let args = [array.at(0), mantissas.at(0), exponents.at(0)];
            let steps = [array.size, mantissas.size, exponents.size];
            // SAFETY: the arrays have as many elements.
            let flags = unsafe { call("frexp", types, &args, &[20], &steps) };
            let (expected, bits) = if level() == Level::X86V4 {
                (FpFlags::NONE, signalling)
            } else {
                (FpFlags::INVALID, quiet)
            };
            assert_eq!(flags, expected, "{types}");
            let expected = Array::new(code, &[Item::from_bits(code, bits); 20]);
            assert_eq!(mantissas.data, expected.data, "{types}");
        }
    });
}

/// NumPy also multiplies a single number by the `1 + 1j` that fills up its last vector. That
/// can overflow, although no result does.
#[test]
fn products_in_unused_lanes() {
    at_every_level(|| {
        for (types, part, max) in [("FF->F", b'f', f32::MAX.into()), ("DD->D", b'd', f64::MAX)] {
            let real = |x| Item::from_f64(part, x);
            let complex = |re, im| Item::complex(real(re), real(im));
            let code = types.as_bytes()[0];
            let mut number = Array::new(code, &[complex(max, max)]);
            let mut ones = Array::new(code, &[complex(1.0, 0.0); 9]);
            let mut results = Array::zeros(code, 9);
            let vector = if level() == Level::Baseline { 16 } else { 32 };
            for len in 0..=9 {
                let expected = match len * number.size % vector {
                    0 => FpFlags::NONE,
                    _ => FpFlags::OVERFLOW,
                };
                let (number, ones) = ((number.at(0), 0), (ones.at(0), ones.size));
                for (a, b) in [(number, ones), (ones, number)] {
                    let args = [a.0, b.0, results.at(0)];
                    // SAFETY: the arrays have at least as many elements, except for the one
                    // whose stride is 0.
                    let flags =
                        unsafe { call("multiply", types, &args, &[len], &[a.1, b.1, ones.1]) };
                    assert_eq!(flags, expected, "{types} {len}");
                }
            }
        }
    });
}

/// Which of two zeros with different signs `np.fmax` and `np.fmin` return. This tests the
/// results that NumPy has with each instruction set (`NPY_DISABLE_CPU_FEATURES`).
#[cfg(target_arch = "x86_64")]
#[test]
fn zeros_of_both_signs() {
    /// The sign of the first zero, and the name of the function.
    const CASES: [(f64, &str); 4] = [(1.0, "fmax"), (-1.0, "fmax"), (1.0, "fmin"), (-1.0, "fmin")];

    fn is_negative(mut array: Array, index: isize) -> bool {
        let item = array.at(index);
        // SAFETY: the caller chooses an index of an item.
        unsafe { item.add(array.size as usize - 1).read() == 0x80 }
    }

    /// `tail` tells for the elements after the last whole vector which operand they are.
    fn check(code: u8, vector: usize, strides: [isize; 3], tail: &str) {
        let types = format!("{0}{0}->{0}", code as char);
        for (n, (sign, name)) in (0..40).flat_map(|n| CASES.map(|case| (n, case))) {
            let whole = n - n % vector;
            let zeros = |sign: f64| Array::new(code, &vec![Item::from_f64(code, 0.0 * sign); 80]);
            let start = |k: usize| if strides[k] < 0 { 79 } else { 0 };
            let (mut a, mut b, mut r) = (zeros(sign), zeros(-sign), zeros(1.0));
            let args = [a.at(start(0)), b.at(start(1)), r.at(start(2))];
            let steps = strides.map(|stride| stride * r.size);
            // SAFETY: the arrays have twice as many elements.
            unsafe { call(name, &types, &args, &[n as isize], &steps) };
            for i in 0..n {
                let first = i >= whole && tail.as_bytes()[i - whole] == b'1';
                let result = is_negative(r.clone(), start(2) + i as isize * strides[2]);
                assert_eq!(
                    result,
                    (sign < 0.0) == first,
                    "{name} {types} {n} {i} {strides:?}"
                );
            }
        }
    }

    /// Reduces `n` elements that are NaN except for two zeros. The index 0 stands for the
    /// start value.
    fn check_reduction(code: u8, stride: isize, n: isize, [first, second]: [isize; 2], result: u8) {
        for (sign, name) in CASES {
            let mut array = Array::new(code, &vec![Item::from_f64(code, f64::NAN); 80]);
            for (index, zero) in [(first, 0.0 * sign), (second, 0.0 * -sign)] {
                let item = Item::from_f64(code, zero);
                // SAFETY: the element is one of the array.
                unsafe {
                    array
                        .at(index * stride)
                        .copy_from(item.bytes.as_ptr(), item.size)
                };
            }
            let args = [array.at(0), array.at(stride), array.at(0)];
            let types = format!("{0}{0}->{0}", code as char);
            // SAFETY: all elements are in the array.
            unsafe { call(name, &types, &args, &[n], &[0, stride * array.size, 0]) };
            let expected = (sign < 0.0) == (result == 1);
            let case = format!("{name} {types} {stride} {n} {first} {second}");
            assert_eq!(is_negative(array, 0), expected, "{case}");
        }
    }

    at_every_level(|| {
        let level = level();
        let (f32_tail, f64_tail) = match level {
            Level::Baseline => ("112", "2"),
            Level::X86V3 => ("1111222", "112"),
            Level::X86V4 => ("122222222222222", "1112112"),
        };
        let vector = 16 << (level as usize - 1);
        check(b'f', vector / 4, [1; 3], f32_tail);
        check(b'd', vector / 8, [1; 3], f64_tail);
        for strides in [[2, 1, 1], [1, 1, 2], [0, 1, 1], [-1, 1, 1], [1, 1, -2]] {
            let f32_tail = if level == Level::Baseline {
                "112"
            } else {
                "222222222222222"
            };
            let f64_tail = match level {
                Level::X86V4 if strides.contains(&-1) || strides.contains(&-2) => "2222222",
                Level::X86V4 => "1222222",
                _ => f64_tail,
            };
            check(b'f', vector / 4, strides, f32_tail);
            check(b'd', vector / 8, strides, f64_tail);
        }
        check_reduction(b'f', 1, 1, [0, 1], 1);
        check_reduction(
            b'd',
            1,
            1,
            [0, 1],
            if level == Level::Baseline { 2 } else { 1 },
        );
        for code in *b"fd" {
            check_reduction(code, 2, 1, [0, 1], 2);
            for k in 1..=8 {
                check_reduction(code, 2, 16, [k, k + 8], 1);
            }
            for pair in [
                [1, 2],
                [3, 4],
                [5, 6],
                [7, 8],
                [1, 3],
                [5, 7],
                [1, 5],
                [0, 1],
                [1, 17],
            ] {
                check_reduction(code, 2, 17, pair, 2);
            }
        }
    });
}
