//! Compares the loops with NumPy, and their fast paths with element by element
//! calculation.

use super::*;
use crate::datetime::NAT;
use crate::dtype::{DType, TypeNum};
use crate::math::fpstatus::{self, FpFlags};
use crate::raw::RawArray;
use crate::ufunc::definitions::DEFINITIONS;
use crate::ufunc::{ArrayMethod, LoopFlags, simple};

const TIMES: [i64; 5] = [NAT, -7, 0, 3, i64::MAX];
const INTEGERS: [i64; 5] = [i64::MIN, -1, 0, 2, i64::MAX];
const FLOATS: [f64; 5] = [f64::NAN, -0.5, 0.0, 1e300, f64::INFINITY];

/// Results of NumPy 2.5.3 for every element of `TIMES`, `INTEGERS` or `FLOATS`, as the
/// type string says, or for all pairs of them. `|` separates the values of the first
/// operand. `N` is NaT, `X` the largest integer, `!` an `OverflowError`. A colon is
/// followed by the floating point errors raised: `z` divide by zero, `o` overflow, `i`
/// invalid value.
#[rustfmt::skip]
const NUMPY: &[(&str, &str, &str)] = &[
    ("add", "Mm->M mM->M mm->m", "N N N N N | N -14 -7 -4 9223372036854775800 | N -7 0 3 X | N -4 3 6 ! | N 9223372036854775800 X ! !"),
    ("subtract", "Mm->M MM->m mm->m", "N N N N N | N 0 -7 -10 ! | N 7 0 -3 -X | N 10 3 0 -9223372036854775804 | N ! X 9223372036854775804 0"),
    ("multiply", "mq->m", "N N N N N | ! 7 0 -14 ! | 0 0 0 0 0 | ! -3 0 6 ! | ! -X 0 ! !"),
    ("multiply", "qm->m", "N ! 0 ! ! | N 7 0 -3 -X | N 0 0 0 0 | N -14 0 6 ! | N ! 0 ! !"),
    ("multiply", "md->m", "N N N N N | N 3 0 N:i N | N 0 0 0 N:i | N -1 0 N:i N | N -4611686018427387904 0 N:o N"),
    ("multiply", "dm->m", "N N N N N | N 3 0 -1 -4611686018427387904 | N 0 0 0 0 | N N:i 0 N:i N:o | N N N:i N N"),
    ("divide", "mq->m", "N N N:z N N | 0 7 N:z -3 0 | 0 0 N:z 0 0 | 0 -3 N:z 1 0 | 0 -X N:z 4611686018427387903 1"),
    ("divide", "md->m", "N N N N N | N 14 N:z 0 0 | N 0 N:i 0 0 | N -6 N:z 0 0 | N N:i N:z 0 0"),
    ("divide", "mm->d", "nan nan nan nan nan | nan 1.0 -inf:z -2.3333333333333335 -7.589415207398531e-19 | nan -0.0 nan:i 0.0 0.0 | nan -0.42857142857142855 inf:z 1.0 3.2526065174565133e-19 | nan -1.3176245766935393e18 inf:z 3.0744573456182584e18 1.0"),
    ("floor_divide", "mq->m", "N N N:z N N | 0 7 N:z -3 0 | 0 0 N:z 0 0 | 0 -3 N:z 1 0 | 0 -X N:z 4611686018427387903 1"),
    ("floor_divide", "md->m", "N N N N N | N 14 N:z 0 0 | N 0 N:i 0 0 | N -6 N:z 0 0 | N N:i N:z 0 0"),
    ("floor_divide", "mm->q", "0:i 0:i 0:z 0:i 0:i | 0:i 1 0:z -3 -1 | 0:i 0 0:z 0 0 | 0:i -1 0:z 1 0 | 0:i -1317624576693539401 0:z 3074457345618258602 1"),
    ("remainder", "mm->m", "N N N N N | N 0 N:z 2 9223372036854775800 | N 0 N:z 0 0 | N -4 N:z 0 3 | N 0 N:z 1 0"),
    ("divmod", "mm->qm", "0,N:i 0,N:i 0,N:i 0,N:i 0,N:i | 0,N:i 1,0 0,N:z -3,2 -1,9223372036854775800 | 0,N:i 0,0 0,N:z 0,0 0,0 | 0,N:i -1,-4 0,N:z 1,0 0,3 | 0,N:i -1317624576693539401,0 0,N:z 3074457345618258602,1 1,0"),
    ("equal", "MM->? mm->?", "0 0 0 0 0 | 0 1 0 0 0 | 0 0 1 0 0 | 0 0 0 1 0 | 0 0 0 0 1"),
    ("not_equal", "MM->? mm->?", "1 1 1 1 1 | 1 0 1 1 1 | 1 1 0 1 1 | 1 1 1 0 1 | 1 1 1 1 0"),
    ("less", "MM->? mm->?", "0 0 0 0 0 | 0 0 1 1 1 | 0 0 0 1 1 | 0 0 0 0 1 | 0 0 0 0 0"),
    ("less_equal", "MM->? mm->?", "0 0 0 0 0 | 0 1 1 1 1 | 0 0 1 1 1 | 0 0 0 1 1 | 0 0 0 0 1"),
    ("greater", "MM->? mm->?", "0 0 0 0 0 | 0 0 0 0 0 | 0 1 0 0 0 | 0 1 1 0 0 | 0 1 1 1 0"),
    ("greater_equal", "MM->? mm->?", "0 0 0 0 0 | 0 1 0 0 0 | 0 1 1 0 0 | 0 1 1 1 0 | 0 1 1 1 1"),
    ("maximum", "MM->M mm->m", "N N N N N | N -7 0 3 X | N 0 0 3 X | N 3 3 3 X | N X X X X"),
    ("minimum", "MM->M mm->m", "N N N N N | N -7 -7 -7 -7 | N -7 0 0 0 | N -7 0 3 3 | N -7 0 3 X"),
    ("fmax", "MM->M mm->m", "N -7 0 3 X | -7 -7 0 3 X | 0 0 0 3 X | 3 3 3 3 X | X X X X X"),
    ("fmin", "MM->M mm->m", "N -7 0 3 X | -7 -7 -7 -7 -7 | 0 -7 0 0 0 | 3 -7 0 3 3 | X -7 0 3 X"),
    ("negative", "m->m", "N 7 0 -3 -X"),
    ("absolute", "m->m", "N 7 0 3 X"),
    ("positive", "m->m", "N -7 0 3 X"),
    ("sign", "m->d", "nan -1.0 0.0 1.0 1.0"),
    ("isnat", "M->? m->?", "1 0 0 0 0"),
    ("isnan", "M->? m->?", "1 0 0 0 0"),
    ("isfinite", "M->? m->?", "0 1 1 1 1"),
    ("isinf", "M->? m->?", "0 0 0 0 0"),
    ("_ones_like", "M->M m->m", "1 1 1 1 1"),
];

/// The bits of the operands that belong to a type character.
fn samples(kind: char) -> [i64; 5] {
    match kind {
        'q' => INTEGERS,
        'd' => FLOATS.map(|value| value.to_bits() as i64),
        _ => TIMES,
    }
}

/// Runs a loop and returns the floating point errors it raised.
fn run(func: LoopFn, args: &[*mut u8], n: usize, steps: &[isize]) -> crate::Result<FpFlags> {
    let dims = [n as isize];
    fpstatus::clear();
    // SAFETY: the callers pass valid operands.
    unsafe {
        match func {
            LoopFn::Kernel(kernel) => kernel(args, &dims, steps),
            LoopFn::Strided(strided) => {
                let types = [TypeNum::LongLong; 2];
                let method = ArrayMethod::simple("test", 1, &types, func, LoopFlags::NONE);
                let ctx = LoopCtx {
                    method: &method,
                    dtypes: &[],
                    data: None,
                };
                strided(&ctx, args, &dims, steps)?;
            }
        }
    }
    Ok(fpstatus::take())
}

fn both(ufunc: &str, types: &str) -> [LoopFn; 2] {
    let find = |entry: &&Entry| entry.ufunc == ufunc && entry.types.contains(&types);
    let entry = LOOPS.iter().find(find).unwrap();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return [entry.baseline, entry.avx2];
    }
    [entry.baseline; 2]
}

fn format(kind: char, bits: i64) -> String {
    match (kind, bits) {
        ('?', bits) => (bits & 0xff).to_string(),
        ('d', bits) => match f64::from_bits(bits as u64) {
            value if value.is_nan() => "nan".into(),
            value => format!("{value:?}"),
        },
        (_, NAT) => "N".into(),
        (_, i64::MAX) => "X".into(),
        (_, -9_223_372_036_854_775_807) => "-X".into(),
        (_, value) => value.to_string(),
    }
}

/// Runs a loop for one set of operands and formats the result like `NUMPY`.
fn evaluate(func: LoopFn, types: &str, operands: &[i64]) -> String {
    let (_, outputs) = types.split_once("->").unwrap();
    let mut memory = [0i64; 4];
    memory[..operands.len()].copy_from_slice(operands);
    let count = operands.len() + outputs.len();
    let args: Vec<*mut u8> = memory[..count]
        .iter_mut()
        .map(|x| (&raw mut *x).cast())
        .collect();
    let Ok(flags) = run(func, &args, 1, &[0; 4][..count]) else {
        return "!".into();
    };
    let results = memory[operands.len()..].iter();
    let mut text = outputs
        .chars()
        .zip(results)
        .map(|(kind, &bits)| format(kind, bits))
        .collect::<Vec<_>>()
        .join(",");
    if !flags.is_empty() {
        text.push(':');
    }
    for (flag, name) in [
        (FpFlags::DIVIDE_BY_ZERO, 'z'),
        (FpFlags::OVERFLOW, 'o'),
        (FpFlags::UNDERFLOW, 'u'),
        (FpFlags::INVALID, 'i'),
    ] {
        if flags.contains(flag) {
            text.push(name);
        }
    }
    text
}

#[test]
fn single_elements_agree_with_numpy() {
    for (ufunc, all_types, expected) in NUMPY {
        for types in all_types.split(' ') {
            let (inputs, _) = types.split_once("->").unwrap();
            for func in both(ufunc, types) {
                let mut kinds = inputs.chars();
                let first = samples(kinds.next().unwrap());
                let rows = match kinds.next() {
                    Some(second) => first
                        .map(|a| {
                            samples(second)
                                .map(|b| evaluate(func, types, &[a, b]))
                                .join(" ")
                        })
                        .join(" | "),
                    None => first.map(|a| evaluate(func, types, &[a])).join(" "),
                };
                assert_eq!(&rows, expected, "{ufunc} {types}");
            }
        }
    }
}

#[test]
fn clip_agrees_with_maximum_and_minimum() {
    for func in both("clip", "MMM->M")
        .into_iter()
        .chain(both("clip", "mmm->m"))
    {
        for x in TIMES {
            for low in TIMES {
                for high in TIMES {
                    // Not in `NUMPY` because there are too many combinations.
                    let expected = element::minimum(element::maximum(x, low), high);
                    let result = evaluate(func, "mmm->m", &[x, low, high]);
                    assert_eq!(result, format('m', expected), "clip({x}, {low}, {high})");
                }
            }
        }
    }
}

#[test]
fn all_type_strings_are_known() {
    let mut count = 0;
    for definition in DEFINITIONS {
        for types in definition.types.split_whitespace() {
            let expected = types.contains(['M', 'm']);
            assert_eq!(
                get(definition.name, types).is_some(),
                expected,
                "{} {types}",
                definition.name
            );
            count += usize::from(expected);
        }
    }
    assert_eq!(
        count,
        LOOPS.iter().map(|entry| entry.types.len()).sum::<usize>()
    );
}

/// A small, fast random number generator (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A number that fits most operations, with a few exceptions.
    fn operand(&mut self, kind: char, unusual: usize) -> i64 {
        if self.below(unusual) == 0 {
            return samples(kind)[self.below(5)];
        }
        let small = (self.next() as i64) >> (34 + self.below(28));
        if kind == 'd' {
            (small as f64 / 8.0).to_bits() as i64
        } else {
            small
        }
    }
}

/// An operand in some memory layout.
struct Operand {
    memory: Vec<i64>,
    start: usize,
    /// In elements.
    step: isize,
}

impl Operand {
    fn new(random: &mut Random, values: &[i64]) -> Operand {
        let n = values.len();
        let step: isize = [1, 1, 1, 3, -1, -2][random.below(6)];
        let mut memory = vec![0x5555; n * step.unsigned_abs() + 1];
        let start = if step < 0 {
            (n - 1) * step.unsigned_abs()
        } else {
            0
        };
        for (i, &value) in values.iter().enumerate() {
            memory[start.wrapping_add_signed(i as isize * step)] = value;
        }
        Operand {
            memory,
            start,
            step,
        }
    }

    fn values(&self, n: usize) -> Vec<i64> {
        (0..n as isize)
            .map(|i| self.memory[self.start.wrapping_add_signed(i * self.step)])
            .collect()
    }

    fn ptr(&mut self) -> *mut u8 {
        (&raw mut self.memory[self.start]).cast()
    }
}

/// Compares whole loops, in all kinds of layouts, with the same loop run for one
/// element after the other, which the first test compares with NumPy.
#[test]
fn whole_loops_agree_with_single_elements() {
    let mut random = Random(1);
    for entry in &LOOPS {
        for types in entry.types {
            let (inputs, outputs) = types.split_once("->").unwrap();
            for round in 0..160 {
                let func = both(entry.ufunc, types)[round % 2];
                let n = [1, 2, 7, 11, 12, 16, 31, 33, 255, 256, 300, 513][random.below(12)];
                let unusual = [3, 40, 100_000][random.below(3)];
                let mut constant = [
                    random.below(4) == 0,
                    random.below(3) == 0,
                    random.below(3) == 0,
                ];
                let mut operands: Vec<Operand> = Vec::new();
                for (k, kind) in inputs.chars().enumerate() {
                    let mut values: Vec<i64> =
                        (0..n).map(|_| random.operand(kind, unusual)).collect();
                    if constant[k] {
                        let first = values[0];
                        values.fill(first);
                    }
                    operands.push(Operand::new(&mut random, &values));
                }
                let given: Vec<Vec<i64>> =
                    operands.iter().map(|operand| operand.values(n)).collect();
                // An output may be the same memory as an input.
                let in_place = !outputs.contains('?') && random.below(4) == 0;
                constant[0] &= !in_place;

                let mut args: Vec<*mut u8> = operands.iter_mut().map(Operand::ptr).collect();
                let mut steps: Vec<isize> = operands
                    .iter()
                    .zip(constant)
                    .map(|(operand, constant)| if constant { 0 } else { 8 * operand.step })
                    .collect();
                let mut results: Vec<Operand> = outputs
                    .chars()
                    .map(|_| Operand::new(&mut random, &vec![-1; n]))
                    .collect();
                for (k, result) in results.iter_mut().enumerate() {
                    if in_place && k == 0 {
                        args.push(args[0]);
                        steps.push(steps[0]);
                    } else {
                        args.push(result.ptr());
                        steps.push(8 * result.step);
                    }
                }
                let outcome = run(func, &args, n, &steps);

                // The same for single elements. Integer division by an operand with step
                // zero raises "divide by zero", so keep that.
                let mut expected = vec![vec![-1i64; n]; outputs.len()];
                if in_place {
                    expected[0].copy_from_slice(&given[0]);
                }
                let mut flags = FpFlags::NONE;
                let mut failed = false;
                for i in 0..n {
                    let mut element: Vec<i64> = given.iter().map(|values| values[i]).collect();
                    element.extend(outputs.chars().map(|_| -1i64));
                    let args: Vec<*mut u8> =
                        element.iter_mut().map(|x| (&raw mut *x).cast()).collect();
                    let steps: Vec<isize> = steps
                        .iter()
                        .map(|&step| if step == 0 { 0 } else { 8 })
                        .collect();
                    match run(func, &args, 1, &steps) {
                        Ok(raised) => flags |= raised,
                        Err(_) => {
                            failed = true;
                            break;
                        }
                    }
                    for (k, values) in expected.iter_mut().enumerate() {
                        values[i] = element[inputs.len() + k];
                    }
                }
                let context = format!("{} {types} round {round} n {n}", entry.ufunc);
                match outcome {
                    Ok(raised) => assert_eq!((raised, false), (flags, failed), "{context}"),
                    Err(error) => {
                        assert!(failed, "{context}");
                        assert_eq!(error.kind(), crate::ErrorKind::Overflow);
                    }
                }
                for (k, expected) in expected.iter().enumerate() {
                    let result = if in_place && k == 0 {
                        &operands[0]
                    } else {
                        &results[k]
                    };
                    assert_eq!(&result.values(n), expected, "{context}");
                }
            }
        }
    }
}

#[test]
fn reductions_and_accumulations_agree_with_single_elements() {
    let mut random = Random(2);
    let cases = [
        ("add", "mm->m"),
        ("subtract", "mm->m"),
        ("maximum", "MM->M"),
        ("minimum", "mm->m"),
        ("fmax", "mm->m"),
        ("fmin", "MM->M"),
        ("remainder", "mm->m"),
    ];
    for round in 0..600 {
        let (ufunc, types) = cases[random.below(cases.len())];
        let func = both(ufunc, types)[round % 2];
        let n = [1, 5, 31, 64, 255, 256, 257, 600][random.below(8)];
        let bits = [1, 2, 8, 9, 10, 40][random.below(6)];
        let mut values: Vec<i64> = (0..n).map(|_| random.next() as i64 >> bits).collect();
        if random.below(4) == 0 {
            values[random.below(n)] = NAT;
        }
        let mut operand = Operand::new(&mut random, &values);
        let (input, step) = (operand.ptr(), 8 * operand.step);

        let first = random.next() as i64 >> bits;
        let mut totals = vec![first];
        let mut failed = false;
        for &value in &values {
            let mut element = [*totals.last().unwrap(), value, 0];
            let args = element.each_mut().map(|x| (&raw mut *x).cast());
            if run(func, &args, 1, &[8; 3]).is_err() {
                failed = true;
                break;
            }
            totals.push(element[2]);
        }

        let mut total = first;
        let result: *mut u8 = (&raw mut total).cast();
        let outcome = run(func, &[result, input, result], n, &[0, step, 0]);
        assert_eq!(outcome.is_err(), failed, "{ufunc} round {round}");
        assert_eq!(total, *totals.last().unwrap(), "{ufunc} round {round}");

        let mut running = vec![-1; n + 1];
        running[0] = first;
        let output: *mut u8 = running.as_mut_ptr().cast();
        // SAFETY: there are `n` more elements.
        let next = unsafe { output.add(8) };
        let outcome = run(func, &[output, input, next], n, &[8, step, 8]);
        assert_eq!(outcome.is_err(), failed, "{ufunc} round {round}");
        assert_eq!(running[..totals.len()], totals, "{ufunc} round {round}");
        assert!(
            running[totals.len()..]
                .iter()
                .all(|&untouched| untouched == -1)
        );
    }
}

#[test]
fn conversion_to_float_rounds_correctly() {
    let mut random = Random(4);
    for bits in 0..64 {
        let power = 1i64.wrapping_shl(bits);
        for value in [power, power.wrapping_sub(1), power.wrapping_add(1), !power] {
            assert_eq!(ops::to_f64(value).to_bits(), (value as f64).to_bits());
        }
        for _ in 0..100 {
            let value = random.next() as i64 >> bits;
            assert_eq!(ops::to_f64(value).to_bits(), (value as f64).to_bits());
        }
    }
}

#[test]
fn reciprocals_are_exact() {
    let mut random = Random(3);
    let mut divisors: Vec<i64> = (2..100).collect();
    for bits in 2..63 {
        divisors.extend([(1 << bits) - 1, 1 << bits, (1 << bits) + 1]);
    }
    divisors.extend([i64::MAX, 86_400, 1_000_000_007]);
    for divisor in divisors.iter().flat_map(|&d| [d, -d]).chain([i64::MIN]) {
        for _ in 0..100 {
            let a = random.next() as i64 >> random.below(63);
            // Multiples of the divisor and their neighbours are the hard cases.
            let multiple = (a / divisor).wrapping_mul(divisor);
            for a in [
                a,
                multiple,
                multiple.wrapping_add(1),
                multiple.wrapping_sub(1),
                i64::MAX,
                -i64::MAX,
            ] {
                if a == NAT {
                    continue;
                }
                let quotients = arith::reciprocal_quotients(a, divisor);
                let floor = i128::from(a).div_euclid(i128::from(divisor).abs());
                let floor = if divisor > 0 {
                    floor
                } else {
                    (-i128::from(a)).div_euclid(-i128::from(divisor))
                };
                assert_eq!(quotients, (a / divisor, floor as i64), "{a} / {divisor}");
            }
        }
    }
}

/// A generic unit asks to keep the dtype of an array when it is converted. NumPy therefore
/// passes such operands to the loops with their bytes swapped.
#[test]
fn swapped_operands_with_generic_units() {
    let ticks = [1, 2].map(i64::swap_bytes);
    let double = |dtype| {
        let dtype = DType::parse(dtype).unwrap();
        let array = RawArray::contiguous(ticks.as_ptr() as *mut u8, &[2], dtype, false);
        // SAFETY: the input is alive, and the sum has two integers.
        unsafe {
            let sum = simple::call("add", &[(&array).into(), (&array).into()]).unwrap();
            assert!(!sum.raw().dtype.is_swapped());
            sum.raw().data.cast::<[i64; 2]>().read()
        }
    };
    assert_eq!(double(">m8"), [1 << 57, 1 << 58]);
    assert_eq!(double(">m8[s]"), [2, 4]);
}
