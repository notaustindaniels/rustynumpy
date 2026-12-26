//! Kernels, called directly: every element on its own, all lengths up to some vectors, and
//! the memory layouts that kernels treat differently, with the floating point errors.

use flate2::Crc;
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::element::f16;
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{DTypeArg, ResolveOpts, ResolvedLoop, UFunc};
use rustynumpy_core::{NdArray, args::Order};
use rustynumpy_math::fpe;
use rustynumpy_testkit::{Case, Value, golden};

use super::ufunc;

/// Elements in memory, without gaps.
#[derive(Clone, PartialEq, Debug)]
struct Data {
    bytes: Vec<u8>,
    size: usize,
}
impl Data {
    fn new(a: &NdArray) -> Data {
        Data { bytes: a.tobytes(Order::C).unwrap(), size: a.dtype().itemsize() }
    }
    fn len(&self) -> usize {
        self.bytes.len() / self.size
    }
    fn part(&self, start: usize, n: usize) -> Data {
        let bytes = self.bytes[start * self.size..][..n * self.size].to_vec();
        Data { bytes, size: self.size }
    }
    fn repeat(&self, n: usize) -> Data {
        Data { bytes: self.bytes.repeat(n), size: self.size }
    }
    fn into_array(self, dtype: &DType, shape: &[usize]) -> Value {
        NdArray::from_vec(self.bytes).view_dtype(dtype).unwrap().reshape(shape).unwrap().into()
    }
}

/// Memory of an operand: `step` in elements, 0 for a single number. Around the elements
/// are bytes that nobody may change.
struct Memory {
    bytes: Vec<u8>,
    first: usize,
    step: isize,
    size: usize,
    n: usize,
}
const FILL: u8 = 0xA5;
impl Memory {
    fn new(size: usize, n: usize, step: isize, shift: usize) -> Memory {
        let span = (step.unsigned_abs() * n.max(1)).max(1) * size;
        let last = if step < 0 { step.unsigned_abs() * n.saturating_sub(1) * size } else { 0 };
        Memory { bytes: vec![FILL; span + 128], first: 64 + shift + last, step, size, n }
    }
    fn from(data: &Data, step: isize, shift: usize) -> Memory {
        let mut m = Memory::new(data.size, data.len(), step, shift);
        let elements = if step == 0 { data.len().min(1) } else { data.len() };
        for i in 0..elements {
            let at = m.at(i);
            m.bytes[at..at + m.size].copy_from_slice(&data.bytes[i * m.size..][..m.size]);
        }
        m
    }
    fn at(&self, i: usize) -> usize {
        self.first.wrapping_add_signed(self.step * (i * self.size) as isize)
    }
    fn stride(&self) -> isize {
        self.step * self.size as isize
    }
    fn pointer(&mut self) -> *mut u8 {
        let first = self.first;
        // The pointer has to reach the whole vector, not only what is after it.
        self.bytes.as_mut_ptr().wrapping_add(first)
    }
    fn data(&self) -> Data {
        let elements = (0..self.n).flat_map(|i| self.bytes[self.at(i)..][..self.size].to_vec());
        Data { bytes: elements.collect(), size: self.size }
    }
    fn assert_gaps_untouched(&self) {
        let mut mine = vec![false; self.bytes.len()];
        for i in 0..self.n {
            mine[self.at(i)..][..self.size].fill(true);
        }
        assert!(self.bytes.iter().zip(mine).all(|(b, mine)| mine || *b == FILL));
    }
}

struct Loop {
    ufunc: &'static UFunc,
    kernel: ResolvedLoop<'static>,
    /// Of the outputs.
    dtypes: Vec<DType>,
}

/// Makes NaNs the same: which one comes out of an operation is up to the compiler.
fn canonical(mut data: Data, dtype: &DType) -> Data {
    macro_rules! replace {
        ($t:ident) => {
            for x in data.bytes.chunks_exact_mut(size_of::<$t>()) {
                if $t::from_ne_bytes(x.try_into().unwrap()).is_nan() {
                    x.copy_from_slice(&$t::NAN.to_ne_bytes());
                }
            }
        };
    }
    match dtype.char() {
        'e' => replace!(f16),
        'f' | 'F' => replace!(f32),
        'd' | 'D' | 'g' | 'G' => replace!(f64),
        _ => {}
    }
    data
}

type Results = (u8, Vec<Data>);

impl Loop {
    fn new(name: &str, dtype: &DType) -> Loop {
        let ufunc = ufunc(name);
        let mut args = vec![DTypeArg::Dtype(dtype.clone()); ufunc.nin()];
        args.resize(ufunc.nargs(), DTypeArg::Missing);
        let mut kernel = ufunc.resolve_loop(&args, &ResolveOpts::default()).unwrap();
        kernel.get_strided_loop(ufunc, None).unwrap();
        let dtypes = kernel.dtypes()[ufunc.nin()..].to_vec();
        Loop { ufunc, kernel, dtypes }
    }

    /// Run the kernel, and return the errors it reports.
    ///
    /// # Safety
    /// See `LoopFn`.
    unsafe fn call(&self, args: &[*mut u8], n: usize, steps: &[isize]) -> u8 {
        fpe::clear();
        unsafe { self.kernel.call(args, &[n], steps).unwrap() };
        let flags = fpe::take();
        if self.kernel.no_floatingpoint_errors() { 0 } else { flags.bits() }
    }

    /// With memory of its own for each operand, whose steps are given.
    fn run(&self, inputs: &[Data], steps: &[isize], shift: usize) -> Results {
        let n = inputs[0].len();
        let mut memory: Vec<Memory> =
            inputs.iter().zip(steps).map(|(d, s)| Memory::from(d, *s, shift)).collect();
        for (dtype, step) in self.dtypes.iter().zip(&steps[inputs.len()..]) {
            memory.push(Memory::new(dtype.itemsize(), n, *step, shift));
        }
        let strides: Vec<isize> = memory.iter().map(Memory::stride).collect();
        let args: Vec<*mut u8> = memory.iter_mut().map(Memory::pointer).collect();
        // SAFETY: the operands have `n` elements each at these steps, and do not overlap.
        let flags = unsafe { self.call(&args, n, &strides) };
        for (m, d) in memory.iter().zip(inputs) {
            assert!(m.step == 0 || m.data() == *d, "an input has changed");
        }
        let outputs = &memory[inputs.len()..];
        outputs.iter().for_each(Memory::assert_gaps_untouched);
        let outputs = outputs.iter().zip(&self.dtypes);
        (flags, outputs.map(|(m, t)| canonical(m.data(), t)).collect())
    }

    /// The first output takes the place of input `k`.
    fn run_in_place(&self, inputs: &[Data], steps: &[isize], k: usize) -> Results {
        let n = inputs[0].len();
        let mut memory: Vec<Memory> =
            inputs.iter().zip(steps).map(|(d, s)| Memory::from(d, *s, 0)).collect();
        let mut args: Vec<*mut u8> = memory.iter_mut().map(Memory::pointer).collect();
        let mut strides: Vec<isize> = memory.iter().map(Memory::stride).collect();
        args.push(args[k]);
        strides.push(strides[k]);
        let mut second = Memory::new(inputs[0].size, n, 1, 0);
        if self.dtypes.len() == 2 {
            args.push(second.pointer());
            strides.push(second.stride());
        }
        // SAFETY: as above, but for the output that is an input.
        let flags = unsafe { self.call(&args, n, &strides) };
        let outputs = [&memory[k], &second].into_iter().zip(&self.dtypes);
        (flags, outputs.map(|(m, t)| canonical(m.data(), t)).collect())
    }

    /// Everything in one array, without gaps.
    fn plain(&self, inputs: &[Data]) -> Results {
        self.run(inputs, &vec![1; self.ufunc.nargs()], 0)
    }

    fn in_place_possible(&self, inputs: &[Data]) -> bool {
        self.dtypes[0].itemsize() == inputs[0].size
    }
}

/// Lengths around the sizes of vectors and of unrolled loops.
fn lengths(all: usize) -> Vec<usize> {
    let most = if cfg!(miri) { 5 } else { 70 };
    (0..=most.min(all)).chain([129, 300, all]).filter(|n| *n <= all).collect()
}

/// Flags of every element, and the results.
fn elements(name: &str, case: &Case) -> Result<Value> {
    let arrays: Vec<NdArray> = case.args().into_iter().map(|a| a.array()).collect();
    let kernel = Loop::new(name, arrays[0].dtype());
    let inputs: Vec<Data> = arrays.iter().map(Data::new).collect();
    let part =
        |start: usize, n: usize| -> Vec<Data> { inputs.iter().map(|d| d.part(start, n)).collect() };
    let n = inputs[0].len();
    let (_, all) = kernel.plain(&inputs);
    let mut flags = Vec::new();
    for i in 0..n {
        let (f, out) = kernel.plain(&part(i, 1));
        assert!(out.iter().zip(&all).all(|(x, all)| *x == all.part(i, 1)), "element {i}");
        flags.push(f);
    }

    let nargs = kernel.ufunc.nargs();
    let mut layouts = vec![vec![1; nargs], vec![2; nargs], vec![-1; nargs], vec![3; nargs]];
    for k in 0..nargs {
        for step in [2, -1] {
            layouts.push((0..nargs).map(|i| if i == k { step } else { 1 }).collect());
            layouts.push((0..nargs).map(|i| if i == k { 1 } else { step }).collect());
        }
    }
    // Lengths start at different elements, so that all of them get everywhere.
    for (round, m) in lengths(n).into_iter().enumerate() {
        let start = (round * 37) % (n - m + 1);
        let inputs = part(start, m);
        let want: Results = (
            flags[start..start + m].iter().fold(0, |a, b| a | b),
            all.iter().map(|d| d.part(start, m)).collect(),
        );
        for (i, steps) in layouts.iter().enumerate() {
            let shift = if i % 2 == 0 { 0 } else { 1 };
            assert!(kernel.run(&inputs, steps, shift) == want, "{m} from {start}, {steps:?}");
        }
        assert!(kernel.run(&inputs, &layouts[0], 1) == want, "{m} from {start}, unaligned");
        if kernel.in_place_possible(&inputs) {
            for k in 0..inputs.len() {
                for steps in [vec![1, 1], vec![2, 1], vec![1, 2], vec![-1, -1]] {
                    let got = kernel.run_in_place(&inputs, &steps, k);
                    assert!(got == want, "{m} from {start}, in place of {k}, {steps:?}");
                }
            }
        }
    }
    let mut out = vec![Value::from(NdArray::from_vec(flags))];
    for (data, dtype) in all.into_iter().zip(&kernel.dtypes) {
        out.push(data.into_array(dtype, &[n]));
    }
    Ok(Value::Tuple(out))
}

/// `ufunc(a, d)` and `ufunc(d, a)` for every `d` in `b`.
fn rows(name: &str, case: &Case) -> Result<Value> {
    let (a, b) = (case.arg(0).array(), case.arg(1).array());
    let kernel = Loop::new(name, a.dtype());
    let (a, b) = (Data::new(&a), Data::new(&b));
    let n = a.len();
    let mut flags = Vec::new();
    let mut outputs: Vec<Vec<u8>> = vec![Vec::new(); kernel.dtypes.len()];
    for constant in [1, 0] {
        for i in 0..b.len() {
            let row = b.part(i, 1).repeat(n);
            let inputs = if constant == 1 { [a.clone(), row] } else { [row, a.clone()] };
            let nargs = kernel.ufunc.nargs();
            let steps = |step: isize, out: isize| -> Vec<isize> {
                let one = |k| {
                    if k == constant {
                        0
                    } else if k < 2 {
                        step
                    } else {
                        out
                    }
                };
                (0..nargs).map(one).collect()
            };
            let want = kernel.run(&inputs, &steps(1, 1), 0);
            for (step, out) in [(1, 1), (2, 1), (1, 2), (-1, 1), (-1, -1)] {
                assert!(kernel.run(&inputs, &steps(step, out), 1) == want, "{i} {step} {out}");
            }
            let got = kernel.run_in_place(&inputs, &steps(1, 1), 1 - constant);
            assert!(got == want, "{i} in place");
            for m in [1, 5, 13, 21].into_iter().filter(|m| *m <= n) {
                let start = (i * 7) % (n - m + 1);
                let inputs = inputs.each_ref().map(|d| d.part(start, m));
                let (_, got) = kernel.run(&inputs, &steps(1, 1), 0);
                let same = |(got, all): (&Data, &Data)| *got == all.part(start, m);
                assert!(got.iter().zip(&want.1).all(same), "{i}, {m} from {start}");
            }
            flags.push(want.0);
            for (all, one) in outputs.iter_mut().zip(want.1) {
                all.extend(one.bytes);
            }
        }
    }
    let shape = [flags.len(), n];
    let mut out = vec![Value::from(NdArray::from_vec(flags))];
    for (bytes, dtype) in outputs.into_iter().zip(&kernel.dtypes) {
        out.push(Data { bytes, size: a.size }.into_array(dtype, &shape));
    }
    Ok(Value::Tuple(out))
}

/// The calls that `reduce` and `accumulate` make.
fn folds(name: &str, case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    let kernel = Loop::new(name, a.dtype());
    let input = Data::new(&a);
    let n = input.len();
    let mut results: Vec<(u8, Data, u8, Data)> = Vec::new();
    for step in [1, 2, -1] {
        let mut from = Memory::from(&input, step, 0);
        let (stride, first) = (from.stride(), from.pointer());
        let rest = first.wrapping_offset(stride);

        let mut acc = Memory::from(&input.part(0, 1), 1, 0);
        let out = acc.pointer();
        // SAFETY: `rest` has one element less than `from`.
        let reduce_flags = unsafe { kernel.call(&[out, rest, out], n - 1, &[0, stride, 0]) };

        let mut all = Memory::new(input.size, n, step, 0);
        let at = all.at(0);
        all.bytes[at..at + input.size].copy_from_slice(&input.bytes[..input.size]);
        let out = all.pointer();
        let args = [out, rest, out.wrapping_offset(stride)];
        // SAFETY: as above, and the first input is where the output has already been.
        let flags = unsafe { kernel.call(&args, n - 1, &[stride; 3]) };
        let same = |m: &Memory| canonical(m.data(), a.dtype());
        results.push((reduce_flags, same(&acc), flags, same(&all)));
    }
    assert!(results.iter().all(|r| *r == results[0]), "steps differ");
    let (f, r, g, s) = results.swap_remove(0);
    Ok(Value::Tuple(vec![
        NdArray::from_vec(vec![f, g]).into(),
        r.into_array(a.dtype(), &[1]),
        s.into_array(a.dtype(), &[n]),
    ]))
}

fn replay(case: &Case) -> Result<Value> {
    match case.op().split_once(' ').unwrap() {
        ("elements", name) => elements(name, case),
        ("rows", name) => rows(name, case),
        ("folds", name) => folds(name, case),
        (other, _) => panic!("no such kind of case: {other}"),
    }
}

#[test]
fn elements_in_all_layouts() {
    golden!("arith_kernels").filter("elements ").run(replay);
}
#[test]
fn constant_operands() {
    golden!("arith_kernels").filter("rows ").run(replay);
}
#[test]
fn reductions() {
    golden!("arith_kernels").filter("folds ").run(replay);
}

const COUNT: usize = 1 << 16;
const BLOCK: usize = 1 << 11;

/// The function of the same name in the generator.
fn mix(seed: u64, i: usize) -> u64 {
    let x = (i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(seed);
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// Pseudorandom elements, as in the generator.
fn numbers(num: TypeNum, seed: u64, count: usize) -> Data {
    macro_rules! ints {
        ($t:ident) => {
            data((0..count).map(|i| {
                let bits = mix(seed, i);
                let value = (bits as i64 >> (64 - $t::BITS)) as $t;
                let shift = (bits >> 8) % $t::BITS as u64;
                (if i % 2 == 1 { value >> shift } else { value }).to_ne_bytes()
            }))
        };
    }
    macro_rules! floats {
        ($t:ident, $bits:ident, $from:expr) => {
            data((0..count).map(|i| {
                let bits = mix(seed, i);
                let small = (bits as i64 >> 51) as f64 / 16.0;
                let any = $t::from_bits((bits >> (64 - $bits::BITS)) as $bits);
                (if i % 2 == 1 { $from(small) } else { any }).to_ne_bytes()
            }))
        };
    }
    fn data<const N: usize>(elements: impl Iterator<Item = [u8; N]>) -> Data {
        Data { bytes: elements.flatten().collect(), size: N }
    }
    let complex = |part: TypeNum| {
        let (re, im) = (numbers(part, seed, count), numbers(part, seed + 1, count));
        let pairs = re.bytes.chunks_exact(re.size).zip(im.bytes.chunks_exact(im.size));
        Data { bytes: pairs.flat_map(|(re, im)| [re, im].concat()).collect(), size: 2 * re.size }
    };
    match num {
        TypeNum::Byte => ints!(i8),
        TypeNum::UByte => ints!(u8),
        TypeNum::Short => ints!(i16),
        TypeNum::UShort => ints!(u16),
        TypeNum::Int => ints!(i32),
        TypeNum::UInt => ints!(u32),
        TypeNum::Long | TypeNum::LongLong => ints!(i64),
        TypeNum::ULong | TypeNum::ULongLong => ints!(u64),
        TypeNum::Half => floats!(f16, u16, f16::from_f64),
        TypeNum::Float => floats!(f32, u32, |x| x as f32),
        TypeNum::Double => floats!(f64, u64, |x| x),
        TypeNum::CFloat => complex(TypeNum::Float),
        TypeNum::CDouble => complex(TypeNum::Double),
        other => panic!("no numbers for {other:?}"),
    }
}

/// CRC-32 with a fixed pattern in place of NaNs.
fn check_sum(data: &Data, dtype: &DType) -> u32 {
    let mut bytes = data.bytes.clone();
    macro_rules! replace {
        ($t:ident, $bits:ident) => {
            for x in bytes.chunks_exact_mut(size_of::<$t>()) {
                if $t::from_ne_bytes((&*x).try_into().unwrap()).is_nan() {
                    x.copy_from_slice(&(1 as $bits).to_ne_bytes());
                }
            }
        };
    }
    match dtype.char() {
        'e' => replace!(f16, u16),
        'f' | 'F' => replace!(f32, u32),
        'd' | 'D' => replace!(f64, u64),
        _ => {}
    }
    let mut crc = Crc::new();
    crc.update(&bytes);
    crc.sum()
}

fn block_sums(kernel: &Loop, inputs: &[Data], block: usize) -> Value {
    let (mut flags, mut sums) = (Vec::new(), Vec::new());
    for start in (0..inputs[0].len()).step_by(block) {
        let part: Vec<Data> = inputs.iter().map(|d| d.part(start, block)).collect();
        let (f, out) = kernel.plain(&part);
        flags.push(f);
        sums.extend(out.iter().zip(&kernel.dtypes).map(|(d, t)| check_sum(d, t)));
    }
    Value::Tuple(vec![NdArray::from_vec(flags).into(), NdArray::from_vec(sums).into()])
}

#[test]
fn many_numbers() {
    golden!("arith_blocks").run(|case| {
        let dtype = case.arg(0).dtype();
        let (kind, name) = case.op().split_once(' ').unwrap();
        let kernel = Loop::new(name, &dtype);
        if kind == "halves" {
            let every = (0..=u16::MAX).flat_map(u16::to_ne_bytes).collect();
            return Ok(block_sums(&kernel, &[Data { bytes: every, size: 2 }], 256));
        }
        let num = dtype.num();
        if kind == "flags" {
            let count = 1 << 13;
            let inputs: Vec<Data> =
                (0..kernel.ufunc.nin()).map(|k| numbers(num, 10 * k as u64 + 1, count)).collect();
            let one = |i| inputs.iter().map(|d| d.part(i, 1)).collect::<Vec<_>>();
            let flags: Vec<u8> = (0..count).map(|i| kernel.plain(&one(i)).0).collect();
            return Ok(NdArray::from_vec(flags).into());
        }
        let inputs: Vec<Data> =
            (0..kernel.ufunc.nin()).map(|k| numbers(num, 10 * k as u64 + 1, COUNT)).collect();
        Ok(block_sums(&kernel, &inputs, BLOCK))
    });
}

/// Small enough for Miri: kernels stay within their operands, wherever these are.
#[test]
fn memory() {
    let names = "absolute conjugate negative positive reciprocal sign square _ones_like divide \
                 floor_divide remainder divmod";
    // One type for every version of the code.
    stay_in_memory(names, if cfg!(miri) { "hleF" } else { "bBhHiIlLefdFD" });
}

/// The same for products of complex numbers, whose two sizes have loops of their own.
#[test]
fn memory_of_products() {
    stay_in_memory("multiply", "FD");
}

fn stay_in_memory(names: &str, types: &str) {
    for name in names.split_whitespace() {
        for row in ufunc(name).types() {
            let (inputs, _) = row.split_once("->").unwrap();
            let c = inputs.chars().next().unwrap();
            if !types.contains(c) || inputs.chars().any(|x| x != c) {
                continue;
            }
            let dtype = DType::from_text(&c.to_string(), false).unwrap();
            let kernel = Loop::new(name, &dtype);
            for n in if cfg!(miri) { vec![0, 34] } else { vec![0, 3, 34, 100] } {
                let inputs: Vec<Data> =
                    (0..kernel.ufunc.nin()).map(|k| numbers(dtype.num(), k as u64, n)).collect();
                let nargs = kernel.ufunc.nargs();
                for steps in [vec![1; nargs], vec![-2; nargs]] {
                    kernel.run(&inputs, &steps, 1);
                }
                if n > 0 && kernel.in_place_possible(&inputs) {
                    kernel.run_in_place(&inputs, &vec![1; inputs.len()], 0);
                }
                if n > 0 && inputs.len() == 2 {
                    let row = inputs[1].part(0, 1).repeat(n);
                    let mut steps = vec![1; nargs];
                    steps[1] = 0;
                    kernel.run(&[inputs[0].clone(), row.clone()], &steps, 0);
                    steps.swap(0, 1);
                    kernel.run(&[row, inputs[0].clone()], &steps, 0);
                }
            }
        }
    }
}
