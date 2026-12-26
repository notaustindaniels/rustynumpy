//! The loops themselves, called by hand: every record of numbers is replayed in many memory
//! layouts and lengths, whose results must not differ.

use rustynumpy_core::dtype::DType;
use rustynumpy_core::element::f16;
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{DTypeArg, ResolveOpts, ResolvedLoop, UFunc};
use rustynumpy_math::fpe;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Ulp, Value};

use super::{libm_ulps, ufunc};

/// Numbers of one type, as bytes.
struct Numbers {
    code: String,
    size: usize,
    bytes: Vec<u8>,
}

impl Numbers {
    fn read(v: &Value) -> Numbers {
        let code = raw::code(v).to_owned();
        let data = v.as_str().unwrap().split_once(':').unwrap().1;
        Numbers { size: code[1..].parse().unwrap(), code, bytes: raw::base64(data) }
    }
    fn len(&self) -> usize {
        self.bytes.len() / self.size
    }
    fn get(&self, i: usize) -> &[u8] {
        &self.bytes[i * self.size..][..self.size]
    }
    fn dtype(&self) -> DType {
        self.code.parse().unwrap()
    }
}

/// Are these the same numbers of type `code`? All NaNs are.
fn same(code: &str, a: &[u8], b: &[u8]) -> bool {
    if a == b || !code.starts_with(['f', 'c']) {
        return a == b;
    }
    let part = a.len() / if code.starts_with('c') { 2 } else { 1 };
    a.chunks(part).zip(b.chunks(part)).all(|(a, b)| {
        let ulps = match part {
            2 => f16::from_ne_bytes(a.try_into().unwrap())
                .ulps(f16::from_ne_bytes(b.try_into().unwrap())),
            4 => f32::from_ne_bytes(a.try_into().unwrap())
                .ulps(f32::from_ne_bytes(b.try_into().unwrap())),
            _ => f64::from_ne_bytes(a.try_into().unwrap())
                .ulps(f64::from_ne_bytes(b.try_into().unwrap())),
        };
        ulps <= libm_ulps()
    })
}

fn resolve(ufunc: &'static UFunc, inputs: &[&Numbers]) -> ResolvedLoop<'static> {
    let mut dtypes: Vec<DTypeArg> = inputs.iter().map(|x| x.dtype().into()).collect();
    dtypes.push(DTypeArg::Missing);
    ufunc.resolve_loop(&dtypes, &ResolveOpts::default()).unwrap()
}

/// Distance of the elements of each operand in elements, bytes that they are out of
/// alignment, and the input whose memory takes the result.
struct Layout {
    steps: [isize; 3],
    offset: usize,
    in_place: Option<usize>,
}

const LAYOUTS: &[Layout] = &{
    const fn l(steps: [isize; 3], offset: usize, in_place: Option<usize>) -> Layout {
        Layout { steps, offset, in_place }
    }
    [
        l([1, 1, 1], 0, None),
        l([1, 1, 1], 1, None),
        l([2, 1, 1], 0, None),
        l([1, 3, 1], 0, None),
        l([1, 1, 2], 0, None),
        l([-1, 1, 1], 0, None),
        l([1, -2, -1], 0, None),
        l([-1, -1, -1], 1, None),
        l([1, 1, 1], 0, Some(0)),
        l([1, 1, 1], 0, Some(1)),
        l([2, 1, 2], 0, Some(0)),
        l([1, -1, -1], 0, Some(1)),
    ]
};

/// What is in the gaps between elements, and in outputs before the call.
const FILL: u8 = 0xA5;

/// Memory for `n` elements at a distance of `step` elements.
struct Memory {
    bytes: Vec<u8>,
    first: usize,
    step: isize,
}

impl Memory {
    fn new(size: usize, n: usize, step: isize, offset: usize) -> Memory {
        let reach = n.saturating_sub(1) * step.unsigned_abs() * size;
        // Allocations are aligned to 8 bytes at least, as those of `f64` are.
        let bytes = vec![FILL; reach + size + offset + 32];
        let align = bytes.as_ptr().align_offset(16) + offset;
        let first = align + if step < 0 { reach } else { 0 };
        Memory { bytes, first, step: step * size as isize }
    }
    fn at(&self, i: usize) -> usize {
        self.first.wrapping_add_signed(i as isize * self.step)
    }
    fn fill(mut self, x: &Numbers, n: usize) -> Memory {
        for i in 0..n {
            let at = self.at(i);
            self.bytes[at..at + x.size].copy_from_slice(x.get(i));
        }
        self
    }
    fn ptr(&mut self) -> *mut u8 {
        self.bytes[self.first..].as_mut_ptr()
    }
}

/// Run the loop over the first `n` elements. Returns the results, the floating point errors,
/// and whether the bytes between the results are untouched. `None` if the layout is not
/// possible for these operands.
fn run(
    f: &ResolvedLoop,
    inputs: &[&Numbers],
    size: usize,
    n: usize,
    layout: &Layout,
) -> Option<(Vec<u8>, u8, bool)> {
    let total = inputs.iter().map(|x| x.len()).max().unwrap();
    let repeated = |i: usize| inputs[i].len() == 1 && total > 1;
    if let Some(i) = layout.in_place
        && (i >= inputs.len() || repeated(i) || inputs[i].size != size)
    {
        return None;
    }
    let mut memory: Vec<Memory> = (inputs.iter().enumerate())
        .map(|(i, x)| match repeated(i) {
            true => Memory::new(x.size, 1, 0, layout.offset).fill(x, 1),
            false => Memory::new(x.size, n, layout.steps[i], layout.offset).fill(x, n),
        })
        .collect();
    let out = layout.in_place.unwrap_or_else(|| {
        memory.push(Memory::new(size, n, layout.steps[2], layout.offset));
        memory.len() - 1
    });
    let mut args: Vec<*mut u8> = memory.iter_mut().map(Memory::ptr).collect();
    let mut steps: Vec<isize> = memory.iter().map(|m| m.step).collect();
    if layout.in_place.is_some() {
        args.push(args[out]);
        steps.push(steps[out]);
    }
    fpe::clear();
    // SAFETY: all operands have memory for `n` elements.
    unsafe { f.call(&args, &[n], &steps) }.unwrap();
    let flags = fpe::take().bits();
    let out = &mut memory[out];
    let mut results = Vec::new();
    for i in 0..n {
        let at = out.at(i);
        results.extend_from_slice(&out.bytes[at..at + size]);
        out.bytes[at..at + size].fill(FILL);
    }
    Some((results, flags, out.bytes.iter().all(|b| *b == FILL)))
}

/// One element at a time, as from arrays of one element, with the errors of each.
fn check_each(c: &mut Checker, record: &Value, f: &ResolvedLoop, x: &Numbers, y: &Numbers) {
    let want = Numbers::read(&record["out"]);
    let flags = raw::vec::<u8>(&record["each_flags"]);
    let repeated = y.len() == 1 && x.len() > 1;
    let mut out = vec![0u64; 2];
    for i in 0..x.len() {
        let (a, b) = (x.get(i), y.get(if repeated { 0 } else { i }));
        let mut ab = [[0u64; 2]; 2];
        for (to, from) in ab.iter_mut().zip([a, b]) {
            for (w, bytes) in to.iter_mut().zip(from.chunks(8)) {
                let mut word = [0; 8];
                word[..bytes.len()].copy_from_slice(bytes);
                *w = u64::from_ne_bytes(word);
            }
        }
        let z = x.size as isize;
        let steps = [z, if repeated { 0 } else { z }, z];
        let args = [ab[0].as_mut_ptr().cast(), ab[1].as_mut_ptr().cast(), out.as_mut_ptr().cast()];
        fpe::clear();
        // SAFETY: every operand is one element.
        unsafe { f.call(&args, &[1], &steps) }.unwrap();
        let got = fpe::take().bits();
        // SAFETY: the numbers have no padding.
        let r = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), x.size) };
        let exact_flags = libm_ulps() > 0 || got == flags[i];
        c.check(same(&want.code, r, want.get(i)) && exact_flags, || {
            format!(
                "{} {} {a:?} {b:?} repeated {repeated}: {r:?} with errors {got}, not {:?} with {}",
                record["op"],
                x.code,
                want.get(i),
                flags[i]
            )
        });
    }
}

fn check_layouts(c: &mut Checker, record: &Value, f: &ResolvedLoop, inputs: &[&Numbers]) {
    let want = Numbers::read(&record["out"]);
    let total = want.len();
    let lengths = (0..=20).chain([31, 32, 33, 63, 64, 65, 70]).filter(|n| *n < total);
    for n in lengths.chain([total]) {
        for (l, layout) in LAYOUTS.iter().enumerate() {
            let Some((got, flags, intact)) = run(f, inputs, want.size, n, layout) else {
                continue;
            };
            let bad = (0..n)
                .find(|&i| !same(&want.code, &got[i * want.size..][..want.size], want.get(i)));
            let flags_ok = n < total
                || libm_ulps() > 0
                || record["flags"].as_u64().is_none_or(|want| want == flags as u64);
            c.check(bad.is_none() && intact && flags_ok, || {
                let i = bad.unwrap_or(0);
                format!(
                    "{} {} layout {l} n={n}: element {i} differs: {bad:?}, errors {flags} not {}, \
                     gaps intact: {intact}",
                    record["op"], inputs[0].code, record["flags"]
                )
            });
        }
    }
}

/// `out = reduce(x)`, or `out[i] = reduce(x[..=i])`, by a loop that is called like NumPy does.
fn reduce(f: &ResolvedLoop, x: &Numbers, step: isize, accumulate: bool) -> Result<Vec<u8>> {
    let (n, z) = (x.len(), x.size);
    let mut input = Memory::new(z, n, step, 0).fill(x, n);
    let mut out = vec![FILL; if accumulate { n * z } else { z }];
    out[..z].copy_from_slice(x.get(0));
    if n > 1 {
        let o = out.as_mut_ptr();
        let second = input.ptr().wrapping_offset(input.step);
        let move_out = if accumulate { z } else { 0 };
        let args = [o, second, o.wrapping_add(move_out)];
        let steps = [move_out as isize, input.step, move_out as isize];
        // SAFETY: the input has `n - 1` elements after the first, and so has the output if
        // it moves.
        unsafe { f.call(&args, &[n - 1], &steps)? };
    }
    Ok(out)
}

fn check_reduction(c: &mut Checker, record: &Value) {
    let x = Numbers::read(&record["reduce"]);
    let op = record["op"].as_str().unwrap();
    let f = resolve(ufunc(op), &[&x, &x]);
    for step in [1, 2, -1] {
        if let Some(message) = record["error"].as_str() {
            for accumulate in [false, true] {
                let got = reduce(&f, &x, step, accumulate).map_err(|e| e.message().to_string());
                let ok = got.as_ref().is_err_and(|e| e == message);
                c.check(ok, || format!("{op} {} should fail: {got:?}", x.code));
            }
            continue;
        }
        for (key, accumulate) in [("out", false), ("accumulate", true)] {
            let want = Numbers::read(&record[key]);
            let got = reduce(&f, &x, step, accumulate).unwrap();
            let bad = (0..want.len())
                .find(|&i| !same(&want.code, &got[i * want.size..][..want.size], want.get(i)));
            c.check(bad.is_none(), || {
                format!("{op} {} {key} of {} step {step}: element {bad:?}", x.code, x.len())
            });
        }
    }
}

fn check_all_pairs(c: &mut Checker, record: &Value, code: &str) {
    let all: Vec<u8> = match code {
        "i1" => (i8::MIN..=i8::MAX).map(|x| x as u8).collect(),
        _ => (0..=u8::MAX).collect(),
    };
    let op = record["op"].as_str().unwrap();
    let positive = |y: &&u8| code == "u1" || op != "power" || **y < 128;
    let second: Vec<u8> = all.iter().filter(positive).copied().collect();
    let numbers = |bytes| Numbers { code: code.to_owned(), size: 1, bytes };
    let x = numbers(all.iter().flat_map(|x| vec![*x; second.len()]).collect());
    let y = numbers(second.repeat(256));
    let f = resolve(ufunc(op), &[&x, &y]);
    let (out, _, _) = run(&f, &[&x, &y], 1, x.len(), &LAYOUTS[0]).unwrap();
    let mut crc = flate2::Crc::new();
    crc.update(&out);
    c.check(record["crc"] == crc.sum(), || format!("{op} of all pairs of {code}"));
    // A scalar operand on either side gives the same.
    for (i, value) in all.iter().enumerate() {
        let row = i * second.len()..(i + 1) * second.len();
        let (a, b) = (numbers(vec![*value]), numbers(second.clone()));
        let (got, _, _) = run(&f, &[&a, &b], 1, second.len(), &LAYOUTS[0]).unwrap();
        c.check(got == out[row], || format!("{op} {code} {value} with all"));
    }
    for (j, value) in second.iter().enumerate() {
        let (a, b) = (numbers(all.clone()), numbers(vec![*value]));
        let (got, _, _) = run(&f, &[&a, &b], 1, 256, &LAYOUTS[0]).unwrap();
        let ok = got.iter().enumerate().all(|(i, r)| *r == out[i * second.len() + j]);
        c.check(ok, || format!("{op} {code} all with {value}"));
    }
}

#[test]
fn loops_in_all_layouts() {
    let mut c = Checker::new("arith_ext_kernels");
    for record in &golden_records!("arith_ext_kernels") {
        if !record["reduce"].is_null() {
            check_reduction(&mut c, record);
            continue;
        } else if let Some(code) = record["all_pairs_of"].as_str() {
            check_all_pairs(&mut c, record, code);
            continue;
        }
        let x = Numbers::read(&record["x"]);
        let y = (!record["y"].is_null()).then(|| Numbers::read(&record["y"]));
        let inputs: Vec<&Numbers> = [Some(&x), y.as_ref()].into_iter().flatten().collect();
        let f = resolve(ufunc(record["op"].as_str().unwrap()), &inputs);
        if !record["each_flags"].is_null() {
            check_each(&mut c, record, &f, &x, y.as_ref().unwrap());
        }
        check_layouts(&mut c, record, &f, &inputs);
    }
    c.finish();
}
