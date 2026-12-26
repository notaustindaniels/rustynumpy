//! Runs the loops of the `umath` module on the cases in `data/gufuncs.txt`, whose
//! results were computed by NumPy.

use rnp_linalg::blas::{SimdLevel, set_simd_level};
use rnp_linalg::umath::{GUFUNCS, Gufunc, Loop};
use rnp_math::fpstatus::{self, FpFlags};
use std::sync::{Mutex, PoisonError};

const CASES: &str = include_str!("data/gufuncs.txt");

/// An array operand with elements of one of NumPy's types, aligned to 16 bytes.
struct Array {
    kind: u8,
    words: Vec<[u64; 2]>,
    /// Bytes from the start of the buffer to the first element.
    offset: isize,
    outer: isize,
    core: Vec<isize>,
    shape: Vec<usize>,
}

fn size_of_kind(kind: u8) -> usize {
    match kind {
        b'f' | b'i' => 4,
        b'd' | b'F' => 8,
        b'D' => 16,
        _ => panic!("unknown type {}", kind as char),
    }
}

/// How operands are laid out: for the k-th of `COUNT` ones, whether each dimension
/// is reversed, whether columns are contiguous, and how much padding there is.
#[derive(Clone, Copy)]
struct Style {
    reversed: bool,
    fortran: bool,
    padding: usize,
}

impl Array {
    /// `count` matrices, all elements of which are zero.
    fn new(kind: u8, count: usize, shape: &[usize], style: Style) -> Array {
        let size = size_of_kind(kind) as isize;
        let mut core = vec![0; shape.len()];
        let mut step = size * (1 + style.padding as isize);
        let mut place = |d: usize| {
            core[d] = step;
            step *= (shape[d] + style.padding).max(1) as isize;
        };
        if style.fortran {
            (0..shape.len()).for_each(&mut place);
        } else {
            (0..shape.len()).rev().for_each(&mut place);
        }
        let mut outer = step;
        let total = outer * count.max(1) as isize;
        let mut offset = 0;
        if style.reversed {
            for (step, &n) in core.iter_mut().zip(shape) {
                offset += *step * n.saturating_sub(1) as isize;
                *step = -*step;
            }
            offset += outer * count.saturating_sub(1) as isize;
            outer = -outer;
        }
        Array {
            kind,
            words: vec![[0; 2]; total as usize / 16 + 1],
            offset,
            outer,
            core,
            shape: shape.to_vec(),
        }
    }

    fn start(&mut self) -> *mut u8 {
        (self.words.as_mut_ptr() as *mut u8).wrapping_offset(self.offset)
    }

    /// Byte offsets of the elements of one matrix, in C order.
    fn elements(&self, index: usize) -> Vec<isize> {
        let mut all = vec![self.offset + index as isize * self.outer];
        for (&n, &step) in self.shape.iter().zip(&self.core) {
            all = all
                .iter()
                .flat_map(|&at| (0..n as isize).map(move |i| at + i * step))
                .collect();
        }
        all
    }

    fn fill(&mut self, index: usize, values: &[&str]) {
        let parts = 1 + (self.kind == b'F' || self.kind == b'D') as usize;
        let elements = self.elements(index);
        assert_eq!(elements.len() * parts, values.len());
        let kind = self.kind;
        let base = self.words.as_mut_ptr() as *mut u8;
        for (value, i) in values.iter().zip(0..) {
            let at = base.wrapping_offset(elements[i / parts]);
            // SAFETY: the element is inside the buffer.
            unsafe {
                match kind {
                    b'f' | b'F' => *(at as *mut f32).add(i % parts) = value.parse().unwrap(),
                    b'd' | b'D' => *(at as *mut f64).add(i % parts) = value.parse().unwrap(),
                    _ => *(at as *mut i32) = value.parse().unwrap(),
                }
            }
        }
    }

    /// The elements of one matrix as numbers in C order, complex ones as pairs.
    fn values(&self, index: usize) -> Vec<f64> {
        let base = self.words.as_ptr() as *const u8;
        let mut out = Vec::new();
        for offset in self.elements(index) {
            let at = base.wrapping_offset(offset);
            // SAFETY: the element is inside the buffer.
            unsafe {
                match self.kind {
                    b'f' => out.push(*(at as *const f32) as f64),
                    b'd' => out.push(*(at as *const f64)),
                    b'F' => out.extend([0, 1].map(|p| *(at as *const f32).add(p) as f64)),
                    b'D' => out.extend([0, 1].map(|p| *(at as *const f64).add(p))),
                    _ => out.push(*(at as *const i32) as f64),
                }
            }
        }
        out
    }
}

/// One case of the file.
struct Case<'a> {
    title: &'a str,
    ufunc: &'static Gufunc,
    types: &'static str,
    run: Loop,
    dims: Vec<isize>,
    inputs: Vec<Vec<&'a str>>,
    /// What the first input should be afterwards.
    in_place: Option<(f64, Vec<&'a str>)>,
    outputs: Vec<(f64, Vec<&'a str>)>,
    flags: FpFlags,
}

fn cases() -> Vec<Case<'static>> {
    let mut cases: Vec<Case> = Vec::new();
    for line in CASES.lines() {
        let mut words = line.split(' ');
        let mark = words.next().unwrap();
        let mut result = || {
            let tolerance = words.next().unwrap().parse().unwrap();
            (tolerance, words.clone().collect::<Vec<_>>())
        };
        match mark {
            ">" => cases.last_mut().unwrap().inputs.push(words.collect()),
            "=" => cases.last_mut().unwrap().in_place = Some(result()),
            "<" => {
                let result = result();
                cases.last_mut().unwrap().outputs.push(result);
            }
            "!" => {
                for word in words {
                    cases.last_mut().unwrap().flags |= match word {
                        "invalid" => FpFlags::INVALID,
                        "overflow" => FpFlags::OVERFLOW,
                        _ => panic!("unknown exception {word}"),
                    };
                }
            }
            name => {
                let ufunc = GUFUNCS.iter().find(|g| g.name == name).unwrap();
                let types = words.next().unwrap();
                let typed = ufunc.loops.iter().find(|l| l.types == types).unwrap();
                cases.push(Case {
                    title: line,
                    ufunc,
                    types: typed.types,
                    run: typed.run,
                    dims: words.map(|w| w.parse().unwrap()).collect(),
                    inputs: Vec::new(),
                    in_place: None,
                    outputs: Vec::new(),
                    flags: FpFlags::NONE,
                });
            }
        }
    }
    cases
}

/// Sizes of the core dimensions of each operand.
fn shapes(signature: &str, dims: &[isize]) -> Vec<Vec<usize>> {
    let mut names: Vec<String> = Vec::new();
    let mut shapes = Vec::new();
    for operand in signature.split('(').skip(1) {
        let operand = operand.split(')').next().unwrap().replace(' ', "");
        let mut shape = Vec::new();
        for name in operand.split(',').filter(|name| !name.is_empty()) {
            let index = names.iter().position(|n| n == name).unwrap_or_else(|| {
                names.push(name.to_string());
                names.len() - 1
            });
            shape.push(dims[index] as usize);
        }
        shapes.push(shape);
    }
    assert_eq!(names.len(), dims.len(), "{signature}");
    shapes
}

/// Runs the loop on `count` copies of a case. Returns all operands and the exceptions.
fn run(case: &Case, count: usize, style: impl Fn(usize) -> Style) -> (Vec<Array>, FpFlags) {
    let shapes = shapes(case.ufunc.signature, &case.dims);
    let mut operands: Vec<Array> = shapes
        .iter()
        .zip(case.types.bytes())
        .enumerate()
        .map(|(k, (shape, kind))| Array::new(kind, count, shape, style(k)))
        .collect();
    for (operand, values) in operands.iter_mut().zip(&case.inputs) {
        for index in 0..count {
            operand.fill(index, values);
        }
    }
    let args: Vec<*mut u8> = operands.iter_mut().map(Array::start).collect();
    let mut dims = vec![count as isize];
    dims.extend(&case.dims);
    let mut steps: Vec<isize> = operands.iter().map(|x| x.outer).collect();
    steps.extend(operands.iter().flat_map(|x| &x.core));
    fpstatus::clear();
    // SAFETY: the operands have the shapes and steps that are passed.
    unsafe { (case.run)(&args, &dims, &steps) };
    (operands, fpstatus::take())
}

/// Describes the first element that differs by more than the tolerance.
fn difference(operand: &Array, tolerance: f64, expected: &[&str]) -> Option<String> {
    let got = operand.values(0);
    assert_eq!(got.len(), expected.len());
    let single = operand.kind == b'f' || operand.kind == b'F';
    got.iter()
        .zip(expected)
        .enumerate()
        .find_map(|(i, (x, y))| {
            let y: f64 = if single {
                y.parse::<f32>().unwrap() as f64
            } else {
                y.parse().unwrap()
            };
            let same = x == &y || x.is_nan() && y.is_nan() || (x - y).abs() <= tolerance;
            (!same).then(|| format!("element {i} is {x} instead of {y}, tolerance {tolerance}"))
        })
}

/// Held by whoever depends on the instruction set, which is a global setting.
static LEVEL: Mutex<()> = Mutex::new(());

const PLAIN: Style = Style {
    reversed: false,
    fortran: false,
    padding: 0,
};

#[test]
fn results_agree_with_numpy() {
    let _guard = LEVEL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut failures = Vec::new();
    for level in [SimdLevel::Portable, SimdLevel::Avx2, SimdLevel::Avx512] {
        set_simd_level(level);
        for case in &cases() {
            let (operands, flags) = run(case, 1, |_| PLAIN);
            let watched = FpFlags::INVALID | FpFlags::OVERFLOW;
            let mut fail = |what| failures.push(format!("{level:?} {}: {what}", case.title));
            if flags.0 & watched.0 != case.flags.0 {
                fail(format!("raised {flags:?} instead of {:?}", case.flags));
            }
            let outputs = &operands[case.ufunc.nin..];
            assert_eq!(outputs.len(), case.outputs.len(), "{}", case.title);
            let in_place = case.in_place.iter().map(|x| (&operands[0], x));
            for (operand, (tolerance, expected)) in
                in_place.chain(outputs.iter().zip(&case.outputs))
            {
                if let Some(what) = difference(operand, *tolerance, expected) {
                    fail(what);
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn layout_does_not_matter() {
    let _guard = LEVEL.lock().unwrap_or_else(PoisonError::into_inner);
    for case in &cases() {
        let (plain, flags) = run(case, 1, |_| PLAIN);
        for variant in 0..3 {
            let style = |k: usize| Style {
                reversed: (k + variant).is_multiple_of(2),
                fortran: (k + variant).is_multiple_of(3),
                padding: (k + variant) % 3,
            };
            let count = 1 + 2 * variant;
            let (operands, others) = run(case, count, style);
            assert_eq!(flags, others, "{}", case.title);
            for (x, y) in plain.iter().zip(&operands) {
                for index in 0..count {
                    let (x, y) = (x.values(0), y.values(index));
                    let same = x.iter().zip(&y).all(|(x, y)| x.to_bits() == y.to_bits());
                    assert!(same, "{} variant {variant}: {x:?} {y:?}", case.title);
                }
            }
        }
    }
}
