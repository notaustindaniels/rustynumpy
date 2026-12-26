//! The layout of the operands has no influence on the results. The generator of the golden
//! files checks the same for NumPy.

use rustynumpy_core::Operand;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_math::fpe::FpFlags;

use super::ufunc;
use super::values::{canonical, inputs};

const NAMES: &str = "arccos arccosh arcsin arcsinh arctan arctan2 arctanh cbrt ceil copysign cos \
    cosh deg2rad degrees exp exp2 expm1 fabs floor fmod frexp heaviside hypot isfinite isinf isnan \
    ldexp log log10 log1p log2 logaddexp logaddexp2 modf nextafter rad2deg radians rint signbit \
    sin sinh spacing sqrt tan tanh trunc _arg real imag";

/// The ufuncs of this package. For Miri one for every kind of loop.
fn ufuncs() -> Vec<&'static UFunc> {
    let names = match cfg!(miri) {
        true => "exp floor isnan ldexp modf imag",
        false => NAMES,
    };
    names.split_whitespace().map(ufunc).collect()
}

/// Rows for numbers.
fn rows(f: &UFunc) -> Vec<String> {
    let mut rows = f.types();
    if rows.is_empty() {
        rows = ["F->f", "D->d", "G->g"].map(String::from).to_vec();
    }
    rows.retain(|row| !row.contains(['O', 'm', 'M']));
    if cfg!(miri) {
        rows.retain(|row| row.starts_with(['f', 'F', '?']));
    }
    rows
}

/// Distance of the elements in elements, and of the first one from an aligned address in bytes.
const LAYOUTS: [(isize, usize); 7] = [(1, 0), (2, 0), (-1, 0), (1, 1), (3, 1), (-2, 3), (7, 0)];

/// Memory with room for `n` elements in this layout, and the view.
fn room(like: &NdArray, n: usize, (step, offset): (isize, usize)) -> NdArray {
    let size = like.itemsize();
    let memory = NdArray::zeros([n * step.unsigned_abs() + 1], like.dtype()).unwrap();
    let first = if step < 0 { (n.max(1) - 1) * step.unsigned_abs() * size } else { 0 };
    let offset = if n == 0 { 0 } else { (first + offset % size) as isize };
    memory.view_layout(offset, one(n), one(step * size as isize)).unwrap()
}

/// The first `n` elements in this layout.
fn arrange(a: &NdArray, n: usize, layout: (isize, usize)) -> NdArray {
    let out = room(a, n, layout);
    let source = a.view_layout(0, one(n), one(a.itemsize() as isize)).unwrap();
    out.assign(&source).unwrap();
    out
}

/// Shape or strides of a one-dimensional array.
pub fn one<T, C: FromIterator<T>>(x: T) -> C {
    [x].into_iter().collect()
}

fn number(t: char, kind: &str, seed: u64, n: usize) -> NdArray {
    match t {
        'g' => inputs('d', kind, seed, n).with_dtype(TypeNum::LongDouble.into()),
        'G' => inputs('D', kind, seed, n).with_dtype(TypeNum::CLongDouble.into()),
        _ => inputs(t, kind, seed, n),
    }
}

type Results = (Vec<Vec<u8>>, FpFlags);

/// Miri adds random errors to the results of the C library, so it only looks at memory.
fn same(a: &Results, b: &Results) -> bool {
    cfg!(miri) || a == b
}

fn run(f: &UFunc, row: &str, args: &[NdArray], out: Vec<Option<NdArray>>) -> Results {
    let args: Vec<Operand> = args.iter().map(Operand::from).collect();
    let opts = UFuncOpts {
        signature: f.signature_from_str(row).unwrap(),
        out: out.into_iter().collect(),
        ..Default::default()
    };
    let (results, flags) = f.call_status(&args, &opts).unwrap();
    (results.iter().map(canonical).collect(), flags)
}

#[test]
fn layout_does_not_matter() {
    let sizes: Vec<usize> =
        if cfg!(miri) { vec![3] } else { (0..=20).chain(31..=35).chain(63..=70).collect() };
    for f in ufuncs() {
        for row in rows(f) {
            let (ins, _) = row.split_once("->").unwrap();
            for &n in &sizes {
                let kind = if n % 2 == 0 { "near" } else { "bits" };
                let seeds = 7 + n as u64..;
                let args: Vec<_> = ins
                    .chars()
                    .zip(seeds)
                    .map(|(t, seed)| number(t, kind, seed, n.max(1)))
                    .collect();
                let plain: Vec<_> = args.iter().map(|a| arrange(a, n, LAYOUTS[0])).collect();
                let expected = run(f, &row, &plain, vec![]);
                let outputs = f.call_with(
                    &plain.iter().map(Operand::from).collect::<Vec<_>>(),
                    &UFuncOpts {
                        signature: f.signature_from_str(&row).unwrap(),
                        ..Default::default()
                    },
                );
                let outputs = outputs.unwrap();
                for (i, &layout) in LAYOUTS.iter().enumerate() {
                    for other in if cfg!(miri) { i + 3..i + 4 } else { i..i + 4 } {
                        let other = LAYOUTS[other % LAYOUTS.len()];
                        let args: Vec<_> = args
                            .iter()
                            .zip([layout, other])
                            .map(|(a, layout)| arrange(a, n, layout))
                            .collect();
                        let out = |(o, layout)| Some(room(o, n, layout));
                        let out = outputs.iter().zip([other, layout]).map(out).collect();
                        let found = run(f, &row, &args, out);
                        assert!(
                            same(&found, &expected),
                            "{} {row}: {n} elements {layout:?} {other:?}",
                            f.name()
                        );
                    }
                }
                for (k, x) in plain.iter().enumerate() {
                    if outputs.len() == 1 && x.dtype() == outputs[0].dtype() {
                        let args: Vec<_> = plain.iter().map(|a| a.copy().unwrap()).collect();
                        let out = vec![Some(args[k].clone())];
                        let found = run(f, &row, &args, out);
                        assert!(
                            same(&found, &expected),
                            "{} {row}: {n} elements in place",
                            f.name()
                        );
                    }
                }
            }
        }
    }
}

/// The scalar operand of a loop has stride 0.
#[test]
fn scalar_operands() {
    let n = if cfg!(miri) { 5 } else { 70 };
    for f in ufuncs() {
        if f.nin() != 2 {
            continue;
        }
        for row in rows(f) {
            let (ins, _) = row.split_once("->").unwrap();
            let args: Vec<_> =
                ins.chars().zip(3..).map(|(t, seed)| number(t, "near", seed, n)).collect();
            for k in 0..2 {
                let first = args[k].view_layout(0, one(1), one(0)).unwrap();
                let repeated = args[k].view_layout(0, one(n), one(0)).unwrap();
                let mut left = args.clone();
                left[k] = first;
                let mut right = args.clone();
                right[k] = repeated.copy().unwrap();
                let (left, right) = (run(f, &row, &left, vec![]), run(f, &row, &right, vec![]));
                assert!(same(&left, &right), "{} {row}", f.name());
            }
        }
    }
}
