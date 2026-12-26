//! The loops of the ufuncs.

use rustynumpy_core::args::Order;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::operand::Operand;
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use super::{api, call, reductions, ufunc};

/// `x[start::step][:n]`, or `None` if there are fewer elements.
pub fn view(x: &NdArray, start: usize, step: isize, n: usize) -> Option<NdArray> {
    if n > 0 && !(0..x.size() as isize).contains(&(start as isize + (n as isize - 1) * step)) {
        return None;
    }
    let size = x.itemsize() as isize;
    let offset = if n == 0 { 0 } else { start as isize * size };
    Some(
        x.view_layout(offset, [n].into_iter().collect(), [step * size].into_iter().collect())
            .unwrap(),
    )
}

/// `views(x, n)[i]` of the generator.
fn select(x: &NdArray, n: usize, i: usize) -> Option<NdArray> {
    let last = x.size() - 1;
    match i {
        0 => view(x, 0, 1, n),
        1 => view(x, 0, 2, n),
        2 => view(x, last, -1, n),
        3 => view(x, last, -3, n),
        _ => {
            let offset = n % x.size() * x.itemsize();
            Some(x.view_layout(offset as isize, Default::default(), Default::default()).unwrap())
        }
    }
}
const SWEEP: [(usize, usize); 7] = [(0, 0), (1, 0), (0, 2), (3, 1), (4, 0), (0, 4), (1, 4)];

/// All elements of the arrays in one array.
pub fn concatenated(results: &[NdArray]) -> Value {
    let bytes: Vec<u8> = results.iter().flat_map(|r| r.tobytes(Order::C).unwrap()).collect();
    NdArray::from_vec(bytes).view_dtype(results[0].dtype()).unwrap().into()
}

fn sweep(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let args: Vec<NdArray> = case.args().into_iter().map(Arg::array).collect();
    let mut results = Vec::new();
    for n in 0..=args[0].size() {
        for (first, other) in SWEEP {
            let selected = args.iter().enumerate();
            let selected: Option<Vec<Operand>> = selected
                .map(|(k, x)| select(x, n, if k == 0 { first } else { other }).map(Operand::from))
                .collect();
            if let Some(args) = selected {
                results.push(ufunc.call_with(&args, &Default::default())?.remove(0));
            }
        }
    }
    Ok(concatenated(&results))
}

fn in_place(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let args: Vec<NdArray> = case.args().into_iter().map(Arg::array).collect();
    let mut results = Vec::new();
    for n in 0..=args[0].size() {
        for target in 0..2 {
            let mut inputs: Vec<NdArray> = args.iter().map(|x| view(x, 0, 1, n).unwrap()).collect();
            inputs[target] = inputs[target].copy()?;
            let out = inputs[target].clone();
            let inputs: Vec<Operand> = inputs.into_iter().map(Operand::from).collect();
            let opts = rustynumpy_core::ufunc::UFuncOpts {
                out: [Some(out)].into_iter().collect(),
                ..Default::default()
            };
            results.push(ufunc.call_with(&inputs, &opts)?.remove(0));
        }
    }
    Ok(concatenated(&results))
}

fn replay(case: &Case) -> Result<Value> {
    let (how, name) = case.op().rsplit_once(' ').unwrap_or(("", case.op()));
    let Some(ufunc) = ufunc(name) else { return unknown(case.op()) };
    match how {
        "" => call(ufunc, case),
        "sweep" => sweep(ufunc, case),
        "in place" => in_place(ufunc, case),
        _ => unknown(case.op()),
    }
}

#[test]
fn comparisons_and_logical_functions() {
    golden!("compare_loops").layout_if(|case| !case.op().contains(' ')).run(replay);
}

#[test]
fn extrema_and_clip() {
    golden!("compare_extrema").layout_if(|case| !case.op().contains(' ')).run(replay);
}

/// Op names of ufuncs are `<ufunc> <buffer size> <errstate>` or `reduce <ufunc>` and
/// `accumulate <ufunc>`.
#[test]
fn random_calls() {
    golden!("compare_random").layout().run(|case| {
        let words: Vec<&str> = case.op().split(' ').collect();
        let (name, bufsize, mode) = match words[..] {
            [how @ ("reduce" | "accumulate"), name] => {
                let Some(ufunc) = ufunc(name) else { return unknown(case.op()) };
                let run = if how == "reduce" { reductions::reduce } else { reductions::accumulate };
                return Ok(run(ufunc, &case.arg(0).array())?.into());
            }
            [name, bufsize, mode] => (name, bufsize, mode),
            _ => return api::replay(case.op(), case),
        };
        let mode = match mode {
            "warn" => ErrMode::Warn,
            "raise" => ErrMode::Raise,
            _ => ErrMode::Ignore,
        };
        let state = ErrState { bufsize: bufsize.parse().unwrap(), ..errstate::current()? };
        let Some(ufunc) = ufunc(name) else { return unknown(case.op()) };
        errstate::with(state.with_mode(errstate::ALL, mode), || call(ufunc, case))
    });
}
