//! Measurements, not a test:
//! `cargo test --profile fastrel -p rustynumpy-core --test arith speed -- --ignored --nocapture`

use std::time::{Duration, Instant};

use rustynumpy_core::element::f16;
use rustynumpy_core::operand::Operand;
use rustynumpy_core::ufunc::{UFuncOpts, table};
use rustynumpy_core::{DType, NdArray};

/// `n` numbers from 1 to 100 of this type, integers or multiples of 1/128, and one more.
fn numbers(dtype: &DType, n: usize, seed: usize) -> NdArray {
    let raw = (0..n).map(|i| (i.wrapping_mul(7919) + seed) * 10_007 % 12_671 + 128);
    macro_rules! make {
        ($t:ident, $unit:expr) => {
            NdArray::from_vec(raw.map(|x| $t::from((x / $unit) as u8)).collect::<Vec<$t>>())
        };
        ($f:expr) => {
            NdArray::from_vec(raw.map(|x| $f(x as f32 / 128.0)).collect::<Vec<_>>())
        };
    }
    match dtype.char() {
        'B' => make!(u8, 128),
        'b' => make!(|x| x as i8),
        'h' => make!(i16, 128),
        'i' => make!(i32, 128),
        'I' => make!(u32, 128),
        'l' => make!(i64, 128),
        'L' => make!(u64, 128),
        'e' => make!(f16::from_f32),
        'f' => make!(|x| x),
        'd' => make!(|x| x as f64),
        'F' => make!(|x| num_complex::Complex32::new(x, x + 1.0)),
        'D' => make!(|x| num_complex::Complex64::new(x as f64, x as f64 + 1.0)),
        other => panic!("no numbers for {other}"),
    }
}

/// Best time of one call in ns.
fn time(mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    while begin.elapsed() < Duration::from_millis(12) {
        let start = Instant::now();
        let mut calls = 0;
        while calls < 8 && start.elapsed() < Duration::from_millis(2) {
            f();
            calls += 1;
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / calls as f64);
    }
    best
}

#[test]
#[ignore = "measures time and needs an optimised build"]
fn speed() {
    let names = "multiply absolute conjugate negative positive reciprocal sign square divide \
                 floor_divide remainder divmod";
    for name in names.split_whitespace() {
        let ufunc = table::ALL.iter().find(|u| u.name() == name).unwrap();
        for row in ufunc.types() {
            let (inputs, output) = row.split_once("->").unwrap();
            let c = inputs.chars().next().unwrap();
            let same = inputs.chars().all(|x| x == c);
            if !same || !"BbhiIlLefdFD".contains(c) {
                continue;
            }
            let dtype = DType::from_text(&c.to_string(), false).unwrap();
            for n in [1000, 1_000_000] {
                let (a, b) = (numbers(&dtype, n, 1), numbers(&dtype, n, 5));
                let seven = numbers(&dtype, 1, 768).reshape(&[] as &[usize]).unwrap();
                let layouts: Vec<(&str, Vec<&NdArray>)> = match inputs.len() {
                    1 => vec![("v", vec![&a])],
                    _ => vec![
                        ("vv", vec![&a, &b]),
                        ("vs", vec![&a, &seven]),
                        ("sv", vec![&seven, &b]),
                    ],
                };
                for (layout, args) in layouts {
                    let args: Vec<Operand> = args.into_iter().map(|a| a.clone().into()).collect();
                    let out = output.chars().map(|c| {
                        let dtype = DType::from_text(&c.to_string(), false).unwrap();
                        Some(NdArray::zeros([n], &dtype).unwrap())
                    });
                    let opts = UFuncOpts { out: out.collect(), ..Default::default() };
                    let ns = time(|| drop(ufunc.call_with(&args, &opts).unwrap()));
                    println!("SPEED {name} {c} {n} {layout} {ns:.1}");
                }
            }
        }
    }
}
