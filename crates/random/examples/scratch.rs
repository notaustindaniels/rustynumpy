use rustynumpy_core::NdArray;
use rustynumpy_random::*;
use std::sync::mpsc;
fn run(name: &str, f: impl FnOnce() -> String + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    println!(
        "{name}: {}",
        rx.recv_timeout(std::time::Duration::from_secs(4)).unwrap_or("HANG or panic".into())
    );
}
fn main() {
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    macro_rules! t {
        ($e:expr) => {
            run(stringify!($e), move || {
                let r = default_rng(1).unwrap();
                let r = &r;
                let f: &dyn Fn(&Generator) -> Result<NdArray, rustynumpy_core::Error> = &$e;
                match f(r) {
                    Ok(a) => format!("{:?}", a.to_string()),
                    Err(e) => format!("{:?} {e}", e.kind()),
                }
            })
        };
    }
    t!(|r| r.noncentral_chisquare(1.0, inf, None));
    t!(|r| r.noncentral_chisquare(0.5, inf, None));
    t!(|r| r.noncentral_chisquare(0.5, 1e300, None));
    t!(|r| r.noncentral_chisquare(2.0, inf, None));
    t!(|r| r.noncentral_chisquare(0.5, nan, None));
    t!(|r| r.noncentral_f(0.5, 1.0, inf, None));
    t!(|r| r.negative_binomial(inf, 1.0, None));
    t!(|r| r.negative_binomial(NdArray::from_vec(vec![inf]), 1.0, None));
    t!(|r| r.negative_binomial(1e10, 1.0, None));
    t!(|r| r.zipf(inf, None));
    t!(|r| r.vonmises(nan, 1.0, None));
    t!(|r| r.vonmises(inf, 1.0, None));
    t!(|r| r.vonmises(0.0, inf, None));
    t!(|r| r.vonmises(0.0, nan, None));
    t!(|r| r.wald(inf, inf, None));
    t!(|r| r.wald(nan, nan, None));
    t!(|r| r.gamma(inf, inf, None));
    t!(|r| r.beta(inf, inf, None));
    t!(|r| r.beta(nan, 0.5, None));
    t!(|r| r.beta(5e-324, 0.5, None));
    t!(|r| r.beta(5e-324, 1e-10, None));
    t!(|r| r.standard_t(nan, None));
    t!(|r| r.power(inf, None));
    t!(|r| r.dirichlet(NdArray::from_vec(vec![1e-6, -0.0, 1e-4]), None));
    t!(|r| r.dirichlet(NdArray::from_vec(vec![-0.0, 1e-4]), None));
    t!(|r| r.dirichlet(NdArray::from_vec(vec![1e-4, -0.0]), None));
    t!(|r| r.dirichlet(NdArray::from_vec(vec![5e-324, 1e-4, 5e-324]), None));
    t!(|r| r.geometric(5e-324, None));
    t!(|r| r.logseries(5e-324, None));
    t!(|r| r.binomial(i64::MAX, 1.0, None));
    t!(|r| r.binomial(i64::MAX, 5e-324, None));
    t!(|r| r.binomial(i64::MAX, 1.0 - 1e-16, None));
    t!(|r| r.multinomial(i64::MAX, NdArray::from_vec(vec![0.5, 0.5, 0.0]), None));
    t!(|r| r.hypergeometric(0, 0, 0, None));
    t!(|r| r.poisson(9.223372006484771e18, None));
    use rustynumpy_random::generator::*;
    for m in [
        MultivariateNormalMethod::Svd,
        MultivariateNormalMethod::Eigh,
        MultivariateNormalMethod::Cholesky,
    ] {
        for v in [nan, inf] {
            for n in [2usize, 40] {
                run(&format!("mvn {m:?} {v} {n}"), move || {
                    let r = default_rng(1).unwrap();
                    let mut c = vec![0.0; n * n];
                    for i in 0..n {
                        c[i * n + i] = 1.0;
                    }
                    c[0] = v;
                    match r.multivariate_normal_with(
                        &NdArray::from_vec(vec![0.0; n]),
                        &NdArray::from_shape_vec((n, n), c).unwrap(),
                        &MultivariateNormalOpts { method: m, ..Default::default() },
                    ) {
                        Ok(a) => a.to_string().chars().take(60).collect(),
                        Err(e) => format!("{:?} {e}", e.kind()),
                    }
                });
            }
        }
        run(&format!("mvn {m:?} n=0"), move || {
            match default_rng(1).unwrap().multivariate_normal_with(
                &NdArray::from_vec(Vec::<f64>::new()),
                &NdArray::zeros((0, 0), rustynumpy_core::DType::F64).unwrap(),
                &MultivariateNormalOpts { method: m, ..Default::default() },
            ) {
                Ok(a) => a.to_string(),
                Err(e) => format!("{:?} {e}", e.kind()),
            }
        });
    }
    t!(|r| r.permutation(1i64 << 62, 0));
    t!(|r| r.permutation(1i64 << 40, 0));
    t!(|r| r.permutation(rustynumpy_core::operand::Operand::from(1i64 << 62), 0));
    t!(|r| r.choice_with(
        1i64 << 41,
        &ChoiceOpts { size: (1usize << 40).into(), replace: false, ..Default::default() }
    ));
    t!(|r| r.choice_with(
        1i64 << 41,
        &ChoiceOpts { size: (1usize << 35).into(), replace: false, ..Default::default() }
    ));
    t!(|r| r.random(usize::MAX));
    t!(|r| r.random((usize::MAX, usize::MAX)));
    t!(|r| r.integers(0, 5, (usize::MAX, 2)));
    t!(|r| r.multinomial(3, NdArray::from_vec(vec![0.5, 0.5]), usize::MAX));
    t!(|r| r.bytes(usize::MAX).map(|_| NdArray::from_elem(0)));
    t!(|r| r.bytes(1 << 40).map(|_| NdArray::from_elem(0)));
    t!(|r| r.spawn(usize::MAX).map(|_| NdArray::from_elem(0)));
    t!(|r| r
        .shuffle(&NdArray::zeros((2, 3), rustynumpy_core::DType::F64)?, isize::MIN)
        .map(|_| NdArray::from_elem(0)));
    t!(|r| r.choice_with(
        &NdArray::zeros((2, 3), rustynumpy_core::DType::F64)?,
        &ChoiceOpts { axis: isize::MIN, ..Default::default() }
    ));
    t!(|r| r.choice(true, None));
}
