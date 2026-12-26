// Prices an option, watches random walks and computes π, all with random numbers. In Python:
//
//     import numpy as np
//
//     def price(spot, strike, rate, volatility, years, n, rng):
//         z = rng.standard_normal(n)
//         z = np.concatenate([z, -z])
//         growth = (rate - 0.5 * volatility**2) * years + volatility * np.sqrt(years) * z
//         payoff = np.exp(-rate * years) * np.maximum(spot * np.exp(growth) - strike, 0)
//         return payoff.mean(), payoff.std(ddof=1) / np.sqrt(payoff.size)
//
//     rng = np.random.default_rng(42)
//     value, error = price(100, 105, 0.02, 0.25, 1, 100_000, rng)
//     print(f"option: {value:.3f} ± {error:.3f}")
//
//     walks = rng.choice([-1, 1], size=(1000, 500)).cumsum(axis=1)
//     is_far = np.abs(walks) >= 30
//     arrived = is_far.any(axis=1)
//     steps = is_far.argmax(axis=1)[arrived]
//     print(f"{arrived.sum()} walks went 30 steps away, after {steps.mean():.1f} steps")
//
//     points = rng.random((100_000, 2))
//     print("π is about", 4 * np.mean((points**2).sum(axis=1) < 1))

use np::random::Generator;
use np::{Array, Var};
use rustynumpy as np;

fn price(
    spot: f64,
    strike: f64,
    rate: f64,
    volatility: f64,
    years: f64,
    n: usize,
    rng: &mut Generator,
) -> np::Result<(Array, Array)> {
    let z = rng.standard_normal(n)?;
    let z = np::concatenate((&z, -&z), ())?;
    let growth = (rate - 0.5 * volatility.powi(2)) * years + volatility * years.sqrt() * z;
    let payoff = (-rate * years).exp() * np::maximum(spot * np::exp(growth)? - strike, 0)?;
    let error = payoff.std(Var::new().ddof(1))? / (payoff.size() as f64).sqrt();
    Ok((payoff.mean(())?, error))
}

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(42)?;
    let (value, error) = price(100.0, 105.0, 0.02, 0.25, 1.0, 100_000, &mut rng)?;
    let (value, error): (f64, f64) = (value.item()?, error.item()?);
    println!("option: {value:.3} ± {error:.3}");

    let walks = rng.choice([-1, 1], (1000, 500))?.cumsum(1)?;
    let is_far = walks.abs().greater_equal(30);
    let arrived = is_far.any(1)?;
    let steps: f64 = is_far.argmax(1)?.get(&arrived)?.mean(())?.item()?;
    println!(
        "{} walks went 30 steps away, after {steps:.1} steps",
        arrived.sum(())?
    );

    let points = rng.random((100_000, 2))?;
    println!("π is about {}", 4 * points.pow(2).sum(1)?.less(1).mean(())?);
    Ok(())
}
