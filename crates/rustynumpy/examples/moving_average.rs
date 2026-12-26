// Moving averages of a price, and where the price crosses them. In Python:
//
//     import numpy as np
//     from numpy.lib.stride_tricks import sliding_window_view
//
//     rng = np.random.default_rng(9)
//     price = 100 + rng.normal(0, 1, 250).cumsum()
//     windows = sliding_window_view(price, 20)
//     mean, std = windows.mean(axis=-1), windows.std(axis=-1)
//
//     # Two other ways to the same averages:
//     sums = np.insert(price, 0, 0).cumsum()
//     assert np.allclose((sums[20:] - sums[:-20]) / 20, mean)
//     assert np.allclose(np.convolve(price, np.ones(20) / 20, mode="valid"), mean)
//
//     last = price[19:]
//     is_above = last > mean
//     crossings = np.flatnonzero(is_above[1:] != is_above[:-1]) + 20
//     print(f"{crossings.size} crossings, the first ones at {crossings[:5]}")
//     is_outside = (last > mean + 2 * std) | (last < mean - 2 * std)
//     print("outside of the band:", is_outside.mean().round(3))
//
//     smooth = price[0]
//     for x in price[1:]:
//         smooth = 0.1 * x + 0.9 * smooth
//     returns = np.diff(price) / price[:-1]
//     print(f"{smooth:.4f}, volatility {returns.std() * np.sqrt(252):.4f}")

use np::ConvolveMode;
use np::lib::stride_tricks::sliding_window_view;
use rustynumpy as np;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(9)?;
    let price = 100 + rng.normal(0, 1, 250)?.cumsum(())?;
    let windows = sliding_window_view(&price, 20, ())?;
    let (mean, std) = (windows.mean(-1)?, windows.std(-1)?);

    // Two other ways to the same averages:
    let sums = np::insert(&price, 0, 0, ())?.cumsum(())?;
    let differences = sums.get(20..)? - sums.get(..-20)?;
    assert!(np::allclose(differences / 20, &mean, ())?);
    let weights = np::ones(20, ())? / 20;
    assert!(np::allclose(
        np::convolve(&price, weights, ConvolveMode::Valid)?,
        &mean,
        ()
    )?);

    let last = price.get(19..)?;
    let is_above = last.greater(&mean);
    let changes = is_above.get(1..)?.not_equal(is_above.get(..-1)?);
    let crossings = np::flatnonzero(changes)? + 20;
    println!(
        "{} crossings, the first ones at {}",
        crossings.size(),
        crossings.get(..5)?
    );
    let is_outside = last.greater(&mean + 2 * &std) | last.less(&mean - 2 * &std);
    println!("outside of the band: {}", is_outside.mean(())?.round(3)?);

    let mut prices = price.iter::<f64>()?;
    let mut smooth = prices.next().unwrap();
    for x in prices {
        smooth = 0.1 * x + 0.9 * smooth;
    }
    let returns = np::diff(&price, ())? / price.get(..-1)?;
    let volatility: f64 = (returns.std(())? * 252f64.sqrt()).item()?;
    println!("{smooth:.4}, volatility {volatility:.4}");
    Ok(())
}
