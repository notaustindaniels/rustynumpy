// Finds out how many directions explain most of the variance of some data. In Python:
//
//     import numpy as np
//
//     rng = np.random.default_rng(1)
//     x = rng.normal(size=(200, 5)) @ np.diag([3, 2, 1, 0.5, 0.1])
//     mean = x.mean(axis=0)
//     _, s, vh = np.linalg.svd(x - mean, full_matrices=False)
//     variances = s**2 / (len(x) - 1)
//     shares = variances / variances.sum()
//     k = np.searchsorted(shares.cumsum(), 0.95) + 1
//     print(f"{k} of {len(shares)} components: {shares.round(3)}")
//
//     scores = (x - mean) @ vh[:k].T
//     restored = scores @ vh[:k] + mean
//     print("error", np.sqrt(np.mean((x - restored) ** 2)).round(6))
//     assert np.allclose(np.cov(scores, rowvar=False), np.diag(variances[:k]))

use np::Cov;
use rustynumpy as np;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(1)?;
    let x = rng.normal(0.0, 1.0, (200, 5))?;
    let x = x.matmul(np::diag([3.0, 2.0, 1.0, 0.5, 0.1], ())?);
    let mean = x.mean(0)?;
    let svd = np::linalg::svd(&x - &mean, false)?;
    let variances = svd.s.pow(2) / (x.shape()[0] - 1);
    let shares = &variances / variances.sum(())?;
    let k = shares.cumsum(())?.searchsorted(0.95, ())?.item::<usize>()? + 1;
    println!("{k} of {} components: {}", shares.size(), shares.round(3)?);

    let directions = svd.vh.get(..k)?;
    let scores = (&x - &mean).matmul(directions.t());
    let restored = scores.matmul(&directions) + &mean;
    let error = np::sqrt((&x - restored).pow(2).mean(())?)?;
    println!("error {}", error.round(6)?);
    let covariance = np::cov(&scores, Cov::new().rowvar(false))?;
    assert!(np::allclose(
        covariance,
        np::diag(variances.get(..k)?, ())?,
        ()
    )?);
    Ok(())
}
