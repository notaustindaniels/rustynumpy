// Fits a line and a parabola to noisy measurements. In Python:
//
//     import numpy as np
//
//     rng = np.random.default_rng(5)
//     x = np.linspace(0, 10, 50)
//     y = 2.5 * x - 1 + rng.normal(0, 0.5, x.size)
//
//     a = np.column_stack([x, np.ones_like(x)])
//     coefficients, residuals, rank, _ = np.linalg.lstsq(a, y)
//     slope, intercept = coefficients
//     r2 = 1 - residuals[0] / ((y - y.mean()) ** 2).sum()
//     print(f"y = {slope:.3f} x {intercept:+.3f}, r² = {r2:.4f}, rank = {rank}")
//     covariance = np.linalg.inv(a.T @ a) * residuals / (x.size - 2)
//     print("standard errors", np.sqrt(np.diag(covariance)).round(4))
//
//     parabola = np.polynomial.Polynomial.fit(x, y, deg=2)
//     print(parabola.convert().coef.round(3), f"{parabola(4.0):.3f}")
//     print(np.polyfit(x, y, 1).round(3))

use np::polynomial::Polynomial;
use rustynumpy as np;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(5)?;
    let x = np::linspace(0, 10, 50)?;
    let y = 2.5 * &x - 1 + rng.normal(0.0, 0.5, x.size())?;

    let a = np::column_stack((&x, np::ones_like(&x, ())?))?;
    let line = np::linalg::lstsq(&a, &y, ())?;
    let [slope, intercept]: [f64; 2] = line.x.unpack()?;
    let total: f64 = (&y - y.mean(())?).pow(2).sum(())?.item()?;
    let r2 = 1.0 - line.residuals.at::<f64>(0)? / total;
    println!(
        "y = {slope:.3} x {intercept:+.3}, r² = {r2:.4}, rank = {}",
        line.rank
    );
    let covariance = np::linalg::inv(a.t().matmul(&a))? * &line.residuals / (x.size() - 2);
    let errors = np::sqrt(np::diag(&covariance, ())?)?;
    println!("standard errors {}", errors.round(4)?);

    let parabola = Polynomial::fit(&x, &y, 2, ())?;
    println!(
        "{} {:.3}",
        parabola.convert(())?.coef().round(3)?,
        parabola.eval(4.0)?
    );
    println!("{}", np::polyfit(&x, &y, 1, ())?.round(3)?);
    Ok(())
}
