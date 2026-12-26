// Finds the x with a @ x == b for which x @ h @ x / 2 + g @ x is as small as possible. In Python:
//
//     import numpy as np
//
//     h = np.array([[4.0, 1, 0], [1, 3, 1], [0, 1, 2]])
//     g = np.array([-1, 2, 0.5])
//     a, b = np.array([[1.0, 1, 1]]), np.array([1.0])
//     n, m = h.shape[0], a.shape[0]
//
//     system = np.block([[h, a.T], [a, np.zeros((m, m))]])
//     solution = np.linalg.solve(system, np.concatenate([-g, b]))
//     x, multipliers = np.split(solution, [n])
//     print(x.round(4), multipliers.round(4))
//     assert np.allclose(a @ x, b)
//     assert np.allclose(h @ x + g + a.T @ multipliers, 0)
//
//     # There is only one minimum if h is positive definite.
//     factor = np.linalg.cholesky(h)
//     assert np.allclose(factor @ factor.T, h)
//     print(np.linalg.eigvalsh(h).round(3), np.linalg.matrix_rank(system))
//     print(np.linalg.cond(h).round(3), np.linalg.norm(h, "fro").round(3), np.linalg.det(h).round(3))

use np::linalg;
use rustynumpy as np;

fn main() -> np::Result<()> {
    let h = np::array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]);
    let g = np::array([-1.0, 2.0, 0.5]);
    let (a, b) = (np::array([[1.0, 1.0, 1.0]]), np::array([1.0]));
    let (n, m) = (h.shape()[0], a.shape()[0]);

    let system = np::block(((&h, a.t()), (&a, np::zeros((m, m), ())?)))?;
    let solution = linalg::solve(&system, np::concatenate((-&g, &b), ())?)?;
    let [x, multipliers] = np::split(&solution, [n], ())?.unpack()?;
    println!("{} {}", x.round(4)?, multipliers.round(4)?);
    assert!(np::allclose(a.matmul(&x), &b, ())?);
    assert!(np::allclose(
        h.matmul(&x) + &g + a.t().matmul(&multipliers),
        0,
        ()
    )?);

    // There is only one minimum if h is positive definite.
    let factor = linalg::cholesky(&h, ())?;
    assert!(np::allclose(factor.matmul(factor.t()), &h, ())?);
    println!(
        "{} {}",
        linalg::eigvalsh(&h, ())?.round(3)?,
        linalg::matrix_rank(&system, ())?
    );
    let (cond, norm) = (linalg::cond(&h, ())?, linalg::norm(&h, "fro")?);
    println!(
        "{} {} {}",
        cond.round(3)?,
        norm.round(3)?,
        linalg::det(&h)?.round(3)?
    );
    Ok(())
}
