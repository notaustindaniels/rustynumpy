// Finds out the class of points from their nearest neighbours. In Python:
//
//     import numpy as np
//
//     rng = np.random.default_rng(12)
//     centers = [[0, 0], [4, 4], [0, 5]]
//     x = np.vstack([rng.normal(center, 1, (30, 2)) for center in centers])
//     y = np.repeat([0, 1, 2], 30)
//
//     squares = (x**2).sum(axis=1)
//     distances = squares[:, None] + squares - 2 * x @ x.T
//     np.fill_diagonal(distances, np.inf)
//     nearest = np.argpartition(distances, 5, axis=1)[:, :5]
//     votes = (y[nearest][:, :, None] == np.arange(3)).sum(axis=1)
//     print("right:", (votes.argmax(axis=1) == y).mean().round(3))
//
//     i, j = np.unravel_index(distances.argmin(), distances.shape)
//     print(f"the closest points are {i} and {j}, {np.sqrt(distances[i, j]):.4f} apart")
//     pairs = np.triu_indices(4, k=1)
//     print(np.sqrt(distances[pairs]).round(3))
//     print(np.linalg.norm(x[:4, None] - x[:4], axis=-1).round(3))

use rustynumpy as np;
use rustynumpy::prelude::*;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(12)?;
    let mut groups = Vec::new();
    for center in [[0, 0], [4, 4], [0, 5]] {
        groups.push(rng.normal(center, 1, (30, 2))?);
    }
    let x = np::vstack(&groups)?;
    let y = np::repeat([0, 1, 2], 30, ())?;

    let squares = x.pow(2).sum(1)?;
    let mut distances = squares.get(s![:, None])? + &squares - 2 * x.matmul(x.t());
    np::fill_diagonal(&mut distances, np::inf, ())?;
    let nearest = np::argpartition(&distances, 5, 1)?.get(s![:, :5])?;
    let votes = y
        .get(nearest)?
        .get(s![:, :, None])?
        .equal(np::arange(3)?)
        .sum(1)?;
    println!("right: {}", votes.argmax(1)?.equal(&y).mean(())?.round(3)?);

    let [i, j] = np::unravel_index(distances.argmin(())?, distances.shape(), ())?.unpack()?;
    let distance = distances.at::<f64>((&i, &j))?.sqrt();
    println!("the closest points are {i} and {j}, {distance:.4} apart");
    let pairs = np::triu_indices(4, 1)?;
    println!("{}", np::sqrt(distances.get(&pairs)?)?.round(3)?);
    let differences = x.get(s![:4, None])? - x.get(..4)?;
    println!(
        "{}",
        np::linalg::norm(&differences, np::axis(-1))?.round(3)?
    );
    Ok(())
}
