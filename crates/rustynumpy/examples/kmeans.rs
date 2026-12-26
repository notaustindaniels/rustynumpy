// Finds groups of points with the k-means algorithm. In Python:
//
//     import numpy as np
//
//     def kmeans(x, k, rng, max_iterations=100):
//         centers = x[rng.choice(len(x), k, replace=False)]
//         for _ in range(max_iterations):
//             distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
//             labels = distances.argmin(axis=1)
//             new = np.stack([x[labels == j].mean(axis=0) for j in range(k)])
//             if np.allclose(new, centers):
//                 break
//             centers = new
//         return centers, labels
//
//     rng = np.random.default_rng(0)
//     groups = [rng.normal(center, 0.3, size=(100, 2)) for center in ([0, 0], [3, 3], [0, 4])]
//     centers, labels = kmeans(np.concatenate(groups), 3, rng)
//     order = np.lexsort(centers.T[::-1])
//     print(centers[order].round(2))
//     print(np.bincount(labels))

use np::random::{Choice, Generator};
use rustynumpy as np;
use rustynumpy::prelude::*;

fn kmeans(
    x: &Array,
    k: usize,
    rng: &mut Generator,
    max_iterations: usize,
) -> np::Result<(Array, Array)> {
    let [n, _] = x.dims()?;
    let start = rng.choice(n, Choice::new().size(k).replace(false))?;
    let mut centers = x.get(start)?.into_owned();
    let mut labels = np::zeros(n, np::int64)?;
    for _ in 0..max_iterations {
        let differences = x.get(s![:, None, :])? - centers.get(s![None, :, :])?;
        labels = differences.pow(2).sum(-1)?.argmin(1)?;
        let means: np::Result<Vec<Array>> =
            (0..k).map(|j| x.get(labels.equal(j))?.mean(0)).collect();
        let new = np::stack(means?, ())?;
        if np::allclose(&new, &centers, ())? {
            break;
        }
        centers = new;
    }
    Ok((centers, labels))
}

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(0)?;
    let mut groups = Vec::new();
    for center in [[0, 0], [3, 3], [0, 4]] {
        groups.push(rng.normal(center, 0.3, (100, 2))?);
    }
    let (centers, labels) = kmeans(&np::concatenate(&groups, ())?, 3, &mut rng, 100)?;
    let order = np::lexsort(centers.t().get(s![::-1])?, ())?;
    println!("{}", centers.get(order)?.round(2)?);
    println!("{}", np::bincount(&labels, ())?);
    Ok(())
}
