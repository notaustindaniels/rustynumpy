// The distribution of random numbers. In Python:
//
//     import numpy as np
//
//     rng = np.random.default_rng(10)
//     x = np.concatenate([rng.normal(-1, 0.5, 700), rng.normal(2, 1, 300)])
//     counts, edges = np.histogram(x, bins=8, range=(-4, 4))
//     for i, count in enumerate(counts):
//         print(f"{edges[i]:5.1f} {edges[i + 1]:5.1f} {'#' * (count // 10)}")
//
//     q1, median, q3 = np.percentile(x, [25, 50, 75])
//     print(f"quartiles {q1:.3f} {median:.3f} {q3:.3f}")
//     reach = 1.5 * (q3 - q1)
//     outliers = x[(x < q1 - reach) | (x > q3 + reach)]
//     print(outliers.size, "outliers, up to", np.quantile(x, 0.99, method="nearest").round(3))
//
//     density, _ = np.histogram(x, bins=edges, density=True)
//     print("area", (density * np.diff(edges)).sum().round(6))
//     print(np.bincount(np.digitize(x, edges), minlength=10))
//     pairs, _, _ = np.histogram2d(x[:-1], x[1:], bins=(3, 4))
//     print(pairs)

use np::{Bincount, Histogram, Quantile};
use rustynumpy as np;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(10)?;
    let x = np::concatenate((rng.normal(-1.0, 0.5, 700)?, rng.normal(2, 1, 300)?), ())?;
    let (counts, edges) = np::histogram(&x, Histogram::new().bins(8).range((-4, 4)))?;
    for (i, count) in counts.iter::<usize>()?.enumerate() {
        let (from, to) = (edges.at::<f64>(i)?, edges.at::<f64>(i + 1)?);
        println!("{from:5.1} {to:5.1} {}", "#".repeat(count / 10));
    }

    let [q1, median, q3]: [f64; 3] = np::percentile(&x, [25, 50, 75], ())?.unpack()?;
    println!("quartiles {q1:.3} {median:.3} {q3:.3}");
    let reach = 1.5 * (q3 - q1);
    let outliers = x.get(x.less(q1 - reach) | x.greater(q3 + reach))?;
    let largest = np::quantile(&x, 0.99, Quantile::new().method("nearest"))?;
    println!("{} outliers, up to {}", outliers.size(), largest.round(3)?);

    let (density, _) = np::histogram(&x, Histogram::new().bins(&edges).density(true))?;
    println!(
        "area {}",
        (density * np::diff(&edges, ())?).sum(())?.round(6)?
    );
    let bins = np::digitize(&x, &edges, ())?;
    println!("{}", np::bincount(bins, Bincount::new().minlength(10))?);
    let pairs = np::histogram2d(x.get(..-1)?, x.get(1..)?, (3, 4))?;
    println!("{}", pairs.h);
    Ok(())
}
