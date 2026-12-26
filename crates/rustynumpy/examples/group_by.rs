// Statistics of groups, without a data frame. In Python:
//
//     import numpy as np
//
//     rng = np.random.default_rng(8)
//     keys = rng.choice(["north", "south", "west"], 1000)
//     values = rng.exponential(10, 1000)
//
//     names, index, counts = np.unique(keys, return_inverse=True, return_counts=True)
//     means = np.bincount(index, weights=values) / counts
//     largest = np.full(names.size, -np.inf)
//     np.maximum.at(largest, index, values)
//
//     # Sorted by group, each group is a range.
//     values = values[np.argsort(index, stable=True)]
//     ends = counts.cumsum()
//     smallest = np.minimum.reduceat(values, np.r_[0, ends[:-1]])
//     for i, group in enumerate(np.split(values, ends[:-1])):
//         print(f"{names[i]:<6} {counts[i]:4d} {means[i]:7.3f} {np.median(group):7.3f}"
//               f" {smallest[i]:7.3f} {largest[i]:7.3f}")
//     print("largest mean:", names[means.argmax()])

use np::Sort;
use np::ufunc::{MAXIMUM, MINIMUM};
use rustynumpy as np;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(8)?;
    let keys = rng.choice(["north", "south", "west"], 1000)?;
    let values = rng.exponential(10, 1000)?;

    let groups = np::unique_all(&keys, ())?;
    let (names, index, counts) = (groups.values, groups.inverse_indices, groups.counts);
    let means = np::bincount(&index, &values)? / &counts;
    let mut largest = np::full(names.size(), -np::inf, ())?;
    MAXIMUM.at(&mut largest, &index, &values)?;

    // Sorted by group, each group is a range.
    let values = values.get(np::argsort(&index, Sort::new().stable(true))?)?;
    let ends = counts.cumsum(())?;
    let starts = np::r_((0, ends.get(..-1)?))?;
    let smallest = MINIMUM.reduceat(&values, starts.to_vec::<usize>()?, ())?;
    for (i, group) in np::split(&values, ends.get(..-1)?, ())?.iter().enumerate() {
        println!(
            "{:<6} {:4} {:7.3} {:7.3} {:7.3} {:7.3}",
            names.at::<String>(i)?,
            counts.at::<usize>(i)?,
            means.at::<f64>(i)?,
            np::median(group, ())?.item::<f64>()?,
            smallest.at::<f64>(i)?,
            largest.at::<f64>(i)?,
        );
    }
    println!("largest mean: {}", names.get(means.argmax(())?)?);
    Ok(())
}
