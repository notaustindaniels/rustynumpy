// Fills gaps in measurements and tames outliers. In Python:
//
//     import numpy as np
//
//     rng = np.random.default_rng(7)
//     data = rng.normal(20, 5, (6, 4))
//     data[rng.random(data.shape) < 0.2] = np.nan
//     data[data > 27] = 27
//     print("missing:", np.isnan(data).sum(axis=0), "largest:", np.nanmax(data))
//
//     means = np.nanmean(data, axis=0)
//     rows, columns = np.nonzero(np.isnan(data))
//     data[rows, columns] = means[columns]
//     z = (data - data.mean(axis=0)) / data.std(axis=0)
//     data[np.abs(z) > 1.8] *= 0.5
//     data = np.where(data < 10, 10, data)
//     np.copyto(data, 0, where=(data > 12) & (data < 13))
//     print(data.round(1))

use np::CopyTo;
use rustynumpy as np;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(7)?;
    let mut data = rng.normal(20, 5, (6, 4))?;
    data.set(rng.random((6, 4))?.less(0.2), np::nan)?;
    data.set(data.greater(27), 27)?;
    let missing = np::isnan(&data)?.sum(0)?;
    println!("missing: {missing} largest: {}", np::nanmax(&data, ())?);

    let means = np::nanmean(&data, 0)?;
    let [rows, columns] = np::isnan(&data)?.nonzero()?.unpack()?;
    data.set((&rows, &columns), means.get(&columns)?)?;
    let z = (&data - data.mean(0)?) / data.std(0)?;
    data.update(z.abs().greater(1.8), |outlier| outlier * 0.5)?;
    let mut data = np::where_(data.less(10), 10, &data)?;
    let mask = data.greater(12) & data.less(13);
    np::copyto(&mut data, 0, CopyTo::new().where_(mask))?;
    println!("{}", data.round(1)?);
    Ok(())
}
