// Solves the differential equations of Lorenz with the method of Runge and Kutta. In Python:
//
//     import numpy as np
//
//     def lorenz(state):
//         x, y, z = state
//         return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])
//
//     def solve(f, start, t):
//         path = np.empty((len(t), len(start)))
//         path[0] = start
//         for i, h in enumerate(np.diff(t)):
//             state = path[i]
//             k1 = f(state)
//             k2 = f(state + h / 2 * k1)
//             k3 = f(state + h / 2 * k2)
//             k4 = f(state + h * k3)
//             path[i + 1] = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
//         return path
//
//     path = solve(lorenz, [1, 1, 1], np.linspace(0, 5, 501))
//     print("at the end", path[-1].round(4))
//     print("from", path.min(axis=0).round(2), "to", path.max(axis=0).round(2))

use rustynumpy as np;
use rustynumpy::prelude::*;

fn lorenz(state: &ArrayView<'_>) -> np::Result<Array> {
    let [x, y, z]: [f64; 3] = state.unpack()?;
    Ok(np::array([
        10.0 * (y - x),
        x * (28.0 - z) - y,
        x * y - 8.0 / 3.0 * z,
    ]))
}

fn solve(
    f: impl Fn(&ArrayView<'_>) -> np::Result<Array>,
    start: &[f64],
    t: &Array,
) -> np::Result<Array> {
    let mut path = np::empty((t.size(), start.len()), ())?;
    path.set(0, start)?;
    for (i, h) in np::diff(t, ())?.iter::<f64>()?.enumerate() {
        let state = path.get(i)?;
        let k1 = f(&state)?;
        let k2 = f(&(&state + h / 2.0 * &k1))?;
        let k3 = f(&(&state + h / 2.0 * &k2))?;
        let k4 = f(&(&state + h * &k3))?;
        path.set(i + 1, state + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4))?;
    }
    Ok(path)
}

fn main() -> np::Result<()> {
    let path = solve(lorenz, &[1.0, 1.0, 1.0], &np::linspace(0, 5, 501)?)?;
    println!("at the end {}", path.get(-1)?.round(4)?);
    println!(
        "from {} to {}",
        path.min(0)?.round(2)?,
        path.max(0)?.round(2)?
    );
    Ok(())
}
