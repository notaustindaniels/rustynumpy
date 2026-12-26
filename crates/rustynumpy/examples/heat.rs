// How heat spreads: in a plate until nothing changes, and along a rod in small steps. In Python:
//
//     import numpy as np
//
//     plate = np.zeros((20, 30))
//     plate[0] = 100
//     plate[:, -1] = 50
//     steps, change = 0, np.inf
//     while change > 1e-3:
//         inner = 0.25 * (plate[:-2, 1:-1] + plate[2:, 1:-1] + plate[1:-1, :-2] + plate[1:-1, 2:])
//         change = np.abs(inner - plate[1:-1, 1:-1]).max()
//         plate[1:-1, 1:-1] = inner
//         steps += 1
//     print(f"{steps} steps, in the middle {plate[10, 15]:.3f}")
//     print(plate[::5, ::6].round(1))
//
//     rod = np.zeros(101)
//     rod[40:60] = 1
//     change = np.empty(99)
//     for _ in range(500):
//         np.add(rod[:-2], rod[2:], out=change)
//         change -= 2 * rod[1:-1]
//         change *= 0.25
//         rod[1:-1] += change
//     print(rod.sum().round(6), rod[45:55].round(3))

use np::ufunc::ADD;
use rustynumpy as np;
use rustynumpy::prelude::*;

fn main() -> np::Result<()> {
    let mut plate = np::zeros((20, 30), ())?;
    plate.set(0, 100)?;
    plate.set((.., -1), 50)?;
    let (mut steps, mut change) = (0, np::inf);
    while change > 1e-3 {
        let vertical = plate.get(s![:-2, 1:-1])? + plate.get(s![2:, 1:-1])?;
        let inner = 0.25 * (vertical + plate.get(s![1:-1, :-2])? + plate.get(s![1:-1, 2:])?);
        change = (&inner - plate.get(s![1:-1, 1:-1])?)
            .abs()
            .max(())?
            .item()?;
        plate.set(s![1:-1, 1:-1], inner)?;
        steps += 1;
    }
    println!(
        "{steps} steps, in the middle {:.3}",
        plate.at::<f64>((10, 15))?
    );
    println!("{}", plate.get(s![::5, ::6])?.round(1)?);

    let mut rod = np::zeros(101, ())?;
    rod.set(40..60, 1)?;
    let mut change = np::empty(99, ())?;
    for _ in 0..500 {
        ADD.call_into((rod.get(..-2)?, rod.get(2..)?), &mut change, ())?;
        change -= 2 * rod.get(s![1:-1])?;
        change *= 0.25;
        *rod.slice_mut(s![1:-1])? += &change;
    }
    println!("{} {}", rod.sum(())?.round(6)?, rod.get(45..55)?.round(3)?);
    Ok(())
}
