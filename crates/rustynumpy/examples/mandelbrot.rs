// The Mandelbrot set. In Python:
//
//     import numpy as np
//
//     x, y = np.meshgrid(np.linspace(-2, 0.6, 66), np.linspace(-1.2, 1.2, 25))
//     c = x + 1j * y
//     z = np.zeros_like(c)
//     steps = np.zeros(c.shape, dtype=int)
//     for i in range(1, 41):
//         is_near = np.abs(z) <= 2
//         z[is_near] = z[is_near] ** 2 + c[is_near]
//         steps[is_near] = i
//     characters = np.array(list(" .:-=+*#%@"))
//     for row in characters[np.minimum(steps // 4, 9)]:
//         print("".join(row))
//
//     # A disk
//     y, x = np.ogrid[-1:1:5j, -1:1:5j]
//     print((x**2 + y**2 <= 1).astype(int))

use rustynumpy as np;

fn main() -> np::Result<()> {
    let axes = (np::linspace(-2, 0.6, 66)?, np::linspace(-1.2, 1.2, 25)?);
    let [x, y] = np::meshgrid(axes, ())?.unpack()?;
    let c = x + np::complex128::new(0.0, 1.0) * y;
    let mut z = np::zeros_like(&c, ())?;
    let mut steps = np::zeros(c.shape(), np::int64)?;
    for i in 1..=40 {
        let is_near = z.abs().less_equal(2);
        z.set(&is_near, z.get(&is_near)?.pow(2) + c.get(&is_near)?)?;
        steps.set(&is_near, i)?;
    }
    let characters = np::array([" ", ".", ":", "-", "=", "+", "*", "#", "%", "@"]);
    let picture = characters.get(np::minimum(steps.floor_divide(4), 9)?)?;
    for row in &picture {
        println!("{}", row.to_vec::<String>()?.concat());
    }

    // A disk
    let [y, x] = np::ogrid((np::points(-1, 1, 5), np::points(-1, 1, 5)))?.unpack()?;
    println!("{}", (x.pow(2) + y.pow(2)).less_equal(1).astype(np::int64)?);
    Ok(())
}
