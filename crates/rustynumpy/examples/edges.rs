// Finds the edges in an image with the Sobel operator. In Python:
//
//     import numpy as np
//     from numpy.lib.stride_tricks import sliding_window_view
//
//     def convolve(image, kernel):
//         y, x = kernel.shape[0] // 2, kernel.shape[1] // 2
//         padded = np.pad(image, ((y, y), (x, x)), mode="reflect")
//         windows = sliding_window_view(padded, kernel.shape)
//         return np.einsum("ijkl,kl->ij", windows, kernel[::-1, ::-1])
//
//     image = np.zeros((64, 64))
//     image[16:48, 16:48] = 1
//     sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
//     dx, dy = convolve(image, sobel), convolve(image, sobel.T)
//     strength = np.hypot(dx, dy)
//     angle = np.degrees(np.arctan2(dy, dx))
//     edges = strength > 0.5 * strength.max()
//     print(edges.sum(), np.unique(angle[edges]))
//     gray = np.clip(np.rint(strength / strength.max() * 255), 0, 255).astype(np.uint8)
//     print(gray.dtype, gray.max())
//     print(gray[14:19, 14:21])

use np::lib::stride_tricks::sliding_window_view;
use rustynumpy as np;
use rustynumpy::prelude::*;

fn convolve(image: &ArrayView<'_>, kernel: &ArrayView<'_>) -> np::Result<Array> {
    let [rows, columns] = kernel.dims()?;
    let (y, x) = (rows / 2, columns / 2);
    let padded = np::pad(image, ((y, y), (x, x)), "reflect")?;
    let windows = sliding_window_view(&padded, kernel.shape(), ())?;
    np::einsum("ijkl,kl->ij", (windows, kernel.get(s![::-1, ::-1])?), ())
}

fn main() -> np::Result<()> {
    let mut image = np::zeros((64, 64), ())?;
    image.set((16..48, 16..48), 1)?;
    let sobel = np::array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]);
    let (dx, dy) = (convolve(&image, &sobel)?, convolve(&image, &sobel.t())?);
    let strength = np::hypot(&dx, &dy)?;
    let angle = np::degrees(np::arctan2(&dy, &dx)?)?;
    let edges = strength.greater(0.5 * strength.max(())?);
    println!("{} {}", edges.sum(())?, np::unique(angle.get(&edges)?, ())?);
    let gray = np::rint(&strength / strength.max(())? * 255)?;
    let gray = np::clip(gray, 0, 255)?.astype(np::uint8)?;
    println!("{} {}", gray.dtype(), gray.max(())?);
    println!("{}", gray.get((14..19, 14..21))?);
    Ok(())
}
