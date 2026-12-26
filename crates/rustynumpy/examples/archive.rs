// Stores several arrays in one file, and reads them again. In Python:
//
//     import io
//     import numpy as np
//
//     rng = np.random.default_rng(11)
//     weights, bias = rng.normal(size=(4, 3)), np.zeros(3, dtype=np.float32)
//     file = io.BytesIO()
//     np.savez_compressed(file, weights=weights, bias=bias, epoch=7)
//
//     file.seek(0)
//     with np.load(file) as archive:
//         for name in archive.files:
//             print(name, archive[name].dtype, archive[name].ndim)
//         assert np.array_equal(archive["weights"], weights)
//         print("epoch", archive["epoch"])
//
//     # A single array, and the bare numbers
//     file = io.BytesIO()
//     np.save(file, bias)
//     print(file.getvalue()[:6], len(file.getvalue()))
//     numbers = np.frombuffer(weights.astype("<f4").tobytes(), dtype="<f4")
//     print(numbers.reshape(4, 3).round(2))

use rustynumpy as np;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(11)?;
    let (weights, bias) = (rng.normal(0, 1, (4, 3))?, np::zeros(3, np::float32)?);
    // A path would do as well.
    let mut file = Vec::new();
    let arrays = [
        ("weights", &weights),
        ("bias", &bias),
        ("epoch", &np::array(7)),
    ];
    np::savez_compressed(&mut file, arrays)?;

    let archive = np::NpzFile::open(&file)?;
    for name in archive.files() {
        let array = archive.get(name)?;
        println!("{name} {} {}", array.dtype(), array.ndim());
    }
    assert_eq!(archive.get("weights")?, weights);
    println!("epoch {}", archive.get("epoch")?);

    // A single array, and the bare numbers
    let mut file = Vec::new();
    np::save(&mut file, &bias)?;
    println!("b'{}' {}", file[..6].escape_ascii(), file.len());
    let bytes = weights.astype("<f4")?.tobytes(())?;
    let numbers = np::frombuffer(&bytes, "<f4")?;
    println!("{}", numbers.reshape((4, 3))?.round(2)?);
    Ok(())
}
