// Removes the high frequencies of a signal. In Python:
//
//     import numpy as np
//
//     rng = np.random.default_rng(3)
//     rate = 500.0
//     t = np.arange(0, 2, 1 / rate)
//     clean = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 12 * t)
//     signal = clean + rng.normal(scale=0.4, size=t.shape)
//
//     spectrum = np.fft.rfft(signal)
//     frequencies = np.fft.rfftfreq(t.size, d=1 / rate)
//     spectrum[frequencies > 20] = 0
//     filtered = np.fft.irfft(spectrum, n=t.size)
//
//     power = np.abs(spectrum) ** 2
//     strongest = frequencies[np.argsort(power)[::-1][:2]]
//     print("strongest frequencies:", np.sort(strongest))
//     before, after = np.std(signal - clean), np.std(filtered - clean)
//     print(f"noise: {before:.3f} -> {after:.3f}")

use rustynumpy as np;
use rustynumpy::prelude::*;

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(3)?;
    let rate = 500.0;
    let t = np::arange((0, 2, 1.0 / rate))?;
    let clean = np::sin(2.0 * np::pi * 5.0 * &t)? + 0.5 * np::sin(2.0 * np::pi * 12.0 * &t)?;
    let signal = &clean + rng.normal(0.0, 0.4, t.shape())?;

    let mut spectrum = np::fft::rfft(&signal, ())?;
    let frequencies = np::fft::rfftfreq(t.size(), 1.0 / rate)?;
    spectrum.set(frequencies.greater(20), 0)?;
    let filtered = np::fft::irfft(&spectrum, t.size())?;

    let power = spectrum.abs().pow(2);
    let strongest = frequencies.get(power.argsort(())?.get(s![::-1])?.get(..2)?)?;
    println!("strongest frequencies: {}", np::sort(strongest, ())?);
    let noise = |x: &Array| (x - &clean).std(())?.item::<f64>();
    let (before, after) = (noise(&signal)?, noise(&filtered)?);
    println!("noise: {before:.3} -> {after:.3}");
    Ok(())
}
