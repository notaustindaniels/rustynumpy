# rnp-fft

Real and complex Fourier transforms for single and double precision, based on
NumPy's pocketfft implementation. The kernels work with strided data and power
the high-level `rustynumpy::fft` functions.

For a safe array API, start with [rustynumpy](https://github.com/notaustindaniels/rustynumpy/tree/main/crates/rustynumpy).
This lower-level interface can change as the workspace evolves.

[Source and licenses](https://github.com/notaustindaniels/rustynumpy/tree/main/crates/rnp-fft)
