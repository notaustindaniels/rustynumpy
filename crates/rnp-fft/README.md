# rnp-fft

Real and complex Fourier transforms for single and double precision, based on
NumPy's pocketfft implementation. The kernels work with strided data and power
the high-level `rustynumpy::fft` functions.

For a safe array API, start with [rustynumpy](https://crates.io/crates/rustynumpy).
This lower-level crate is released in step with the rest of the workspace.
Its interface can change between releases.

[API documentation](https://docs.rs/rnp-fft) · [Source and licenses](https://github.com/notaustindaniels/rustynumpy/tree/main/crates/rnp-fft)
