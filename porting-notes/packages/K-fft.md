# K-fft: pocketfft  (crates/fft/src/pocketfft/)

Port the one-dimensional transforms of fft/pocketfft/pocketfft_hdronly.h and the way fft/_pocketfft_umath.cpp uses them: cmplx arithmetic, sincos_2pibyn, util (largest_prime_factor, cost_guess, good_size_cmplx, good_size_real), cfftp (pass2,3,4,5,7,8,11,generic), rfftp
(radf2-5,g and radb2-5,g), fftblue, pocketfft_c, pocketfft_r, the plan cache (thread local or a mutex-protected small LRU; plans are `Arc`), and `copy_input/copy_output`-style loops: transforms of n points read from strided input, zero-padded or truncated, scaled by `fct`, written to strided
output (fft_loop, rfft_impl for even/odd npts with the Hermitian half output, irfft_loop) on raw pointers so that the gufunc layer is trivial.
Generic over f32 and f64 (long double = f64). Results must be bit-identical to real NumPy for f64 and f32: same operation order, twiddle factors computed exactly like sincos_2pibyn (it uses higher precision internally: f64 for f32, long double for f64! find a way to
get the same correctly rounded values without long double, e.g. double-double arithmetic, and prove it against NumPy for many n), no FMA contraction.
Performance: comparable with NumPy (1.5x) for n = 1024, 4096, 1e5, 1e6 and for batches of short transforms: pocketfft processes several transforms at once with SIMD vectors; provide the multi-transform path (generic element type `V: Vec4<f64>`-like array lanes that LLVM vectorises) and let the strided loop
use it for batches, with bit-identical results.
Tests: golden records of real NumPy's fft/ifft/rfft/irfft for all n in 1..=130, primes up to 1009, powers of two to 2^14, products of small primes, 4096+1, 10007 (Bluestein), both types, random input, n smaller/larger than the input, norm factors; compare bits. inf/nan input.
