# K-fft: notes of its authors

rustynumpy_fft::pocketfft (T = f32 or f64, trait Real; Complex<T> = the matching c64/c128):

PocketfftC::<T>::new(n) -> Result<Self>
  .exec(&self, c: &mut [Complex<T>], fct: T, forward: bool) -> Result<()>
PocketfftR::<T>::new(n) -> Result<Self>
  .exec(&self, c: &mut [T], fct: T, forward: bool) -> Result<()>   // halfcomplex order R0,R1,I1,R2,I2,..
  exec panics if the slice length is not the plan length.
complex_plan::<T>(n) / real_plan::<T>(n) -> Result<Arc<_>>         // cached, thread safe

loops (all unsafe fn, -> Result<()>):
  fft_loop::<T>(args: &[*mut u8], dims: &[usize], steps: &[isize], forward: bool)
  rfft_loop::<T>(args, dims, steps, odd: bool)   // npts = 2m-1 if odd, else 2m-2
  irfft_loop::<T>(args, dims, steps)
  args  = [input, factor, output]
  dims  = [outer count, input points n, output points m]
  steps = [outer step of input, of factor, of output, inner step of input, inner step of output], in bytes
  Input shorter than needed is zero-padded, longer is truncated. Unaligned operands are fine.
  The output must not overlap an input, except that a transform's output may be exactly its input.
  Errors: RuntimeError "zero-length FFT requested"; MemoryError (empty message).
  npts == 0 is a silent no-op where NumPy takes its vectorised branch, as in NumPy.

util::{largest_prime_factor, cost_guess, good_size_cmplx, good_size_real}
twiddle::SinCos2PiByN::new(n), .pair::<T>(k)      // exp(2 pi i k/n)
set_portable_only(bool)                           // doc(hidden), for tests: no AVX2

Notes for the numpy.fft layer:
- ufunc loop order in NumPy is Dd->D, Ff->F, Gg->G. With the default norm the factor is the Python int 1,
  so complex64/float32 input goes through the DOUBLE loop and the result is cast down. The single loop is
  used only if the factor is a float32 (norm "ortho", or "forward"/"backward" on the scaled side).
  Checked with resolve_dtypes for fft, ifft, rfft and irfft. This is needed for equal bits.
- Factors: 1, reciprocal(sqrt(n)) or reciprocal(n), computed in the real dtype of the result.

Known gaps (missing):
- long double: there is no 80-bit transform; long double is f64 as the package says, so results differ from NumPy's Gg->G loop.
- The last bits of twiddle factors depend on the platform's libm sin/cos, as in NumPy. The golden files were recorded with glibc 2.39; the tests could differ in last bits on another libm.
- The package text says the twiddle calculation uses long double for f64. NumPy's code uses double for both types, and only the angle goes through long double. I followed the code.
- irfft of an input with 0 points: NumPy reads out of bounds; here the spectrum counts as zeros.
- rfft_n_even with m = 0: NumPy crashes; here it is a RuntimeError.
- NumPy 2.5.3 has its plan cache disabled; the cache here is an addition that the package asks for.
- Parts of pocketfft_hdronly.h that NumPy does not use and the package does not name are not ported: DCT/DST, Hartley, multi-dimensional drivers, threading, prev_good_size.
- Only x86-64 with AVX2 has hand-written SIMD. Other CPUs use the portable path (same bits). In measurements before the last optimisations it was 0.78-1.42x NumPy for batches and up to 2.42x for a single irfft f32 of n = 1e6, so the 1.5x target is not met everywhere without AVX2.

Changed later:
No function changed. The public trait `Real` has a new associated type `Half`; the trait cannot be implemented outside the crate. The safety contract of `rfft_loop` and `irfft_loop` is stricter in the documentation: their output must not overlap the input at all.

Known gaps (remaining):
- Floating point status flags can differ from NumPy when the input contains inf or a transform overflows. In 52 of about 795,000 fuzz cases run on the final library code the flags differed, for example 'invalid' set where NumPy sets none (f32 ifft, n = 11, one inf in the input), or NumPy setting 'overflow' where we do not. The values had the same bits. I did not trace the cause; the likely one is that LLVM and GCC vectorise scalar code differently. A ufunc layer that reads the flags could give an extra or a missing RuntimeWarning in such cases. No differing case with finite input and finite output was seen.
- Some speeds are still above 1.5x NumPy: fft f32 with 2 strided transforms of 100000 points at about 1.7x, irfft f32 with 5 of them at about 1.55x. fft f32 with 5 is at about 1.48x. The machine was shared and noisy.
- Without AVX2 the target is missed in more cases: single f32 fft and irfft of 1e5 and 1e6 points take 1.55x to 1.74x, and an f64 fft of 4 strided transforms of 4096 points 1.70x. Only AVX2 has the code that runs several butterfly columns at once.
- Long double is f64, as the package says, so results differ from NumPy's long double loops.
- The last bits of twiddle factors depend on the platform's sin and cos, as in NumPy. The golden files were recorded with glibc 2.39.
- DCT, DST, Hartley, multi-dimensional drivers, threading and prev_good_size are not ported. NumPy does not use them and the package does not ask for them.
- The code for CPUs other than x86-64 was only checked on x86-64, by switching the cfg in a scratch copy: it compiled and all 14 tests passed. It was not built for a real aarch64 target.
