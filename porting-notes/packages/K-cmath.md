# K-cmath: complex functions from the C library  (crates/math/src/cmath.rs, cmath/{inverse,clib,fallback}.rs)

`crates/math/src/cmath.rs` is merged and gives the right bits, but `cexp clog csqrt ccosh csinh ctanh` (and what is built on them) follow the algorithms of glibc, which is LGPL. This project is BSD-3-Clause,
so that code has to go. NumPy itself solves this simply: `npymath/npy_math_complex.c.src` calls the C99 functions of the platform where they exist and otherwise uses its own code derived from FreeBSD's msun (BSD). Do the same.

1. `cmath/clib.rs`: `unsafe extern "C"` declarations of `cexp clog csqrt cpow ccos csin ctan ccosh csinh ctanh cacos casin catan cacosh casinh catanh` for both precisions, on `num_complex::Complex<f64>`/`<f32>` (`#[repr(C)]`).
   C's `double _Complex`/`float _Complex` and a struct of two such floats are passed and returned the same way on x86-64 System V and AArch64 (state the ABI rule in the SAFETY comment and prove it with tests that call every function with four distinct values). Use the platform's
   functions only for `all(unix, any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))`; everything else takes the fallback. Bind like `real/clib.rs` does (same style, `safe fn` where every argument is allowed).
   Look at `npy_math_complex.c.src` and `meson.build` for functions that NumPy does not take from some C libraries (`HAVE_C...` undefined for old glibc, musl, macOS) and follow it where it matters on current systems.
2. `cmath/fallback.rs`: NumPy's own versions of these functions, ported from `npy_math_complex.c.src` (msun), nothing else. The inverse functions in `inverse.rs` are already that port: move or keep them, as you like. Write from NumPy's source, not from the present code and not from memory of glibc.
   Then delete all code that follows glibc, including its helper functions and the comments that say so. `git grep -i glibc crates/math` may only find remarks about results, not about algorithms.
3. `cpow`: NumPy's `npy_cpow` (its special cases and the loop for small integer exponents), then the C library's `cpow`, or the fallback `cexp(b * clog(a))` as written there. `clog2 clog10 clog1p cexp2 cexpm1` as in `umath/funcs.inc.src` (`nc_*`).
4. The public names, generics (`F: Float`) and signatures of `cmath` do not change: other packages use them now. Dispatch from the generic function to the C function through the `Float` trait or a sealed helper, without cost at run time.
5. Flags: the C functions set them; check that nothing is lost by inlining or reordering (`fpe` module text; the golden tests also in optimised inlined loops of 1 to 11 elements, as the present `loop` records do).
Tests: the golden files `math_complex_c8/c16` stay and must now pass *exactly* (0 ULP) for all functions on this machine, the inverse ones included: remove their tolerance. The fallback gets its own test run over the same records with a documented bound per function (call it through a test-only path or a hidden `#[doc(hidden)] pub mod`),
because nobody else will ever see it fail. A fuzz run against NumPy with a million arguments per function and type.
Speed: `cexp`, `clog`, `csqrt`, `cpow` per element not slower than NumPy's loops.
Documentation: module text, `LICENSES/THIRD-PARTY.md` row for the complex functions (msun, BSD-2) stays right.
