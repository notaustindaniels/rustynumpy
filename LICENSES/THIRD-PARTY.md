# Third-party licenses

rustynumpy ports NumPy (BSD 3-Clause, see `../LICENSE`). NumPy itself bundles
algorithms by other authors. Where rustynumpy ports those too, their terms apply
to the corresponding Rust code:

| part | ported from | license |
| --- | --- | --- |
| `crates/core` (`pytext`: Python's text forms and parsing of numbers) | CPython's algorithms, Python Software Foundation | [PSF 2.0](python.txt) |
| `crates/core` (`strings::search`) | CPython's `fastsearch.h` as adapted by NumPy | [PSF 2.0](python.txt) |
| `crates/core` (`strings::fixed`: text encodings, `%` formatting) | CPython's codecs and formatting, Python Software Foundation | [PSF 2.0](python.txt) |
| `crates/core` (`strings::unicode_tables`) | generated from the Unicode Character Database | [Unicode 3.0](unicode.txt) |
| `crates/fft` | pocketfft, Max-Planck-Society | [BSD 3-Clause](pocketfft.md) |
| `crates/linalg` | reference LAPACK and BLAS | [modified BSD](lapack.txt) |
| `crates/math` (Dragon4) | Ryan Juckett's Dragon4 | [MIT](dragon4.txt) |
| `crates/math` (complex functions) | msun, FreeBSD | [BSD 2-Clause](msun.txt) |
| `crates/math` (`clog` where the C library has no good one) | CPython's `cmath` as adapted by NumPy | [PSF 2.0](python.txt) |
| `crates/random` | randomgen, Kevin Sheppard | [NCSA / BSD 3-Clause](random.md) |
| `crates/random` (distributions, ziggurat) | NumPy and Julia | [BSD 3-Clause / MIT](random-distributions.md) |
| `crates/random` (MT19937) | Matsumoto, Nishimura, Roy, Wagner | [BSD 3-Clause / MIT](random-mt19937.md) |
| `crates/random` (PCG64) | Melissa O'Neill | [MIT](random-pcg64.md) |
| `crates/random` (Philox) | D. E. Shaw Research | [BSD 3-Clause](random-philox.md) |
| `crates/random` (SeedSequence) | Melissa O'Neill | [MIT](random-seed-sequence.md) |
| `crates/random` (SFC64) | Chris Doty-Humphrey, Melissa O'Neill | [MIT](random-sfc64.md) |
| `crates/random` (SplitMix64) | Sebastiano Vigna | [public domain](random-splitmix64.md) |

Changes to the CPython algorithms: they are rewritten in Rust, work on byte slices and code points instead of
Python objects, and return Rust errors.
