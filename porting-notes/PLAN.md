# Work packages

Reference source: `/tmp/claude-0/s/451962231063/scratchpad/ref/numpy-2.5.3/numpy` (called `$NP` below).
Python with real NumPy 2.5.3, pytest, hypothesis: `/tmp/claude-0/s/451962231063/scratchpad/pyenv/bin/python`.
Contract: `docs/ARCHITECTURE.md` in the repository. All `core/...` paths are under `crates/core/src/`.

"Methods" means inherent methods on `NdArray` in addition to free functions.

---------------------------------------------------------------------------

## Stage F: foundation (merged before anything else starts)

### F-math  (`crates/math`)
NumPy: `_core/src/npymath/*`, `_core/src/common/half*.hpp`, `_core/src/multiarray/dragon4.[ch]`, `_core/src/umath/funcs.inc.src` (gcd/lcm...), `_core/src/umath/loops_modulo*`, `npy_math_complex.c.src`, `ieee754.*`.
Deliver:
* `fpe`: `FpFlags` {DIVIDE=1, OVERFLOW=2, UNDERFLOW=4, INVALID=8}, `clear()`, `get()`, `raise()`; x86-64 MXCSR and aarch64 FPSR via inline asm (stable), no-op fallback. Must act as an optimisation barrier around loops.
* `half`: conversions to/from f32/f64 with NumPy's rounding, NaN payload and FP-status behaviour; `nextafter`, `spacing`, `divmod`, comparisons.
* `real`: trait `Real` for f32/f64 (and f16 through f32) with all libm functions NumPy uses; where Rust's std is less accurate than libm (`asinh`, `acosh`, `atanh`, ...) use a better implementation. `logaddexp`, `logaddexp2`, `heaviside`, `nextafter`, `spacing`, `copysign`, floor `divmod`, Python-style `remainder`, `rint`, `deg2rad`, `gcd`, `lcm`, integer power.
* `cmath`: C99 Annex G complex functions as in npy_math_complex (`csqrt cexp clog cpow csin ccos ctan csinh ccosh ctanh casin cacos catan casinh cacosh catanh cabs carg`), NumPy's complex power special cases, Smith division, lexicographic comparisons with NaN rules.
* `dragon4`: port of Dragon4 with every option of `format_float_positional`/`format_float_scientific` for f16/f32/f64 (`unique, precision, fractional, trim, sign, pad_left, pad_right, exp_digits, min_digits`).

### F-dtype  (`core/dtype/*`, `core/limits.rs`, `core/numerictypes.rs`)
NumPy: `_core/src/multiarray/{descriptor.c,common_dtype.c,abstractdtypes.c,convert_datatype.c (can_cast/promotion parts),dtypemeta.c,hashdescr.c}`, `_core/{_dtype.py,_internal.py,getlimits.py,numerictypes.py,_type_aliases.py}`, `_array_api_info.py`, `lib/_type_check_impl.py (common_type, mintypecode)`; datetime *metadata* only from `datetime.c` (unit parsing, gcd, can_cast between units).
Deliver:
* `parse.rs`: `DType: FromStr` for every string NumPy accepts: names, aliases, char codes, `<f8`, `S10`, `U5`, `V8`, `M8[25us]`, comma strings `"i4, (2,3)f8, S5"`; NumPy's error messages.
* `structured.rs`: checked construction from (name/title, dtype, shape) lists, from dicts of names/formats/offsets/titles/itemsize, `align=True`; `descr`, `names`, `fields`, field subset/`repack_fields`-style helpers, renaming.
* `fmt.rs`: `str`, `repr`, `name`, `str()` typestring, `descr`, exactly as NumPy.
* `newbyteorder`, `isbuiltin`, `isnative`, `hasobject`, `alignment`, `flags`.
* promotion and casting rules for *all* dtypes: `promote_types`, `result_type` (arrays, dtypes and weak scalars, NEP 50), `can_cast` with every casting level, `min_scalar_type`, `common_type`, `issubdtype`, `isdtype`, the abstract scalar type hierarchy, `sctypes`, `typecodes`, `sctypeDict`.
* `finfo`, `iinfo` with every attribute and their `repr`/`str`.

### F-array  (`core/array/*`, `core/index/basic.rs`, `core/overlap.rs`, `core/broadcast.rs`, `core/create/basic.rs`)
NumPy: `_core/src/multiarray/{shape.c,ctors.c,convert.c,getset.c,flagsobject.c,array_assign_*.c,arrayobject.c,refcount.c}`, `_core/src/common/{mem_overlap.c,array_assign.c}`, `mapping.c` (basic indexing only), `lib/_stride_tricks_impl.py`.
Deliver:
* reshape (all orders, `-1`, no-copy detection, `copy=` argument), ravel, flatten, transpose, swapaxes, moveaxis, rollaxis, squeeze, expand_dims, `permute_dims`, matrix_transpose, `atleast_*`, view with another dtype (last axis rules), `getfield`/field views, `real`/`imag` views, resize, `byteswap`, `newbyteorder` views, `as_strided`, `sliding_window_view`, `broadcast_to`, `broadcast_shapes`, `broadcast_arrays`.
* basic indexing: `Index` enum, the `s![]` macro (`s![1.., ..;2, -1, NewAxis, Ellipsis]`), `a.i(..)`-style getters returning views and setters; NumPy's IndexError messages.
* creation: `array` from nested Rust arrays/Vecs/slices/scalars, `asarray`, `zeros/ones/empty/full` and `_like` variants with dtype/order/shape, `copy`, `ascontiguousarray`, `asfortranarray`, `require`.
* assignment: `assign`, `copyto(dst, src, casting, where)`, `fill`, `putmask`-free masks; overlap-safe; correct refcounting for object and structured dtypes.
* `overlap.rs`: exact solver port (`shares_memory`, `may_share_memory`, `max_work`, internal overlap).
* scalar access for every dtype: `item`, `itemset`-like setters, `Scalar` <-> memory for strings, datetimes, void/structured, object, byte-swapped data.

### F-cast  (`core/cast/*`)
NumPy: `_core/src/multiarray/{dtype_transfer.c,lowlevel_strided_loops.c.src,convert_datatype.c,array_method.c,arraytypes.c.src}`, `_core/src/common/npy_*`.
Deliver:
* complete numeric matrix with FP-status behaviour of NumPy, byte-swapped and unaligned data, `casting="same_value"` checks, ComplexWarning, `astype(dtype, order, casting, subok-free, copy)` with NumPy's errors.
* structured to structured, subarray broadcasting, void, field-wise conversion, scalar to structured.
* hooks so that `strings`, `datetime`, `vstring`, `object` modules plug in their casts: each exports `fn cast_from(from, to) -> Option<Result<CastLoop>>`.
* in-place byte swap, strided copy with specialised sizes, masked copy.
* datetime/timedelta unit conversion casts are in W-datetime; string casts in W-strings; object casts in F-object.

### F-ufunc  (`core/ufunc/*`, `core/errstate.rs`, `core/operand.rs`, `core/loops/arith.rs` (add, subtract, multiply only), `core/umath.rs`, `core/array/ops.rs`)
NumPy: `_core/src/umath/{ufunc_object.c,dispatching.cpp,ufunc_type_resolution.c,reduction.c,legacy_array_method.c,extobj.c,override.c}`, `_core/code_generators/generate_umath.py`, `_core/_ufunc_config.py`.
Deliver: everything in section 4 of the architecture document: types, builder, registry, type resolution (all special resolvers of `ufunc_type_resolution.c`, NEP 50 weak scalars, `dtype=`/`signature=`), execution (trivial fast path, buffered path, overlap, `where`, `out`, output allocation in K order), `reduce` (axis tuples, keepdims, initial, where, dtype, identity rules, object/empty behaviour), `accumulate`, `reduceat`, `outer`, `at`, gufuncs (`axes`, `axis`, `keepdims`, optional and fixed-size core dims), `resolve_dtypes`, errstate, `frompyfunc`-style dynamic ufuncs from Rust closures, public function wrappers, operators and in-place operators.

### F-testkit  (`crates/testkit`, `tools/golden/*`, `.github/workflows/ci.yml`)
Deliver the golden harness of section 9: Python writer, Rust reader/comparator, layouts (`C`, `F`, strided, reversed, unaligned, byte-swapped, 0-d, broadcast), ULP/relative tolerances, readable failure output, `run_golden!` style macro, plus golden tests for numeric casts (all pairs, special values) as the worked example, and a README section for authors.

### F-object  (`core/object/*`)
Deliver `object::Value` (None, bool, big int, float, complex, str, bytes, list, tuple, array, custom trait object) with Python semantics for arithmetic, comparison, hashing, `repr`; the default `ObjectRuntime`; object casts to/from numbers and strings; `loops` for object dtype for every ufunc (`extra_loops`), including method-call fallback for math functions, comparison loops returning bool or object, logical functions returning operands, reductions with `None` initial.

---------------------------------------------------------------------------

## Stage W1: numpy._core modules (parallel)

* **W-arith** `loops/arith*.rs`: every arithmetic, division, modulo, power, shift, bitwise, gcd/lcm, sign, absolute, square, reciprocal, ... loop for all types, with integer overflow/zero-division behaviour, SIMD-friendly fast paths, `divmod`, `float_power`, `bitwise_count`, `matmul`-free. (`loops.c.src`, `loops_arith*`, `loops_modulo*`, `fast_loop_macros.h`, `loops_utils.h.src`)
* **W-math** `loops/math*.rs`: exp/log/trig/hyperbolic/rounding/classification/frexp/ldexp/modf/nextafter/spacing/hypot/arctan2/logaddexp/heaviside/fmod..., real and complex. 
* **W-compare** `loops/compare*.rs`, `loops/logical*.rs`, `loops/minmax*.rs`: comparisons incl. mixed signed/unsigned and Python-int out-of-range comparisons, logical, maximum/minimum/fmax/fmin, clip, `isclose`/`allclose`/`array_equal`/`array_equiv`.
* **W-reduce** `core/reduce/*`: sum prod mean var std min max ptp any all argmin argmax cumsum cumprod cumulative_* count_nonzero average-free, `where`, `initial`, `correction`/`mean`, `round`, `trace`, with method forms; bit-exact pairwise sums. (`calculation.c`, `_methods.py`, `fromnumeric.py`, `argfunc.dispatch.c.src`)
* **W-sort** `core/sort/*`: quick/heap/merge/tim/radix sorts, stable and descending, argsort, partition/argpartition, lexsort, searchsorted, NaN ordering, all dtypes incl. strings/structured/datetime, `sort_complex`, `unique` hash kernels. (`npysort/*`, `item_selection.c`, `unique.cpp`)
* **W-index** `core/index/*`: advanced indexing get/set, boolean masks, field indexing, `take put choose compress extract nonzero flatnonzero argwhere where repeat diagonal take_along_axis put_along_axis putmask place ravel_multi_index unravel_index ix_ diag_indices`. (`mapping.c`, `item_selection.c`, `compiled_base.c`)
* **W-manip** `core/manip/*`: concatenate stack vstack hstack dstack column_stack block split family tile roll rot90 flip append insert delete resize-free pad-free, `unstack`. 
* **W-linear** `core/linear/*`: dot vdot inner outer matmul matvec vecmat vecdot tensordot kron cross correlate convolve + blocked GEMM/GEMV/SYRK kernels with runtime SIMD dispatch; einsum (`c_einsum`), `einsum_path`, optimize modes.
* **W-nditer** `core/nditer/*`: full NpyIter port (all flags, buffering, external loop, reduction, multi_index, C/F index, ranges, copy-if-overlap, writeback), `nested_iters`, `ndindex`, `ndenumerate`, `broadcast` object, `flatiter`.
* **W-datetime** `core/datetime/*`: ISO parsing/formatting, unit conversion casts, arithmetic loops, NaT rules, busday functions, `datetime_as_string`, `datetime_data`.
* **W-strings** `core/strings/*`: bytes/str casts to and from everything, all string ufuncs and `numpy.strings`/`numpy.char` functions, comparison loops.
* **W-vstring** `core/vstring/*`: StringDType storage (packed small/medium/long strings), NA handling, casts, ufuncs, sorting hooks.
* **W-print** `core/print/*`: array2string and all options, repr/str of arrays, scalars, dtypes, structured, datetime, `format_float_*`, printoptions, legacy modes. 
* **W-create** `core/create/*`: arange linspace logspace geomspace eye identity tri tril triu vander diag diagflat fromfunction frombuffer fromstring fromfile tofile fromiter tobytes indices meshgrid mgrid ogrid r_ c_.
* **W-io** `core/io/*` + `crates/lib/src/npyio/*`: `.npy` format all versions, npz (own zip writer/reader + deflate), loadtxt/savetxt/genfromtxt/fromregex, memmap, DataSource-local files.

## Stage W2: packages on top (parallel; kernels of L, X and R can start with W1)

* **L-factor** LU, solve, inv, det, slogdet, Cholesky, QR (blocked, all modes); **L-eig** Hessenberg/QR algorithm, symmetric tridiagonal, eigh/eig for real and complex; **L-svd** bidiagonalisation + SVD, lstsq, pinv, matrix_rank, cond, norms and all remaining `numpy.linalg` functions.
* **X-fft** pocketfft port (radix kernels, Bluestein, real transforms, any length, f32/f64) and the `numpy.fft` API.
* **R-bitgen** SeedSequence, MT19937, PCG64, PCG64DXSM, Philox, SFC64, jump/advance/spawn/state; **R-dist** distributions (ziggurat, bounded ints, ...) bit-exact; **R-api** Generator; **R-legacy** RandomState.
* **B-func** (three packages) `_function_base_impl.py`; **B-nan/hist/pad/set** nanfunctions, histograms, arraypad, arraysetops; **B-misc** index_tricks, twodim, shape_base, type_check, ufunclike, scimath, poly1d family, utils, arrayterator; **B-rec** recfunctions, `rec`.
* **P-poly** (two packages) six series modules and classes, printing.
* **M-ma** (two packages) core and extras/mrecords.
* **T-testing** `numpy.testing` assertions; **T-matrix** `np.matrix`, `matlib`; **T-facade** facade crate, docs, examples.

## Stage Y: Python extension

Replaces `_multiarray_umath`, `_umath_linalg`, `lapack_lite`, `_pocketfft_umath`, `numpy.random.*` and the C test helper modules. NumPy's own Python layer runs on top; NumPy's test suite is the acceptance test (50,370 tests pass on real NumPy here).
