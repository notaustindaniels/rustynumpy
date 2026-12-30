# Differences from NumPy

The reference is NumPy 2.5.3 on Linux x86-64. This page covers intentional
differences and cases where results depend on the platform.

## In progress

* **The C API is in progress.** The slots match NumPy 2.5.3. The headers,
  `np.get_include()`, Cython declarations, math and random archives and f2py are
  available. The [consumer tests](DOWNSTREAM.md) cover only a subset of possible
  callers. In particular, do not rely on the private allocator or dispatch cache
  layouts. User-defined dtypes may supply initialization callbacks, but
  registration rejects element types that own references. Untested uses
  may crash the interpreter.
* The side-by-side installation uses `rustynumpy-config` and `rustynumpy-f2py` to
  avoid replacing NumPy's commands. The compatibility build uses `numpy-config`
  and `f2py`.
* When both packages are installed, create dtypes with the package that
  will consume them. For instance, `numpy.result_type` raises `TypeError`
  for `rustynumpy.dtype("bool")`, and `rustynumpy.result_type` does the
  same for `numpy.dtype("bool")`. The build installed as `numpy` gives
  all dependencies the same dtype classes.

## Private SIMD module

* The Rust implementation of `numpy._core._simd` exposes the CPU targets
  available on the host. The private test intrinsics are separate from
  the kernels used for ordinary array expressions.
* `np.lib.introspect.opt_func_info()` reports the Rust kernels. The
  available signatures and CPU targets depend on the build. A normal
  x86-64 Rust build uses SSE and SSE2 as the baseline. NumPy 2.5.3
  wheels use X86_V2. On Windows the Rust array engine can dispatch
  AVX-512 loops even though both private vector modules stop at X86_V3.
  The environment variables for optional CPU features apply to the
  groups listed in `np._core._multiarray_umath.__cpu_dispatch__`.
* Inputs outside the valid range of a private intrinsic can trigger
  unsafe memory access in NumPy. The port checks both halves of paired
  loads and stores, requires complete lookup tables and uses the fill value
  for a missing final lane of `setf`. A zero integer divisor raises
  `ZeroDivisionError`. On Arm64 the unused fields of the 64-bit
  division parameters are zeroed.
* A vector index below `-len(vector)` raises `IndexError`. NumPy can
  read outside the vector on this input. When converting a sequence,
  the port stops on the first Python exception. NumPy can keep converting
  later values and replace the original exception with `SystemError`.
  See [the input checks](../tests/memory/programs/simd_sequences.py).

## Numbers

* **The last bits of some functions on processors with AVX-512.** There, NumPy calculates
  `exp`, `sin`, `power` and others with a library of Intel (SVML), whose results differ in
  the last one to four bits from those that NumPy itself has on other processors. The port
  always gives the latter.
* **`reduce` and `reduceat` of `arctan2`, `power` and `ldexp` on processors with AVX-512.**
  There, NumPy leaves out most of the numbers: `np.arctan2.reduce([3., 1., 4., 1., 5.])` is
  `arctan2(3, 5)`. The port gives the same result on all processors, which is that of NumPy
  without AVX-512.
* **The last digits on Arm processors.** Compilers for C turn a multiplication and an addition into
  a single operation there, which rounds once instead of twice. So the results of NumPy's Fourier
  transforms, products and `einsum` can end in other digits than on x86 processors. The port
  calculates as on the latter.
* **Signaling NaNs on Arm64.** For an array of 20 signaling `float32` NaNs
  (bits `0x7fa00000`), `fmin` and `fmax` with 2 return 2 here. NumPy 2.5.3
  returned NaNs on Linux Arm64 and Apple Silicon. Both packages returned 2
  for quiet NaNs. On Linux Arm64, NumPy also warned about an invalid value
  in `frexp` with the signaling NaNs. The port gave the same values silently.
* **Complex infinity on Arm64.** For `a = np.array([complex(np.inf, 1)])`,
  the real part of `np.correlate(a, [1])` is NaN here. NumPy can return
  positive infinity for that part.
* **Oversized ranges on Arm64.** Both packages reject `np.arange(2**63)`
  with `ValueError`. The port reports "Maximum allowed size exceeded" and
  NumPy on Arm64 can report "array is too big".
* **Functions of complex numbers on Windows.** NumPy takes `exp`, `sin`, `sqrt` and others from
  Microsoft's C library, the port has its own ones. The last digits differ, and for numbers with
  infinities or NaN also the warnings and a few signs.
* **Three warnings on macOS and Windows.** Apple's C library does not report that the remainder of
  `1.0` and `0.0` is an invalid value, but reports one for `tan` of NaN, and that of newer versions
  of Windows does not report the underflow of `exp2`. NumPy passes that on to the user. The port
  corrects it, so that the warnings are those that one gets on Linux.
* **Floating-point numbers that do not fit into an integer type, on Arm processors.** C leaves
  open what becomes of them. With NumPy it depends on the length of the array: `-5.5` as a
  `uint8` can be 0 or 251, and `1e10` as an `int32` 2147483647 or 1410065408. With the port it
  is always 251, like on other processors, and 2147483647.
* **Which NaN** the result is if two operands are NaN: their signs and spare bits, which
  `np.signbit` shows, may be those of the other operand.
* **LAPACK error handling.** On both [Linux x86-64 runners](https://github.com/notaustindaniels/rustynumpy/actions/runs/52738200708),
  the NumPy wheel skipped `test_xerbla_override` because its error handler
  was not linked in. The Rust wrapper raised the expected `ValueError`
  for an invalid fifth argument to `dorgqr` and the test passed.
* **Linear algebra.** The order of additions can differ from that of the
  BLAS library used by the NumPy wheel, where it also depends on the processor.
  On Apple Silicon, double-precision dot products and small matrix-vector products
  use Accelerate's order, including the alignment of contiguous dot inputs.
  The Rust loops for [small complex products](DOWNSTREAM.md#scipy-hermitian-eigenvectors-on-apple-silicon)
  on Apple Silicon accumulate separate real dot products for matrix-vector
  operations with dimensions 2 through 32 and matrix products with dimensions
  2 through 16. The standalone Rust library retains its portable complex
  BLAS calculation. Scaling the result by complex one can yield a NaN
  where the macOS wheel and Python package give infinity. Larger
  products can also differ in reduction order.
  On Linux x86-64 with AVX-512, double-precision dots and narrow matrix-vector
  products follow OpenBLAS on Skylake-X. Other vector products generally follow
  the AVX2 order of OpenBLAS. Factors of small matrices are those of processors with
  AVX-512, and with them whether a matrix that is singular except for rounding raises
  `LinAlgError`. The rank at the threshold or the order of the eigenvalues of a large
  nonsymmetric matrix can differ. Products of matrices with whole numbers are exact. `lstsq`
  and `svd` always return, also for matrices with infinities or NaN, where LAPACK may run
  forever. `det`, `inv` and `solve` give NaN for a matrix with NaN, where OpenBLAS's search for
  the largest number of a column goes wrong and NumPy may call the matrix singular or return
  ordinary numbers. Only products with at least 192³ multiplications use threads;
  `RNP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` limit their number.
* **Stray floating-point warnings** of NumPy are missing, for example an "overflow" in
  `np.fft.fft` of infinite numbers that comes from the vectorisation of the C++ code, or an
  "invalid value" in products of matrices with infinities that comes from the padding in
  OpenBLAS.

## Strings

* **String storage.** The packed flags, offsets and length headers follow NumPy's
  `StringDType`. The arena grows in stable chunks so that extending it leaves borrowed
  bytes valid. Loops over these arrays still hold the GIL. The C allocator interface
  has a lock for callers working without the GIL.
* **Mistakes of NumPy with `StringDType` are not repeated** where they give wrong results:
  string functions respect the byte order of integers, `argsort(axis=None)` and `lexsort`
  work for arrays that are not contiguous, short strings survive if they are copied onto
  themselves, as by `a.cumsum(out=a)` or `a.flat = a`, and errors about dates do not quote
  what happens to be in memory after the text.
* **Searches in long strings of dtype `U` are right.** If a string has at least 2500
  characters, NumPy's `find`, `count` and similar functions can find some substrings that
  consist of repetitions where they are not, or miss them. For the same reason, NumPy's
  `replace` can write outside of its result.

## Where NumPy crashes, hangs or reads what it must not

The port raises an exception or returns something sensible instead.

* Accesses outside of arrays, in the few places where NumPy trusts its caller, such as
  `numpy.linalg.lapack_lite`, the ufuncs behind `np.strings` with an output that is too
  short, or the states of bit generators, dtypes and arrays (`__setstate__`), raise exceptions
  or are cut off.
* `np.einsum('ii->i', np.ones((0, 3)))` raises a `ValueError` and does not return three
  numbers from somewhere in memory, nor does it if a letter stands for axes of length 0 and
  1. A letter may occur more than 127 times in the subscripts.
* `np.matvec` and similar products with an output whose elements lie in the same place, as in
  a result of `np.broadcast_arrays`, leave the last number there. NumPy leaves the output as
  it was, and its BLAS prints a message.
* Arrays do not leave the memory that they are made for. `np.ndarray(...)` with a negative
  offset, with strides for an empty buffer or with strides and lengths that overflow, a buffer
  in `__array_interface__` that is too small, `a.strides = ...` beyond the ends of the memory,
  a negative length behind a zero in `a.resize`, and `-1` as the number of elements without a
  size raise exceptions. So do references to objects in foreign memory (also in `np.memmap` and
  `np.rec.fromstring`), strides that do not end at references, and an `__array_finalize__` that
  exchanges the memory of a new array.
* Python code cannot pull the memory out from under an operation or a view. If a method of an
  element, an `__array_finalize__` or another thread gives an array another size, shape or dtype
  while it is in use, the operation goes on with the old one. After `a.resize(...,
  refcheck=False)` or `a.__setstate__(...)`, views, iterators and buffers of `a` still have the
  old memory. `a.resize(...)` with `refcheck` always notices views and iterators. The state of a
  dtype that arrays use cannot be set, as this would give their memory another meaning.
* Operations on an object array that contains itself, such as `a == a` or `a.sum()`, raise a
  `RecursionError`. Long chains of arrays, each of which is an element of the next, can be deleted.
* `np.stack` and `np.dstack` of matrices, from which `np.matrix` removes the new axis again,
  either fail as in NumPy or have the right values. NumPy can write to other memory. So does it if
  it transposes a matrix with three dimensions, like `m[..., None]`: the port has the right result.
* `flags.writebackifcopy = False` keeps the memory of a view alive.
* `np.fft.irfft`, `hfft`, `irfft2` and `irfftn` along an axis without elements give zeros
  and do not read what is behind the array.
* `np.vecmat` of complex numbers respects the strides of its output, for example with
  `order='F'`. NumPy writes all of it as if it were contiguous.
* Read-only arrays are never written to. In NumPy, `ufunc.at` does not notice them if there is
  an integer index for every axis, nor does an assignment of a number to `.real` of an array
  without dimensions.
* If an object in an index changes the shape of the array when it is converted, the index is
  checked against the new one. With another number of dimensions, NumPy uses memory that it has
  freed. Closing an iterator while one of its attributes is set is an error in the port.
* `ufunc.at` always broadcasts the second operand like an assignment does. If a
  one-dimensional array has an index with more axes, NumPy adds numbers from beside the operand
  instead.
* If dates or timedeltas do not fit into the unit that they are converted to, there is an
  `OverflowError`. NumPy crashes in `ufunc.at`, and if there are more than 500 of them.
* Arrays with more than 32 axes can be written with `tofile`, and work with `ufunc.at` and an
  in-place `byteswap`.
* Results of operators only replace arrays that nobody can see. NumPy stores a result of 256 KiB
  or more in an operand to which there is one reference, assuming that it is a temporary one. This
  changes elements of object arrays in `np.add(objects, 1)`, the argument of
  `functools.partial(operator.add, array)`, and arrays that have weak references. Therefore only
  the operators themselves do this here, and not functions that call them, such as `abs(a + b)`
  (they do with Python 3.14, which can tell what is a temporary object). Results of such functions
  can have another byte order or memory order than in NumPy.
* An output with a step does not harm the results. In NumPy, `isfinite`, `isinf`, `isnan` and
  `signbit` only write some of them if there are 16 or more, and `np.vecmat` puts complex
  numbers into the gaps, or behind the end of the array.
* Results that NumPy leaves unwritten when a calculation is not finished, such as the output of
  `np.power` after "Integers to negative integer powers are not allowed", hold what has been
  calculated so far, and zeros or old values in the rest. `np.unpackbits` with a `count` adds
  zeros also if there is nothing to unpack, and so does `np.fromstring` if there are fewer
  numbers in the text.
* Reductions of numbers into object arrays, such as `np.mean([1, 2], out=...)`, and running
  totals into arrays without dimensions work or raise an exception.
* Arrays in Fortran order whose dtype is a subarray have the right values. For
  `np.array([1, 2], dtype=('i4', 2), order='F')`, NumPy writes each pair in one piece, although
  its numbers do not lie next to each other: some are overwritten, others never set.
* The common dtype of two subarray dtypes has the size of its elements. NumPy keeps the size of
  the first one, which is 6 for `np.promote_types(('i2', 3), ('i4', 3))`. Therefore fields
  overlap if `np.concatenate` joins structured arrays with such fields.
* `__array_struct__` works for arrays of text. NumPy takes the number of their bytes for that
  of their characters, and reads four times as much memory as there is.
* A buffer that has no elements, and whose shape was not asked for, does not become an array.
  An example is `np.asarray(np.zeros(0).__buffer__(0))`. NumPy reads an element nevertheless.
* Dates with a multiple of zero (`[0D]`, `[D/0]`), `np.random` distributions with extreme
  arguments (`zipf(2000)`, `vonmises(0, 1e17)`), sorting `float16` with AVX-512 on processors
  without AVX512-FP16, lists that contain themselves in object arrays, `np.busday_count` with
  the last possible dates, `np.fill_diagonal` with a duration for an array of durations
  without a unit, `np.take(np.zeros((0, 0)), [0], axis=0, mode='wrap')`, `tofile`, `byteswap`
  and `np.add.at` for arrays with more than 32 dimensions, and memory maps of strings without a
  size work or raise an exception.
* In `np.random`, exceptions are raised for an `out` that is no array, for bounds without
  elements if `integers` or `randint` have a `size` with some, for methods with another object
  as `self`, such as `np.random.Generator.random(5)`, and if a seed sequence that is written in
  Python returns too few numbers.
* Standalone subarray descriptors can nest beyond 100 levels. Storage and structured
  fields still have a 100-level limit and raise `RecursionError` beyond it. This protects
  recursive operations on arrays. The ordinary limit on array dimensions also applies.
* A dtype such as `np.dtype((np.dtype(('i4', 0)), 64))` describes 64 bytes
  of padding on an empty subarray. Expanding its shape leaves no room for
  them. Binary `fromfile` consumes the padding separately and returns an
  empty inner axis. Constructing arrays or larger dtypes with inconsistent
  sizes raises an exception before anything can write past the buffer.
* Neighborhood iterators work wherever they are moved to. In a one-dimensional array, NumPy's
  still show the surroundings of the first elements after `PyArray_ITER_GOTO1D`.
* `np.nditer` and `np.nested_iters` show zeros if there is something to iterate over although an
  array has no elements. With buffers, `index` is that of the first element in them, as
  `multi_index` is in NumPy. An iterator with `delay_bufalloc` cannot be used before its
  `reset()`, and if an element cannot be converted, those that follow it keep their values.
  New outputs with a dtype like `('i4', 5)` are written completely. If the loop has a single
  step, NumPy can fail, or write only the first of the five numbers and leave the others as they
  are in memory. With the flag `ranged`, all elements of the range are visited, and none behind
  it. NumPy skips most of them if there is an index as well, and forgets the end of the range if
  the external loop is enabled later. If the range is empty, a copy of the iterator offers zeros
  after `reset()`. That of NumPy offers what is in the buffers of the original, even if they
  have been freed.
* `arr.flat[True]`, the current element, raises an `IndexError` behind the last one, and an
  `np.broadcast` object ends if one of its `iters` has been used up. Numbers other than 0, 1 and
  2 are no `mode` for `np.take`, `np.put` and the like.
* Lengths that do not fit into an integer raise an exception. In NumPy, `np.arange(2**63)` is an
  empty array.
* Dates and times with a unit cannot be assigned to `arr.flat` if those in `arr` have none.
* Scalars have working methods if their class has another base before that of NumPy, as in
  `class Length(Named, np.float64)`. Like in NumPy, their `dtype` is `object`, but there
  `item`, `astype`, `sum`, `copy` and many others crash, because they take the number for a
  reference to an object.
* If an operation fails that has to convert its operands, such as `c **= b` with different types
  of integers and a negative number in `b`, there can be zeros in its output. In NumPy, there
  can be anything that was in the memory before.

NumPy's other mistakes are repeated if somebody could rely on them, for example that
`np.lexsort` reverses the characters of byte-swapped strings.

## Python

* **Pickles name the package `rustynumpy`**, so that NumPy cannot read them. `np.load` reads
  object arrays that NumPy has saved, but `pickle.load` does not. Files in the formats `.npy`
  and `.npz` without objects are the same in both.
* `np.show_config()` describes the Rust build. `rustynumpy.__version__` is the version of
  NumPy, and `rustynumpy.__rustynumpy_version__` that of the port.
* While an array is being transposed, `__array_finalize__` sees the strides that the result
  is going to have. In NumPy, they are those of an array without gaps.
* Functions such as `take`, `put`, `putmask` and `argmax` make a copy for themselves if indices have
  another dtype than they need, or if an output shares memory with an input or cannot be written to
  directly. In NumPy, this copy is an instance of the class of the array, and `__array_finalize__` is
  called for it. In the port, no class sees it.
* If several comparisons or additions of an object array fail, only the first exception is
  raised, and the loop stops there. NumPy may go on.
* `np.nditer` holds no references to the Python objects of its dtypes, which only
  `sys.getrefcount` shows.
* Names and titles of fields are always plain `str` objects. NumPy keeps those of subclasses,
  such as `np.str_('x')` from an array of names, and shows them like that, also if a field
  that is asked for does not exist. They cannot have a surrogate without its partner in them,
  such as `'\udc80'`.
* More or less memory is used in places: sorting needs a buffer that NumPy does not need, the
  plans of Fourier transforms are kept (at most 128 MiB), and `take` and `repeat` do not copy an
  array first if its elements are not next to each other. An array object itself is 16 bytes
  larger, which `sys.getsizeof` does not tell.
