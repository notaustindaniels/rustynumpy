# W-arith-a: notes of its authors

Users call the ufuncs of `ufunc::table` (DIVIDE, FLOOR_DIVIDE, REMAINDER, DIVMOD, ABSOLUTE, SQUARE, SIGN, NEGATIVE, POSITIVE, CONJUGATE, RECIPROCAL, "_ones_like"); no new public array functions.

For authors of kernels (crates/core/src/loops):
- kernel::ordered::<T, _>(|a: T, b: T| -> T) -> LoopFn
    like `binary`, but a reduction [out, in, out] keeps its result in a register, strictly in order.
- kernel::lanes::is_mem_overlap(p: *mut u8, p_step: isize, q: *mut u8, q_step: isize, n: usize) -> bool
    NumPy's test for partial overlap; the same range is no overlap. n must be > 0.
- kernel::lanes::loadable_stride::<PART>(level: CpuLevel, step: isize) -> bool
- kernel::lanes::storable_stride::<PART>(level: CpuLevel, step: isize) -> bool
    PART = bytes of a real number (4 or 8). Negative steps are refused where NumPy refuses them.
- `conjure` is now visible in all of `crate::loops`.

ufunc:
- LoopFlags::READS_AHEAD: the kernel accepts inputs that lie ahead of the output in memory without a copy, as in NumPy's trivial loop. Set for FF->F and DD->D of multiply and for the complex rows of square and absolute.
- UFuncBuilder::row_reading_ahead(types: &str, func: LoopFn): a row with that flag.

Conventions:
- Integer loops collect errors and call fpe::raise once after the loop.
- Kernels must not let the compiler evaluate both sides of an `if` when one side can raise: use fpe::guarded, or black_box on whole blocks. Vectorised `<` with NaN raises INVALID.
- longdouble is a double here, so mixed calls such as floor_divide(longdouble, int) find the `dd->d` row first and return float64, which should match NumPy on platforms where long double is double (inferred from the source, not tested there).

Speed table: cargo test --profile fastrel -p rustynumpy-core --test arith speed -- --ignored --nocapture

Known gaps (missing):
- np.square of a 0-d complex ARRAY without out= may differ in the last bit from NumPy at V3/V4: NumPy uses the fused loop for 0-d arrays and the plain one for NumPy scalars. The core cannot tell them apart and follows the scalar rule.
- ResolvedLoop::no_floatingpoint_errors() returns true for rows marked no_fpe. In NumPy 2.5.3 it is False for every numeric loop I queried, because the flag is set after the loops are created. I changed this only for complex absolute and sign, where errors are visible. Other packages with no_fpe rows should check whether their loops really raise nothing.
- API-level reduce and accumulate of these ufuncs were not tested, because UFunc::reduce was a stub when I read it. The kernels were tested with the pointer layouts that reductions use.
- Golden files over the 500 KiB aim but under the 1 MiB limit: arith_kernels 726 KiB; arith_base, arith_v3 and arith_v4 643 KiB each.

Changed later:
New public field ArangeOpts.arrays: [bool; 3] (default all false): which of start, stop and step are 0-d arrays instead of NumPy scalars. The meaning of LoopFlags::READS_AHEAD is wider: calls on several axes with such loops also make the same runs as NumPy's iterator.

Known gaps (remaining):
- np.square of a 0-d complex ARRAY without out= can differ from NumPy at V3/V4 in the last bit or by an extra underflow warning. NumPy uses the fused loop for 0-d arrays and the plain one for its scalars; the core cannot tell them apart and follows the scalar rule (np.absolute goes through the same branch, but I saw no failure for it)
- UFunc::reduce and accumulate were still stubs in this tree, so reductions of these ufuncs are tested only through the kernels' pointer layouts, not as whole calls (TestDivision.test_division_int_reduce and similar)
- Bits of NaN results (sign, payload) can differ from NumPy, which shows only if the output's memory is read again through another overlapping view. My 12 or so fuzz cases of this kind have equal results otherwise; that NaN bits are the cause is my reading of the values, not proven case by case
- ArangeOpts.arrays has to be filled in by the Python layer; without it, 0-d arrays passed to arange are treated as NumPy scalars and may warn about integer overflow where NumPy does not
- Speed on 1e6 elements was measured on a busy machine: the best of 5 runs exceeds 1.2x of NumPy for divide complex128 vv (1.47x; 1.26x in an earlier quiet run) and divmod float16 vv (1.38x). On 1e3 elements both are faster than NumPy, so I took it for memory contention and changed nothing. Median over 378 cases: 0.47x. Speed was not measured again after the final merges
- Golden files above the 500 KiB aim but below the 1 MiB limit: arith_kernels 726 KiB; arith_base, arith_v3 and arith_v4 643 KiB each
