# Notes for every package in crates/core (and above)

Read docs/ARCHITECTURE.md, then skim `crates/core/src/{lib,args,error,errstate,operand,scalar,storage,strided,element,pyint}.rs`, `dtype/mod.rs`, `dtype/class.rs`,
`array/{mod,access,assign,ops}.rs`, `cast/mod.rs`, `ufunc/mod.rs`, `ufunc/call.rs`, `loops/kernel.rs`, `index/mod.rs`, `dtype_ops.rs`, `object/mod.rs`. They are short, compile, and define
the types everybody shares. A function that returns `NotImplemented ... not implemented yet` is a stub that a package fills in.

## Working at the same time as others
* Each file belongs to exactly one package (list below). You may add files below your own files' directories. Do not fill in stubs of other packages, not even
  temporarily; do not change shared signatures unless they are wrong for your purpose, and then list the change under "shared_fixes".
* Packages of the same wave are merged one after the other while you work. Before your final tests run `git merge full`, fix what breaks,
  and rely on what has arrived. Some packages you build on may still be in review: their interface stays, details may improve. If one of their functions is wrong, fix it only if
  the reviewer has not done so already (merge `full` first).
* If a behaviour of yours needs a package that is still missing at the end, write the golden cases anyway and put them into a test of their own marked
  `#[ignore = "late: needs <package id>"]`. A later package collects these. Say so in your report. Nothing else may be ignored.
* Array functions are tested with the harness of docs/TESTING.md (`run_golden!`, `Golden.case`), which also handles object and string arrays. If you need more from it, extend it
  (testkit is shared: keep changes small and general).
* When you finish, search the tests for `late: needs <your package>`: enable them, and fix what they find.

## Files and owners in core
F-dtype: dtype/{parse,names,structured}.rs, dtype/pep3118.rs (new) | F-promote: dtype/{promote,info}.rs | F-array: array/{shape,broadcast,overlap,stride_tricks,flags(new),view(new)}.rs
F-create: create.rs, array/{access,assign}.rs, index/basic.rs | F-cast: cast/{mod,numeric,strings,structured}.rs | F-ops: dtype_ops.rs
F-ufunc: ufunc/{call,dispatch,buffer,user}.rs, loops/{basic,kernel}.rs | F-resolve: ufunc/resolve.rs | F-reduce: ufunc/{reduce,accumulate,gufunc,pyfunc}.rs
F-object: object/, loops/object.rs, cast/object.rs | W-arith-a: loops/arith.rs | W-arith-b: loops/arith_ext.rs | W-math: loops/math.rs | W-compare: loops/compare.rs, compare.rs
W-index: index/{advanced,at,funcs}.rs | W-sort: sorting/ | W-datetime: datetime/{funcs,ufuncs}.rs, cast/datetime.rs | W-nditer: iter/ | W-reduce: reductions/ | W-build: manip/
W-linear: linear/{products,ufuncs}.rs | W-einsum: linear/einsum.rs | W-print: printing/, array/fmt.rs | W-raw: raw/ | W-strings: strings/{fixed,chararray}.rs
W-vstring: strings/vstring/, cast/vstring.rs | W-npy: io/npy.rs | W-textio: io/text.rs
A single file may become a directory module of the same name.

## Names
`/tmp/claude-0/s/451962231063/scratchpad/bin/names.py <package>` lists every public NumPy name your package has to provide, with NumPy's signature and, for ufuncs, the loop types. It is the checklist for completeness; docs/ownership.toml says which Rust module has which name.
Every ufunc exists already as a `static` with its type table (`ufunc/table.rs`, `umath.rs`); packages under `loops/` supply the kernels for its rows and never change the table except to fix a mistake.

## API habits (docs/ARCHITECTURE.md sections 3.2 and 7 are binding)
* Functions carry NumPy's names and take their required arguments; options go into `foo_with(.., &FooOpts)`. The Python extension will call the `_with` forms and passes everything Python passes, so every
  keyword of the Python function must be reachable, `out=`, `where=`, `casting=`, `order=`, `dtype=` and `copy=` included.
* Methods of ndarray are inherent methods; the free function of the same name calls them. Free functions live in the module that owns them and are `pub`; the facade crate re-exports them later.
* Where NumPy treats Python objects specially (subclasses, `__array_function__`, `__array_ufunc__`, sequences), that is the Python layer's job. Core sees arrays, weak numbers and Rust values.
* Exact error kinds and messages, in NumPy's order of checks: the first problem NumPy reports is the one we report.
* Pick the cheap path for small arrays: no allocation and no `LoopNest` where a direct answer exists. `SmallVec` types `Dims`/`Strides` hold shapes.
