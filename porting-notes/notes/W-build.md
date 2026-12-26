# W-build: notes of its authors

All in rustynumpy_core::manip. foo(..) uses NumPy's defaults; foo_with(.., &FooOpts{..Default::default()}) takes the options.
JOIN (arrays: &[A], A: Borrow<NdArray>)
 stack(arrays, axis), stack_with(.., &StackOpts{out,dtype,casting}); vstack/hstack(arrays), vstack_with/hstack_with(.., &JoinOpts{dtype,casting})
 column_stack(arrays), dstack(arrays) -> NdArray; unstack(&x, axis) -> Vec<NdArray> (views)
 block(impl Into<Block>); enum Block{Array(NdArray), List(Vec<Block>)}, From numbers, arrays, Vec, [_;N]
 append(&a, values, axis)   (Axis::None flattens)
SPLIT (Vec of views)
 split/array_split(&a, sections, axis), hsplit/vsplit/dsplit(&a, sections)
 enum Sections{Count(isize), Indices(Vec<isize>)}, From ints and lists, TryFrom<&NdArray>
REARRANGE
 tile(&a, reps); flip(&m, axis), fliplr, flipud (views); rot90(&m), rot90_with(&Rot90Opts{k,axes}) (view)
 roll(&a, shift: impl IntoArray, axis)
 insert(&a, obj: impl Into<Index>, values: impl IntoArray, axis), delete(&a, obj: impl Into<Index>, axis)
   obj: int, slice/range, list, or integer/bool array
 trim_zeros(&a), trim_zeros_with(&TrimZerosOpts{trim: TrimZeros, axis}); TrimZeros: FromStr
 take_along_axis(&a, &indices, axis); put_along_axis(&a, &indices, values, axis) -> Result<()>
   the default axis -1 has to be written out
DIAGONALS, MATRICES (k: isize)
 diag(&v,k), diagflat(&v,k), tril(&m,k), triu(&m,k)
 fill_diagonal(&a, val), fill_diagonal_with(.., &FillDiagonalOpts{wrap}) (in place)
 eye(n), eye_with(n,&EyeOpts{m,k,dtype,order}); identity(n), identity_with(&IdentityOpts{dtype})
 tri(n), tri_with(n,&TriOpts{m,k,dtype}); vander(&x), vander_with(&x,&VanderOpts{n,increasing})
 Vec<NdArray>: diag_indices(n,ndim), diag_indices_from(&a), tril_indices/triu_indices(n,k,m: Option<isize>),
   tril_indices_from/triu_indices_from(&a,k), mask_indices(n, |&m,k| .., k)
RANGES (ends: impl Into<Operand>)
 linspace(start,stop,num) -> NdArray; linspace_with(.., &LinspaceOpts{endpoint,retstep,dtype,axis}) -> Linspace{samples, step: Option}
   step is Some if retstep is set (0-d NaN if there is no step)
 logspace, logspace_with(&LogspaceOpts{endpoint,base: Operand,dtype,axis}); geomspace, geomspace_with(&GeomspaceOpts{endpoint,dtype,axis})
GRIDS
 meshgrid(&[A]) -> Vec, meshgrid_with(&MeshgridOpts{copy,sparse,indexing: Indexing::{Xy,Ij}}); Indexing: FromStr
 indices(dims), indices_with(&IndicesOpts{dtype}); indices_sparse(dims,dtype) -> Vec (this is sparse=True)
 fromfunction(|args: &[NdArray]| -> Result<R>, shape), fromfunction_with(&FromFunctionOpts{dtype})
 GridSlice{start,stop,step: Option<Operand>}: From ranges, new(a,b), .by(step), .points(n) (complex step)
   arrays without axes in it count as NumPy's scalars
 mgrid(&[GridSlice]) -> NdArray, ogrid(&[GridSlice]) -> Vec, grid_slice(slice) (np.mgrid[a:b:c] without a tuple)
 ix_(&[A]) -> Vec
 r_(&[Item]), c_(&[Item]); enum Item{Directive(String), Slice(Box<GridSlice>), Scalar(Operand), Array(NdArray)} with From impls
 AxisConcatenator{axis,matrix,ndmin,trans1d}, consts ROWS/COLUMNS, .get(&[Item])
s_ and index_exp are the macro rustynumpy_core::s!.

Known gaps (missing):
- r_ and c_ with the directives 'r' and 'c' return the 2-D array that np.matrix would hold, without a matrix class or its PendingDeprecationWarning. The Python layer keeps NumPy's own classes.
- The DeprecationWarning of rot90 for a k that is not an integer is not issued: k is an isize in Rust, so the Python layer must handle it.
- longdouble is float64 in the port, and longdouble divided by a plain number resolves to float64 (the safe cast exists because both have the same size). The step of linspace is then float64, and values can differ in the last digit from x87. Those cases are not in the golden files.
- One conversion is not recorded because NumPy 2.5.3 crashes on it: fill_diagonal on a timedelta64 array with a datetime64 array. What the port returns there is unverified. If it is an error, please add a line to section 11 of docs/ARCHITECTURE.md.
- Behaviour for object, datetime64/timedelta64 and StringDType arrays is confirmed only as far as their conversions and ufuncs existed; the rest is recorded and waits in the late tests.

Changed later:
No public signature changed. Behaviour changes:
- flip of an array without axes, and unstack of a 1-d array, now return copies, because NumPy returns scalars there. The docs say so.
- Internal only: GridSlice counts are PyInt.

Known gaps (remaining):
- Object, datetime64/timedelta64 and StringDType arrays are not confirmed: object loops, time conversions and arange of times are still stubs in this tree. Their cases are recorded in late_objects, late_times and late_vstrings (ignored). Replaying NumPy's own tests showed trim_zeros, tril/triu and linspace on object arrays failing for this reason.
- Please add to section 11 of docs/ARCHITECTURE.md: writing datetime64 or timedelta64 values that have a unit through `flat` (also fill_diagonal) to an array of either dtype without a unit crashes NumPy 2.5.3 (segfault); the port will write the values. For datetime64 values into timedelta64 the port returns a TypeError today, because that conversion belongs to W-datetime. This corrects the engineer's report, which blamed the conversion itself. The line is not in the docs yet.
- arange, mgrid and ogrid where start and stop are both NumPy bools (np.True_) treat them as Python's 0 and 1, unlike NumPy. It comes from arange (F-create) and is left out of the random cases.
- split/array_split take a 0-d float array as a truncated integer: split(arange(5), np.array(2.5)) is an error, while NumPy gives 2 parts. 1-d object arrays of positions are rejected, while NumPy accepts them.
- r_/c_ with 'r' or 'c' return the 2-d array without the matrix class or its PendingDeprecationWarning; the deprecation of a non-integer k in rot90 and tri is left to the Python layer.
- longdouble is float64, so the last digits of linspace can differ from x87. Not in the golden files.
- Three failures of the large random run were left alone: for operands whose dtype was made by newbyteorder, NumPy prints dtype('<i2') in a casting error and the port prints dtype('int16'). The port does not keep that distinction.
- Speed was measured by the first half of the review on a busy machine and not repeated. Nothing was quadratic, and small arrays were faster than NumPy (indices about equal). Slower for a million elements: eye 1.9x, indices and fromfunction 1.9x, geomspace 1.7x, tril 1.7x, logspace 1.65x, mgrid 1.5x. The package text names no targets.
