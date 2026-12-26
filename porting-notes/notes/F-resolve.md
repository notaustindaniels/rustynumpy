# F-resolve: notes of its authors

Module rustynumpy_core::ufunc::resolve
Resolvers, all `fn(&UFunc, &TypeQuery) -> Result<SmallVec<[DType; 4]>>` (type TypeResolver):
  default, object, simple_binary_comparison, simple_uniform_operation, negative, sign, ones_like, absolute, is_nat, is_finite, addition, subtraction, multiplication, division, true_division, remainder, divmod
  Call a ufunc's own one with `ufunc.type_resolver()(ufunc, &query)`.
TypeQuery { casting, operands: &[Option<DType>], weak: &[bool], signature: &[Option<DTypeClass>] }
  operands: None for outputs not given; plain numbers have int64/float64/complex128 whatever their value.
  weak: which operands are plain numbers; may be shorter than operands. query.is_weak(i).
  signature: may be empty.
  Dispatch calls resolvers with Casting::Unsafe; by_type_resolver calls them with the real casting.

ResolveFns, `fn(&ResolveArgs) -> Result<Resolved>`:
  fixed             loops whose dtypes follow from the classes (default of LoopDef::new)
  by_type_resolver  old style loops with a parametric class (datetimes, structures, strings); LoopDef::new picks it by itself. It checks casting already, so calls skip validate_casting.
ResolveArgs { ufunc, def, casting, given, scalars, original, weak }
  original: real dtypes; plain numbers have been converted for the loop, and a missing first operand of a reduction is like the second one.
  weak: float/complex numbers that did not have to be converted. Only by_type_resolver needs original and weak.

Loops for structures: LoopData::Dyn(Arc::new(StructLoop { dtypes, data })) and UFunc::register_loop(TypeNum::Void.into(), def). In a kernel or resolver: StructLoop::of(&def) -> Option<&StructLoop>.

Casting checks:
  validate_casting(&UFunc, Casting, operands: &[Option<DType>], weak: &[bool], dtypes: &[DType]) -> Result<()>
  validate_output_casting(&UFunc, Casting, operands: &[Option<DType>], dtypes: &[DType]) -> Result<()>
  operands and dtypes have one entry per operand, inputs first; None is not checked.

Errors, return them with Err(..):
  no_loop_error(&UFunc, impl IntoIterator<Item = Option<TypeArg>>)        _UFuncNoLoopError
  binary_type_error(&UFunc, a: &DType, b: &DType)                         _UFuncBinaryResolutionError
  input_casting_error(&UFunc, Casting, from: &DType, to: &DType, index)   _UFuncInputCastingError
  output_casting_error(&UFunc, Casting, from: &DType, to: &DType, index)  _UFuncOutputCastingError (index counted from the first input)
  They carry Detail::UFuncTypes. "No loop matching ..." and "... not supported for the input types" are plain TypeErrors, as in NumPy.

Dispatch cache: an answer of the old rules is not kept if signature= fixes an input or if an output is an object or of a user dtype. Results never depend on earlier calls.

Test tools:
  tools/golden/legacy_resolver.py: resolve(ufunc, casting, operands, signature) calls the C type resolver; forget(ufunc) empties NumPy's dispatch cache. Use forget() in every generator that records calls with signature=.
  crates/core/tests/type_resolvers/cases.rs: dtype codes and replay() for the tables.

Known gaps (missing):
- Object and datetime operands are verified only with temporary, uncommitted stand-ins for their casts. The committed tests for them are marked late until F-object and W-datetime land.
- longdouble is float64 in the port, so g with complex operands differs from x86 NumPy. These cases are left out of the tables on purpose.
- Differs from NumPy on purpose: NumPy's answer to a call with signature= or an object output can depend on earlier calls (its dispatch cache does not see these). The port always gives the answer of a fresh process.
- Not in this package, and no package text names it: the new style loops of the ufuncs real and imag (umath/real_imag_ufuncs.cpp). Their test is marked 'late: needs W-math' as the most likely owner; someone has to be assigned.
- Not in this package: string loops and promoters (W-strings) and comparison loops with plain Python integers (W-compare, special_integer_comparisons.cpp).
- Heads-up for F-create: arange(False, True, True) now raises 'numpy boolean subtract ... is not supported'. NumPy does that for np.bool_ but not for Python bool; arange has to treat a Rust bool as an integer if it stands for Python's.

Changed later:
New public field Resolved.by_type_resolver: bool (false from Resolved::new; code that builds Resolved with a full struct literal has to set it). resolve_dtypes and resolve_loop reject Casting::SameValue. ResolvedLoop::get_strided_loop can now return the no-loop error.

Known gaps (remaining):
- Object and datetime operands are verified only with temporary stand-ins for cast/object.rs and cast/datetime.rs, which are not committed. The late tests have to be enabled when F-object and W-datetime are merged; with the stand-ins they all pass.
- Late tests that fail even with the stand-ins, because the loops belong to other packages: resolve_dtypes_with_strings (W-strings, 1151 of 43944 cases), resolve_dtypes_with_plain_integers (W-compare, 62 of 1962), resolve_dtypes_of_real_and_imag (W-math, 15 of 177). I did not check every one of these cases individually; the first ones shown are all missing loops.
- Not from this package, not fixed: rustynumpy-core tests that still fail on this branch. array shape::shapes 4 cases (ravel/flatten order='K'); assignment 76 and access 42 cases; creation_filled 26, creation_array 21, concatenate 1. The engineer had reported them, except that creation_filled was 21: at least 3 of the 26 are MemoryError cases with identical text, probably because the merged harness compares exception names more strictly.
- StringDType operands were in my fuzz but are not in the committed golden table, since they need the loops of W-strings.
- A StructLoop registered with the wrong number of dtypes panics on an index. This is safe but not a proper error.
- long double is float64 in the port, so 'g'/'G' combinations with other complex types are not compared. Answers are always those of a fresh NumPy process, whereas NumPy's own can depend on earlier calls.
