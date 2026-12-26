# F-dtype: notes of its authors

use rustynumpy_core::dtype::*;
// Text
"i4, (2,3)f8".parse::<DType>(); DType::from_text(&str, align: bool) -> Result<DType>
parse_type_string(&str) -> Result<TypeArg>   // Class for S, U, V, M8, m8 without parameters
format!("{d:?}") = repr, d.to_string() = str; d.legacy_repr(), d.legacy_str()  // printoptions legacy <= 1.21
d.name(), d.typestr() (= dtype.str), d.scalar_name(), d.scalar_module(), d.char(), d.kind(), d.type_number()
d.descr() -> Result<Vec<DescrField>>; DescrField{name,title,descr}
enum Descr { Type(String, Option<Metadata>), Fields(Vec<DescrField>), SubArray(Box<Descr>, Dims) }; Descr::to_dtype()
DType::from_interface(typestr, Option<&[DescrField]>) -> Result<DType>   // __array_interface__
// Building
FieldSpec::new(name, dtype).titled(t).shaped(&[usize]).at(offset)   // name may be empty
DType::from_list(&[FieldSpec], align); from_dict(&[FieldSpec], itemsize: Option<usize>, align)
DType::from_field_dict(&[FieldSpec], align)   // {name: (format, offset[, title])}
DType::structured(Vec<Field>, itemsize, alignment, aligned)   // checked
DType::from_packed_ctypes(&[FieldSpec], pack, itemsize)
StructBuilder::new(align); .push(name, title, dtype); .push_at(name, title, dtype, Option<&PyInt>)
  .finish(); .finish_with(Option<&PyInt> itemsize); StructBuilder::field_name(name, title, index)
  // Feed fields one at a time while converting Python objects: errors then come in NumPy's order.
DType::from_tuple(base, TupleArg::{Int(&PyInt), Ints(&[PyInt]), DType(&DType), Invalid})   // dtype((base, x))
base.with_view(&fields_dtype)   // (base, fields) union, record types
DType::subarray(base, &[usize])   // nests, no flattening; empty shape returns base
d.repeat(n: isize)   // dtype * n
// Structure
d.fields() -> Option<&[Field]>; d.names() -> Option<iterator>; d.len(); d.is_empty(); d.shape(); d.ndim(); d.base()
d.get_field(name) (string titles work), d.get_field_at(isize) -> Result<&Field>
d.select_fields(&[names])   // view: offsets and itemsize stay
d.with_names(&[names])      // dtype.names = ...
d.newbyteorder("S" | "<" | ">" | "=" | "|" | names), d.ensure_canonical()
d.repack_fields(align, recurse), d.to_record()
d.isnative() (the Python attribute), d.is_native() (needs no byte swap; use this in kernels)
d.is_aligned_struct(), d.isbuiltin(), d.flags(), d.has_object(), d.is_refcounted()
d.ext_flags() -> ExtFlags{char_code, hidden_refs, holes}
ScalarType::{Record, Other{class, module, name}}
d.to_type_arg() -> TypeArg
// == and Hash follow NumPy: titles, offsets, itemsize and shapes count; aligned flag, metadata and scalar type do not.
// ExtKind implements Drop: match it by reference, its parts cannot be moved out.
// Buffers
pep3118::format_of(&DType, Placement) -> Result<String>; Placement::Scalar or Placement::of(&NdArray)
pep3118::parse(Option<&str>) -> Result<DType>     // _descriptor_from_pep3118_format; None gives int8
pep3118::dtype_from_spec(&str) -> Result<DType>   // _dtype_from_pep3118
// Hooks with defaults: UserDType::repr(&DType) -> Option<String>; ObjectRuntime::metadata_repr(&Metadata) -> String
// The Python layer must implement metadata_repr for dtype.descr with metadata.

Known gaps (missing):
- repr after newbyteorder('<'): NumPy keeps an explicit '<' (dtype('<c8')); here it is native and prints complex64. The generator normalises these records.
- Titles: NumPy loses the title entries of dtype.fields after renaming or newbyteorder; here title lookup keeps working. A title given as None in a 3-tuple is not kept.
- StringDType inside structured or subarray dtypes: NumPy finds separately built copies unequal; here they are equal. Such structured dtypes are excluded from the equality records.
- Zero-size subarrays: NumPy finds ((i4,(0,)),(k,)) equal to (i4,(0,)), and multiplying an empty subarray gives a dtype with an inconsistent size. Here the first is unequal and the second is a ValueError. Such dtypes are left out of the golden data.
- dtype.flags differs in rare cases: (fields, 'V8') has flags 0 in NumPy, and NumPy keeps the needs-init bit of strings left out by dtype[[names]]. The flags key is dropped from those records.
- ensure_canonical of a subarray whose base shrinks gets a consistent size and flags; NumPy keeps the old ones. Not compared.
- Unions: (subarray, fields) drops the subarray. (str, fields) with a size that is no multiple of 4, (S/U, object fields), and fields on user dtypes such as rational are errors here, while NumPy accepts the last.
- long double is 64 bit in this project: f16, c32, float128 and complex256 are invalid and longdouble prints as float64. NumPy's records with these types are skipped.
- Total sizes beyond a C int raise ValueError where NumPy wraps around.
- Datetime strings with a zero divisor raise an error where NumPy crashes.
- Names with lone surrogates cannot be represented, since Field.name is a String.
- isbuiltin is an approximation: datetimes parsed from text give 0 in NumPy.
- Left to the Python extension: type checks of Python arguments (names not being str, metadata not a dict, bool or float offsets), pickling, reading ctypes classes, recursion errors of self-referencing lists. sctypeDict as a table, issubdtype and similar functions belong to F-promote.
- Parts of the named NumPy tests that need casts, array assignment or views (union assignment, buffer round trips of array values, can_cast checks) were not ported here.

Changed later:
New: DType::byteorder_char() (dtype.byteorder; the binding should use it instead of byteorder().char()); ExtFlags has the fields explicit_order and titles_dropped. Changed behaviour: DType::field does not find string titles after with_names/newbyteorder; DType::from_field_dict returns an error for a missing offset; DType::with_byteorder clears explicit_order.

Known gaps (remaining):
- Stack use of deeply nested structs: repr, ==, newbyteorder and canonical recurse, so nesting beyond roughly 400 to 600 levels on a 2 MiB stack in debug builds (2000 passed in an optimised build) aborts where NumPy raises RecursionError (repr from about 340 levels). The same holds for repr, newbyteorder and canonical of deeply nested subarrays.
- PEP 3118 formats may nest 250 structures at most; NumPy accepts 980.
- has_object and is_refcounted of a structured dtype walk through all fields at every call, where NumPy reads a flag. Not measured; may matter for hot paths with very wide dtypes.
- dtype.flags differs from NumPy in some cases: 1327 of 1.29 million checks failed in a trial with flags added to the fuzz. Seen: selections of fields, record types, S/U or numbers with fields, and canonical subarrays (needs-init, list-pickle and not-trivially-copyable bits). It is not part of the committed fuzz test.
- Unions of (subarray, fields), S/U with objects or with a size that is no multiple of 4, and fields on user dtypes are not supported and raise ValueError.
- Void dtypes that hold references without a field (np.dtype(('V', 'O'))) are not modelled as such: has_object is false, NumPy has True. The fuzz skips them.
- Deliberate: long double has 64 bits; sizes beyond a C int always raise, where NumPy wraps around in some places; a zero divisor in a datetime unit raises, where NumPy crashes; zero-size subarrays and the canonical form of a subarray whose base shrinks have consistent sizes and flags.
- If a field is renamed to the title of another one, NumPy confuses the two (skipped in the fuzz); our result is the consistent one.
- Not kept or approximated: a title given as None, comparison of StringDType inside structured dtypes, lone surrogates in names, isbuiltin.
- Left to the Python layer: type checks of arguments, duplicate keys, pickling, ctypes classes, merging of metadata.
