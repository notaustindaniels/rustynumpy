# F-promote: notes of its authors

All in rustynumpy_core::dtype unless noted.
Class level:
 can_cast_types(TypeNum, TypeNum) -> bool (const); promote_type_nums(TypeNum, TypeNum) -> Option<TypeNum>  // renamed from promote_types
 common_class(DTypeClass, DTypeClass) -> Result<DTypeClass>   // PyArray_CommonDType
 promote_classes(&[DTypeClass]) -> Result<DTypeClass>         // for ufunc dispatch; order matters only for messages; PyInt/PyFloat/PyComplex allowed, returned only if all inputs are such
 promote_legacy_user(own: UserClass, other: DTypeClass, can_cast: impl Fn(DTypeClass, DTypeClass)->bool) -> Option<DTypeClass>  // helper for UserDType::promote; can_cast must not count Void as safe
Instances:
 promote_types(&DType, &DType) -> Result<DType>
 promote_to_class(&[DType], DTypeClass) -> Result<DType>      // e.g. all as S or M8
 cast_dtype_to_class(&DType, DTypeClass) -> Result<DType>     // i8 -> S21
 common_instance(&DType, &DType) -> Result<DType>             // same class only
 DType::canonical(&self) -> Result<DType>                     // native, structures packed again
 result_type(impl IntoIterator<Item: Into<ResultArg>>) -> Result<DType>
 enum ResultArg { DType, Text, Array, Weak }: From DType/&DType/TypeNum/&str/NdArray/&NdArray/Operand/&Operand/WeakScalar/PyInt/Scalar/&Scalar/&ResultArg and Rust numbers (bool, i32, i64, isize, usize, f64, c128 as in Operand; other number types carry their dtype)
 concatenation_dtype(arrays: &[DType], requested: Option<&TypeArg>) -> Result<DType>  // PyArray_FindConcatenationDescriptor; pass TypeArg::Class for S, U, V, M8, m8 without size or unit
 min_scalar_type(impl Into<Operand>) -> Result<DType>
Cast questions:
 can_cast(impl Into<ResultArg>, impl IntoDType, Casting) -> Result<bool>  // np.can_cast; Python numbers and same_value are NumPy's errors; unsized S/U/V targets mean any length
 can_cast_dtypes(&DType, &DType, Casting) -> bool; can_cast_to_class(&DType, DTypeClass, Casting) -> bool
 can_cast_weak(number: DTypeClass, to: &DType, Casting) -> bool   // can_cast_pyscalar_scalar_to
 weak_dtype_for(number: DTypeClass, class: DTypeClass) -> DType   // npy_find_descr_for_scalar without a value
 weak_cast_error() -> Error                                       // TypeError of np.can_cast(1, ..)
rustynumpy_core::dtype::info:
 enum AbstractType {Generic, Number, Integer, SignedInteger, UnsignedInteger, Inexact, Floating, ComplexFloating, Flexible, Character}: ALL, parent(), is_subclass(other), name(), of(TypeNum) -> Option; Display is Python's repr
 enum ScalarClass { Abstract(AbstractType), Of(DType) }; issubdtype(impl Into<ScalarClass>, impl Into<ScalarClass>) -> bool
 enum DTypeKind (FromStr for "signed integer" etc. with NumPy's error; From DType/TypeNum/AbstractType); isdtype(&DType, &[DTypeKind]) -> Result<bool>
 issctype(&DType) -> bool; sctype2char(&DType) -> Result<char>
 SCTYPE_DICT, SCTYPES, TYPECODES, PYTHON_SCALAR_TYPES, SCALAR_TYPES (const tables in NumPy's order)
 finfo(impl IntoDType) -> Result<FInfo>: pub fields dtype, bits, eps, epsneg, machep, negep, max, min, maxexp, minexp, nexp, iexp, nmant, precision, resolution, smallest_normal, tiny, smallest_subnormal; numbers are f64, the Python layer wraps them in the scalar type of .dtype
 iinfo(impl IntoDType) -> Result<IInfo>: dtype (byte order kept), kind, bits, min, max (i128), key()
 FInfo and IInfo: Display = Python str, Debug = Python repr
 common_type(iter of Into<ResultArg>) -> Result<DType>; mintypecode(&[&str]) -> Result<String>; mintypecode_with(&[&str], typeset, default)
 typename(&str) -> Result<&'static str> (issues the DeprecationWarning); iscomplexobj / isrealobj(impl Into<Operand>) -> bool
 ArrayNamespaceInfo: capabilities(), default_device(), devices(), default_dtypes(device: Option<&str>), dtypes(device, kinds: Option<&[&str]>) -> Result<Vec<(&'static str, DType)>>
Conventions: missing common dtype = ErrorKind::DTypePromotion. Metadata survives where NumPy returns the same object.

Known gaps (missing):
- Intended difference: when promotion or canonical() changes the base dtype of a subarray, the itemsize is recomputed. NumPy keeps the old one, which allows out-of-bounds writes; the golden data is repaired accordingly.
- Intended difference: longdouble has 64 bits, so it casts like double in both directions, promote_types('g','F') is complex128, and sctypeDict has no float128/complex256. Class sequences and result_type calls that mix longdouble with a complex type other than clongdouble are left out of the golden data because real NumPy here has 16-byte long doubles.
- Difference: ArrayNamespaceInfo::dtypes gives DType::BOOL for bool where NumPy returns the scalar type np.bool; the Python layer has to convert it.
- The finfo error is 'data type dtype(...) not compatible with finfo' (ValueError), as in 2.5.3; the package text quotes an older wording.
- Not usable until other packages land (they return None or NotImplemented now): anything that needs cast_info for S/U/V/structures (F-cast), datetime (W-datetime), StringDType (W-vstring) or object (F-object); min_scalar_type of byte-swapped values and of integers outside 64 bits; dtype names such as 'complex64' or 'i2' as arguments, and exact dtype text in messages (F-dtype).
- Not verified against NumPy yet: can_cast answers for strings, structures, datetimes, StringDType and objects. They are recorded in the ignored tests.

Changed later:
No signatures changed. Behaviour: min_scalar_type returns object for Python integers above 64 bits; iinfo returns a NotImplemented error for integer user dtypes of 0 bytes. No files outside the package were changed.

Known gaps (remaining):
- Nine promotion tests and one type_info test stay ignored until F-cast, F-dtype, F-object, W-datetime and W-vstring are merged. On a temporary merge with the unfinished F-dtype, F-cast, F-array and F-create branches, the five that need only F-cast or F-dtype passed. The five for times, objects and StringDType still failed: datetime, object and StringDType casts were my stand-ins that always answer 'unsafe', so can_cast and can_cast_weak for these types are NOT verified. promote_types and result_type for them were verified by the fuzz.
- Work when F-dtype is merged: ScalarType::Other gets fields, so the match in crates/core/src/dtype/info/hierarchy.rs (about line 150) has to be adapted, and the `pub use` lines of dtype/mod.rs conflict (keep both sides, without the old can_cast_types/promote_types export).
- Work when F-create is merged: its create/common.rs calls the old promote_types(TypeNum, TypeNum) and repeats promotion logic; it should use promote_types, promote_type_nums and common_instance of this package.
- concatenation_dtype takes TypeArg::Instance literally, also 'S' and unit-less 'M8', which NumPy takes for classes. Callers have to pass TypeArg::Class; this is now documented on the function.
- can_cast_weak only gets the class of a Python number, so an integer above 64 bits counts as int64.
- New style user dtypes cannot be asked about Python numbers, a limit of the UserDType trait.
- The golden format does not store the alignment of a subarray. The fuzz skips dtypes where it differs from that of the base; only one direct test covers this.
- Intended differences: the itemsize of a subarray is recomputed when its base dtype changes (NumPy keeps the old one, which is too small or too large); long double has 64 bits, no float128/complex256; ArrayNamespaceInfo::dtypes gives DType::BOOL for kind 'bool'; finfo error texts follow 2.5.3.
