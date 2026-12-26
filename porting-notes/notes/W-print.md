# W-print: notes of its authors

All in `rustynumpy_core::printing`. `*_with` variants take an opts struct (Clone + Debug + Default; fill the rest with `..Default::default()`).

array2string(&NdArray) -> Result<String>;  array2string_with(&NdArray, &Array2StringOpts)
array_repr(&NdArray) -> Result<String>;    array_repr_with(&NdArray, &ArrayReprOpts)
array_str(&NdArray) -> Result<String>;     array_str_with(&NdArray, &ArrayStrOpts)
array_format(&NdArray, spec: &str) -> Result<String>          // ndarray.__format__
dtype_is_implied(impl IntoDType) -> Result<bool>;  dtype_short_repr(&DType) -> String
scalar_str(&Scalar), scalar_repr(&Scalar), scalar_format(&Scalar, spec) -> Result<String>

Array2StringOpts { max_line_width, precision, suppress_small, separator: String, prefix: String, formatter: Option<Formatters>, threshold: Option<f64>, edgeitems, sign, floatmode, suffix: String, legacy, identity }
ArrayReprOpts { max_line_width, precision, suppress_small, class_name: String, identity }
ArrayStrOpts { max_line_width, precision, suppress_small, identity }
`identity: Option<usize>`: what `id(a)` is for the recursion guard. The Python layer should pass the address of the array object; without it, arrays with the same memory and layout count as the same array.
`class_name`: `type(a).__name__` for subclasses ("array" is the default).

format_float_positional(impl Into<Operand>) -> Result<String>; format_float_positional_with(x, &FormatFloatPositionalOpts { precision, unique, fractional, trim: Trim, sign, pad_left, pad_right, min_digits })
format_float_scientific(impl Into<Operand>) -> Result<String>; format_float_scientific_with(x, &FormatFloatScientificOpts { precision, unique, trim, sign, pad_left, exp_digits, min_digits })
Operands that are 0-d arrays stand for NumPy scalars: digits have the precision of their dtype.

PrintOptions: the values (edgeitems, threshold: f64, floatmode, precision, suppress, linewidth, nanstr, infstr, sign, formatter, legacy, override_repr); `updated(&self, &PrintOpts) -> Result<PrintOptions>` validates and merges.
PrintOpts: the same fields as Option; None = unchanged (formatter and override_repr are reset by every set, as in NumPy).
get_printoptions() -> Result<PrintOptions>;  set_printoptions(&PrintOpts) -> Result<()>
printoptions(&PrintOpts, |&PrintOptions| -> R) -> Result<R>   // `with np.printoptions(...)`; restored on panic too
Options are per thread and start with NumPy's defaults.
set_provider(Option<Provider>) -> Option<Provider>, with Provider = fn() -> Result<Arc<PrintOptions>>: global hook that says which options are active outside of `printoptions` blocks. With a provider the Python layer implements set_printoptions/printoptions itself on its context variable, using `PrintOptions::updated`. A block starts from the provided options and wins over them.

Enums with FromStr/as_str: FloatMode, Sign, Legacy { V1_13 < V1_21 < V1_25 < V2_1 < V2_2 < Off } (ordered; as_str is None for Off), FormatterKey (from_name for the dict keys "int", "float_kind", "all", ...). Trim is the `trim` argument of format_float_*.
Formatters::new().with(FormatterKey::Int, |x: &Scalar| -> Result<String> {..}); with_shared takes a FormatFn = Arc<dyn Fn(&Scalar) -> Result<String> + Send + Sync>.
OverrideRepr::new(|a: &NdArray| -> Result<String>).

Display/Debug of NdArray = array_str/array_repr ("<unprintable: message>" when an element fails); Display/Debug of Scalar = scalar_str/scalar_repr.

Crate-internal: printing::write_number (digits of numeric scalars in any legacy mode, used by number-to-string casts), printing::legacy_mode(), printing::legacy_or_default().
UserDType has two new default methods, `unsafe fn element_str/element_repr(&self, dtype, ptr) -> Result<String>`: text of an element; the default loads the element through the object runtime.

Known gaps (missing):
- longdouble/clongdouble print as f64 values with the names float64/complex128 (documented difference: no float128). The golden files hold their values but not array_repr or dtype names.
- format_float_positional/scientific: 0-d arrays are treated as NumPy scalars (precision of their dtype; complex gives ComplexWarning and the real part). NumPy converts true 0-d arrays to float64 first and raises TypeError for complex ones. Added to section 11 of docs/ARCHITECTURE.md.
- Subarray fields of objects whose elements are lists, tuples or arrays: the port prints the object's own text (list([1, 2])). NumPy's np.ndim check iterates into them ([1, 2]) and fails with ValueError/AttributeError for ragged or summarised ones. The object runtime trait has no access to the items of a sequence.
- NumPy's str() of a structured scalar modifies the user's formatter dict in place; not reproduced.
- Scalar::VString(None) prints None, because the scalar does not carry the missing-value object of its dtype. Arrays of StringDType print the na_object correctly.
- Scalars of foreign scalar classes (ScalarType::Other) are printed with the text of numpy.void, not with a __str__/__repr__ that the Python class overrides; the Python layer has to handle that.
- Without `identity` the recursion guard compares memory, shape, strides and dtype, so two different views with the same layout count as the same array.
- format() of object elements depends on the object runtime's from_scalar/load (F-object); its test is marked late.

Changed later:
No signatures changed. Behaviour: custom formatters receive a missing string as Scalar::Object(na_object), or as Scalar::VString(Some(text)) if the na_object is a string, no longer as Scalar::VString(None). For this, printing calls ObjectRuntime::load on StringDType elements, so the Python LOAD hook must return the na_object for missing ones.
Shared edits: crates/core/src/object/value.rs (ValueRuntime::load handles StringDType elements) and one entry in section 11 of docs/ARCHITECTURE.md (width of byte-swapped timedelta64 without a unit).

Known gaps (remaining):
- Subarray fields of objects whose elements are lists, tuples or arrays: NumPy iterates into them ([1, 2]) and raises ValueError for ragged ones; the port prints list([1, 2]). ObjectRuntime offers no access to the items of a sequence, so this needs a new trait method. The random generator leaves these inputs out.
- 0-d object arrays with threshold < 1 whose object has a dtype attribute (NumPy scalar or array): NumPy formats them with the format of that dtype, the port prints the object's repr.
- longdouble/clongdouble print as float64/complex128 (documented in section 11).
- format_float_positional/scientific treat 0-d arrays like NumPy scalars (documented in section 11). The Python layer must also refuse np.str_/np.bytes_ scalars itself (TypeError 'must be real number, not numpy.str_'), because core cannot tell them from 0-d string arrays, which NumPy parses.
- Scalar::VString(None) on its own still prints None, because the scalar does not know its dtype. The Python layer should pass the na_object.
- Scalars of foreign scalar classes print with the text of numpy.void; an overridden __str__/__repr__ is up to the Python layer.
- NumPy's str() of a structured scalar adds 'float_kind' to the user's formatter dict in place; not reproduced.
- Without `identity` the recursion guard takes two views with the same memory, layout and dtype for the same array.
- Printing an array with axes from a thread-local destructor while the thread is ending can still panic; only the lookup of the legacy mode handles that state.
- Two tests stay ignored as late: casts_to_variable_width_strings (W-vstring) and formatted_objects (F-object).
