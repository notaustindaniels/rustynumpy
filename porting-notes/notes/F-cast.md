# F-cast: notes of its authors

rustynumpy_core::cast

// How safe is a conversion, and is there one? Ok(None) = no conversion.
fn cast_info(from: &DType, to: &DType) -> Result<Option<CastInfo>>
fn cast_info_to_class(from: &DType, to: DTypeClass) -> Result<Option<CastInfo>>   // e.g. int64 -> S gives S21
struct CastInfo { to: DType, level: CastLevel, same_value: bool, view_offset: Option<isize> }
  CastInfo::new(to, level); .same_value()
Casting::allows(self, &CastInfo) -> bool            // "no", "equiv", "safe", "same_kind", "unsafe", "same_value"
fn equiv_types(from, to) -> bool                    // usable as the other without touching the data (directional)
fn adapt_dtype(a: &NdArray, to: DTypeClass) -> Result<DType>
    // dtype for a.astype("S"); looks at elements only for objects (needs F-object)
fn cast_error(from, to, casting, is_scalar: bool) -> Error   // TypeError "Cannot cast array data from ..."

// Kernels
struct CastOpts { same_value: bool }                // Default: false
fn get_cast(from: &DType, to: &DType, opts: CastOpts) -> Result<CastLoop>
fn read_cast<T: Element>(from: &DType, opts) -> Result<CastLoop>   // to native T; bools normalised to 0/1
unsafe fn cast_raw(from, to, src: *const u8, dst: *mut u8) -> Result<()>   // one element, reports FP errors
fn copy_loop(size: usize) -> CastLoop               // plain bytes

struct CastLoop { flags: CastFlags, .. }            // Clone, Send + Sync
  CastLoop::direct(CastFn), CastLoop::from_closure(closure), .no_fpe()
  unsafe fn call(&self, src: *const u8, src_stride: isize, dst: *mut u8, dst_stride: isize, n: usize) -> Result<()>
  fn checked<R>(&self, f: impl FnOnce() -> Result<R>) -> Result<R>
CastFlags::NO_FPE                                   // set for bool, integer, string and copy kernels
type CastFn = unsafe fn(*const u8, isize, *mut u8, isize, usize) -> Result<()>

Conventions
- get_cast ignores safety. Check `rule.allows(&info)` first and return cast_error(..) if it fails.
- get_cast issues the ComplexWarning for complex -> real. Ask for ONE kernel per operation, not per inner loop.
- call() leaves FP flags pending. Wrap the whole operation in kernel.checked(|| ...) to get
  "overflow/invalid value encountered in cast" according to errstate.
- Strides are in bytes, may be 0 or negative; data may be unaligned; the kernel handles byte order.
- src and dst may not overlap, except that elements of equal size may be converted where they are.
- Refcounted targets must be initialised (null = None is fine): the kernel releases what it overwrites.
  The source is only borrowed.
- An error ends the loop; elements after the failing one are left untouched.
- Bytes of a structure that belong to no field are kept, unless both dtypes are equivalent.
- In cast_info, S0/U0/V0 are taken literally. For "whatever length is needed" use
  cast_info_to_class or adapt_dtype (DType::is_unsized tells).
- same_value: ValueError if a value changes. Structures pass the request on to their fields.

For other cast modules (crate-internal)
- cast::write_scalar_str (re-exported in cast::strings): str() of a numeric scalar, appended to a String:
  unsafe fn write_scalar_str(out: &mut String, num: TypeNum, ptr: *const u8)
- object.rs, vstring.rs and datetime.rs keep their contract: cast_info(from, to_class, given) and cast_loop(from, to, opts).
  Structures use them through get_cast as soon as they exist.

Known gaps (missing):
- long double is a 64-bit double in the port: relations of g/G to d/D and to void (levels, item sizes, precision) differ from NumPy on x86-64. Those pairs are left out of the golden files with a comment.
- Number to string ignores np.set_printoptions(legacy=...): NumPy's str() of floats follows the legacy modes. The print options belong to W-print; the place to connect them is crates/core/src/cast/strings/text.rs.
- void to a user-defined dtype has no conversion (TypeError).
- After an error in text of swapped byte order, elements of the same 128-element block before the bad one may already be written, where NumPy's buffered loop may not have written them yet. The exception is the same.
- Subarray conversion from shape (2,0) to (0,2): NumPy writes past a buffer; the port is memory safe and therefore has no golden case for it.
- NumPy quirk reproduced on purpose: casting="same_value" between numbers is not checked when one side has swapped byte order.
- Conversions with object, datetime64/timedelta64 and StringDType return NotImplemented or "no conversion" until F-object, W-datetime and W-vstring fill cast/object.rs, cast/datetime.rs and cast/vstring.rs.

Changed later:
No change to the public API of cast. Internal: new pub(super) cast::datetime::discover_dtype(a: &NdArray) -> Result<DType> for W-datetime to implement. Shared small edit outside the package: pytext::parse::decimal_value is now pub(crate) and re-exported from crates/core/src/pytext.rs.

Known gaps (remaining):
- Casts from and to object, datetime64/timedelta64 and StringDType are still stubs that belong to F-object, W-datetime and W-vstring. The 3 casting and 5 promotion tests that need them stay ignored and fail today if run. W-datetime must also fill in the new datetime::discover_dtype(a) in crates/core/src/cast/datetime.rs.
- longdouble is stored in 64 bits, so its values and range differ from NumPy on x86-64 by design.
- np.set_printoptions(legacy=...) is ignored when numbers become strings.
- Void to a user dtype has no conversion.
- same_value to float16 from longdouble: after an error in an aligned array, the wrong value left in the target can differ from NumPy by one rounding step. Seen in the code, not tested.
- Very deeply nested subarray dtypes (thousands of levels) are converted by recursion and could exhaust the stack. Not tested.
- Slowest conversions in the last measurement, relative to NumPy: uint64 to float32 at 1e6 elements 1.46x, U4 to U8 at 1e5 elements 1.44x; both within the 1.5x target. Measured before the longdouble to float16 change and the merges, which do not touch those kernels.
