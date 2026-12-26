# F-text: notes of its authors

rustynumpy_math::dragon4
  enum DigitMode { Unique, Exact }   enum CutoffMode { TotalLength, FractionLength }
  enum TrimMode { None ('k'), LeaveOneZero ('0'), Zeros ('.'), DptZeros ('-') }
  struct Options { digit_mode, cutoff_mode, precision: i32, min_digits: i32, sign: bool, trim, pad_left: i32, pad_right: i32, exp_digits: i32 }
    Default = C defaults (Unique, TotalLength, all counts -1). np.format_float_positional defaults to fractional=True, so set cutoff_mode: FractionLength for it.
  trait Float (f16, f32, f64). Pass the value in its own type: f32 digits differ from those of the same number as f64.
  positional(v, &Options) -> String; scientific(v, &Options) -> String      // no length limit
  write_positional(&mut String, v, &Options); write_scientific(..)          // append
  try_positional / try_scientific(v, &Options) -> Result<String, TooLarge>  // exact NumPy behaviour at 16 KiB; TooLarge displays "Float formatting result too large" (RuntimeError). Use these behind np.format_float_* / dragon4_*.
  digits(v, DigitMode, CutoffMode, precision, min_digits, &mut Vec<u8>) -> Option<i32>  // appends raw digits, returns power of ten of the first; None for inf/nan
  Not checked here, because NumPy checks them in its Python/argument layer: "precision must be greater than 0 if fractional=False" (ValueError) and "in non-unique mode `precision` must be supplied" (TypeError).

rustynumpy_core::pytext   (text input is &[u32] code points; locale is always "C")
  repr_f64(f64) -> String; write_repr_f64(&mut Vec<u8>, f64)               // also str(float)
  repr_complex(re, im) -> String; write_repr_complex(&mut Vec<u8>, re, im)
  repr_str(&[u32]) -> String; repr_bytes(&[u8]) -> String; is_printable(u32) -> bool
  parse_float(&[u32]) / parse_float_bytes(&[u8]) -> Option<f64>
  parse_complex(&[u32]) -> Option<c128>
  parse_int(&[u32], base) -> Option<BigInt>                                 // base 0 or 2..=36
  float_from_str, float_from_bytes, complex_from_str, int_from_str(s, base) -> Result<..>  // same, with Python's ValueError text
  ascii_strtod(&[u8]) -> (f64, usize)   // prefix parse; the count includes leading white space. Without a number: (-1.0, white space length), as in C. Accepts nan(...).
  enum FormatArg<'a> { Int(BigInt), Float(f64), Complex(c128), Bool(bool), Str(&'a [u32]), Bytes(&'a [u8]) }
    From<i8..i64, u8..u64, BigInt, f64, c128, bool>; type_name()
  format_spec(&FormatArg, spec: &str) -> Result<String>                     // format(x, spec); empty spec = str(x)
  percent_format(fmt: &str, args: &[FormatArg]) -> Result<String>           // fmt % tuple(args)
  format_spec_u32(&FormatArg, &[u32]) / percent_format_u32(&[u32], &[FormatArg]) -> Result<Vec<u32>>
    Use the _u32 forms when text may hold lone surrogates; the String forms then fail with UnicodeEncodeError.
  write_float(&mut Vec<u8>, f64, FloatStyle { Exponent, Fixed, General }, precision: u32, FloatFlags { sign, add_dot_0, alternate, no_negative_zero, upper }) -> Result<()>  // PyOS_double_to_string for e/f/g; fastest way to do '%.18e' in a loop
  write_* functions append ASCII to a Vec<u8>.
  int <-> decimal text of more than 4300 digits fails as in Python; parse_int then returns None.

Known gaps (missing):
- Nothing from the package text is left out. The remaining points are deliberate limits or gaps in proof.
- min_digits/precision within a few units of i32::MAX: the C code overflows a signed int, and the port reproduces the wrap-around seen in the reference build (the count is then ignored).
- try_scientific near 16 KiB: NumPy writes a few bytes past its buffer; the port returns the same text without the overrun.
- ascii_strtod: NumPyOS_ascii_strtod is not exported, so its expected values come from CPython's PyOS_string_to_double plus a Python transcription of NumPy's small wrapper, not from calling NumPy's function itself.
- sys.set_int_max_str_digits() is not configurable: the default limit of 4300 digits is fixed.
- Code points above 0x10FFFF in a FormatArg::Str are printed as U+FFFD (repr escapes them as \U........); Python cannot hold such text, so there is no reference.
- NumPyOS_ascii_ftolf (reading numbers from a FILE) and NumPyOS_ascii_format* from numpyos.c were not in the package text and are not ported.

Changed later:
none

Known gaps (remaining):
- Licence: pytext follows CPython algorithms (PSF licence), but LICENSES/THIRD-PARTY.md has no CPython entry. I left that shared file alone; a maintainer has to add it.
- White space and decimal digit tables live in pytext/tables.rs because core::strings::unicode was still a stub on the integration branch when I looked. The two should be merged once that module exists.
- try_positional with min_digits == i32::MIN returns the plain number, where the reference NumPy build raises 'Float formatting result too large' after a signed overflow in C. Documented, and deliberately not reproduced.
- A lone surrogate in an error message appears as U+FFFD, because Error holds a Rust String.
- sys.set_int_max_str_digits() is not configurable; the limit is fixed at Python's default of 4300 digits.
- format(x, ',09223372036854775807'-like specs with digits before the comma, e.g. '09223372036854775807,d'): the port should fail at once with MemoryError, but real Python did not finish within two minutes, so there is no reference value.
- The functions without a limit (positional, scientific, digits) allocate what is asked for, up to about 2 GiB per i32 option.
- NumPyOS_ascii_ftolf and NumPyOS_ascii_format* are not ported; the package text does not name them.
- Miri covered only the tests numpy_scalarprint_cases and raw_digits in crates/math, which reach the only unsafe block of the package (as_mut_vec in dragon4.rs). pytext has no unsafe code and was not run under Miri.
