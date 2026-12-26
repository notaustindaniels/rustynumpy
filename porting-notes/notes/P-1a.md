# P-1a: notes of its authors

Adding a basis (guide in src/basis.rs; model: src/polynomial.rs)
1. `pub enum XBasis {}` (derive Clone, Copy, Debug) + `impl Basis for XBasis`:
   consts CLASS_NAME, MODULE, BASIS_NAME: Option<&str>, DOMAIN, WINDOW (= DOMAIN), MAXPOWER (= 100), POW_LIMIT (= Some(16)), ROOTS: RootsPlan{reversed, real}
     cheb/leg: reversed, not real; herm/herme/lag: reversed + real
   required: line(&Operand,&Operand), mulx_series(&NdArray), mul(c1,c2), eval<K: Basis>(x:&Num<K>, c:&[Num<K>]), der_step(c), int_step(c), vander_fill(v,x,deg), companion_matrix(c,n)
   default: linear_root(c0,c1) = -c0/c1 (override for hermite, laguerre)
   provided, override if NumPy differs: mulx add sub div pow val val_array der int vander fit companion roots fromroots (cheb: mul, div, pow with z-series)
2. `pub type X = Series<XBasis>;`
3. `basis_functions! { basis: ..; series: ".."; constants: ..; arithmetic: ..; values: ..; calculus: ..; fits: ..; }` (order of names in src/functions.rs)
   writes the constants, all functions, their _with forms, and re-exports the option types.
`eval`: use Num::{add,sub,mul,div} (all return Result) in NumPy's operand order.

generic:: helpers
  row(c,i) set_row add_to_row subtract_from_row inexact(c,copy) as_int(op,desc)
  add sub begin_division div(mul,..) pow(mul,c,n,max) checked_power fromroots(line,mul,roots)
  der int valnd gridnd vander vander_nd vander_nd_flat fit diagonal_from companion_roots roots companion monic line
number::{add,subtract,multiply,divide,negative,power,settle,equals,is_true,to_int,index,text}
  scalar arithmetic; 0-d arrays count as NumPy scalars, Operand::Weak as Python numbers

polyutils
  as_series(iter) -> Vec<NdArray>; as_series_with(iter, &AsSeriesOpts{trim})
  trimseq(NdArray | &NdArray | Vec<T>); trimcoef(c); trimcoef_with(c, &TrimcoefOpts{tol})
  getdomain(x); mapparms(old,new) -> (Operand, Operand); mapdomain(x,old,new) -> Operand
  format_float(x) -> String; format_float_with(x, &FormatFloatOpts{parens})

polynomial: POLYDOMAIN POLYZERO POLYONE POLYX; polyline polyfromroots polyadd polysub polymulx polymul polydiv
  polypow(_with PowOpts{maxpower: MaxPower}) polytrim(_with) polyval(_with ValOpts{tensor})
  polyval2d polyval3d polyvalnd polygrid2d polygrid3d
  polyder(_with DerOpts{m,scl,axis}) polyint(_with IntOpts{m,k,lbnd,scl,axis})
  polyvander polyvander2d polyvander3d polycompanion polyroots polyvalfromroots(_with)
  polyfit(x,y,deg) -> coef; polyfit_with(.., &FitOpts{rcond,full,w}) -> FitResult{coef, status}
  points are impl Into<Operand>, coefficients impl IntoArray

Series<B> { coef, domain, window } + symbol()
  new(_with SeriesOpts{domain,window,symbol}) identity basis fromroots fit(_with -> SeriesFit{series,status}) cast
  call(x) compose(&q) (= p(q)) convert::<K>() convert_with(&ConvertOpts{domain,window})
  linspace mapparms roots copy trim truncate cutdeg integ deriv deriv_with(m) len degree iter
  add sub mul radd rsub rmul truediv floordiv mod_ divmod (and reflected) pow negative has_same*
  Rust operators + - * / % and unary - panic on errors
  for the Python extension: try_binary / try_divmod return Ok(None) for NotImplemented
  Debug shows the parts; Display is left to P-1b.

Tests for another basis
  tools/golden/polynomial_cases.py: record_functions, record_random, record_fits, record_series, record_series_fits, record_objects (topic, module)
  tests/polynomial/common.rs: replay_functions!{name list}, series::<B,K>, series_fits::<B>, rounding::<B>
  main.rs: without_fma(test_name, ..) for complex products (the golden CPU has no FMA)
  other_basis.rs is a test-only minimal Chebyshev basis. P-1b should replace it with the real one.

Known gaps (missing):
- 0-d arrays are treated as NumPy scalars throughout: warnings say 'scalar add' and the like, and format_float formats them as numbers instead of str(array).
- A Python bool is the weak integer 0 or 1. Truediv by a Python bool or by a 0-d array is for the caller (the Python extension) to reject.
- Error messages cannot name Python types that Rust does not have: list, tuple and str operands are reported as numpy.ndarray or numpy.str_, and len() of an int as 'len() of unsized object'. The tests translate these names.
- Text (str) operands get the ufunc's error instead of Python's own (repeating or concatenating strings). Such cases were left out of the golden files.
- Fits with clongdouble points return complex128 instead of NumPy's TypeError, because the core's divide(clongdouble, longdouble) gives complex128 when longdouble has 64 bits. I did not establish whether NumPy built with a 64-bit longdouble does the same. Not covered by the golden files.
- maxpower (PowOpts) and the n of linspace are Rust integers, not arbitrary objects.
- The behaviour with object, datetime64 and timedelta64 coefficients is written but unverified: most of those golden cases fail today for lack of F-object and W-datetime (see late).
