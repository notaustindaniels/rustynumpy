# P-1b: numpy.polynomial, base, second part  (crates/polynomial/src/{chebyshev,text}.rs)

The first part (P-1a: polyutils, trait `Basis`, `Series`, polynomial.rs) is written; the setup command puts you on it. Another engineer writes P-2 (legendre, hermite, hermite_e, laguerre) at the same time: keep the interface.
Yours: chebyshev.rs complete with its extras; all text output of `Series` for every basis (`str`/`format` in both styles, `set_default_printstyle`, print options, `repr`, LaTeX); then what is still missing of `names.py P-1`. Tests to mine: test_chebyshev.py,
test_printing.py, test_symbol.py, test_classes.py. The full text of the package follows.

# P-1: numpy.polynomial, base  (crates/polynomial/src/{lib,polyutils,series,polynomial,chebyshev}.rs)

Names: `names.py P-1`. Sources: `polynomial/polyutils.py` (public functions and the private generic ones `_vander_nd, _vander_nd_flat, _fromroots, _valnd, _gridnd, _div, _add, _sub, _fit, _pow, _nth_slice`), `polynomial/_polybase.py`, `polynomial/polynomial.py`, `polynomial/chebyshev.py`, `polynomial/__init__.py`.
* `series.rs`: the generic class `ABCPolyBase` as `Series<B: Basis>` where the trait `Basis` supplies `val add sub mul div pow int der fit line roots fromroots`, `domain`, `window`, `basis_name`: P-2 implements the trait for four more bases, so finish trait and struct first, commit, and document how to add a basis. All methods: `copy degree cutdeg trim truncate convert mapparms integ deriv roots linspace fit fromroots identity basis cast`, call, operators with scalars and series
  (errors "Domains differ", "Windows differ", "Symbols differ"), `**`, `//`, `%`, `divmod`, equality, len, iteration, `symbol`, text output: `str`/`format` in "ascii" and "unicode" styles, `set_default_printstyle`, print options (precision, line width with wrapping), `repr`, LaTeX (`_repr_latex_`) exact.
* Functions: same order of floating point operations as the Python source, so results are bit-exact except where LAPACK/BLAS is involved (roots, fit); `tensor=`, multi-dimensional coefficients, `axis`, object coefficients, dtype rules through `as_series`, errors.
* chebyshev extras: `chebinterpolate`, `chebgauss`, `chebpts1/2`, `_cseries_to_zseries` family.
Golden: every function on random series (float, int, complex, object ints), domains/windows, text for many coefficient patterns. Tests to mine: polynomial/tests/test_polynomial.py, test_chebyshev.py, test_classes.py, test_polyutils.py, test_printing.py, test_symbol.py.
