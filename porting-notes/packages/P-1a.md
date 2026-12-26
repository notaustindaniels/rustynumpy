# P-1a: numpy.polynomial, base, first part  (crates/polynomial/src/{lib,polyutils,series,polynomial}.rs)

First of two parts. P-1b (chebyshev.rs, text output) and P-2 (four more bases) start as soon as you report. Yours: polyutils.rs complete, the trait `Basis` and `Series<B>` with all methods and operators except text output, polynomial.rs complete (functions and the
basis `Polynomial`), with golden tests. Document how to add a basis; `polynomial.rs` is the model for the others, so write everything that differs only by name once (generic functions or a macro). Leave no stubs for the text output. The full text of the package follows.

# P-1: numpy.polynomial, base  (crates/polynomial/src/{lib,polyutils,series,polynomial,chebyshev}.rs)

Names: `names.py P-1`. Sources: `polynomial/polyutils.py` (public functions and the private generic ones `_vander_nd, _vander_nd_flat, _fromroots, _valnd, _gridnd, _div, _add, _sub, _fit, _pow, _nth_slice`), `polynomial/_polybase.py`, `polynomial/polynomial.py`, `polynomial/chebyshev.py`, `polynomial/__init__.py`.
* `series.rs`: the generic class `ABCPolyBase` as `Series<B: Basis>` where the trait `Basis` supplies `val add sub mul div pow int der fit line roots fromroots`, `domain`, `window`, `basis_name`: P-2 implements the trait for four more bases, so finish trait and struct first, commit, and document how to add a basis. All methods: `copy degree cutdeg trim truncate convert mapparms integ deriv roots linspace fit fromroots identity basis cast`, call, operators with scalars and series
  (errors "Domains differ", "Windows differ", "Symbols differ"), `**`, `//`, `%`, `divmod`, equality, len, iteration, `symbol`, text output: `str`/`format` in "ascii" and "unicode" styles, `set_default_printstyle`, print options (precision, line width with wrapping), `repr`, LaTeX (`_repr_latex_`) exact.
* Functions: same order of floating point operations as the Python source, so results are bit-exact except where LAPACK/BLAS is involved (roots, fit); `tensor=`, multi-dimensional coefficients, `axis`, object coefficients, dtype rules through `as_series`, errors.
* chebyshev extras: `chebinterpolate`, `chebgauss`, `chebpts1/2`, `_cseries_to_zseries` family.
Golden: every function on random series (float, int, complex, object ints), domains/windows, text for many coefficient patterns. Tests to mine: polynomial/tests/test_polynomial.py, test_chebyshev.py, test_classes.py, test_polyutils.py, test_printing.py, test_symbol.py.
