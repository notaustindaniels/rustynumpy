# B-legacy: poly1d, matrix, user_array  (crates/lib/src/{poly,matrix,user_array}.rs)

Names: `names.py B-legacy`. Sources: `lib/_polynomial_impl.py`, `matrixlib/defmatrix.py`, `matlib.py` (rand, randn are R-legacy's), `lib/_user_array_impl.py`.
* `poly, roots, polyint, polyder, polyfit (full, cov, weights, RankWarning), polyval (poly1d argument), polyadd/sub/mul/div`, type `Poly1d` with all operators, `integ`, `deriv`, call, indexing beyond the order, equality, text (`__str__` with raised exponents and line wrapping exactly), `repr`, `variable`.
* `Matrix`: struct over `NdArray` that is always 2-d: `*` is matmul, `**` matrix power, reductions keep 2-d, `.T .H .I .A .A1`, indexing rules (row/column results), string constructor "1 2; 3 4", `bmat` (string form with a lookup of names: a closure or map; nested lists), `asmatrix`, `matlib` functions incl. `repmat`; text forms ("matrix([[1, 2]])").
* `Container` (user_array): the simple wrapper class with its operators.
Tests to mine: lib test_polynomial.py, test_regression.py (poly parts), matrixlib/tests/* (all), tests/test_matlib.py, linalg/tests/test_linalg.py matrix subclasses, lib test_user_array? (`lib/tests/test_mixins.py` no).
