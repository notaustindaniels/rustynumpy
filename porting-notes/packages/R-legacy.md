# R-legacy: RandomState and the module functions  (crates/random/src/mtrand.rs, a directory if needed)

Names: `names.py R-legacy`. Sources: `random/mtrand.pyx`, `random/src/legacy/legacy-distributions.c`, `random/_common.pyx`, `random/_bounded_integers.pyx.in` (legacy masked integers). Kernels: K-bitgen, K-dist (legacy distributions included; read their notes); the broadcasting helpers of `generator.rs` (R-api).
* Frozen streams, bit-exact: Box-Muller gauss with the cached second value (`has_gauss`, `gauss` in the state; which methods use or reset it), `randint` with every dtype and the legacy `long` behaviour, `random_integers` (deprecation), `choice`, `permutation`/`shuffle` (interval sampling), `multinomial`, `multivariate_normal` (check_valid, tol; SVD based), `dirichlet`, `seed` (int, array: init_by_array; None), `get_state/set_state` legacy tuple form ("MT19937", keys, pos, has_gauss, cached).
* Module-level functions act on one global `RandomState` (thread safe: `OnceLock<RandomState>` with an inner lock) and can be re-seeded; `matlib.rand/randn`; `set_bit_generator/get_bit_generator`.
* Warnings and errors with NumPy's text ("This function is deprecated. Please call randint(%d, %d + 1) instead").
Golden: like R-api.md. Tests to mine: random/tests/test_random.py, test_randomstate.py, test_randomstate_regression.py, test_regression.py, data/*.csv.
