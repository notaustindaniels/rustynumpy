# M-extras: numpy.ma.extras  (crates/ma/src/extras.rs, a directory if needed)

Names: `names.py M-extras`. Source: `ma/extras.py`.
All functions there: `count_masked, masked_all(_like), _fromnxfunction` wrappers (`atleast_*, vstack, hstack, stack, dstack, column_stack, hsplit, diagflat`), `apply_along_axis` (object results, masked results), `apply_over_axes`, `average` (weights with masks, `returned`, keepdims), `median` (own algorithm: sort, counts per lane, inf handling), `compress_*`, `mask_rowcols`, set functions with masked values (`unique`, `intersect1d`, `isin`, ...), `cov/corrcoef` (`_covhelper`, pairwise masks), `mr_`,
`ndenumerate`, `flatnotmasked_*`, `notmasked_*`, `clump_*` (slices), `vander`, `polyfit`. Order of floating point operations as in the source. Tests to mine: ma/tests/test_extras.py (all), test_subclassing.py for what applies in Rust (mask propagation through wrappers).
