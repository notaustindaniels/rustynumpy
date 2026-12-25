//! String kernels against Python's `str`/`bytes` and `numpy.strings`.
//! Golden data: `tools/golden/gen_string_kernels.py`.

#[path = "k_string/ops.rs"]
mod ops;
#[path = "k_string/robust.rs"]
mod robust;
#[path = "k_string/search.rs"]
mod search;
#[path = "k_string/text.rs"]
mod text;
#[path = "k_string/unicode.rs"]
mod unicode;
