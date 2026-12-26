//! `.npy` and `.npz` files, memory maps and `DataSource`, against NumPy and Python's `zipfile`.

#[path = "npy/api.rs"]
mod api;
#[path = "npy/arrays.rs"]
mod arrays;
#[path = "npy/common.rs"]
mod common;
#[path = "npy/headers.rs"]
mod headers;
#[path = "npy/maps.rs"]
mod maps;
#[path = "npy/npz.rs"]
mod npz;
#[path = "npy/random.rs"]
mod random;
