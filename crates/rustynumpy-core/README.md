# rustynumpy-core

The shared Rust array engine behind the Python package and Rust library.
It implements dtypes, broadcasting, indexing, casting, iteration and universal
functions without a Python dependency. Some entry points work directly on raw
memory and require the caller to uphold their safety contracts.

For a safe array API, start with [rustynumpy](https://crates.io/crates/rustynumpy).
This lower-level crate is released in step with the rest of the workspace.
Its interface can change between releases.

[API documentation](https://docs.rs/rustynumpy-core) · [Source and licenses](https://github.com/notaustindaniels/rustynumpy/tree/main/crates/rustynumpy-core)
