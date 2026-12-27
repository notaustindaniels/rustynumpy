# rustynumpy-core

The shared Rust array engine behind the Python package and Rust library.
It implements dtypes, broadcasting, indexing, casting, iteration and universal
functions without a Python dependency. Some entry points work directly on raw
memory and require the caller to uphold their safety contracts.

For a safe array API, start with [rustynumpy](https://github.com/notaustindaniels/rustynumpy/tree/main/crates/rustynumpy).
This lower-level interface can change as the workspace evolves.

[Source and licenses](https://github.com/notaustindaniels/rustynumpy/tree/main/crates/rustynumpy-core)
