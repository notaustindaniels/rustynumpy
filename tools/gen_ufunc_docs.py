"""Writes the documentation of the ufuncs to a text file for the extension.

NumPy compiles these texts into its C code. Usage:

    python tools/gen_ufunc_docs.py NUMPY_SOURCE_TREE
"""

import importlib.util
import pathlib
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "crates/rustynumpy-python/src/ufunc/docs.txt"


def main() -> None:
    path = pathlib.Path(sys.argv[1], "numpy/_core/code_generators/ufunc_docstrings.py")
    spec = importlib.util.spec_from_file_location("ufunc_docstrings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prefix = "numpy._core.umath."
    docs = {place.removeprefix(prefix): text for place, text in module.docdict.items()}
    assert not any("\x1e" in text or "\x1f" in text for text in docs.values())
    # Every entry starts with a record separator; a unit separator follows its
    # name.
    OUT.write_text("".join(f"\x1e{name}\x1f{text}" for name, text in sorted(docs.items())))


if __name__ == "__main__":
    main()
