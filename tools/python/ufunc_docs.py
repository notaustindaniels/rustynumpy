"""Write `crates/python/src/ufunc/docs.txt`: the docstrings of the ufuncs of the official NumPy,
which are compiled into its library.

    python tools/python/ufunc_docs.py
"""

import pathlib

from numpy._core import _multiarray_umath
from numpy import ufunc

OUT = pathlib.Path(__file__).resolve().parents[2] / "crates/python/src/ufunc/docs.txt"


def main():
    text = ""
    for name, value in sorted(vars(_multiarray_umath).items()):
        if isinstance(value, ufunc) and value.__name__ == name:
            # The first line is computed.
            _, found, doc = value.__doc__.partition("\n\n")
            assert found and "\x1e" not in doc, name
            text += f"\x1e{name}\n{doc}\n"
    OUT.write_text(text + "\x1e", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
