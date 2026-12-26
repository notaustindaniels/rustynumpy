"""Write the docstrings of numpy.random's compiled modules to crates/python/src/random/docs.

Run with the original NumPy:  python tools/python/random_docs.py

Each file belongs to one module. A docstring starts after a line `@@@ name line`, where `line` is the
line of the function in the .pyx file or 0, and ends before the line break in front of the next `@@@`.
The docstring of a class starts with its text signature, as in C.
"""
import importlib
import pathlib

MODULES = "bit_generator _mt19937 _pcg64 _philox _sfc64 _generator mtrand".split()
TARGET = pathlib.Path(__file__).resolve().parents[2] / "crates/python/src/random/docs"
FUNCTION = "cython_function_or_method"


def sections(module):
    def entry(name, value):
        value = getattr(value, "__wrapped__", value)
        code = getattr(value, "__code__", None)
        doc = value.__doc__
        if isinstance(value, type) and value.__text_signature__:
            doc = f"{value.__name__}{value.__text_signature__}\n--\n\n{doc}"
        if doc is not None or code is not None:
            yield name, code.co_firstlineno if code else 0, doc

    for name, value in vars(module).items():
        if isinstance(value, type):
            if value.__module__ != module.__name__:
                continue
            yield from entry(name, value)
            for key, member in vars(value).items():
                member = getattr(member, "__wrapped__", member)
                if type(member).__name__ in (FUNCTION, "getset_descriptor") and key not in ("__dict__", "__weakref__"):
                    yield from entry(f"{name}.{key}", member)
        elif type(value).__name__ == FUNCTION:
            yield from entry(name, value)


def main():
    TARGET.mkdir(exist_ok=True)
    for name in MODULES:
        module = importlib.import_module(f"numpy.random.{name}")
        text = []
        for key, line, doc in sections(module):
            assert "\n@@@" not in (doc or "")
            text.append(f"@@@ {key} {line}" + (" none" if doc is None else f"\n{doc}"))
        (TARGET / f"{name.strip('_')}.txt").write_text("\n".join(text) + "\n@@@\n")


if __name__ == "__main__":
    main()
