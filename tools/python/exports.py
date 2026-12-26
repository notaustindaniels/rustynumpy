"""Record what the compiled modules of an official NumPy export.

    python tools/python/exports.py [--output FILE]

Run it with an interpreter that has the reference NumPy. The result,
`exports.json`, is what `crates/python/tests/test_exports.py` compares our modules with, and
a reference for whoever ports a function or type: calling conventions, bases,
sizes and members. Order is the order of definition.

The C modules are loaded without running `numpy/__init__.py`, because NumPy's Python code adds
docstrings and attributes afterwards; the Cython modules need a complete NumPy.
"""

import argparse
import ctypes
import importlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import types

C_MODULES = """
numpy._core._multiarray_umath numpy._core._multiarray_tests numpy._core._umath_tests
numpy._core._rational_tests numpy._core._struct_ufunc_tests numpy._core._operand_flag_tests
numpy._core._simd numpy.linalg._umath_linalg numpy.linalg.lapack_lite numpy.fft._pocketfft_umath
""".split()
CYTHON_MODULES = """
numpy.random._bounded_integers numpy.random._common numpy.random.bit_generator
numpy.random._mt19937 numpy.random._pcg64 numpy.random._philox numpy.random._sfc64
numpy.random._generator numpy.random.mtrand
""".split()
# Set by the import system.
IMPORT_ATTRIBUTES = {"__name__", "__doc__", "__package__", "__loader__", "__spec__", "__file__", "__builtins__"}
FUNCTIONS = {
    "builtin_function_or_method": "function",
    "cython_function_or_method": "function",
    "function": "function",
    "method": "function",
    "wrapper_descriptor": "slot",
    "method_descriptor": "method",
    "classmethod_descriptor": "classmethod",
    "getset_descriptor": "getset",
    "member_descriptor": "member",
}


class MethodDef(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("function", ctypes.c_void_p),
        ("flags", ctypes.c_int),
        ("doc", ctypes.c_char_p),
    ]


HEAD = object.__basicsize__
WORD = ctypes.sizeof(ctypes.c_void_p)


def method_flags(value):
    """`ml_flags` of a C function (first field after the header) or of a method
    descriptor (after d_type, d_name and d_qualname)."""
    offset = {"builtin_function_or_method": HEAD, "method_descriptor": HEAD + 3 * WORD,
              "classmethod_descriptor": HEAD + 3 * WORD}.get(type(value).__name__)
    if offset is None:
        return None
    flags = ctypes.POINTER(MethodDef).from_address(id(value) + offset).contents.flags
    names = {1: "VARARGS", 2: "KEYWORDS", 4: "NOARGS", 8: "O", 16: "CLASS", 32: "STATIC", 128: "FASTCALL"}
    return "|".join(name for bit, name in names.items() if flags & bit)


def full_name(cls):
    return cls.__qualname__ if cls.__module__ == "builtins" else f"{cls.__module__}.{cls.__qualname__}"


def first_line(text):
    lines = text.strip().splitlines() if isinstance(text, str) else []
    return lines[0].strip() if lines else None


def describe_type(cls):
    members = {}
    for name, value in vars(cls).items():
        kind = FUNCTIONS.get(type(value).__name__, type(value).__name__)
        flags = method_flags(value)
        members[name] = f"{kind} {flags}" if flags else kind
    return {
        "name": full_name(cls),
        "metaclass": full_name(type(cls)),
        "bases": [full_name(b) for b in cls.__bases__],
        "basicsize": cls.__basicsize__,
        "itemsize": cls.__itemsize__,
        "flags": {
            "basetype": bool(cls.__flags__ & 1 << 10),
            "gc": bool(cls.__flags__ & 1 << 14),
            "abstract": bool(cls.__flags__ & 1 << 20),
            "immutable": bool(cls.__flags__ & 1 << 8),
            "vectorcall": bool(cls.__flags__ & 1 << 11),
        },
        "members": members,
    }


def describe(value):
    """The entry of one object; `kind` is what our module must reproduce."""
    real = type(value).__name__
    if isinstance(value, type):
        entry = {"kind": "type", **describe_type(value)}
        entry["text_signature"] = value.__text_signature__
        entry["doc"] = first_line(value.__doc__)
        return entry
    if real in FUNCTIONS:
        entry = {"kind": "function", "text_signature": getattr(value, "__text_signature__", None)}
        entry["doc"] = first_line(value.__doc__)
        entry["flags"] = method_flags(value)
        entry["name"] = value.__name__
        entry["module"] = value.__module__
        return entry
    if real == "ufunc":
        # Not all are there as long as ufuncs are not ported.
        entry = {k: getattr(value, k, None) for k in ("nin", "nout", "types", "identity", "signature")}
        entry["identity"] = repr(entry["identity"])
        doc = first_line(value.__doc__)
        return {"kind": "ufunc", "doc": doc, **entry, "name": value.__name__}
    if value is None or isinstance(value, (bool, int, str)):
        return {"kind": real, "value": value}
    if isinstance(value, float):
        return {"kind": "float", "value": repr(value)}
    if real == "PyCapsule":
        text = repr(value)
        return {"kind": "capsule", "name": None if " NULL " in text else text.split('"')[1]}
    if real == "ContextVar":
        return {"kind": "contextvar", "name": value.name}
    if real == "module":
        return {"kind": "module", "name": value.__name__}
    if isinstance(value, (list, dict)):
        entry = {"kind": real, "keys": list(value)} if isinstance(value, dict) else {"kind": real}
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            entry["value_types"] = {k: type(v).__name__ for k, v in value.items()}
        else:
            entry["value"] = value
        return entry
    return {"kind": "object", "type": full_name(type(value))}


def describe_module(module):
    names = {k: describe(v) for k, v in vars(module).items() if k not in IMPORT_ATTRIBUTES}
    for name in ("__test__", "__cpu_features__"):
        # Docstrings for doctest, and facts about the machine: the names are enough.
        if name in names:
            names[name] = {"kind": "dict", "keys": names[name]["keys"]}
    return {"doc": first_line(module.__doc__), "exports": names}


def stub_packages():
    """Make `numpy._core.x` importable without running the `__init__.py` files."""
    root = pathlib.Path(importlib.util.find_spec("numpy").submodule_search_locations[0])
    for name in ("numpy", "numpy._core", "numpy.linalg", "numpy.fft"):
        module = types.ModuleType(name)
        module.__path__ = [str(root.joinpath(*name.split(".")[1:]))]
        sys.modules[name] = module
    # `ufunc.__doc__` imports numpy._core._internal, which wants this one.
    sys.modules["numpy"]._NoValue = importlib.import_module("numpy._globals")._NoValue


def collect(names):
    return {name: describe_module(importlib.import_module(name)) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path(__file__).with_name("exports.json"))
    parser.add_argument("--part", choices=["c", "cython"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.part == "c":
        stub_packages()
        result = collect(C_MODULES[:1])
        # The test modules look for `numpy.add` and others.
        for name, value in vars(sys.modules[C_MODULES[0]]).items():
            vars(sys.modules["numpy"]).setdefault(name, value)
        print(json.dumps(result | collect(C_MODULES[1:])))
    elif args.part == "cython":
        import numpy  # noqa: F401

        print(json.dumps(collect(CYTHON_MODULES)))
    else:
        result = {}
        for part in ("c", "cython"):
            command = [sys.executable, __file__, "--part", part]
            result |= json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout)
        # One line for each name keeps the file readable and its diffs small.
        lines = []
        for module, content in result.items():
            entries = [f"   {json.dumps(k)}: {json.dumps(v)}" for k, v in content["exports"].items()]
            body = ",\n".join(entries)
            lines.append(f' {json.dumps(module)}: {{"doc": {json.dumps(content["doc"])}, "exports": {{\n{body}\n }}}}')
        args.output.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf8")
        print(f"{sum(len(m['exports']) for m in result.values())} names written to {args.output}")


if __name__ == "__main__":
    main()
