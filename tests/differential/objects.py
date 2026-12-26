#!/usr/bin/env python3
"""Compares the public objects of NumPy and rustynumpy: names, types, signatures and texts.

    python tools/dev.py python tests/differential/objects.py

These are the modules, functions and classes with their members that one can look at from
Python, for example with ``help``. Fails if there are differences that ``KNOWN`` does not
explain.
"""

import importlib
import inspect
import re
import sys
import types
import warnings

MODULES = """
    . .char .core .ctypeslib .dtypes .exceptions .fft .lib .lib.array_utils .lib.format
    .lib.introspect .lib.mixins .lib.npyio .lib.recfunctions .lib.scimath .lib.stride_tricks
    .lib.user_array .linalg .ma .ma.extras .ma.mrecords .matrixlib .polynomial
    .polynomial.chebyshev .polynomial.hermite .polynomial.hermite_e .polynomial.laguerre
    .polynomial.legendre .polynomial.polynomial .polynomial.polyutils .random .rec .strings
    .testing .typing .version
    ._core._multiarray_umath ._core.arrayprint ._core.defchararray ._core.einsumfunc
    ._core.fromnumeric ._core.function_base ._core.getlimits ._core.multiarray ._core.numeric
    ._core.numerictypes ._core.records ._core.shape_base ._core.umath
    .fft._pocketfft_umath .linalg._umath_linalg .linalg.lapack_lite
    .random._bounded_integers .random._common .random._generator .random._mt19937
    .random._pcg64 .random._philox .random._sfc64 .random.bit_generator .random.mtrand
""".split()

# What each module or class has for itself.
IGNORED = {
    "__builtins__", "__cached__", "__dict__", "__file__", "__firstlineno__", "__loader__", "__path__", "__spec__",
    "__static_attributes__", "__weakref__",
}

# Patterns for objects and what is different about them, with the reason.
KNOWN = [
    (r"__(pyx_\w+|reduce_cython__|setstate_cython__|test__)$", r"missing", "made by Cython"),
    (r"\.random\.", r"type: .*cython_function_or_method|__text_signature__", "made by Cython"),
    (r"\._common\.interface$", r"__module__", "made by Cython"),
    (r"_(rust|native|pickle_compat)$|__rustynumpy_version__$|\.umath\.rustynumpy$", r"new", "ours"),
    (r"\.umath\.numpy$|_pyinstaller_hooks_dir$", r"missing", "the other name of the package"),
    (r"\.(float128|complex256)$", r"missing", "long double is the same as double"),
    (r"\.c?longdouble$", r"__doc__", "long double is the same as double"),
    (r"\.get_include$", r"__doc__", "there are no header files"),
    (r"^np\.f2py$", r"missing", "left out"),
    (r"\.object_\.__\w+__$", r"missing", "there are no objects of this type"),
    (r"\.(ufunc|dtypes\.StringDType)\.__\w+__$", r"missing", "inherited and the same"),
    (
        r"\.(broadcast\.(nd|ndim|numiter)|flatiter\.base|StringDType\.(coerce|na_object))$",
        r"type: builtins.getset_descriptor instead of builtins.member_descriptor",
        "functions get these from Rust objects",
    ),
]


def same_name(value):
    """A text without the name of the package and addresses."""
    if not isinstance(value, str):
        return value
    return re.sub(r" at 0x[0-9a-f]+", "", value.replace("rustynumpy", "numpy"))


def signature(value):
    try:
        return str(inspect.signature(value))
    except (TypeError, ValueError):
        return None


def type_name(value):
    return f"{type(value).__module__}.{type(value).__name__}"


class Comparison:
    def __init__(self):
        self.seen = set()
        self.differences = []

    def report(self, path, text):
        self.differences.append((path, text))

    def objects(self, path, ours, theirs):
        """Compares two objects of the same name."""
        if (id(ours), id(theirs)) in self.seen:
            return
        self.seen.add((id(ours), id(theirs)))
        is_attribute = isinstance(ours, (types.GetSetDescriptorType, types.MemberDescriptorType, property))
        if isinstance(ours, types.ModuleType) or not (callable(ours) or is_attribute):
            return
        names = ["__doc__", "__name__", "__qualname__", "__module__", "__text_signature__"]
        if same_name(type_name(ours)) != type_name(theirs):
            self.report(path, f"type: {type_name(ours)} instead of {type_name(theirs)}")
            names = ["__doc__"]
        else:
            self.values(path, "signature", signature(ours), signature(theirs))
        for name in names:
            self.values(path, name, *(getattr(value, name, "(missing)") for value in (ours, theirs)))
        if isinstance(ours, type) and ours.__module__.startswith("rustynumpy"):
            self.members(path, vars(ours), vars(theirs))

    def values(self, path, name, ours, theirs):
        if same_name(ours) != same_name(theirs):
            self.report(path, f"{name}: {ours!r:.300} instead of {theirs!r:.300}")

    def members(self, path, ours, theirs):
        """Compares two modules or classes."""
        for name in sorted((ours.keys() | theirs.keys()) - IGNORED):
            if name not in theirs:
                self.report(f"{path}.{name}", "new")
            elif name not in ours:
                self.report(f"{path}.{name}", "missing")
            else:
                self.objects(f"{path}.{name}", ours[name], theirs[name])


def main():
    warnings.simplefilter("ignore")
    comparison = Comparison()
    for name in MODULES:
        name = name.removesuffix(".")
        modules = [importlib.import_module(package + name) for package in ("rustynumpy", "numpy")]
        for module in modules:
            # Some fill their namespace when somebody looks.
            for attribute in dir(module):
                getattr(module, attribute, None)
        comparison.members("np" + name, *map(vars, modules))
    unexpected = [
        (path, text)
        for path, text in comparison.differences
        if not any(re.search(where, path) and re.match(what, text) for where, what, _ in KNOWN)
    ]
    for path, text in unexpected:
        print(f"{path}: {text}")
    known = len(comparison.differences) - len(unexpected)
    print(f"{len(comparison.seen)} objects, {known} known differences, {len(unexpected)} others")
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
