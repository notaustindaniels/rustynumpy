#!/usr/bin/env -S /tmp/claude-0/s/451962231063/scratchpad/pyenv/bin/python
"""names.py <package id> | <rust module>...: the public NumPy names a package has to provide, with their signatures."""
import importlib, inspect, sys, tomllib

ROOT = "/home/user/rustynumpy/docs/ownership.toml"
MODULES = {
    "F-dtype": ["core::dtype"], "F-promote": ["core::dtype::promote", "core::dtype::info"], "F-array": ["core::array", "core::array::stride_tricks"],
    "F-create": ["core::create"], "F-cast": ["core::cast"], "F-ufunc": ["core::ufunc", "core::loops::basic"], "F-reduce": ["core::ufunc::pyfunc"],
    "W-arith-a": ["core::loops::arith"], "W-arith-b": ["core::loops::arith_ext"], "W-math": ["core::loops::math"], "W-compare": ["core::loops::compare"],
    "W-index": ["core::index::funcs"], "W-sort": ["core::sorting"], "W-datetime": ["core::datetime"], "W-nditer": ["core::iter"], "W-reduce": ["core::reductions"],
    "W-build": ["core::manip"], "W-linear": ["core::linear"], "W-einsum": ["core::linear::einsum"], "W-print": ["core::printing"], "W-raw": ["core::raw"],
    "W-strings": ["core::strings::fixed", "core::strings::chararray"], "W-npy": ["core::io::npy"], "W-textio": ["core::io::text"],
    "L-api1": ["linalg::basic"], "L-api2": ["linalg::spectral", "linalg::norms"], "X-api": ["fft::transforms", "fft::helper"],
    "R-api": ["random::generator"], "R-legacy": ["random::mtrand"], "B-base": ["lib::setops", "lib::functions", "lib::apply", "lib::type_check", "lib::scimath"],
    "B-stat": ["lib::statistics", "lib::nanfunctions", "lib::histograms", "lib::pad"], "B-legacy": ["lib::poly", "lib::matrix", "lib::user_array"],
    "T-testing": ["lib::testing"], "M-rec": ["lib::rec", "ma::mrecords", "ma::recfunctions"], "M-core-a": ["ma::array", "ma::masks"], "M-core-b": ["ma::functions"], "M-extras": ["ma::extras"],
    "P-1": ["polynomial::polyutils", "polynomial::series", "polynomial::polynomial", "polynomial::chebyshev"],
    "P-2": ["polynomial::legendre", "polynomial::hermite", "polynomial::hermite_e", "polynomial::laguerre"], "T-facade": ["rustynumpy"],
}


def flat(prefix, table):
    for key, value in table.items():
        if isinstance(value, dict):
            yield from flat(prefix + [key], value)
        else:
            yield ".".join(prefix), key, value


def signature(obj):
    import numpy as np
    if isinstance(obj, np.ufunc):
        return f"ufunc nin={obj.nin} nout={obj.nout} {obj.signature or ''} types: {' '.join(obj.types)}"
    try:
        return str(inspect.signature(obj))
    except (ValueError, TypeError):
        doc = (getattr(obj, "__doc__", None) or "").strip().split("\n")[0]
        return doc[:110] if callable(obj) else f"= {obj!r}"[:80]


wanted = [m for a in sys.argv[1:] for m in MODULES.get(a, [a])]
data = tomllib.load(open(ROOT, "rb"))
for module in wanted:
    print(f"== {module}")
    for space, owner, names in flat([], data):
        if owner != module:
            continue
        ns = importlib.import_module(space)
        for n in names.split():
            print(f"{space.removeprefix('numpy').lstrip('.') or 'np'}.{n}{signature(getattr(ns, n, None))}")
