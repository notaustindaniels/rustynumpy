#!/usr/bin/env python3
"""Which public names of NumPy does the Rust library not have?

    cargo +nightly rustdoc -p rustynumpy -- -Z unstable-options --output-format json
    python tools/rust_names.py target/doc/rustynumpy.json

It needs NumPy itself. Not every name has to be there: see "What is left out" in
docs/RUST_API.md.
"""

import argparse
import importlib
import json
import keyword

RUST_KEYWORDS = set(
    "as break const continue crate else enum extern false fn for if impl in let loop match mod move mut pub "
    "ref return self static struct super trait true type unsafe use where while async await dyn abstract become "
    "box do final macro override priv typeof unsized virtual yield try gen".split()
)

# NumPy's modules, and what they are called in the library.
MODULES = {
    "numpy": "",
    "numpy.linalg": "linalg",
    "numpy.fft": "fft",
    "numpy.random": "random",
    "numpy.ma": "ma",
    "numpy.polynomial": "polynomial",
    "numpy.polynomial.polynomial": "polynomial::polynomial",
    "numpy.polynomial.chebyshev": "polynomial::chebyshev",
    "numpy.polynomial.legendre": "polynomial::legendre",
    "numpy.polynomial.hermite": "polynomial::hermite",
    "numpy.polynomial.hermite_e": "polynomial::hermite_e",
    "numpy.polynomial.laguerre": "polynomial::laguerre",
    "numpy.polynomial.polyutils": "polynomial::polyutils",
    "numpy.strings": "strings",
    "numpy.testing": "testing",
    "numpy.emath": "emath",
    "numpy.rec": "rec",
    "numpy.lib": "lib",
    "numpy.lib.format": "lib::format",
    "numpy.lib.array_utils": "lib::array_utils",
    "numpy.lib.stride_tricks": "lib::stride_tricks",
    "numpy.lib.recfunctions": "lib::recfunctions",
    "numpy.lib.npyio": "lib::npyio",
    "numpy.dtypes": "dtypes",
    "numpy.exceptions": "exceptions",
}
# NumPy's classes, and where their methods are.
CLASSES = {
    "numpy.ndarray": ["Array", "ArrayView", "ArrayViewMut", "Elements"],
    "numpy.dtype": ["DType"],
    "numpy.random.Generator": ["random::Generator"],
    "numpy.random.SeedSequence": ["random::SeedSequence"],
    "numpy.ma.MaskedArray": ["ma::MaskedArray"],
    "numpy.polynomial.Polynomial": ["polynomial::Polynomial", "polynomial::Series"],
    "numpy.poly1d": ["poly1d", "Poly1d"],
    "numpy.ufunc": ["UFunc", "ufunc::UFunc"],
    "numpy.busdaycalendar": ["busdaycalendar", "BusDayCalendar"],
    "numpy.recarray": ["Array", "ArrayView"],
}


class Crate:
    def __init__(self, path):
        data = json.load(open(path))
        self.index = data["index"]
        self.names = {}  # path -> item id
        self.walk(data["root"], "", set())

    def item(self, id):
        return self.index.get(str(id))

    def walk(self, id, prefix, active):
        if (id, prefix) in active:
            return
        active = active | {(id, prefix)}
        item = self.item(id)
        kind, inner = next(iter(item["inner"].items()))
        for child in inner["items"] if kind in ("module",) else inner.get("variants", []):
            entry = self.item(child)
            if entry is None:
                continue
            kind, inner = next(iter(entry["inner"].items()))
            if kind == "use":
                target = self.item(inner["id"]) if inner["id"] is not None else None
                if inner["is_glob"]:
                    if target is not None:
                        self.walk(inner["id"], prefix, active)
                else:
                    self.add(prefix + inner["name"], inner["id"], active)
            elif entry["name"]:
                self.add(prefix + entry["name"], child, active)

    def add(self, path, id, active):
        self.names.setdefault(path, id)
        item = self.item(id)
        if item and "module" in item["inner"]:
            self.walk(id, path + "::", active)

    def methods(self, path):
        """The methods of a type, with those of the type that it dereferences to."""
        found, id = set(), self.names.get(path)
        while id is not None:
            item, id = self.item(id), None
            if item is None:
                break
            kind, inner = next(iter(item["inner"].items()))
            if kind == "type_alias":
                id = inner["type"].get("resolved_path", {}).get("id")
                continue
            for impl in inner.get("impls", []):
                impl = self.item(impl)["inner"]["impl"]
                trait = impl["trait"]
                for child in impl["items"]:
                    child = self.item(child)
                    if child is None:
                        continue
                    if "function" in child["inner"]:
                        found.add(child["name"])
                    if trait and trait["path"].endswith("Deref") and child["name"] == "Target":
                        id = child["inner"]["assoc_type"]["type"].get("resolved_path", {}).get("id")
        return found


def numpy_names(module):
    module = (
        importlib.import_module(module)
        if module != "numpy.emath"
        else importlib.import_module("numpy").emath
    )
    names = getattr(module, "__all__", None) or [
        name for name in dir(module) if not name.startswith("_")
    ]
    return sorted(set(names))


def variants(name):
    yield name
    yield name + "_"
    yield name.upper()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("json")
    parser.add_argument("--only")
    parser.add_argument(
        "--extra", action="store_true", help="public names that NumPy does not have"
    )
    args = parser.parse_args()
    crate = Crate(args.json)
    if args.extra:
        known = set()
        for module, path in MODULES.items():
            known |= {
                (path + "::" if path else "") + v
                for name in numpy_names(module)
                for v in variants(name)
            }
        for path in sorted(crate.names):
            if path not in known:
                print(path)
        return
    total = found = 0
    for module, path in MODULES.items():
        if args.only and args.only not in module:
            continue
        prefix = path + "::" if path else ""
        names = numpy_names(module)
        missing = [
            name for name in names if not any(prefix + v in crate.names for v in variants(name))
        ]
        total += len(names)
        found += len(names) - len(missing)
        print(f"{module}: {len(names) - len(missing)} of {len(names)}\n    " + " ".join(missing))
    for name, paths in CLASSES.items():
        if args.only and args.only not in name:
            continue
        module, _, cls = name.rpartition(".")
        cls = getattr(importlib.import_module(module), cls)
        methods = set().union(*(crate.methods(path) for path in paths))
        names = [n for n in dir(cls) if not n.startswith("_")]
        missing = [n for n in names if not any(v in methods for v in variants(n))]
        print(f"{name}: {len(names) - len(missing)} of {len(names)}\n    " + " ".join(missing))
    print(found, "of", total)


if __name__ == "__main__":
    main()
