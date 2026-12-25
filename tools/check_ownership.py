"""Check that docs/ownership.toml names every public name of NumPy exactly once.

Run it with an interpreter that has NumPy 2.5.3.
"""

import collections
import importlib
import pathlib
import sys
import tomllib
import types
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Names of submodules, and what `numpy.matlib` passes on from `numpy`.
MATLIB = "rand randn repmat ones zeros empty identity eye".split()


def public_names(name):
    module = importlib.import_module(name)
    if name == "numpy.matlib":
        return set(MATLIB)
    names = getattr(module, "__all__", None) or [n for n in dir(module) if n[0] != "_"]
    return {n for n in names if not isinstance(getattr(module, n), types.ModuleType)}


def main():
    warnings.simplefilter("ignore")
    table = tomllib.loads((ROOT / "docs/ownership.toml").read_text(encoding="utf8"))
    problems = total = 0
    for module, owners in table.items():
        listed = collections.Counter(n for names in owners.values() for n in names.split())
        expected = public_names(module)
        total += len(expected)
        for what, names in (
            ("without owner", expected - set(listed)),
            ("not in NumPy", set(listed) - expected),
            ("listed twice", {n for n, count in listed.items() if count > 1}),
        ):
            if names:
                problems += len(names)
                print(f"{module}: {what}: {' '.join(sorted(names))}")
        for owner in owners:
            crate, *path = owner.split("::")
            src = ROOT / "crates" / crate / "src"
            stem = src.joinpath(*path)
            if path and not (stem.is_dir() or stem.with_suffix(".rs").exists()):
                problems += 1
                print(f"{module}: there is no module {owner}")
    print(f"{total} names in {len(table)} modules, {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
