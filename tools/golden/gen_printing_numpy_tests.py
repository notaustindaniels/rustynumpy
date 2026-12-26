"""What NumPy's own tests print: test_arrayprint.py, test_scalarprint.py and test_print.py run
here with functions that record their calls. Needs pytest and hypothesis.

Calls with formatters, subclasses or objects of test classes cannot be recorded; those are in
gen_printing.py and in the Rust tests."""

import builtins
import collections
import types

import golden
import numpy as np
import printing_calls as calls
import pytest

FILES = ["test_arrayprint", "test_scalarprint", "test_print"]
DEFAULT = np.get_printoptions()
skipped = collections.Counter()

g = golden.Golden("core", "printing_numpy_tests", duplicates="skip")


def fits_double(a):
    """Long doubles are doubles in Rust: keep those with the same digits."""
    if a.dtype.char not in "gG":
        return True
    parts = a.reshape(-1).view("g") if a.dtype.char == "G" else a.reshape(-1)
    with np.errstate(all="ignore"):
        return builtins.str(parts) == builtins.str(parts.astype("d"))


def record(name, original, x, *args, **kwargs):
    """Record a call if its arguments and the active options can be written down."""
    if isinstance(x, (float, np.generic)):
        x = np.array(x)
    options = {k: v for k, v in np.get_printoptions().items() if v is not DEFAULT[k]}
    plain = type(x) is np.ndarray and not x.dtype.hasobject and x.dtype.isbuiltin != 2
    custom = {"formatter", "override_repr", "nonsense"} & set(options | kwargs)
    if not plain or not fits_double(x) or custom or args:
        skipped[name] += 1
        return
    scope = {"scope": options} if options else {}
    if name in ("positional", "scientific"):
        x = x.reshape(1)
    try:
        g.case(name, getattr(calls, name), x.copy(), **scope, **kwargs)
    except (golden.Unencodable, TypeError):
        skipped[name] += 1


def recording(name, original):
    def call(x, *args, **kwargs):
        record(name, original, x, *args, **kwargs)
        return original(x, *args, **kwargs)

    return call


def text(array_name, original):
    def call(x="", *args):
        if isinstance(x, np.generic):
            record("scalars", original, x)
        elif isinstance(x, np.ndarray):
            record(array_name, original, x)
        return original(x, *args)

    return call


def recording_numpy():
    """The module numpy with recording functions."""
    module = types.ModuleType("numpy")
    vars(module).update(vars(np))
    for name in "array2string", "array_repr", "array_str":
        setattr(module, name, recording(name, getattr(np, name)))
    for name in "positional", "scientific":
        full = "format_float_" + name
        setattr(module, full, recording(name, getattr(np, full)))
    return module


class Plugin:
    @staticmethod
    def pytest_collection_modifyitems(items):
        for module in {item.module for item in items}:
            module.np = recording_numpy()
            module.repr = text("array_repr", builtins.repr)
            module.str = text("array_str", builtins.str)


def main():
    # Random texts are in gen_printing_random.py, and threads would record in any order.
    skip = "not any_text and not multithreaded and not asyncio"
    files = [f"numpy._core.tests.{name}" for name in FILES]
    args = ["-q", "-p", "no:cacheprovider", "-k", skip, "--pyargs", *files]
    if code := pytest.main(args, plugins=[Plugin()]):
        raise SystemExit(f"NumPy's tests fail: {code}")
    print("not recorded:", dict(skipped))
    g.save()


if __name__ == "__main__":
    main()
