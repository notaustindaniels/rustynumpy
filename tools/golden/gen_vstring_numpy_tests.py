"""The calls of ufuncs with StringDType operands in NumPy's own tests, recorded while they run.

Writes vstring_numpy_tests and vstring_numpy_tests_late."""

import contextlib
import io
import os

import golden  # must come before numpy
import numpy as np
import pytest
from numpy._core import strings
from vstring_ufuncs import Ufuncs

late = golden.Golden("core", "vstring_numpy_tests_late", duplicates="skip")
g = Ufuncs(late, "core", "vstring_numpy_tests", duplicates="skip")


def recorded(ufunc):
    def call(*args, **kwargs):
        texts = [a.dtype for a in args if isinstance(a, np.ndarray) and a.dtype.char == "T"]
        # Python shares texts of one character, so they cannot be told from such an `na_object`.
        missing = [getattr(dt, "na_object", None) for dt in texts]
        clear = not any(isinstance(na, str) and len(na) == 1 for na in missing)
        if texts and clear and not kwargs and all(np.size(a) < 200 for a in args):
            with contextlib.suppress(golden.Unencodable, TypeError):
                g.case(ufunc.__name__, ufunc, *(a.copy() if isinstance(a, np.ndarray) else a for a in args))
        return ufunc(*args, **kwargs)

    call.reduce = getattr(ufunc, "reduce", None)
    return call


for name, value in list(vars(strings).items()):
    if isinstance(value, np.ufunc) and value.__name__ not in ("add", "multiply", "equal", "not_equal", "less", "less_equal", "greater", "greater_equal"):
        setattr(strings, name, recorded(value))
tests = os.path.join(os.path.dirname(np.__file__), "_core", "tests")
with contextlib.redirect_stdout(io.StringIO()):
    status = pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:randomly", *(os.path.join(tests, f"test_{name}.py") for name in ("strings", "stringdtype"))])
assert status == 0
g.save()
late.save()
