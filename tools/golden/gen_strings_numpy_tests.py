"""Records every call of numpy.strings and numpy.char in NumPy's own tests of both modules."""

import functools

from golden import *  # must come before numpy
import numpy as np
import numpy._core.defchararray as C
import pytest
from golden import Unencodable

warnings.filterwarnings("ignore")
goldens = {
    name: Golden("core", name, duplicates="skip")
    for name in ("strings_numpy_tests", "strings_numpy_tests_char", "strings_numpy_tests_vstring")
}
active = False


def arrays(args):
    return [a for a in args if isinstance(a, (np.ndarray, np.generic))]


def plain(x):
    return x.view(np.ndarray) if isinstance(x, C.chararray) else x


def short(x):
    return x[:100].copy() if isinstance(x, np.ndarray) and x.size > 1000 else x


def recorded(golden, name, function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        global active
        if active:
            return function(*args, **kwargs)
        active = True
        try:
            record(golden, name, function, [short(plain(a)) for a in args], kwargs)
            return function(*args, **kwargs)
        finally:
            active = False

    return wrapper


def record(golden, name, function, args, kwargs):
    given = arrays([*args, *kwargs.values()])
    if any(a.dtype.char == "O" for a in given):
        return
    if any(a.dtype.char == "T" for a in given):
        if golden != "strings_numpy_tests":
            return
        golden = "strings_numpy_tests_vstring"
    call = lambda *args, **kwargs: tuple_of_arrays(function(*args, **kwargs))
    try:
        goldens[golden].case(name, call, *args, **kwargs)
    except (Unencodable, AssertionError):
        pass


def tuple_of_arrays(x):
    return tuple(map(plain, x)) if isinstance(x, tuple) else plain(x)


LISTS = {"split", "rsplit", "splitlines", "array", "asarray", "chararray"}
for module, golden in [(np.strings, "strings_numpy_tests"), (C, "strings_numpy_tests_char"), (np.char, "strings_numpy_tests_char")]:  # fmt: skip
    for name in module.__all__:
        if name not in LISTS:
            setattr(module, name, recorded(golden, name, getattr(module, name)))

np.random.seed(0)
tests = [np.__path__[0] + "/_core/tests/" + name for name in ("test_strings.py", "test_defchararray.py")]
code = pytest.main(["-q", "-x", "-p", "no:cacheprovider", "-W", "ignore", "-k", "not large and not Override", *tests])
assert code == 0
for g in goldens.values():
    g.save()
