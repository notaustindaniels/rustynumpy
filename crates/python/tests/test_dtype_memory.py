"""Dtypes, their conversions and errors leave nothing behind."""

import datetime
import gc
import pickle
import sys

import pytest

from conftest import np as our_numpy, selftest
from test_dtype_user import rational

NAN = float("nan")


def rename(np):
    dtype = np.dtype("i4,f8")
    dtype.names = "x", "y"


CASES = {
    "strings": lambda np: np.dtype("i4,f8,(2,3)U5"),
    "types": lambda np: (np.dtype(int), np.dtype[int], np.dtype(type("A", (), {"dtype": np.dtype("i4,f8")})())),
    "lists": lambda np: np.dtype([("a", "i4"), ("b", [("c", "S3")])]),
    "dicts": lambda np: np.dtype({"names": ["a", "b"], "formats": ["i4", "f8"], "titles": ["x", None]}),
    "metadata": lambda np: np.dtype("i4", metadata={"a": [1]}).metadata,
    "pickles": lambda np: pickle.loads(pickle.dumps(np.dtype([("a", "i4"), ("b", "f8", (2,))]))),
    "parts": lambda np: [(d["a"], d[0], d[["a"]], d.fields, d.descr, d.names, repr(d), hash(d)) for d in [np.dtype([("a", "i4", (2,))])]],
    "rename": rename,
    "StringDType": lambda np: [(d.na_object, d.coerce, repr(d), d == d) for d in [np.dtypes.StringDType(na_object=NAN)]],
    "casts": lambda np: np._get_castingimpl(np.dtypes.Int32DType, np.dtypes.Float64DType)._resolve_descriptors((np.dtype("i4"), None)),
    "promotion": lambda np: (np.can_cast("i4", "f8,f8"), np.promote_types("i4", "f8"), np.result_type("i4", 1.0)),
    "elements": lambda np: [(a.fill((1, [2, 3], "x")), a.tolist(), a.item(0)) for a in [np.zeros(3, "i4,(2,)f8,U5")]],
    "texts": lambda np: [(a.fill("abc" * 20), a.tolist(), a.fill(NAN), a.tolist()) for a in [np.zeros(3, np.dtypes.StringDType(na_object=NAN))]],
    "times": lambda np: [(a.fill(datetime.datetime(2020, 1, 2)), a.tolist()) for a in [np.zeros(3, "M8[us]")]],
    "fractions": lambda np: [(a.fill(rational(1, 2)), a.tolist()) for a in [np.zeros(3, selftest().register_fraction(rational))]],
    "scaled": lambda np: [(s.scaled_by(2.0), s.__reduce__(), s == s) for s in [selftest().scaled_dtype()(4.0)]],
    "no type": lambda np: np.dtype("nope"),
    "no field": lambda np: np.dtype([("a",)]),
    "no format": lambda np: np.dtype({"names": ["a"], "formats": ["nope"]}),
    "no name": lambda np: np.dtype("i4,i4")["zz"],
    "no common type": lambda np: np.promote_types("i4", "i4,i4"),
    "no element": lambda np: np.zeros(3, "M8[s]").fill("x"),
    "no fraction": lambda np: np.zeros(3, selftest().register_fraction(rational)).fill("x"),
}


@pytest.mark.parametrize("name", CASES)
def test_nothing_is_left(name):
    np, case = our_numpy(), CASES[name]

    def run(times):
        for _ in range(times):
            try:
                case(np)
            except (TypeError, ValueError, KeyError):
                assert name.startswith("no ")
            else:
                assert not name.startswith("no ")
        gc.collect()

    def growth():
        before = sys.getallocatedblocks()
        run(500)
        return sys.getallocatedblocks() - before

    # Python's caches, which the garbage collector empties, fill up again in some of the rounds. What
    # each call leaves behind would be there in all of them.
    run(50)
    assert min(growth() for _ in range(6)) < 100
