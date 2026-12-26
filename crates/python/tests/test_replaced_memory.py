"""Iterators over arrays that get other memory or another dtype on the way."""

import pytest

import conftest
from conftest import compiled


@pytest.fixture(name="np")
def library():
    return conftest.np()


def test_flat_goes_on_with_what_it_had(np):
    a = np.arange(4, dtype="i4")
    f = a.flat
    b = np.broadcast(a, 1)
    with pytest.warns(DeprecationWarning):
        a.dtype = "i8"
    # Elements of the new dtype would lie behind the memory.
    assert [int(f[i]) for i in range(4)] == [0, 1, 2, 3]
    assert [int(x) for x in f] == [0, 1, 2, 3]
    assert [int(x) for x, _ in b] == [0, 1, 2, 3]
    f[3] = 7
    f[[0]] = 5
    assert f[...].tolist() == [5, 1, 2, 7]


@pytest.mark.parametrize("dtype", ["f8", "i4,S3", "S5", "O"])
def test_flat_after_resize(np, dtype):
    a = np.zeros(5, dtype)
    f, b = a.flat, np.broadcast(a, 1)
    first = a[0]
    a.resize(1000, refcheck=False)
    assert len(f) == 5
    assert f[4] == first
    assert next(f) == first
    assert next(b)[0] == first
    assert f[1:].shape == (4,)
    del a, b
    assert f[2] == first


@pytest.mark.parametrize("name", ["take", "choose", "compress"])
def test_out_shrinks_while_it_is_written(np, name):
    class Del:
        def __del__(self):
            for array in (out, values):
                array.resize((0,), refcheck=False)

    values, out = np.arange(100).astype(object), np.empty(100, object)
    out[0] = Del()
    if name == "take":
        values.take(np.arange(100), out=out, mode="clip")
    elif name == "choose":
        np.zeros(100, int).choose([values, values], out=out, mode="clip")
    else:
        values.compress(np.ones(100, bool), out=out)
    assert out.size == values.size == 0


@pytest.mark.parametrize("index", ["fancy", "mask", "flat", "slice"])
def test_assignment_that_shrinks_the_array(np, index):
    class Del:
        def __del__(self):
            for array in (a, values, positions):
                array.resize((0,), refcheck=False)

    a, values, positions = np.empty(100, object), np.arange(100).astype(object), np.arange(100)
    a[0] = Del()
    if index == "fancy":
        a[positions] = values
    elif index == "mask":
        a[np.ones(100, bool)] = values
    elif index == "flat":
        a.flat[positions] = values
    else:
        a[:] = values
    assert a.size == 0


def test_number_that_shrinks_the_array(np):
    module = compiled("numpy._core._multiarray_umath")

    class Number:
        def __float__(self):
            a.resize((0,), refcheck=False)
            return 5.0

    def flat():
        a.flat[9] = Number()

    def item():
        a[9] = Number()

    calls = [
        flat,
        item,
        lambda: a.put([9], Number()),
        lambda: module.putmask(a, np.ones(10), [Number()]),
        lambda: module.copyto(a, Number(), casting="unsafe"),
        lambda: a.fill(Number()),
    ]
    for call in calls:
        a = np.arange(10.0)
        try:
            call()
        except (ValueError, IndexError):
            pass
        assert a.size == 0
