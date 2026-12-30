"""Check a C caller's results, reference ownership, and views of external memory."""

import ctypes
import io
import os
import pickle
import tempfile

import numpy as np


def check(probe):
    probe.array_call.argtypes = [ctypes.c_int] + [ctypes.py_object] * 3
    probe.array_call.restype = ctypes.py_object

    def call(slot, array, x=None, y=None):
        return probe.array_call(slot, array, x, y)

    equal = np.testing.assert_array_equal
    a = np.arange(6.0).reshape(2, 3).T[::-1]
    with np.testing.assert_raises_regex(
        ValueError, "PyArray_SetStringFunction was removed"
    ):
        call(44, a)
    cast = call(49, a)
    assert cast.dtype == np.intc and cast.flags.f_contiguous
    equal(cast, a)
    dest = np.empty(6)
    assert call(51, dest, a) is dest
    equal(dest, [2, 5, 1, 4, 0, 3])
    result = call(69, a)
    assert result.flags.carray
    equal(result, a)

    class Sub(np.ndarray):
        pass

    subclass = a.view(Sub)
    plain = call(70, subclass)
    assert type(plain) is np.ndarray and np.shares_memory(plain, a)
    assert call(71, subclass) is subclass
    sequence = call(75, iter([1, 4, 5]))
    assert sequence.dtype == np.short
    equal(sequence, [1, 4, 5])
    records = np.zeros(2, dtype=[("x", "i4"), ("y", "i4")])
    assert call(78, records, 13) is records
    scalar = call(60, records)
    assert scalar["y"] == 13
    scalar["x"] = 4
    assert records["x"][0] == 4
    scalar["x"] = 0
    field = call(77, records)
    assert np.shares_memory(field, records)
    equal(field, [13, 13])
    assert records.tolist() == [(0, 13), (0, 13)]
    swapped = call(79, a)
    assert not np.shares_memory(swapped, a)
    equal(swapped.view(call(106, a)), a)
    matrix = np.empty((2, 3))
    assert call(84, matrix, [1, 2, 3]) is matrix
    assert call(86, matrix) == [[1, 2, 3], [1, 2, 3]]
    assert call(87, a) == a.tobytes(order="F")
    buf = io.BytesIO()
    assert call(89, a, buf) is None
    equal(pickle.loads(buf.getvalue()), a)
    equal(pickle.loads(call(90, a)), a)

    strings = call(93, None)
    assert strings.dtype == np.dtype("S3") and strings.strides == (9, 3)
    descriptor = call(95, records)
    assert descriptor is not records.dtype and descriptor == records.dtype
    assert list(call(107, a)) == [2.0, 5.0]
    native = call(108, a.astype(np.dtype("i4").newbyteorder()))
    assert native.dtype.isnative
    equal(native, a)
    copied = call(109, a)
    assert not np.shares_memory(copied, a)
    equal(copied, a)
    for slot in (110, 111):
        view = call(slot, a)
        assert view.strides == a.strides and np.shares_memory(view, a)
        equal(view, a)
    assert call(112, a) is a
    for slot in (110, 111, 112):
        assert call(slot, object()) is NotImplemented

    v = np.arange(5.0)
    assert call(125, v, [13, 12], [6, 3]) is None
    equal(v, [0, 13, 2, 12, 4])
    assert call(126, v, [9, 8], [1, 0, 1, 0, 1]) is None
    equal(v, [9, 13, 9, 12, 9])
    equal(call(130, a), [[2, 2], [1, 1], [0, 0]])
    equal(call(131, np.arange(5), [2.5, 4]), [3, 5])
    equal(call(133, a), [0, 0, 0])
    equal(call(134, a, (6,)), dest)
    equal(call(135, a), [[2, 0, 4], [1, 5, 3]])
    for view in (call(136, a[:, None]), call(137, a)):
        assert np.shares_memory(a, view)
        equal(view, a)
    for slot in (123, 138):
        assert call(slot, a).strides == a.strides[::-1]
        equal(call(slot, a), a.T)
    assert call(143, a) == 6
    equal(call(145, a, 1.0, 4.0), [[2, 4], [1, 4], [1, 3]])
    equal(call(146, np.array([1 + 2j])), [1 - 2j])
    rows, columns = call(147, a)
    equal(rows, [0, 0, 1, 1, 2])
    equal(columns, [0, 1, 0, 1, 1])
    equal(call(155, a, [1, 0, 1]), [[2, 5], [0, 3]])
    equal(call(156, a), [2, 1, 0, 5, 4, 3])
    equal(call(157, a), dest)
    assert call(160, a) == 1
    x, y = [1 + 1j, 2], [2j, 3, 4]
    equal(call(172, x, y), [4j, 4 + 2j, 11 + 3j, 4 + 4j])
    equal(call(212, x, y), [4 + 4j, 11 + 3j, 8 - 2j, -4j])
    zeros = call(183, None)
    assert zeros.flags.f_contiguous and zeros.dtype == np.int32
    equal(zeros, np.zeros((2, 3)))
    assert call(184, None).tolist() == [[None] * 3] * 2
    equal(call(185, [0, 1], 8, 4), [4, 8])
    equal(call(186, None), [1, 3, 5])
    equal(call(187, 5, 2, -1), [5, 4, 3])
    assert list(call(200, np.arange(3))) == [0, 1, 2] * 2
    checked = call(206, a)
    assert checked.flags.carray
    equal(checked, a)
    assert call(279, ("clip", "wrap", "raise")) == (0, 1, 2)
    expanded = a[:, None]
    assert call(284, expanded) is expanded
    equal(expanded, a)
    items = np.array([5, 3, 2, 1])
    order = call(297, items, np.array([1]))
    assert items[order[1]] == 2
    assert call(296, items, np.array([1])) is items
    assert items[1] == 2 and items[0] < 2 and (items[2:] > 2).all()

    # Both printers bypass Python's sys.stdout. Addresses and allocation
    # sizes belong to the implementation running in the child process.
    with tempfile.TemporaryFile() as stream:
        original = os.dup(1)
        try:
            os.dup2(stream.fileno(), 1)
            call(261, a)
            call(285, a)
        finally:
            os.dup2(original, 1)
            os.close(original)
        stream.seek(0)
        text = stream.read()
    assert b"BEGIN ITERATOR DUMP" in text and b"IterSize: 6" in text
    assert text.count(b"Dump of NumPy ndarray") == 2
    assert b"Dump of array's BASE" in text and b"float64" in text
    assert b" shape  : 3 2" in text and b" strides: -8 24" in text
    assert b" flags : NPY_ALIGNED NPY_WRITEABLE" in text
