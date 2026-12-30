"""Compile against both header sets and check binary compatibility in fresh processes.

Usage: python tests/capi/layout.py DIR
DIR contains numpy/ built with the as-numpy feature. Run on a Unix host.
"""

import contextvars
import ctypes
import datetime
import json
import os
import shlex
import subprocess
import sys
import sysconfig
import tempfile
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def type_slots(slots):
    """Resolve data slots by identity without dereferencing unknown pointers."""
    classes = {id(t): t.__name__ for t in vars(np).values() if isinstance(t, type)}
    classes[id(type(np.dtype))] = type(np.dtype).__name__

    # Include the Python scalar and abstract DTypes without public bindings.
    def visit(base):
        for child in base.__subclasses__():
            classes[id(child)] = child.__name__
            visit(child)

    visit(np.dtype)
    assert slots[9] == id(np.False_)
    assert slots[9] + np.bool_.__basicsize__ == id(np.True_)
    # 214 is a reserved, unready type. The C probe checks the default
    # memory handler at 306 by installing and restoring a custom handler.
    indices = [
        2,
        3,
        5,
        6,
        8,
        *range(10, 40),
        *range(215, 219),
        *range(320, 360),
        *range(366, 369),
    ]
    names = [classes[slots[i]] for i in indices]
    for index in (7, 292):  # NPY_NUMUSERTYPES and NPY_DEFAULT_ASSIGN_CASTING
        names.append(str(ctypes.c_int.from_address(slots[index]).value))
    return ",".join(names)


def casting_rules(slots):
    """Type numbers, scalar classes and sized descriptors use different rules."""
    integer, obj, flag = ctypes.c_int, ctypes.py_object, ctypes.c_ubyte
    types = ctypes.PYFUNCTYPE(integer, integer, integer)(slots[52])
    descriptors = ctypes.PYFUNCTYPE(flag, obj, obj)(slots[53])
    coerce = ctypes.PYFUNCTYPE(integer, integer, integer, integer)(slots[114])
    scalars = ctypes.PYFUNCTYPE(flag, obj, obj)(slots[116])
    by_rule = ctypes.PYFUNCTYPE(flag, obj, obj, integer)(slots[275])
    dtypes = [np.dtype(code) for code in "?bBhHiIlLqQfdgFDGOSUVMmeT"]
    bits = []
    for src in dtypes:
        for dst in dtypes:
            bits.append(types(src.num, dst.num))
            bits.append(descriptors(src, dst))
            bits.append(scalars(src.type, dst.type))
            bits.extend(by_rule(src, dst, k) for k in range(5))
            if src.num < 24 and dst.num < 24:
                bits.extend(coerce(src.num, dst.num, k) for k in range(-1, 6))
    assert set(bits) == {0, 1}
    return "".join(map(str, bits))


def converted_inputs(binary):
    """Compare promotion, layout, aliasing and all in-bounds values."""
    convert = ctypes.PyDLL(binary).converted_view_info
    convert.argtypes = [ctypes.py_object, ctypes.c_int, ctypes.c_int]
    convert.restype = ctypes.py_object
    results = {}
    for dtype in (np.uint8, int, np.float32, float, np.complex64, complex):
        image = np.arange(25, dtype=dtype).reshape(5, 5).copy()
        taps = np.array([1, 2, 4, 2, 1, 3, 2], dtype=dtype)
        for index, a in enumerate((image, image.T, taps, taps[::3], taps[::-3])):
            for code in ("f", "d", "F", "D"):
                for mode in range(7):
                    *meta, shape, strides, value = convert(a, np.dtype(code).num, mode)
                    assert (shape, strides) == (value.shape, value.strides)
                    assert meta[1] == value.dtype.num
                    assert meta[5:] == [value.itemsize, value.nbytes]
                    assert np.array_equal(a, value)
                    key = f"convert {dtype.__name__} {index} {code} {mode}"
                    results[key] = [
                        *meta,
                        list(shape),
                        list(strides),
                        value is a,
                        value.dtype.str,
                        value.tobytes().hex(),
                    ]
    return results


def sort_results(binary):
    """Compare raw output and tie order, including SIMD and scalar paths."""
    sort = ctypes.PyDLL(binary).direct_sort
    sort.argtypes = [ctypes.py_object, ctypes.py_object, ctypes.c_int]
    out = {}
    for code in ("i", "I", "q", "Q", "e", "f", "d", "F", "D", "m8[s]"):
        for label, values in (
            ("ties", [3, 1, 1, 0, 4, 2] * 6),
            ("ordered", [1, 2, 3, 3, 4, 5]),
        ):
            for kind in range(3):
                for step in (1, -1):
                    a = np.array(values, dtype=code)
                    idx = np.arange(len(a), dtype=np.intp)[::step].copy()
                    assert sort(a, idx, kind) == 0
                    out[f"sort {code} {label} {kind} {step}"] = [
                        a.tobytes().hex(),
                        idx.tolist(),
                    ]
    for code in ("e", "f", "d"):
        for kind in range(3):
            a = np.array([np.nan, 0, -np.nan, -0.0, 0, -2, 5, -0.0], dtype=code)
            idx = np.arange(len(a), dtype=np.intp)
            assert sort(a, idx, kind) == 0
            out[f"sort {code} special {kind}"] = [a.tobytes().hex(), idx.tolist()]
    return out


def method_flags(binary):
    """Exercise the public ufunc headers and their strided loop contexts."""
    probe = ctypes.PyDLL(binary)
    obj = ctypes.py_object
    probe.header_flags.argtypes = [obj]
    probe.loop_flags.argtypes = [obj, obj, obj, ctypes.c_int]
    probe.loop_method.argtypes = [obj]
    probe.loop_method.restype = obj
    probe.invoke_negative.argtypes = [obj]
    results = {}
    for op in sorted(
        {
            u
            for u in vars(np._core._multiarray_umath).values()
            if isinstance(u, np.ufunc)
        },
        key=lambda f: f.__name__,
    ):
        results[op.__name__] = probe.header_flags(op)
        for spec in op.types:
            key = f"{op.__name__} {spec}"
            signature = tuple(map(np.dtype, spec.replace("->", "")))
            resolved, info = op._resolve_dtypes_and_context(signature)
            initial = probe.loop_flags(op, info, resolved, 0)
            assert initial >= 0, (key, initial)
            method = probe.loop_method(info)
            op._get_strided_loop(info)
            flags = probe.loop_flags(op, info, resolved, 1)
            assert flags >= 0 and flags & 0xFFFC == initial, (key, flags, initial)
            assert probe.loop_method(info) is method
            results[key] = flags
    types = (np.dtype("d"), None)
    first = np.negative._resolve_dtypes_and_context(types)[1]
    second = np.negative._resolve_dtypes_and_context(types)[1]
    assert probe.loop_method(first) is probe.loop_method(second)
    np.negative._get_strided_loop(first, fixed_strides=(-8, 8))
    assert probe.invoke_negative(first) == 0
    return results


def tables():
    """Slots are part of the ABI. Preserve holes as well as active entries."""
    m = np._core._multiarray_umath
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = ctypes.py_object, ctypes.c_char_p
    get_pointer.restype = ctypes.c_void_p
    result = []
    for capsule, size in [(m._ARRAY_API, 379), (m._UFUNC_API, 49)]:
        ptr = get_pointer(capsule, None)
        table = (ctypes.c_void_p * size).from_address(ptr)
        result.append("".join("1" if p else "0" for p in table))
    # PyArray_ArrFuncs contains 47 pointer fields, counting the three
    # sort kinds individually. Compare all optional function masks.
    slots = (ctypes.c_void_p * 379).from_address(get_pointer(m._ARRAY_API, None))
    result.append(type_slots(slots))
    result.append(casting_rules(slots))
    ufuncs = (ctypes.c_void_p * 49).from_address(get_pointer(m._UFUNC_API, None))
    assert ufuncs[0] == id(np.ufunc)
    functions = ctypes.PYFUNCTYPE(ctypes.POINTER(ctypes.c_void_p), ctypes.py_object)(
        slots[365]
    )
    for code in "?bBhHiIlLqQfdgFDGOSUVMmeT":
        hooks = functions(np.dtype(code))
        result.append("".join("1" if p else "0" for p in hooks[:47]))
        if hooks[39]:
            casts = ctypes.cast(hooks[39], ctypes.py_object).value
            result.append(",".join(str(key) for key in sorted(casts) if key < 24))
    return "/".join(result)


def recursive_dtype():
    # Exercise both rejection and recovery on each native thread under ASan.
    assert np.dtype("bool") == np.bool_
    fields = []
    fields.append(("x", fields))
    try:
        np.dtype(fields)
    except RecursionError:
        pass
    else:
        raise AssertionError("accepted a recursive dtype")
    assert np.dtype("i8") == np.int64


def check_reductions(probe):
    reduce = probe.axis_operation
    reduce.argtypes = (
        ctypes.c_int,
        ctypes.py_object,
        ctypes.c_int,
        ctypes.py_object,
    )
    reduce.restype = ctypes.py_object
    flat = -(2**31)
    values = np.array([[1, 2, 0], [4, 5, 6]], dtype="i2")
    assert reduce(139, values, -1, None).tolist() == [2, 6]
    assert reduce(140, values, 0, None).tolist() == [1, 2, 0]
    spread = reduce(141, values.astype(object), flat, None)
    assert type(spread) is int and spread == 6
    assert reduce(142, np.array(4), 0, None) == 4
    average = reduce(142, values.astype(object), flat, None)
    assert type(average) is float and average == 3
    # The C variance multiplies by the reciprocal after the sum of squares.
    variance = 28 * (1 / 6)
    assert reduce(-148, values, flat, None) == variance
    assert reduce(148, values, flat, None) == np.sqrt(variance)
    z = np.array([1 + 2j, 3 + 4j], dtype="c8")
    assert type(reduce(-148, z, 0, None)) is np.float32
    assert reduce(-148, z, 0, None) == 2
    assert reduce(149, values, flat, None).dtype == np.float64
    assert reduce(150, values, flat, None).tolist() == [1, 3, 3, 7, 12, 18]
    assert reduce(151, values, 0, None).tolist() == [4, 10, 0]
    assert reduce(152, values, 1, None).tolist() == [[1, 2, 0], [4, 20, 120]]
    dst = np.empty(2)
    for slot, result in [(153, [0, 1]), (154, [1, 1]), (142, [1, 5])]:
        assert reduce(slot, values, -1, dst) is dst
        assert dst.tolist() == result


def check_memory(probe):
    domain = np._core._multiarray_umath.tracemalloc_domain
    assert domain == 389047
    probe.new_block.argtypes = [ctypes.c_size_t, ctypes.c_int]
    probe.new_block.restype = ctypes.c_void_p
    probe.resize_block.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    probe.resize_block.restype = ctypes.c_void_p
    probe.release_block.argtypes = [ctypes.c_void_p]
    probe.release_block.restype = None

    def sizes():
        snap = tracemalloc.take_snapshot()
        return sorted(t.size for t in snap.traces if t.domain == domain)

    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        before = sizes()
        for zeroed in (False, True):
            ptr = probe.new_block(359, zeroed)
            assert ptr
            try:
                assert sizes() == sorted([*before, 359])
                if zeroed:
                    assert ctypes.string_at(ptr, 359) == bytes(359)
                ctypes.memset(ptr, 37, 359)
                new = probe.resize_block(ptr, 1031)
                assert new
                ptr = new
                assert ctypes.string_at(ptr, 359) == bytes([37]) * 359
                assert sizes() == sorted([*before, 1031])
            finally:
                probe.release_block(ptr)
            assert sizes() == before
        for size in (1, 359, 1023, 1024, 65534, 65535, 65536):
            a = np.empty(size, np.uint8)
            assert sizes() == sorted([*before, size])
            a.fill(77)
            del a
            assert sizes() == before
            a = np.zeros(size, np.uint8)
            assert a.tobytes() == bytes(size)
            assert sizes() == sorted([*before, size])
            del a
            assert sizes() == before
        a = np.ones(1, np.uint8)
        for rank in (0, 1, 7, 8, 64, 2, 0):
            a.resize((1,) * rank)
            assert a.shape == (1,) * rank and a.item() == 1
        for size in (1031, 65535, 65536, 359, 1):
            a.resize(size)
            assert a.tobytes() == b"\x01" + bytes(size - 1)
            assert sizes() == sorted([*before, size])
        del a
        assert sizes() == before
    finally:
        if started:
            tracemalloc.stop()


def check(binary, expected):
    assert hasattr(np, "__rustynumpy_version__") == (expected == "port"), np.__file__
    assert np.dtype.__basicsize__ == 88
    recursive_dtype()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(recursive_dtype).result()
    probe = ctypes.PyDLL(binary)
    from array_calls import check as check_arrays

    check_arrays(probe)
    check_reductions(probe)

    def run(name, *args):
        fn = getattr(probe, name)
        fn.argtypes = [ctypes.py_object] * len(args)
        result = fn(*args)
        assert result == 0, (name, result)

    a = np.arange(6.0).reshape(2, 3).T[::-1]
    run("ravel_axis", a, (a, a), 2)
    assert np.concatenate((a, a), axis=-(2**31)).shape == (12,)
    it = a.flat
    run("flat", it, a)
    assert it.index == 4 and it.coords == (2, 0)
    assert list(it) == [0.0, 3.0]
    m = np.broadcast([[1.0], [2.0]], [4.0, 5.0, 6.0])
    next(m)
    next(m)
    run("multi", m)
    run("multi_new", a)
    run("storage", a)
    run(
        "item_offsets",
        a,
        a.flat,
        m,
        np.datetime64(-7, "2h"),
        np.timedelta64(23, "5ms"),
    )
    run("data_blocks")
    check_memory(probe)
    run("convert_shape", (3, 2, 4), b"abcdef")
    run(
        "convert_rules",
        (1, "swap", "K", "stable", "wrap", "right", "equiv", "introselect"),
    )
    singles = np.arange(6, dtype="f4")[::-1]
    number = np.int16(23)
    run("parsed_dtypes", [("a", "u1"), ("b", "i4")], singles, number)
    run("common_arrays", (singles, singles.astype("i2")))
    probe.scalar_roundtrip.argtypes = [ctypes.py_object]
    probe.scalar_roundtrip.restype = ctypes.py_object
    minimum, scalar = probe.scalar_roundtrip(number)
    assert minimum == np.dtype("f2") and type(scalar) is np.float64 and scalar == 23
    probe.converted_input.argtypes = [ctypes.py_object]
    probe.converted_input.restype = ctypes.py_object

    class SubArray(np.ndarray):
        pass

    subclass = a.view(SubArray)
    assert probe.converted_input(subclass) is subclass
    contiguous = probe.converted_input(memoryview(a))
    assert contiguous.flags.carray
    np.testing.assert_array_equal(contiguous, a)
    prefix = probe.dimensions_prefix
    prefix.argtypes = [ctypes.py_object]
    prefix.restype = ctypes.py_object
    for value in (5, np.int8(5), np.array(5)):
        assert prefix(value) == (1, (5, 19, 23, 29))
    assert prefix([1, 2, 3, None]) == (4, (1, 2, 3, 29))
    assert prefix(tuple(range(80))) == (80, (0, 1, 2, 29))
    with np.testing.assert_raises_regex(ValueError, "Maximum allowed dimension"):
        prefix([2**80])
    with np.testing.assert_raises_regex(TypeError, "expected a sequence of integers"):
        prefix(True)
    # Unaligned object pointers in noncontiguous structured records.
    obj = object()
    records = np.empty(6, dtype=[("tag", "u1"), ("item", object)])
    records["item"][::-2] = obj
    run("object_refs", records[::-2], obj)
    target = np.arange(10)
    run("copy_back", target[::-2], 17)
    assert target.tolist() == [0, 17, 2, 17, 4, 17, 6, 17, 8, 17]
    probe.owned_view.argtypes = [ctypes.py_object]
    probe.owned_view.restype = ctypes.py_object
    view = probe.owned_view(a)
    assert view.base is a.base and view.strides == a.strides
    assert view.flags.aligned and not view.flags.c_contiguous
    np.testing.assert_array_equal(view, a)
    text = np.empty(5, dtype="S12")
    objects = np.array([object(), object()], dtype=object)
    run("element_hooks", np.empty(5, dtype=np.intc), text, objects)
    run("half_sort_hooks", np.empty(5, dtype=np.float16))
    assert text.tolist() == [b"4", b"2", b"-12", b"7", b"0"]
    assert objects[0] is objects[1]
    # The first four bytes of each record are padding. The integer order
    # reverses if the field's byte order is ignored.
    for values in (np.dtype("i4"), np.dtype("i4").newbyteorder()):
        dtype = np.dtype(
            {"names": ["x"], "formats": [values], "offsets": [4], "itemsize": 12}
        )
        records = np.zeros(2, dtype=dtype)
        records["x"] = [1, 256]
        run("compare_records", records)
    cast = np._core._multiarray_umath._get_castingimpl
    pair = np.dtype("i4,i4")
    for dst in (np.dtype("i4"), np.dtype("S"), np.dtype("U")):
        method = cast(type(pair), type(dst))
        assert method._resolve_descriptors((pair, None)) == (-1, None, None)
    for base in ("0i4", "0O"):
        empty = np.dtype(base)
        for size in (0, 1, 16):
            padded = np.dtype((empty, size))
            assert padded.itemsize == size and padded.subdtype == empty.subdtype
        for invalid in ((), (2,), -1, 1 << 31):
            try:
                np.dtype((empty, invalid))
            except ValueError as exc:
                assert str(exc) == "invalid itemsize in generic type tuple"
            else:
                raise AssertionError((base, invalid))
    record = np.dtype((np.record, np.dtype([("x", ">f8")], align=True)))
    block = np.result_type(record * 5)
    assert block.alignment == record.alignment == 1
    assert block.base.alignment == np.dtype("f8").alignment
    assert block.base["x"].isnative
    left = np.zeros((2, 1), dtype="V1")
    right = np.asfortranarray(np.array([[0, 1, 0], [1, 1, 1]], dtype="u1")).view("V1")
    for result in (left == right, left != right):
        assert result.strides == (1, 2)
    assert (left == right).tolist() == [[True, False, True], [False, False, False]]
    # The .npy reader builds a dictionary of offsets and an explicit itemsize.
    # The individual field lengths fit into a C int. Their sum does not.
    try:
        np.lib.format.descr_to_dtype([("x", "|V2147483647"), ("y", "|V2147483647")])
    except ValueError as exc:
        assert str(exc) == "integer won't fit into a C int"
    else:
        raise AssertionError("unrepresentable itemsize accepted")
    plain = np.dtype(("i4", 2))
    named = np.dtype((plain, "i8,"))
    assert named != plain and named == np.dtype("i8,")
    assert np.can_cast(named, np.dtype("i8,"), casting="no")
    assert not np.can_cast(plain, named, casting="no")
    run("buffer_end", np.arange(2049.0))
    run("iterator", a)
    grid = np.arange(6, dtype="i2").reshape(2, 3)
    run("iterator_state", grid, grid.copy(), np.zeros(3, dtype="i2"))
    run("neighborhood", np.arange(1.0, 4.0)[::-1], np.array(9.0))
    run("resize_shape", np.zeros((10, 3), dtype=np.intc))
    name = np._core.multiarray.get_handler_name
    ctx = contextvars.copy_context()
    ctx.run(run, "set_policy")
    assert name() == "default_allocator"
    assert ctx.run(name) == "probe_allocator"
    x = ctx.run(np.arange, 10)
    y = ctx.run(np.zeros, 10)
    z = ctx.run(np.add, x, y)
    ctx.run(run, "reset_policy")
    assert ctx.run(name) == "default_allocator"
    assert all(name(arr) == "probe_allocator" for arr in (x, y, z))
    assert name(x[:]) is None
    x.resize(20, refcheck=False)
    assert x.tolist() == list(range(10)) + [0] * 10
    del x, y, z
    run("check_policy")
    string_type = np.dtypes.StringDType(na_object="NA", coerce=False)
    letters = "abcdefghijklmnopqrstuvwxyz"
    strings = np.array(["one", letters, "three"], dtype=string_type)
    run("string_values", strings, strings.copy())
    assert strings.tolist() == [letters, "NA", "a\0b"]
    probe.register_boxes.argtypes = [ctypes.py_object]
    probe.register_boxes.restype = ctypes.py_object
    boxed = probe.register_boxes(np.negative)
    assert boxed.type.__name__ == "BoxedInt" and boxed.itemsize == 4
    assert np.can_cast(np.dtype("i"), boxed)
    assert not np.can_cast(boxed, np.dtype("i"))
    v = np.array([5, 0, -3, 11], dtype=boxed)
    assert v.tolist() == [5, 0, -3, 11]
    assert v.argmax() == 3
    assert np.count_nonzero(v) == 2
    assert np.sort(v).tolist() == [-3, 0, 5, 11]
    assert v.byteswap().byteswap().tolist() == v.tolist()
    assert np.negative(v).tolist() == [-5, 0, 3, -11]
    assert v[::-2].astype("i").tolist() == [4, -7]
    assert np.arange(4, dtype="i").astype(boxed).tolist() == [7, 8, 9, 10]
    assert np.arange(1, 8, 2, dtype=boxed).tolist() == [1, 3, 5, 7]
    assert np.dot(v, v) == 155
    run("box_methods", boxed, np.positive, np.add, np.subtract)
    for op in (np.positive, np.add):
        for strides in (None, (boxed.itemsize,) * op.nargs):
            info = op._resolve_dtypes_and_context((boxed,) * op.nin + (None,))[1]
            op._get_strided_loop(info, fixed_strides=strides)
            run("invoke_box_capsule", info, op)
            del info
    assert np.positive(v[::-1]).tolist() == [12, -2, 1, 6]
    assert np.add(v, v).tolist() == [10, 0, -6, 22]
    assert np.add(v, np.arange(4, dtype="i")).tolist() == [12, 8, 6, 21]
    assert np.add.reduce(v) == 13
    assert np.add.reduce(v[:0]) == 42
    assert np.subtract(v, v[::-1]).tolist() == [-6, 3, -3, 6]
    target = v[::-1].copy()[::-1]
    np.add.at(target, [1, -1, 1], np.array([4, 8, -1], dtype=boxed))
    assert target.tolist() == [5, 3, -3, 19]
    np.add.at(target, [2, 0], np.array(3, dtype=boxed))
    assert target.tolist() == [8, 3, 0, 19]
    assert probe.box_indexed_calls() >= 2
    run("method_counts")
    probe.register_shift.argtypes = []
    probe.register_shift.restype = ctypes.py_object
    shifted, legacy = probe.register_shift()
    assert shifted._parametric and shifted._is_numeric and not shifted._legacy
    d = shifted(7)
    assert str(d) == "Shifted(7)" and d.itemsize == 4 and d.num == -1
    for order in ("C", "F"):
        empty = np.zeros((2, 3), dtype=d, order=order)
        assert empty.tolist() == [[0] * 3] * 2
        assert empty.view("i").tolist() == [[7] * 3] * 2
    assert np.zeros(3, dtype=shifted(0)).tolist() == [0, 0, 0]
    assert np.zeros((), dtype=shifted(-19)).item() == 0
    assert np.zeros(0, dtype=d).size == 0
    grow = np.zeros(2, dtype=d)
    grow[1] = 10
    grow.resize(5)
    assert grow.tolist() == [0, 10, 0, 0, 0]
    assert probe.live_zero_loops() == 0
    for value, msg in (
        (10001, "failed while filling zeros"),
        (10002, "failed to get zero loop"),
    ):
        try:
            np.zeros(4, dtype=shifted(value))
        except ValueError as exc:
            assert str(exc) == msg
        else:
            raise AssertionError(value)
        assert probe.live_zero_loops() == 0
    before = probe.shift_finalized()
    x = np.array([5, -3, 11, 6], dtype=d)
    assert probe.shift_finalized() == before + 1
    assert x[::2].dtype is x.dtype and probe.shift_finalized() == before + 1
    info = SimpleNamespace()
    np._core._multiarray_umath._populate_finfo_constants(info, d)
    assert info.max == 4 and info.smallest_normal == 11
    assert info.nmant == 20 and info.precision == 23
    assert repr(x.dtype) == "Shifted(7)" and x.tolist() == [5, -3, 11, 6]
    assert x.view("i").tolist() == [12, 4, 18, 13]
    assert x[::-2].astype("i").tolist() == [6, -3]
    y = x.astype(shifted(-3))
    assert y.tolist() == x.tolist()
    assert y.view("i").tolist() == [2, -6, 8, 3]
    assert repr(np.promote_types(d, y.dtype)) == "Shifted(7)"
    assert np.arange(4, dtype="i").astype(d).view("i").tolist() == [7, 8, 9, 10]
    assert legacy._legacy
    z = np.array([8, -1, 3], dtype=legacy())
    assert np.sort(z).tolist() == [-1, 3, 8]
    assert z[::-1].astype("i").tolist() == [3, -1, 8]
    probe.new_ticks.argtypes = [ctypes.c_int] * 3
    probe.new_ticks.restype = ctypes.py_object
    for duration, code in enumerate(("M8", "m8")):
        for early in (0, 1):
            for multiplier in (1, 3):
                ticks = probe.new_ticks(duration, early, multiplier)
                expected_dtype = np.dtype(f"{code}[{multiplier}ms]")
                assert np.datetime_data(ticks.dtype) == ("ms", multiplier)
                assert ticks.dtype == expected_dtype
                assert hash(ticks.dtype) == hash(expected_dtype)
                assert ticks.copy().dtype == ticks[0].dtype == expected_dtype
                assert ticks.view().dtype is ticks.dtype
                assert ticks.astype(f"{code}[ms]").view("i8").tolist() == [
                    13 * multiplier,
                    -4 * multiplier,
                ]
        assert np.datetime_data(np.dtype(code)) == ("generic", 1)
    run("scalar_ticks", np.datetime64("2020-01-01T00:00:00", "s"))
    run("metadata", a, np.dtype("M8[15m]"), datetime.date(2024, 2, 29))
    assert m.index == 1 and next(m) == (1.0, 5.0)
    assert m.iters[1].index == 2
    probe.scalar_selection.argtypes = [ctypes.py_object] * 4
    probe.scalar_selection.restype = ctypes.py_object
    choices = (np.array(5, dtype="i4"), np.array(9, dtype="i4"))
    obj = np.empty(3, dtype=object)
    obj[2] = [1, 3]
    for src in (obj, np.arange(3, dtype=">i4")):
        out = np.empty((), dtype="i4")
        result = probe.scalar_selection(np.array(2), choices, out, src)
        assert all(type(x) is np.ndarray and x.ndim == 0 for x in result)
        wrap, clip, taken, index, rounded = result
        assert (wrap.item(), clip.item(), index.item(), rounded.item()) == (5, 9, 0, 2)
        assert clip is out and wrap.dtype == out.dtype
        assert taken.dtype == src.dtype and taken.item() == src[2]
        if src is obj:
            assert taken.item() is src[2]

    probe.vector_products.argtypes = [ctypes.py_object] * 3
    probe.vector_products.restype = ctypes.py_object
    for dtype in ("i4", object, "f2", "f4", "f8", "c8", "c16"):
        left = np.array([1, 2, 3], dtype=dtype)
        out = np.empty((), dtype=dtype)
        products = probe.vector_products(left, left[::-1], out)
        assert all(x == 10 for x in products) and out.item() == 10
        if dtype in ("f4", "f8", "c8", "c16"):
            assert all(type(x) is left.dtype.type for x in products)
        else:
            assert all(type(x) is np.ndarray and x.shape == () for x in products)
            assert products[-1] is out
        assert not isinstance(np.dot(left, left), np.ndarray)
        assert not isinstance(np.inner(left, left), np.ndarray)

    probe.selection.argtypes = [ctypes.py_object]
    probe.selection.restype = ctypes.py_object
    arg, taken, total, mean, prod, diagonal, count = probe.selection(a)
    assert arg.ndim == 0 and arg == 1
    assert taken.tolist() == [[2, 5], [0, 3]]
    assert total.tolist() == [7, 5, 3] and mean == 2.5
    assert prod.tolist() == [5, 50]
    assert diagonal.tolist() == [2, 4] and count == 5
    run("generic_loops")
    run("numeric_callbacks")
    run("object_callbacks", 23, 5, divmod)
    run("validate_loops", np.add, np.arange(5, dtype="i4"), np.zeros(5))
    with np.errstate(invalid="raise"):
        try:
            probe.fp_errors()
        except FloatingPointError as exc:
            assert str(exc) == "invalid value encountered in probe"
        else:
            raise AssertionError("floating-point error was lost")

    probe.custom_ufuncs.argtypes = [ctypes.py_object] * 2
    probe.custom_ufuncs.restype = ctypes.py_object
    record = np.dtype([("x", "u4")])
    g, shifted, inc = probe.custom_ufuncs(record, 7.0)
    assert g.signature == "(n)->()" and g.types == ["d->d"]
    np.testing.assert_array_equal(g(a[:, ::-1]), [7.0, 5.0, 3.0])
    assert shifted.identity == 7.0 and shifted.types == ["dd->d"]
    assert shifted.reduce(np.empty(0)) == 7.0
    assert shifted.reduce([7.0, 9.0, 3.0]) == 5.0
    structured = np.array([(2,), (4,)], dtype=record)
    result = inc(structured[::-1])
    assert result.dtype == record and result.tolist() == [(5,), (3,)]
    from longdouble import check as check_longdouble

    real, pair = check_longdouble()
    run("long_storage", real[1], pair[1], real, pair)
    probe.exchange_loop.argtypes = [ctypes.py_object]
    probe.exchange_loop.restype = ctypes.py_object
    np.testing.assert_array_equal(probe.exchange_loop(a), -(a + 2.5))
    run("add", np.add)
    run("gufunc", np.matmul)
    run(
        "legacy_resolvers",
        np.negative,
        np.array(True),
        np.add,
        np.ones(2, dtype="f4"),
        np.array(1.0),
    )
    probe.consumer.argtypes = [ctypes.py_object]
    probe.consumer.restype = ctypes.py_object
    result, no, yes = probe.consumer(a)
    assert no is np.False_ and yes is np.True_
    assert result.tolist() == [[4.5, 7.5], [3.5, 7.5], [2.5, 5.5]]
    print(expected, "C layouts, iterators, memory, ufunc and DType checks passed")


def main(directory):
    assert np.__version__ == "2.5.3" and not hasattr(np, "__rustynumpy_version__")
    with tempfile.TemporaryDirectory() as work:
        env = {**os.environ, "PYTHONPATH": str(Path(directory).resolve())}
        port_include = subprocess.check_output(
            [sys.executable, "-c", "import numpy as np; print(np.get_include())"],
            env=env,
            text=True,
        ).strip()
        assert (
            Path(port_include).resolve()
            == Path(directory).resolve() / "numpy/_core/include"
        )
        from longdouble import edge_cases

        expected = Path(work) / "expected.json"
        before = tables()
        for implementation, include in [
            ("reference", np.get_include()),
            ("port", port_include),
        ]:
            binary = str(Path(work) / f"{implementation}.so")
            cmd = shlex.split(sysconfig.get_config_var("LDSHARED"))
            if os.environ.get("CAPI_ASAN") == "1":
                # Use the same Clang runtime preloaded for the Rust cdylib
                # to instrument the direct struct accesses in the C macros.
                cmd = [
                    "clang",
                    "-shared",
                    "-g",
                    "-O1",
                    "-fno-omit-frame-pointer",
                    "-fsanitize=address",
                ]
            subprocess.run(
                [
                    *cmd,
                    "-fPIC",
                    "-I" + include,
                    "-I" + sysconfig.get_path("include"),
                    Path(__file__).with_suffix(".c"),
                    "-o",
                    binary,
                ],
                check=True,
            )
            if implementation == "reference":
                expected.write_text(
                    json.dumps(
                        {
                            **method_flags(binary),
                            **edge_cases(),
                            **sort_results(binary),
                            **converted_inputs(binary),
                        }
                    )
                )
                check(binary, "reference")
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--check",
                    binary,
                    before,
                    tables(),
                    expected,
                ],
                env=env,
                check=True,
            )


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        assert tables() == sys.argv[3], "C API slot positions differ from NumPy"
        from longdouble import edge_cases

        wanted = json.loads(Path(sys.argv[5]).read_text())
        actual = {
            **method_flags(sys.argv[2]),
            **edge_cases(),
            **sort_results(sys.argv[2]),
            **converted_inputs(sys.argv[2]),
        }
        assert actual.keys() == wanted.keys()
        assert actual == wanted, {
            key: (wanted[key], actual[key])
            for key in wanted
            if actual[key] != wanted[key]
        }
        check(sys.argv[2], "port")
        assert tables() == sys.argv[4], "C API slots differ after dtype registration"
    else:
        main(sys.argv[1])
