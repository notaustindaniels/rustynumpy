"""Replay the actual dtype specifications, including dependent generators.

The pinned driver draws *more* random numbers after constructing a valid dtype,
sometimes based on its fields. One different exception changes every later
argument. Supply the saved input specifications to its original record functions
and build results, comparison classes and PEP 3118 exports afresh.
"""

import ctypes
import gzip
import json
import re
import runpy
import warnings

import numpy as np
from numpy._core import _internal


def stored(golden, topic):
    with gzip.open(golden.path("core", topic)) as stream:
        for line in stream:
            yield json.loads(line)


def specification(module, row):
    spec, align = row["spec"], row.get("align", False)
    record, dtype = module["record"](spec, align)
    if record is None:
        # These are the older port's generation-time exclusions. This
        # specification exists in the corpus and must still be exercised.
        fn = module.get("build", module.get("make"))
        record = {"spec": spec}
        if align:
            record["align"] = True
        try:
            dtype = fn(spec, align)
            record.update(module["describe"](dtype))
        except (
            TypeError,
            ValueError,
            KeyError,
            IndexError,
            OverflowError,
            BufferError,
        ) as exc:
            record["error"] = [type(exc).__name__, str(exc)]
    return record, dtype


def structured(module, inputs):
    classes = []
    last = None
    for row in inputs:
        record, dtype = specification(module, row)
        if "same" in row:
            # A round trip follows the dtype from which its repr was made.
            record["same"] = dtype is not None and dtype == last
        elif dtype is not None:
            last = dtype
            if not (dtype.names is not None and 2056 in module["leaves"](dtype)):
                for i, other in enumerate(classes):
                    if dtype == other:
                        record["class"] = i
                        break
                else:
                    record["class"] = len(classes)
                    classes.append(dtype)
        else:
            last = None
        yield record


def texts(module, inputs):
    for row in inputs:
        record, dtype = specification(module, row)
        if dtype is not None and not row.get("align"):
            if dtype.num not in (21, 22) and not re.match("[ 0-9(]", row["spec"]):
                record["builtin"] = dtype.isbuiltin
            if dtype.names is not None:
                for key in ("descr", "titles", "type", "kind", "num"):
                    record.pop(key, None)
        yield record


def formats(module, inputs):
    # The driver consumes each distinct text once, before any random
    # additions. Reuse its import of a zero-length Py_buffer, including
    # the item-size checks before calling NumPy.
    gen = module["format_records"]
    texts = [row["format"] for row in inputs]
    assert len(set(texts)) == len(texts)
    env = gen.__globals__
    before = env["FORMATS"], env["SPACED_FORMATS"], env["random_format_string"]
    try:
        env.update(
            FORMATS=texts, SPACED_FORMATS=[], random_format_string=lambda: texts[0]
        )
        yield from gen()
    finally:
        env["FORMATS"], env["SPACED_FORMATS"], env["random_format_string"] = before


def exported(module, row, fuzz=False):
    spec, align = row["spec"], row.get("align", False)
    shape, offset, strides = row["shape"], row["offset"], row["strides"]
    result = {"spec": spec, "offset": offset}
    if align:
        result["align"] = True
    try:
        dt = module["make" if fuzz else "build"](spec, align)
        if dt.hasobject:
            array = np.zeros(shape, dt)
        else:
            extent = (
                offset
                + dt.itemsize
                + sum(max(0, n - 1) * s for n, s in zip(shape, strides, strict=True))
            )
            if extent < 0 or extent > 16 * 1024 * 1024:
                raise ValueError("invalid recorded buffer extent")
            data = np.zeros(extent // 8 + 2, "i8")
            array = np.ndarray(shape, dt, data, offset, strides)
        result.update(
            shape=list(array.shape),
            strides=list(array.strides),
            aligned=array.flags.aligned,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result["exported" if fuzz else "format"] = module["attempt"](
                lambda: memoryview(array).format
            )
    except (
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        OverflowError,
        BufferError,
    ) as exc:
        result["error"] = [type(exc).__name__, str(exc)]
    return result


def other(module, inputs, original):
    types = {
        "b": ctypes.c_int8,
        "h": ctypes.c_int16,
        "i": ctypes.c_int32,
        "q": ctypes.c_int64,
        "f": ctypes.c_float,
        "d": ctypes.c_double,
        "?": ctypes.c_bool,
    }
    for row in inputs:
        if row["kind"] == "ctypes":
            fields, pack = row["fields"], row["pack"]
            members = [
                (name, types[t] if n is None else types[t] * n) for name, t, n in fields
            ]
            cls = type(
                "Structure",
                (ctypes.Structure,),
                {"_pack_": pack, "_layout_": "ms", "_fields_": members},
            )
            yield {
                "kind": "ctypes",
                "fields": fields,
                "pack": pack,
                "itemsize": ctypes.sizeof(cls),
                "repr": repr(np.dtype(cls)),
            }
        elif row["kind"] == "legacy":
            spec = row["spec"]
            d = module["attempt"](lambda spec=spec: module["build"](spec))
            with np.printoptions(legacy="1.21"):
                yield {"kind": "legacy", "spec": spec, "repr": repr(d), "str": str(d)}
    yield from (r for r in original if r["kind"] not in ("ctypes", "legacy"))


def fuzzed(module, inputs):
    for row in inputs:
        if "format" in row:
            text = row["format"]
            dt = module["attempt"](
                lambda text=text: _internal._dtype_from_pep3118(text)
            )
            yield {"format": text} | (
                dt if isinstance(dt, dict) else module["describe"](dt)
            )
        elif "shape" in row:
            yield exported(module, row, True)
        else:
            record, dtype = specification(module, row)
            if "than" in row:
                other = module["record"](*row["than"])[1]
                record.update(
                    than=row["than"],
                    equal=dtype is not None and other is not None and other == dtype,
                )
            yield record


def run(path, golden):
    # Run the unchanged driver for its fixed cases and to obtain the same
    # callables. Restore the sink before issuing the recorded random cases.
    original = {}
    write = golden.write_records

    def collect(crate, topic, records):
        assert crate == "core"
        original[topic] = list(records)

    golden.write_records = collect
    try:
        module = runpy.run_path(str(path), run_name="__main__")
    finally:
        golden.write_records = write

    for topic, results in original.items():
        inputs = stored(golden, topic)
        if topic == "dtype_other":
            generated = other(module, inputs, results)
        elif topic == "dtype_export":
            generated = (exported(module, row) for row in inputs)
        elif topic == "dtype_literal":
            generated = results
        else:
            method = {
                "dtype_struct": structured,
                "dtype_text": texts,
                "dtype_format": formats,
                "dtype_fuzz": fuzzed,
            }[topic]
            generated = method(module, inputs)
        write("core", topic, generated)
