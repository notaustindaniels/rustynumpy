"""Describe byte differences after a strict replay. No classification changes a verdict."""

import base64
import math
import re
import struct


def classify(old, new, changes):
    tags = set()
    maxima = [None, None]

    def number(x, y):
        if math.isnan(x) and math.isnan(y):
            tags.add("NaN bits")
        elif x == y == 0:
            tags.add("sign of zero")
        elif not (math.isfinite(x) and math.isfinite(y)):
            tags.add("nonfinite")
        elif x != y:
            tags.add("finite")
            scale = max(1.0, abs(x), abs(y))
            maxima[0] = max(maxima[0] or 0.0, abs(x - y))
            maxima[1] = max(maxima[1] or 0.0, abs(x / scale - y / scale))

    def compare(a, b):
        if type(a) is not type(b):
            tags.add("type")
            return
        if a == b:
            return
        if isinstance(a, list) and len(a) == len(b):
            for x, y in zip(a, b):
                compare(x, y)
            return
        if not isinstance(a, dict):
            tags.add("other value")
            return
        if a.keys() == b.keys() == {"f"}:
            # Plain Python floats are encoded in network byte order.
            if all(isinstance(q["f"], str) and re.fullmatch("[0-9a-f]{16}", q["f"]) for q in (a, b)):
                number(*(struct.unpack(">d", bytes.fromhex(q["f"]))[0] for q in (a, b)))
                return
        if a.keys() == b.keys() == {"c"} and all(
                isinstance(q["c"], list) and len(q["c"]) == 2 for q in (a, b)):
            for x, y in zip(a["c"], b["c"]):
                compare({"f": x}, {"f": y})
            return
        if "x" in a and "x" in b and "d" in a:
            if {k: v for k, v in a.items() if k != "x"} != {k: v for k, v in b.items() if k != "x"}:
                tags.add("array metadata")
            if a["x"] == b["x"]:
                return
            dtype = a["d"]
            if not isinstance(dtype, str) or dtype != b.get("d") or not re.fullmatch(">?[efdgFDG]", dtype):
                tags.add("other storage")
                return
            # The original encoder stores a long double as a double only
            # if this is lossless, with each part of a complex value separate.
            endian = ">" if dtype.startswith(">") else "<"
            fmt = struct.Struct(endian + {"e":"e","f":"f","F":"f","d":"d","D":"d","g":"d","G":"d"}[dtype[-1]])
            x, y = (base64.b64decode(q["x"], validate=True) for q in (a, b))
            if len(x) != len(y) or len(x) % fmt.size:
                tags.add("array length")
                return
            for i in range(0, len(x), fmt.size):
                if x[i:i + fmt.size] != y[i:i + fmt.size]:
                    number(fmt.unpack_from(x, i)[0], fmt.unpack_from(y, i)[0])
            return
        if a.keys() != b.keys():
            tags.add("metadata")
        for k in a.keys() & b.keys():
            compare(a[k], b[k])

    for k in changes:
        if k == "ok" and "err" not in changes:
            compare(old.get(k), new.get(k))
        elif k in ("err", "warn", "after"):
            tags.add({"err":"exception", "warn":"warning", "after":"modified buffer"}[k])
        elif k != "ok":
            tags.add(k)
    if not tags:
        tags.add("other encoding")
    return ", ".join(sorted(tags)), *maxima
