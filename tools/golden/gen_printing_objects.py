"""Arrays of Python objects (crates/core/tests/printing.rs)."""

import golden
import numpy as np
import printing_calls as calls

g = golden.Golden("core", "printing_object", duplicates="skip")


def main():
    values = [None, 1, -(2**70), 1.5, float("nan"), 1e100, 2 - 3j, True, "it's", "\xe9\n\u200b", b"\xffa",
              (1,), (), (1, "a", None), [], [1, [2.0, "b"]], [3]]  # fmt: skip
    a = golden._objects(values)
    plain = golden._objects([v for v in values if not isinstance(v, list)])
    structured = np.zeros(3, [("a", "O"), ("b", "f4"), ("c", "O", (2,)), ("d", [("e", "O")])])
    structured["a"] = [None, "text", 12]
    structured["c"][1] = [1.5, "x"]
    structured["d"]["e"][2] = 2**65
    for legacy in "1.13", "1.21", "1.25", "2.1", "2.2", False:
        scope = {"scope": {"legacy": legacy}}
        for x in a, a[:16].reshape(4, 4), a[-2:], structured, structured[:1], *a[:, None], *structured[:, None]:
            for y in (x, x.reshape(())) if x.size == 1 else (x,):
                g.case("array_repr", calls.array_repr, y, **scope)
                g.case("array_str", calls.array_str, y, **scope)
                g.case("array2string", calls.array2string, y, max_line_width=30, **scope)
        g.case("scalars", calls.scalars, structured, **scope)
    g.case("array_repr", calls.array_repr, plain[:0])
    g.case("array_repr", calls.array_repr, np.array(["\xe9"], dtype=object))
    for key in "object", "all", "int":
        g.case("array2string", calls.array2string, plain, formatter={key: "angle"})
        g.case("array2string", calls.array2string, structured, formatter={key: "angle"})
    g.case("array_str", calls.array_str, plain, scope={"threshold": 4, "edgeitems": 2})
    g.save()

    # `format` needs methods of the objects.
    g.__init__("core", "printing_object_format")
    numbers = golden._objects([1, 2.5, "ab", None, 1 + 2j])
    for spec in "", ">8", ".1f", "d":
        g.case("format_all", calls.format_all, numbers[:2], spec)
        for i in range(len(numbers)):
            g.case("format_array", calls.format_array, numbers[i : i + 1].reshape(()), spec)
        for missing in None, np.nan:
            a = np.array(missing, np.dtypes.StringDType(na_object=missing))
            g.case("format_array", calls.format_array, a, spec)
    g.save()


if __name__ == "__main__":
    main()
