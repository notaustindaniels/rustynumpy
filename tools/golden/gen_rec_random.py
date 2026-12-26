"""numpy.rec, numpy.ma.mrecords and numpy.lib.recfunctions with random dtypes, values and options."""

import sys
import warnings

import golden  # noqa: F401  (before numpy)
import gen_mrecords
import gen_recfunctions as fns
import numpy as np
from gen_mrecords import MASKED, filled
from numpy import rec
from numpy.lib import recfunctions as rfn
from record_values import M, Records, build, describe, steps

NAMES = ["a", "b", "c", "d", "e", "a1", "a2", "f0", "f1", "f2"]
FORMATS = ["?", "i1", "u2", "i4", ">i4", "i8", "u8", "f2", "f4", ">f8", "c8", "S1", "S4", "U2", ">U3", "V3"]


class Random:
    def __init__(self, g):
        self.rng = g.rng

    def chance(self, p):
        return self.rng.random() < p

    def pick(self, items):
        return items[self.rng.integers(len(items))]

    def some(self, items, least=0):
        items = list(items)
        n = self.rng.integers(least, len(items) + 1) if len(items) >= least else 0
        return [items[i] for i in self.rng.permutation(len(items))[:n]]

    def dtype(self, depth=0, formats=FORMATS):
        n = int(self.rng.integers(1, 5))
        names = [str(v) for v in self.rng.permutation(NAMES)[:n]]
        fields = []
        for name in names:
            dt = self.dtype(depth + 1, formats) if depth < 2 and self.chance(0.15) else np.dtype(self.pick(formats))
            if self.chance(0.15):
                dt = np.dtype((dt, self.pick([(1,), (2,), (3,), (2, 2), (0,)])))
            fields.append((name, dt))
        if self.chance(0.1):
            fields = [((name.upper(), name), dt) for name, dt in fields]
        dt = np.dtype(fields, align=self.chance(0.2))
        if n > 1 and self.chance(0.15):
            dt = dt[self.some(names, 1)]
        return dt

    def numbers(self):
        return np.dtype(self.pick(["?", "i1", "u2", "i4", ">i4", "i8", "f4", ">f8", "S3", "U2"]))

    def array(self, dt, n):
        a = filled(max(n, 1), dt)[:n]
        return a[self.rng.integers(0, max(n, 1), n)] if n and self.chance(0.5) else a.copy()

    def mask(self, a):
        dt = np.ma.make_mask_descr(a.dtype)
        m = np.zeros(a.shape, dt)
        if dt.itemsize and m.size:
            m.view("?")[...] = self.rng.random(m.view("?").shape) < self.pick([0, 0.3, 0.8, 1])
        return m

    def value(self, dt, n):
        """An array of one of the four kinds, as an argument."""
        a = self.array(dt, n)
        kind = self.rng.integers(5)
        if kind == 0 and dt.names:
            return {"rec": a}
        if kind in (1, 2):
            fill = None if self.chance(0.6) or a.dtype.names is None else self.pick([0, 7])
            return M(a, self.mask(a), fill, kind == 2 and dt.names is not None)
        return a


def try_dtype(r, *args):
    while True:
        dt = r.dtype(*args)
        try:
            filled(2, dt)
            np.ma.make_mask_descr(dt)
            return dt
        except (TypeError, ValueError):
            pass


def records(g):
    r = Random(g)
    fromarrays, array = (lambda *a, f=f, **k: describe(f(*a, **k)) for f in (rec.fromarrays, rec.array))
    for _ in range(700):
        dt = try_dtype(r)
        n = r.pick([0, 1, 2, 3])
        a = r.array(dt, n)
        names = list(dt.names)
        todo = []
        for _ in range(r.rng.integers(1, 4)):
            name = r.pick([*names, *names, "zz"])
            op = r.pick(["attr", "get", "field", "row", "rows", "copy", "fields", "set_attr", "set", "view"])
            todo.append({
                "row": ("get", int(r.rng.integers(-3, 4))), "rows": ("get", r.pick([slice(None, None, -1), slice(1, None), None, ...])),
                "copy": ("copy",), "fields": ("get", r.some(names, 1)), "set": ("set", name, r.pick([0, 1, "3", (1, 2)])),
                "set_attr": ("set_attr", r.pick(names), r.pick([0, 1, "3", [1, 2]])), "view": ("view", dt),
            }.get(op, (op, name)))  # fmt: skip
        if todo[0][0] in ("set", "set_attr", "attr", "get", "field", "copy", "view"):
            # Records that are not in an array have no other methods.
            if any(op in ("field", "copy", "view") for op, *_ in todo[1:]):
                todo = todo[:1]
            if not any(op == "set_attr" for op, *_ in todo[1:]):
                g.case("steps", steps, a, todo, mutates=(0,))
        columns = [r.array(np.dtype(r.pick(FORMATS[:-1])), n) for _ in names]
        kw = r.pick([{}, {"names": ",".join(names)}, {"names": names[:1]}, {"titles": ["T"]}, {"byteorder": ">", "formats": [r.pick(FORMATS[:6]) for _ in names]}])
        g.case("fromarrays", fromarrays, columns, **kw)
        plain = [name for name in names if dt[name].names is None and dt[name].subdtype is None]
        if plain == names and n:
            g.case("fromarrays", fromarrays, [r.array(r.numbers(), n) for _ in names], dtype=dt)
            rows = [tuple(int(v) for v in r.rng.integers(0, 9, len(names))) for _ in range(n)]
            g.case("array", array, rows, dtype=dt)
        if dt.itemsize:
            data = bytes(i % 7 for i in range(dt.itemsize * 3 + 1))
            if not any(dt[name].base.char in "U" or dt[name].base.names for name in names):
                g.case("array", array, data, dtype=dt, shape=r.pick([0, 1, 3, 4, -1, (1, 2)]), offset=int(r.pick([0, 1, dt.itemsize])))


def masked_records(g):
    r = Random(g)
    for _ in range(700):
        dt = try_dtype(r)
        a = r.array(dt, r.pick([1, 2, 3]))
        x = M(a, r.mask(a), None if r.chance(0.7) else 7, True)
        names = list(dt.names)
        simple = [name for name in names if dt[name].names is None]
        todo = []
        for _ in range(r.rng.integers(1, 5)):
            name = r.pick(names)
            op = r.pick(["harden", "soften", "row", "rows", "set", "set_attr", "set_row", "copy", "view", "field_set", "filled", "get", "attr", "set_mask"])
            if op in ("set_attr", "attr") and (name not in simple or not simple):
                continue
            value = r.pick([MASKED, 0, 3, "5"])
            row = int(r.rng.integers(-1, 2))
            step = {
                "row": ("get", row), "rows": ("get", r.pick([slice(None, None, -1), slice(1, None), ..., np.arange(len(a)) > 0])), "set": ("set", name, value),
                "set_attr": ("set_attr", name, value), "set_row": ("set", row, r.pick([MASKED, 1])), "field_set": ("field_set", name, row, value),
                "get": ("get", name), "attr": ("attr", name), "set_mask": ("set_mask", r.pick([True, False, r.mask(a)])),
            }.get(op, (op,))  # fmt: skip
            todo.append(step)
        if todo:
            g.case("steps", gen_mrecords.steps, x, todo)


def functions(g):
    r = Random(g)
    flags = lambda *names: {name: r.chance(0.5) for name in names if r.chance(0.7)}  # noqa: E731
    for _ in range(450):
        dt, other = try_dtype(r), try_dtype(r)
        n, m = r.pick([0, 1, 2, 3, 5]), r.pick([0, 1, 2, 3, 5])
        x, y = r.value(dt, n), r.value(other, m)
        flat = list(rfn.get_names_flat(dt))
        g.case("drop_fields", fns.drop_fields, x, r.some(flat), **flags("usemask", "asrecarray"))
        g.case("rename_fields", fns.rename_fields, x, [(name, r.pick(["new", name + "_", "a"])) for name in r.some(flat)])
        g.case("repack_fields", fns.repack_fields, x, **flags("align", "recurse"))
        arrays = [x, y, r.value(r.numbers(), r.pick([1, 2, 3]))][: r.pick([1, 2, 3])]
        g.case("merge_arrays", fns.merge_arrays, arrays, **flags("flatten", "usemask", "asrecarray"))
        g.case("stack_arrays", fns.stack_arrays, arrays, **flags("usemask", "asrecarray", "autoconvert"))
        g.case("recursive_fill_fields", fns.fill, r.array(dt, n), r.value(r.pick([dt, other]), n + r.pick([0, 1])))
        g.case("assign_fields_by_name", fns.assign, r.value(dt, n), r.value(r.pick([dt, other]), n), **flags("zero_unassigned"))
        g.case("append_fields", fns.append_fields, x, "new", r.value(r.numbers(), n), **flags("usemask", "asrecarray"))
        key = r.pick([None, *dt.names])
        masked = r.array(dt, 6)
        masked = M(masked, r.mask(masked))
        g.case("find_duplicates", fns.find_duplicates, masked, key=key, return_index=True, **flags("ignoremask"))
        # Arrays with the same key, and other names in common.
        keys = r.pick(["i4", "u1", "S2", ">f8"])
        simple = [f for f in FORMATS if f != "V3"]
        one, two = (np.dtype([("k", keys)] + [(str(v), r.pick(simple)) for v in r.rng.permutation(["a", "b", "c", "a1"])[: r.pick([0, 1, 2])]]) for _ in "xx")
        left, right = (filled(5, one)[r.rng.permutation(5)[: r.pick([1, 3, 5])]], filled(5, two)[r.rng.permutation(5)[: r.pick([1, 3, 5])]])
        left, right = ((v if r.chance(0.5) else M(v, r.mask(v)[["k", *v.dtype.names[1:]]])) for v in (left, right))
        for v in (left, right):
            if isinstance(v, dict):
                v["mask"]["k"] = False
        g.case("join_by", fns.join_by, "k", left, right, jointype=r.pick(["inner", "outer", "leftouter"]), **flags("usemask", "asrecarray"))
        uniform = try_dtype(r, 0, ["i4", "i4", "i2", "f4"])
        a = r.array(uniform, n)
        g.case("structured_to_unstructured", rfn.structured_to_unstructured, a, **flags("copy"))
        width = sum(count for _, count, _ in rfn._get_fields_and_offsets(uniform))
        g.case("unstructured_to_structured", rfn.unstructured_to_structured, filled((max(n, 1), width), r.pick(["i4", "i2", "f8"])), uniform, **flags("copy"))


if __name__ == "__main__":
    warnings.simplefilter("default")
    for package, topic, make in (("lib", "rec_random", records), ("ma", "mrecords_random", masked_records), ("ma", "recfunctions_random", functions)):
        if not sys.argv[1:] or topic in sys.argv[1:]:
            g = Records(package, topic, duplicates="skip")
            make(g)
            g.save()
