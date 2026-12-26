"""Golden cases for nditer and nested_iters: random operands and options, and all pairs of flags.

`python gen_nditer_random.py SEED COUNT TOPIC` makes a longer file for a search for errors:
`NDITER_TOPIC=TOPIC cargo test -p rustynumpy-core --test nditer random`.
"""

import itertools
import os
import sys
import warnings

import golden

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np

from nditer_sessions import attempt, nested, session

GLOBAL = "buffered c_index copy_if_overlap common_dtype delay_bufalloc external_loop f_index "
GLOBAL += "growinner multi_index ranged refs_ok reduce_ok zerosize_ok"
PER_OP = "aligned allocate arraymask copy contig nbo no_subtype no_broadcast "
PER_OP += "overlap_assume_elementwise readonly readwrite updateifcopy virtual writeonly writemasked"
DTYPES = [np.dtype(d) for d in "? i1 u1 i2 >i2 i4 >i4 i8 f4 >f4 f8 c8".split()]
RARE = [np.dtype(d) for d in ("S3", "U2", ">U2", "V3", "O", [("a", "i2"), ("b", "u1")])]
crashes = []
# NPY_ITER_REDUCTION_AXIS
REDUCTION = 1 << 30


class Draw:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def chance(self, p):
        return self.rng.random() < p

    def pick(self, items):
        return items[int(self.rng.integers(0, len(items)))]

    def int(self, low, high):
        return int(self.rng.integers(low, high))

    def dtype(self):
        return self.pick(RARE) if self.chance(0.08) else self.pick(DTYPES)

    def array(self, shape, dtype):
        """Values in memory with any order of the axes, directions and gaps."""
        n = len(shape)
        order = self.rng.permutation(n) if self.chance(0.5) else np.arange(n)
        gaps = [self.pick([1, 1, 1, 2]) for _ in shape]
        full = [int(k) * int(g) for k, g in zip(shape, gaps)]
        block = sample(dtype, [full[i] for i in order], self.rng)
        if dtype.alignment > 1 and not dtype.hasobject and self.chance(0.1):
            raw = np.zeros(block.nbytes + 1, "u1")
            moved = np.ndarray(block.shape, dtype, raw, 1)
            moved[...] = block
            block = moved
        a = block.transpose(np.argsort(order))
        steps = [g * self.pick([1, 1, 1, -1]) for g in gaps]
        a = a[(..., *(slice(None, None, s) for s in steps))]
        if self.chance(0.05):
            a = a.view()
            a.flags.writeable = False
        return a


def layout(a):
    return a.__array_interface__["data"][0], a.shape, a.strides, a.dtype


def flag_lists(d, nop, readers):
    """Flags for each operand that have a good chance to be valid."""
    out = []
    for i in range(nop):
        kind = d.pick(["readonly"] * 3 + ["readwrite"] * 2 + ["writeonly"] * 2)
        if i < readers:
            kind = "readonly"
        flags = [kind]
        for f, p in ("copy", 0.1), ("nbo", 0.05), ("aligned", 0.05), ("contig", 0.08):
            if d.chance(p):
                flags.append(f)
        if kind != "readonly":
            flags += ["updateifcopy"] * d.chance(0.15) + ["no_broadcast"] * d.chance(0.05)
        flags += ["overlap_assume_elementwise"] * d.chance(0.1)
        if d.chance(0.02):
            flags.append(d.pick(PER_OP.split()))
        out.append(flags)
    return out


def random_config(d):
    nop = d.pick([1, 2, 2, 2, 3, 3, 4])
    ndim = d.pick([0, 1, 1, 2, 2, 2, 3, 3, 4])
    shape = [d.pick([1, 2, 2, 3, 3, 4, 5]) for _ in range(ndim)]
    if ndim and d.chance(0.05):
        shape[d.int(0, ndim)] = 0
    op_flags = flag_lists(d, nop, 1)
    operands, op_axes, reduce = [], [], False
    use_axes = d.chance(0.3)
    for i in range(nop):
        keep = [d.chance(0.8 if "readonly" in op_flags[i] else 0.88) for _ in shape]
        if use_axes:
            # Any order of the axes; those that are missing are broadcast, or have length one.
            axes = [k for k in range(ndim) if keep[k] or d.chance(0.3)]
            position = d.rng.permutation(len(axes)).tolist()
            own = [None] * len(axes)
            entry = [-1] * ndim
            for k, p in zip(axes, position):
                own[p] = shape[k] if keep[k] else 1
                entry[k] = p + REDUCTION * (not keep[k] and d.chance(0.4))
            entry = [e + REDUCTION if e == -1 and d.chance(0.1) else e for e in entry]
            op_axes.append(None if d.chance(0.05) else entry)
        else:
            own = [n if k else 1 for n, k in zip(shape, keep)]
            while own and own[0] == 1 and d.chance(0.6):
                del own[0]
        reduce |= "readonly" not in op_flags[i] and not all(keep)
        if i and d.chance(0.12) and "readonly" not in op_flags[i]:
            operands.append(None)
            op_flags[i] = [f for f in op_flags[i] if f != "readwrite"] + ["allocate"]
            if "writeonly" not in op_flags[i]:
                op_flags[i].append(d.pick(["writeonly", "readwrite"]))
            continue
        a = d.array(own, d.dtype())
        same = [b for b in operands if b is not None]
        if same and d.chance(0.12):
            # Memory in common with another operand.
            a = d.pick(same)
            if a.ndim and d.chance(0.6):
                a = a[::-1] if d.chance(0.5) else a[..., ::-1]
                a = next((b for b in same if layout(a) == layout(b)), a)
        operands.append(a)
    config = {"op_flags": op_flags}
    flags = [f for f in ("reduce_ok",) if reduce and d.chance(0.95)]
    if use_axes:
        config["op_axes"] = op_axes
        if d.chance(0.3):
            config["itershape"] = [n if d.chance(0.6) else -1 for n in shape]
    elif d.chance(0.05):
        config["itershape"] = [d.int(1, 3)] * d.chance(0.5) + shape
    convert = d.chance(0.45)
    if convert:
        dtypes = [None if d.chance(0.4) else d.dtype() for _ in range(nop)]
        config["op_dtypes"] = dtypes
        config["casting"] = d.pick(["unsafe"] * 3 + ["same_kind", "safe", "equiv", "no"])
    elif d.chance(0.12):
        flags.append("common_dtype")
        config["casting"] = "unsafe"
    if d.chance(0.8 if convert or "common_dtype" in flags else 0.35):
        flags.append("buffered")
        config["buffersize"] = d.pick([0, 1, 2, 3, 3, 4, 5, 7, 8, 12, 16, 40])
        flags += ["growinner"] * d.chance(0.2) + ["delay_bufalloc"] * d.chance(0.12)
    if d.chance(0.35):
        flags.append("external_loop")
    else:
        flags += d.pick([[], [], ["c_index"], ["f_index"]]) + ["multi_index"] * d.chance(0.3)
    flags += ["zerosize_ok"] * (0 in shape and d.chance(0.8)) + ["ranged"] * d.chance(0.1)
    flags += ["copy_if_overlap"] * d.chance(0.25)
    dtypes = [a.dtype for a in operands if a is not None] + config.get("op_dtypes", [])
    flags += ["refs_ok"] * (np.dtype("O") in dtypes)
    if d.chance(0.02):
        flags.append(d.pick(GLOBAL.split()))
    # A mask.
    written = [i for i in range(nop) if "readonly" not in op_flags[i]]
    if written and d.chance(0.12):
        for i in written:
            op_flags[i].append("writemasked")
        op_flags.append(["readonly", "arraymask"])
        mask = d.array([1 if d.chance(0.2) else n for n in shape], d.pick(DTYPES[:1] * 3 + DTYPES[2:3]))
        operands.append(mask)
        if use_axes:
            op_axes.append(None if d.chance(0.2) else list(range(ndim)))
        if "op_dtypes" in config:
            config["op_dtypes"].append(None)
    config["flags"] = flags
    config["order"] = d.pick("KKKCFA")
    return operands, config


def known(operands, config):
    """False where the result in NumPy depends on memory that nobody has written."""
    flags = config["flags"]
    if "ranged" in flags and "buffered" in flags and "reduce_ok" in flags:
        return False
    # The macros for this combination lack parentheses, so that the inner loop is left out.
    if "ranged" in flags and "buffered" not in flags and {"c_index", "f_index"} & set(flags):
        return False
    kinds = {a.dtype.kind for a in operands if a is not None}
    if "op_dtypes" in config or "common_dtype" in flags:
        wanted = {x.kind for x in config.get("op_dtypes", []) if x is not None}
        # Conversions of objects are tested elsewhere. After an error for a text that is no
        # number the buffers contain anything.
        kinds |= wanted
        return "O" not in kinds and not (kinds & set("SUV") and kinds - set("SUV"))
    return True


def random_writes(d, operands, config):
    out = []
    if any(a is not None and a.dtype.hasobject for a in operands):
        return out
    dtypes = config.get("op_dtypes") or [None] * len(operands)
    dtypes = [t or (None if a is None else a.dtype) for a, t in zip(operands, dtypes)]
    kinds = ["f" if t is None else t.kind for t in dtypes]
    for i, flags in enumerate(config["op_flags"]):
        if "readonly" in flags or d.chance(0.1):
            continue
        source = d.pick([j for j in range(len(operands)) if "writeonly" not in config["op_flags"][j]] or [0])
        if kinds[i] in "iufcb" and d.chance(0.3):
            out.append((i, "set", d.int(0, 2)))
        elif kinds[i] in "iufc" and kinds[source] in "biufc" and "readwrite" in flags and source != i:
            out.append((i, "add", source))
        elif kinds[i] in "biufc" and kinds[source] in "biufc" or dtypes[i] == dtypes[source]:
            out.append((i, "copy", source))
    return out


def random_script(d, size, writes, config):
    flags = config["flags"]
    script = [("info",), ("layouts",), ("debug",)]
    if "delay_bufalloc" in flags:
        # Before this NumPy may read from the address zero.
        script.append(("reset",))
    chunks = "buffered" in flags and "reduce_ok" in flags
    position = lambda: d.int(0, max(size, 1)) if d.chance(0.9) else d.int(-1, size + 2)  # noqa: E731
    for _ in range(d.int(1, 5)):
        name = d.pick("walk walk copy goto range reset next iternext remove_multi_index "
                      "enable_external_loop debug set_index set_multi_index remove_axis".split())
        if name == "walk":
            script.append((name, d.int(0, 6), d.pick([[], writes])))
        elif name == "copy":
            # NumPy may crash with a mask, and what a write to a buffer does is up to luck.
            if "writemasked" not in str(config["op_flags"]) and not chunks:
                script.append((name, d.int(0, 6), []))
        elif name in ("goto", "set_index"):
            # NumPy loses elements of reductions if it does not start with a whole chunk.
            if not chunks:
                script.append((name, position()))
        elif name == "range":
            if "ranged" in flags or d.chance(0.1):
                a, b = sorted([position(), position()])
                script.append((name, a, b) if d.chance(0.9) else (name, b, a))
        elif name == "set_multi_index":
            if "multi_index" in flags:
                n = d.pick([1, 2, 2, 3])
                script.append((name, *[d.int(0, 3) for _ in range(n)]))
        elif name == "remove_axis":
            if "multi_index" in flags:
                script.append((name, d.int(-1, 3)))
        elif name == "remove_multi_index":
            # NumPy forgets that chunks refer to axes that it merges, and can crash.
            if "buffered" not in flags and ("multi_index" in flags or d.chance(0.1)):
                script.append((name,))
        elif name == "enable_external_loop":
            # An error in the port with a range, see the notes of the iterator.
            if "ranged" not in flags and d.chance(0.5):
                script.append((name,))
        else:
            script.append((name,))
    script += [("reset",), ("debug",), ("walk", 70, writes), ("info",), ("outputs",)]
    if d.chance(0.9):
        script += [("close",)]
    return script


def probe(make, operands, *args, **config):
    """An iterator with the same arguments, which leaves the operands alone, or an error."""
    roots = {id(r): r for r in map(golden._root, (a for a in operands if a is not None))}
    saved = [(r, r.copy()) for r in roots.values()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = attempt(lambda: make(operands, *args, **config))
        if isinstance(out, tuple) and out[0] != "Err":  # nested iterators
            for it in out:
                attempt(it.close)
            out = out[0]
        size = out if isinstance(out, tuple) else attempt(lambda: out.itersize)
        size = 0 if size != out and isinstance(size, tuple) else size
        if not isinstance(out, tuple):
            attempt(out.close)
        del out
    for r, content in saved:
        if r.flags.writeable:
            r[...] = content
    return size


def survives(f, *args):
    """Does NumPy get through this without a crash? Tried in a child process."""
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        warnings.simplefilter("ignore")
        attempt(f, *args)
        os._exit(0)
    status = os.waitpid(pid, 0)[1]
    if status:
        crashes.append(args)
    return status == 0


def record(g, d, count):
    kept = failed = 0
    while kept < count:
        operands, config = random_config(d)
        if not known(operands, config):
            continue
        shapes = probe(np.nditer, operands, **config)
        error = isinstance(shapes, tuple)
        if shapes == 1 and {"c_index", "f_index"} & set(config["flags"]):
            continue  # Which axes are merged depends on strides that are not initialised.
        if error and failed > kept / 5:
            continue
        failed += error
        writes = random_writes(d, operands, config)
        script = random_script(d, 1 if error else shapes, writes, config)
        if not survives(session, operands, config, script):
            continue
        try:
            g.case("session", session, operands, config, script, mutates=[0])
        except golden.Unencodable as e:
            print("skipped:", e)
            continue
        kept += 1


def random_nested(g, d, count):
    kept = failed = 0
    while kept < count:
        operands, config = random_config(d)
        if "itershape" in config or "op_axes" in config or not known(operands, config) or "ranged" in config["flags"]:
            continue
        if any(a is not None and a.size == 0 for a in operands):
            continue  # NumPy's inner iterators go over elements that do not exist.
        ndim = max([0 if a is None else a.ndim for a in operands])
        axes = d.rng.permutation(max(ndim, 1)).tolist()
        cuts = sorted(d.int(0, len(axes) + 1) for _ in range(d.pick([1, 1, 2])))
        axes = [axes[a:b] for a, b in zip([0, *cuts], [*cuts, len(axes)])]
        if d.chance(0.05):
            axes[0] = axes[0] + [d.int(-1, 4)]
        shape = np.broadcast_shapes(*[a.shape for a in operands if a is not None])
        if {"c_index", "f_index"} & set(config["flags"]) and any(
            all(shape[k] == 1 for k in part if 0 <= k < len(shape)) for part in axes
        ):
            continue  # As in `record`.
        # NumPy stores buffers of outputs once before anything was written to them, which other
        # operands and invalid casts show.
        given = [a for a in operands if a is not None]
        shared = any(np.may_share_memory(a, b) for a, b in itertools.combinations(given, 2))
        if "buffered" in config["flags"] and (shared or "op_dtypes" in config and "writeonly" in str(config["op_flags"])):
            continue
        writes = random_writes(d, operands, config)
        failure = isinstance(probe(np.nested_iters, operands, axes, **config), tuple)
        if failure and failed > kept / 5:
            continue
        failed += failure
        if not survives(nested, operands, axes, config, 70, writes):
            continue
        g.case("nested", nested, operands, axes, config, 70, writes, mutates=[0])
        kept += 1


def case(g, operands, config, script):
    if not known(operands, config):
        return
    if survives(session, operands, config, script):
        g.case("session", session, operands, config, script, mutates=[0])


def conflicts(g):
    """All pairs of flags for the iterator and for one operand."""
    a = np.arange(6, dtype=">i4").reshape(2, 3)
    b = np.arange(3, dtype="f8")
    script = [("info",), ("debug",), ("walk", 3, []), ("reset",), ("walk", 3, []), ("close",)]
    names = GLOBAL.split()
    for one, two in itertools.combinations_with_replacement(names, 2):
        for more in [], ["external_loop"], ["buffered"]:
            flags = [*dict.fromkeys([one, two, *more])]
            config = {"flags": flags, "op_flags": [["readonly"], ["readwrite"]]}
            for operands in (a, b), (b, a), (a[:0], b):
                case(g, list(operands), config, script)
    mask = np.array([True, False, True])
    names = PER_OP.split()
    for one, two in itertools.combinations_with_replacement(names, 2):
        for more in [], ["readonly"], ["readwrite"], ["writeonly"]:
            flags = [*dict.fromkeys([one, two, *more])]
            for first in a, None:
                for buffered in [], ["buffered"]:
                    operands, op_flags = [first, b], [flags, ["readonly"]]
                    if "writemasked" in flags:
                        operands, op_flags = operands + [mask], op_flags + [["readonly", "arraymask"]]
                    config = {"flags": buffered, "op_flags": op_flags, "casting": "unsafe"}
                    if "virtual" in flags or len(more) and more[0] == "readwrite":
                        config["op_dtypes"] = [np.dtype("f4")] + [None] * (len(operands) - 1)
                    case(g, operands, config, script)
    for flags in ["buffered", "nonsense"], ["Buffered"], ["readonly"]:
        g.case("session", session, [a], {"flags": flags}, script)
    for flags in ["readonly", "nonsense"], [["buffered"]]:
        g.case("session", session, [a], {"op_flags": flags}, script)


def report():
    for args in crashes[:8]:
        print("NumPy crashed:", *args)
    print(len(crashes), "crashes")


if __name__ == "__main__":
    if len(sys.argv) > 3:
        seed, count, topic = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
        g = Golden("core", topic, duplicates="skip")
        record(g, Draw(seed), count)
        random_nested(g, Draw(seed), count // 5)
        g.save()
        report()
    else:
        g = Golden("core", "nditer_random", duplicates="skip")
        record(g, Draw(1), 700)
        random_nested(g, Draw(2), 150)
        g.save()
        g = Golden("core", "nditer_flags", duplicates="skip")
        conflicts(g)
        g.save()
        report()
