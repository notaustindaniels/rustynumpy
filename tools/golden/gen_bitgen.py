"""Golden records for seeding and bit generators (package K-bitgen).

The wheel of NumPy has no test data: point NUMPY_SOURCE at the `numpy` directory of its source.
"""

import ctypes
import pathlib

import golden
import numpy as np
from numpy.random import MT19937, PCG64, PCG64DXSM, SFC64, Philox, SeedSequence
from numpy.random.bit_generator import SeedlessSeedSequence, _coerce_to_uint32_array

raw = golden.raw
CLASSES = {c.__name__: c for c in (MT19937, PCG64, PCG64DXSM, Philox, SFC64)}
rng = np.random.default_rng(20250725)


def enc(v):
    """Seed values: integers as decimal strings, strings marked, sequences as lists."""
    if v is None or isinstance(v, dict):
        return v
    if isinstance(v, str):
        return {"str": v}
    if isinstance(v, (list, tuple)):
        return [enc(x) for x in v]
    return str(int(v))


def attempt(fn):
    try:
        return fn()
    except Exception as e:
        return {"error": type(e).__name__, "message": str(e)}


def big(bits):
    return int.from_bytes(rng.bytes((bits + 7) // 8), "little") >> (-bits % 8)


# --- SeedSequence ---------------------------------------------------------------

INTS = [0, 1, 2, 42, 12345, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 42 << 32, 2**63, 2**64 - 1, 2**64,
        2**96, 2**128 - 1, 2**128, 2**160 + 7, 2**200, 2**1000 + 3, 0xDEADBEAF]
SEQS = [[], [0], [0, 0], [0, 0, 0, 0], [0, 0, 0, 0, 0], [1], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5],
        list(range(10)), list(range(1000, 1040)), [2**32], [0, 2**32, 0], [2**64, 2**32 - 1, 2**200],
        [3735928559, 195939070, 229505742, 305419896], [12345, 0x10DEADBEEF, 67890, 0xDEADBEEF]]
STRINGS = [["0x12345", "67890"], ["12345", 7, "0xdeadbeefdeadbeef"], ["0"], ["0x0"], ["1_000"],
           ["0x_1"], ["0x1_0"], ["12 "], ["0x12\n"], ["1\u0663"], ["012"], ["00"], ["1\u3000"],
           ["1" * 4300], ["0x" + "f" * 100]]
BAD = [-1, -(2**70), [1, -1], [[1, 2], [3]], [1, [2]], [[]], ["abc"], [""], [" 12"], ["-5"], ["0x"],
       ["0xzz"], ["0X12"], ["12abc"], ["1__0"], ["1_"], ["0b1"], ["0x-1"], ["0x 1"], ["1\0"], ["1'2"],
       ["1\"'\n\u0663\u200b"], ["1" * 4301], "12", "0x1", "abc"]


def sequence_record(entropy, **kw):
    record = {"kind": "sequence", "entropy": enc(entropy)}
    record.update({k: enc(v) if k == "spawn_key" else v for k, v in kw.items()})

    def run():
        s = SeedSequence(entropy, **kw)
        return {
            "repr": repr(s),
            "pool": raw(s.pool),
            "u4": {str(n): raw(s.generate_state(n)) for n in (0, 1, 3, 4, 5, 9, 33)},
            "u8": {str(n): raw(s.generate_state(n, np.uint64)) for n in (0, 1, 2, 3, 9)},
        }

    record["result"] = attempt(run)
    return record


def seed_records():
    for e in INTS + SEQS + STRINGS + BAD:
        yield sequence_record(e)
    for bits in (1, 31, 33, 64, 65, 127, 200, 256, 400):
        yield sequence_record(big(bits))
    for e in [0, 42, 2**32, 2**200, [], [1, 2, 3, 4, 5], ["0x12"]]:
        for key in [(0,), (1,), (0, 0), (2**32,), (1, 2, 3), (2**70, 5), ("12",), (2**32 - 1, 0)]:
            yield sequence_record(e, spawn_key=key)
        for pool in (4, 5, 6, 8, 16, 33):
            yield sequence_record(e, pool_size=pool)
            yield sequence_record(e, pool_size=pool, spawn_key=(7,), n_children_spawned=pool)
    for bad in [(-1,), ((1, 2),), ("x",), (1, "2x")]:
        yield sequence_record(3, spawn_key=bad)
    for pool in (0, 1, 3):
        yield sequence_record(3, pool_size=pool)
    yield sequence_record("5", pool_size=3)
    yield sequence_record(-1, spawn_key=((1,),))

    for v in INTS + SEQS + STRINGS + BAD:
        yield {"kind": "coerce", "value": enc(v), "result": attempt(lambda: raw(_coerce_to_uint32_array(v)))}

    # Trees of spawned sequences; every step names a node by its index in creation order.
    for start in (5, [1, 2, 3], 2**140):
        nodes = [SeedSequence(start, pool_size=5, n_children_spawned=2)]
        steps = []
        for node, n in [(0, 2), (0, 0), (1, 3), (0, 1), (4, 2), (1, 1), (7, 2)]:
            children = nodes[node].spawn(n)
            nodes += children
            steps.append([node, n, [[enc(c.spawn_key), raw(c.generate_state(5))] for c in children]])
        yield {"kind": "tree", "entropy": enc(start), "steps": steps,
               "counts": [n.n_children_spawned for n in nodes]}

    # Ends of the counter. (Ranges that end beyond 2**32 - 1 make NumPy loop forever.)
    for start, n in [(2**32 - 2, 1), (2**32 - 1, 0), (0, -1), (3, 0), (300, 2)]:
        s = SeedSequence(1, n_children_spawned=start)
        result = attempt(lambda: [enc(c.spawn_key) for c in s.spawn(n)])
        yield {"kind": "count", "start": start, "n": n, "result": result, "after": s.n_children_spawned}

    for n, dtype in [(3, "uint32"), (3, "uint64"), (3, "int32"), (2, "float64"), (2**62, "uint32"),
                     (2**60, "uint32"), (2**62, "uint64"), (2**60, "uint64"), (0, "uint64")]:
        yield {"kind": "state_array", "n": n, "dtype": dtype,
               "result": attempt(lambda: raw(SeedSequence(5).generate_state(n, dtype)))}

    for n in (0, 3, -1):
        yield {"kind": "seedless", "n": n,
               "spawn": attempt(lambda: len(SeedlessSeedSequence().spawn(n))),
               "state": attempt(lambda: SeedlessSeedSequence().generate_state(4)),
               "generator": attempt(lambda: PCG64(SeedlessSeedSequence()))}

    # Arrays as entropy and as legacy seeds.
    arrays = [np.array(v, dtype=t) for t in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8")
              for v in ([], 5, [5], [[5]], [1, 2, 3], [100, 0, 7], [[1, 2], [3, 4]], [[1], [2]], [[1, 2]])]
    arrays += [np.array([1, -1], "i4"), np.array([-1], "i8"), np.array([2**40, 3], "i8"),
               np.array([2**40, 3], "u8"), np.array([2**64 - 1], "u8"), np.array(2**64 - 1, "u8"),
               np.array([2**32 - 1, 0, 2**32 - 1], "i8"), np.array([2**32, 0], "i8"), np.array(2**32, "i8"),
               np.array([], "f8"), np.zeros((0, 3), "f8"), np.zeros((2, 0), "i8"), np.zeros((2, 2), "u8"),
               np.zeros((0, 3), "u4"), np.array(-1, "i2")]
    for t in ("f2", "f4", "f8", "c8", "c16", "b1"):
        arrays += [np.array(v, t) for v in (1, [1], [1, 0], [[1, 0], [0, 1]], [[1], [0]])]
    for a in arrays:
        def legacy():
            m = MT19937(1)
            m._legacy_seeding(a)
            assert m.seed_seq is None
            return raw(m.random_raw(3))
        yield {"kind": "array", "dtype": a.dtype.str[1:], "shape": list(a.shape), "data": raw(a),
               "sequence": attempt(lambda: raw(SeedSequence(a).generate_state(3))), "legacy": attempt(legacy)}


# --- Generators ------------------------------------------------------------------


def fnv(words):
    h = 0xCBF29CE484222325
    for w in words:
        h = (h ^ int(w)) * 0x100000001B3 % 2**64
    return str(h)


def enc_state(s, full=False):
    name = s["bit_generator"]
    if name == "MT19937":
        key = s["state"]["key"]
        return {"key": raw(key) if full else fnv(key), "pos": s["state"]["pos"]}
    out = {k: raw(v) if isinstance(v, np.ndarray) else v for k, v in s.items() if k not in ("bit_generator", "state")}
    out.update({k: raw(v) if isinstance(v, np.ndarray) else str(v) for k, v in s["state"].items()})
    return out


def draws(g, what, n):
    if what == "raw":
        return raw(g.random_raw(n))
    i = g.ctypes
    f, t = {"u64": (i.next_uint64, "u8"), "u32": (i.next_uint32, "u4"), "double": (i.next_double, "f8")}[what]
    return raw(np.array([f(i.state) for _ in range(n)], dtype=t))


def run(name, make, seed, ops, full=False):
    """Replay `ops` on a generator and record the outcome of each."""
    g = make()
    results = []
    for op in ops:
        what, *args = op

        def step():
            nonlocal g
            if what in ("raw", "u64", "u32", "double"):
                return draws(g, what, args[0])
            if what == "state":
                return enc_state(g.state, full)
            if what == "jumped":
                g = g.jumped(int(args[0]))
            elif what == "advance":
                g.advance(int(args[0]))
            elif what == "spawn":
                children = g.spawn(args[0])
                if children:
                    g = children[-1]
                return len(children)
            elif what == "legacy":
                g._legacy_seeding([int(x) for x in args[0]] if isinstance(args[0], list) else int(args[0]))
            elif what == "set":
                s = g.state
                for k, v in args[0].items():
                    if k in s["state"]:
                        s["state"][k] = np.array([int(x) for x in v], "u8") if isinstance(v, list) else int(v)
                    else:
                        s[k] = np.array([int(x) for x in v], "u8") if isinstance(v, list) else v
                g.state = s
            elif what == "foreign":
                g.state = CLASSES[args[0]](1).state
            else:
                raise SystemExit(what)

        results.append(attempt(step))
    return {"kind": "run", "generator": name, "seed": seed, "ops": ops, "results": results}


def seeded(name, seed, ops, full=False):
    return run(name, lambda: CLASSES[name](seed), enc(seed), ops, full)


def stream_records():
    data = pathlib.Path(np.random.__file__).parent / "tests" / "data"
    if not data.exists():
        data = pathlib.Path(golden.os.environ["NUMPY_SOURCE"]) / "random" / "tests" / "data"
    for name in CLASSES:
        for i in (1, 2):
            lines = (data / f"{name.lower()}-testset-{i}.csv").read_text().split("\n")
            values = [int(line.split(",")[1], 0) for line in lines[1:] if line]
            assert len(values) == 1000
            yield {"kind": "testset", "generator": name, "seed": str(int(lines[0].split(",")[1], 0)),
                   "raw": raw(np.array(values, "u4" if name == "MT19937" else "u8"))}

    mixed = [["u32", 1], ["u64", 1], ["state"], ["u32", 2], ["double", 3], ["u32", 3], ["raw", 2], ["state"],
             ["u32", 1], ["u64", 2], ["u32", 4], ["double", 1], ["state"]]
    for name in CLASSES:
        for seed in INTS[:15] + SEQS + STRINGS[:3] + [big(130)]:
            yield seeded(name, seed, [["state"], ["raw", 5], *mixed])
        for bad in (-1, [1, [2]], "5", [-3]):
            yield {"kind": "bad_seed", "generator": name, "seed": enc(bad), "result": attempt(lambda: CLASSES[name](bad))}
        for key, pool in [((0,), 4), ((1, 2), 4), ((2**33,), 8), ((), 9)]:
            make = lambda: CLASSES[name](SeedSequence(77, spawn_key=key, pool_size=pool))
            yield run(name, make, {"entropy": "77", "spawn_key": enc(key), "pool_size": pool},
                      [["state"], ["raw", 4], ["spawn", 2], ["state"], ["raw", 2]])
        # The full state once per generator, before and after a refill.
        yield seeded(name, 99, [["state"], ["raw", 1], ["state"], ["raw", 1], ["state"]], full=True)
        yield seeded(name, 3, [["raw", 0], ["spawn", 0], ["spawn", 3], ["state"], ["raw", 3], ["spawn", 2], ["raw", 3],
                               ["spawn", 1], ["raw", 3], ["spawn", -1]])
        # Boundaries of blocks and buffers, reached with every kind of draw.
        for n in (1, 2, 3, 4, 5, 311, 312, 313, 622, 623, 624, 625, 626, 1247, 1248, 1249, 1873):
            for what in ("raw", "u32", "u64", "double"):
                yield seeded(name, 11, [["raw", n], [what, 3], ["state"]])
        yield seeded(name, 5, [["u32", 700], ["state"], ["u64", 350], ["state"], ["double", 350], ["state"]])

        for j in (0, 1, 2, 3, -1, -5):
            yield seeded(name, 21, [["u32", 3], ["jumped", str(j)], ["state"], *mixed])
        for before in (1, 2, 100, 226, 227, 228, 623, 624, 625, 1000):
            yield seeded(name, 22, [["raw", before], ["jumped", "1"], ["state"], ["raw", 3], ["jumped", "2"], ["state"], ["raw", 3]])
        yield seeded(name, 23, [["jumped", str(2**63)], ["raw", 1], ["jumped", str(-(2**64))], ["raw", 1]] if name == "MT19937"
                     else [["jumped", str(2**63)], ["raw", 1], ["jumped", str(2**64 + 1)], ["raw", 1],
                           ["jumped", str(2**128 + 1)], ["raw", 1], ["jumped", str(-(2**130) + 3)], ["raw", 1]])

        steps = [0, 1, 2, 3, 4, 5, 63, 64, 1000, 2**32, 2**64 - 1, 2**64, 2**64 + 1, 2**127, 2**128 - 1, 2**128, 2**128 + 5,
                 2**192 + 1, 2**256 - 1, 2**256, 2**256 + 9, 2**300 + 1, -1, -2, -(2**64), -(2**128) - 1, -(2**300) - 1,
                 -0x9E3779B97F4A7C150000000000000000, sum(2**i for i in (96, 64, 32, 16, 8, 4, 2, 1)), big(120), big(250), -big(255)]
        for d in steps if name not in ("MT19937", "SFC64") else steps[:2]:
            yield seeded(name, 31, [["u32", 1], ["advance", str(d)], ["state"], ["u32", 1], ["raw", 5], ["advance", str(-d)], ["state"], ["raw", 1]])

        for other in CLASSES:
            if other != name:
                yield seeded(name, 1, [["foreign", other], ["raw", 1]])

    for name in ("PCG64", "PCG64DXSM"):
        yield seeded(name, 38219308213743, [["state"], ["advance", str(sum(2**i for i in (96, 64, 32, 16, 8, 4, 2, 1)))], ["state"]])
        for s in ({"state": "0", "inc": "0"}, {"state": str(2**128 - 1), "inc": str(2**128 - 1)}, {"inc": "2"},
                  {"has_uint32": 1, "uinteger": 7}, {"has_uint32": 5, "uinteger": 2**32 - 1}, {"has_uint32": 0, "uinteger": 9},
                  {"has_uint32": -1, "uinteger": 3}):
            yield seeded(name, 8, [["set", s], ["state"], *mixed])
    for s in ({"state": ["1", "2", "3", str(2**64 - 1)]}, {"state": ["0", "0", "0", "0"]}, {"has_uint32": 3, "uinteger": 4},
              {"state": ["9957867060933711493", "532597980065565856", "14769588338631205282", "13"]}):
        yield seeded("SFC64", 8, [["set", s], ["state"], *mixed])
    top = str(2**64 - 1)
    for s in ({"counter": [top, "0", "0", "0"]}, {"counter": [top, top, "0", "0"]}, {"counter": [top, top, top, "4"]},
              {"counter": [top] * 4}, {"key": [top, top]}, {"buffer": ["1", "2", "3", "4"], "buffer_pos": 0},
              {"buffer": ["1", "2", "3", "4"], "buffer_pos": 3}, {"buffer_pos": 7}, {"has_uint32": 2, "uinteger": 12}):
        yield seeded("Philox", 8, [["set", s], ["state"], *mixed, ["advance", str(2**64 - 1)], ["state"], ["raw", 5]])
    for pos in (0, 1, 226, 227, 396, 622, 623, 624):
        yield seeded("MT19937", 8, [["raw", 700], ["set", {"pos": str(pos)}], ["state"], *mixed, ["set", {"pos": str(pos)}],
                                    ["jumped", "1"], ["state"], ["raw", 2]])

    for seed in [0, 1, 2, 5, 123456789, 2**31, 2**32 - 1, -1, 2**32, 2**70, [], [0], [5], [1, 2, 3], [2**32 - 1] * 3, [-1], [1, 2**32],
                 list(range(623)), list(range(624)), list(range(625)), list(range(2000)), [2**63 - 1], [-(2**63)]]:
        yield run("MT19937", lambda: MT19937(1), "1", [["legacy", enc(seed)], ["state"], ["raw", 3], ["double", 330], ["spawn", 1], ["jumped", "1"], ["state"]])

    wide = [None, 0, 1, 2**64, 2**127 + 5, 2**128 - 1, 2**128, 2**200 + 1, 2**256 - 1, 2**256, -1, big(255)]
    words = [[1, 2], [top, 0], [1], [], [1, 2, 3, 4], [top] * 4, [1, 2, 3, 4, 5]]
    pairs = [(None, c, 7) for c in wide[1:] + words] + [(None, 7, k) for k in wide[1:] + words]
    pairs += [(None, c, None) for c in ()] + [(3, 5, None), (3, -1, None), (3, 5, 6), (3, -1, -1), (-1, 5, None), (-1, 5, 6), (3, None, 6), (3, [1, 2, 3, 4], None)]
    pairs += [(None, None, 5), (None, -1, -1), (None, [1], [1])]
    for seed, counter, key in pairs:
        dec = lambda v: np.array([int(x) for x in v], "u8") if isinstance(v, list) else v

        def philox():
            p = Philox(seed, counter=dec(counter), key=dec(key))
            return {"seeded": p.seed_seq is not None, "state": enc_state(p.state), "raw": raw(p.random_raw(6)),
                    "spawn": attempt(lambda: len(p.spawn(1))), "spawn_negative": attempt(lambda: p.spawn(-1))}

        show = lambda v: [str(x) for x in v] if isinstance(v, list) else enc(v)
        yield {"kind": "philox", "seed": enc(seed), "counter": show(counter), "key": show(key), "result": attempt(philox)}

    yield {"kind": "benchmark", "result": attempt(lambda: PCG64(1)._benchmark(1, "int32"))}
    from numpy.random._pickle import __bit_generator_ctor as by_name

    yield {"kind": "by_name", "result": attempt(lambda: by_name("foo"))}


golden.write_records("random", "bitgen_seeding", seed_records())
golden.write_records("random", "bitgen_streams", stream_records())
