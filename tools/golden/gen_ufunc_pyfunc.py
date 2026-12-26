"""Golden cases for `frompyfunc`. Nested tuples show the order of the calls."""

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "ufunc_pyfunc", duplicates="skip")
rng = g.rng


def pair(a, b):
    return a, b


def swap(a, b):
    return b, a


def no_nines(a, b):
    if b == 9:
        raise ValueError("nine")
    return (a, b)


FUNCTIONS = {
    "pair": (pair, 2, 1),
    "swap": (swap, 2, 2),
    "triple": (pair, 2, 3),  # which stops at once
    "nothing": (lambda a: None, 1, 0),
    "something": (lambda a: a, 1, 0),
    "wrap": (lambda a: (a,), 1, 1),
    "constant": (lambda: 7, 0, 1),
    "no_nines": (no_nines, 2, 1),
}
IDENTITIES = {"": {}, " unordered": {"identity": None}, " start": {"identity": "start"}, " zero": {"identity": 0}}


def call(op, *args, **kwargs):
    """`op` is "function[ identity][.method]"."""
    text, _, method = op.partition(".")
    name, space, identity = text.partition(" ")
    ufunc = np.frompyfunc(*FUNCTIONS[name], **IDENTITIES[space + identity])
    mutates = ("out",) if kwargs.get("out") is not None else ()
    g.case(op, getattr(ufunc, method) if method else ufunc, *args, mutates=mutates, **kwargs)


def objects(shape):
    """Different numbers, in some layout."""
    n = int(np.prod(shape))
    a = np.empty(n, "O")
    a[:] = [int(i) for i in rng.permutation(n) + 10]
    a = a.reshape(shape, order=str(rng.choice(["C", "F"])))
    if a.ndim > 1 and rng.random() < 0.4:
        a = a.T
    if a.ndim and rng.random() < 0.3:
        a = a[::-1]
    return a


for name in FUNCTIONS:
    g.case("properties", lambda n: (lambda u: (u.__name__, u.nin, u.nout, u.types, u.signature))(np.frompyfunc(*FUNCTIONS[n])), name)
for name in IDENTITIES:
    g.case("identity", lambda n: np.frompyfunc(pair, 2, 1, **IDENTITIES[n]).identity, name)
for nin, nout in [(64, 0), (0, 64), (40, 30), (64, 1), (1, 64), (0, 0), (0, 1)]:
    g.case("sizes", lambda i, o: np.frompyfunc(pair, i, o).nargs, nin, nout)

for shape in [(), (3,), (2, 3), (0,), (2, 3, 2)]:
    x = objects(shape)
    call("wrap", x)
    call("nothing", x)
    call("something", x)
    call("swap", x, x)
    call("triple", x, x)
    call("pair", x, objects((1,)))
    call("pair", x, objects((2, 1, 1)))
    call("pair", x, x, out=x.copy())
    call("pair", x, objects(shape), where=np.asarray(rng.integers(0, 2, shape) > 0), out=objects(shape))
call("constant")
call("constant", out=np.array(None))
call("pair", np.array([None, "a", 2.5, 3j, True, (1, 2)], "O"), np.array(["x"], "O"))
nine = np.array([1, 2, 9, 4], "O")
call("no_nines", nine, nine)
call("no_nines", nine, nine, out=np.array([0, 0, 0, 0], "O"))
call("no_nines.reduce", nine)
call("no_nines.reduce", nine, out=np.array(0, "O"))
call("no_nines.accumulate", nine)
call("no_nines.accumulate", nine, out=nine.copy())
call("no_nines.reduceat", nine, np.array([0, 1, 2]))
call("triple.reduce", nine)
call("wrap.reduce", nine)
call("swap.outer", nine, nine)

for i in range(420):
    shape = [int(n) for n in rng.choice([1, 2, 3, 0], int(rng.integers(0, 4)), p=[0.2, 0.35, 0.35, 0.1])]
    x = objects(shape)
    op = "pair" + str(rng.choice(list(IDENTITIES)))
    axis = int(rng.integers(0, max(x.ndim, 1)))
    kind = i % 3
    if kind < 2:
        kwargs = {"axis": [axis, None, tuple(range(axis))][rng.integers(0, 3)], "keepdims": bool(rng.integers(0, 2))}
        if rng.random() < 0.4:
            kwargs["initial"] = [None, 5, "s"][rng.integers(0, 3)]
        if rng.random() < 0.3:
            kwargs["where"] = np.asarray(rng.integers(0, 3, x.shape) > 0)
        if rng.random() < 0.2:
            kwargs["out"] = objects(np.shape(np.sum(np.ones(x.shape), axis=kwargs["axis"], keepdims=kwargs["keepdims"])) if x.ndim else ())
        call(op + ".reduce", x, **kwargs)
    elif x.ndim:
        kwargs = {"axis": axis}
        if rng.random() < 0.3:
            kwargs["out"] = objects(x.shape) if rng.random() < 0.5 else x
        call(op + ".accumulate", x, **kwargs)
        n = x.shape[axis]
        index = rng.integers(0, n, int(rng.integers(0, 4))) if n else np.zeros(0, "l")
        call(op + ".reduceat", x, index, axis=axis)
        if i % 9 == 2:
            call(op + ".outer", x, objects((2,)))
g.save()

g = Golden("core", "ufunc_pyfunc_casts", duplicates="skip")
rng = g.rng
for dtype in "?bldfD":
    x = np.arange(4).astype(dtype)
    call("wrap", x)
    call("pair", x, 3)
    call("pair", 2.5, x)
    call("pair.reduce", x, keepdims=True)
    call("pair.reduce", x, initial=7, keepdims=True)
    call("pair.accumulate", x)
    call("pair.reduceat", x, np.array([0, 2, 1]))
    call("pair.outer", x, 1)
    call("wrap", x, out=np.zeros(4, dtype), casting="unsafe")
    call("something", x)
    call("pair", x, x, dtype=np.dtype(dtype))
g.save()

# Reductions of objects with ufuncs that are not made from functions: the identity is only used
# for reductions without elements.
g = Golden("core", "ufunc_reduce_objects", duplicates="skip")
rng = g.rng


def method(op, *args, **kwargs):
    name, _, method = op.partition(".")
    mutates = ("out",) if kwargs.get("out") is not None else ()
    g.case(op, getattr(getattr(np, name), method), *args, mutates=mutates, **kwargs)


for i in range(260):
    shape = [int(n) for n in rng.choice([1, 2, 3, 0], int(rng.integers(0, 4)), p=[0.2, 0.35, 0.35, 0.1])]
    x = objects(shape)
    name = str(rng.choice(["add", "multiply", "subtract", "maximum", "minimum", "logical_and", "logical_or", "bitwise_and"]))
    axis = int(rng.integers(0, max(x.ndim, 1)))
    if i % 2 or not x.ndim:
        kwargs = {"axis": [axis, None, tuple(range(axis))][rng.integers(0, 3)], "keepdims": bool(rng.integers(0, 2))}
        if rng.random() < 0.3:
            kwargs["initial"] = [None, 5, 2.5][rng.integers(0, 3)]
        if rng.random() < 0.3:
            kwargs["where"] = np.asarray(rng.integers(0, 3, x.shape) > 0)
        method(name + ".reduce", x, **kwargs)
        if name in ("add", "multiply", "maximum"):
            ints = np.asarray(rng.integers(0, 9, x.shape))
            method(name + ".reduce", ints, dtype="O", **(kwargs | {"keepdims": True}))
    else:
        method(name + ".accumulate", x, axis=axis)
        n = x.shape[axis]
        method(name + ".reduceat", x, rng.integers(0, n, 3) if n else np.zeros(0, "l"), axis=axis)
g.save()
