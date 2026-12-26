"""Golden cases for generalized ufuncs, mostly those of NumPy's own tests, and for a ufunc that
changes its first operand."""

import itertools

from golden import *  # must come before numpy
import numpy as np
from numpy._core import _operand_flag_tests, _umath_tests
from numpy.linalg import _umath_linalg

g = Golden("core", "ufunc_gufunc", duplicates="skip")
rng = g.rng
UFUNCS = {
    name: getattr(_umath_tests, name)
    for name in ["inner1d", "innerwt", "matrix_multiply", "matmul", "cross1d", "euclidean_pdist", "cumsum",
                 "conv1d_full", "always_error", "always_error_gufunc"]
}
UFUNCS["inplace_add"] = _operand_flag_tests.inplace_add
# Two outputs with core dimensions. The kernel of the port knows multiples of the identity only.
UFUNCS["eigh_lo"] = _umath_linalg.eigh_lo
SIGNATURES = {
    "inner1d": ("i,i", ""), "innerwt": ("i,i,i", ""), "matrix_multiply": ("mn,np", "mp"), "matmul": ("mn,np", "mp"),
    "cross1d": ("3,3", "3"), "euclidean_pdist": ("nd", "q"), "cumsum": ("i", "i"), "conv1d_full": ("m,n", "p"),
}


def call(op, *args, mutates=("out",), **kwargs):
    if kwargs.get("out") is None:
        mutates = tuple(m for m in mutates if m != "out")
    g.case(op, UFUNCS[op], *args, mutates=mutates, **kwargs)


def layout(shape, dtype, whole=False):
    """Small numbers in one of many layouts."""
    shape = tuple(shape)
    steps = [int(s) for s in rng.choice([1, 1, 1, 2, -1, -2], len(shape))] if rng.random() < 0.6 else [1] * len(shape)
    perm = rng.permutation(len(shape)) if rng.random() < 0.5 else np.arange(len(shape))
    full = tuple(shape[i] * abs(steps[i]) for i in perm)
    root = rng.integers(0, 9, full).astype(dtype, order=str(rng.choice(["C", "F"])))
    a = root.transpose(np.argsort(perm).tolist())
    return a[(*(slice(None, None, s) for s in steps), ...)]


def random_call(op):
    ins, outs = SIGNATURES[op]
    sizes = {c: int(rng.choice([0, 1, 2, 3, 4], p=[0.06, 0.14, 0.3, 0.3, 0.2])) for c in "imnpd"} | {"3": 3}
    if op == "euclidean_pdist":
        sizes["n"] = max(sizes["n"], 1)
    if op == "conv1d_full":
        sizes["m"] = max(sizes["m"], 1)
        sizes["p"] = sizes["m"] + sizes["n"] - 1
    sizes["q"] = sizes["n"] * (sizes["n"] - 1) // 2
    loop = [int(n) for n in rng.choice([1, 2, 3, 0], int(rng.integers(0, 4)), p=[0.2, 0.4, 0.37, 0.03])]
    dtypes = {"euclidean_pdist": "fd", "conv1d_full": "dld", "matrix_multiply": "lfd"}.get(op, "ldd")
    main = str(rng.choice(list(dtypes)))
    args, axes = [], []
    missing = {c for c in "mp" if op == "matmul" and rng.random() < 0.25}
    ndims = []

    def operand(core, loop, dtype):
        core = [c for c in core if c not in missing]
        shape = list(loop) + [sizes[c] for c in core]
        ndim = len(shape)
        where = list(range(len(loop), ndim))
        if remap:
            where = [int(a) for a in rng.permutation(ndim)[: len(core)]]
            rest = [a for a in range(ndim) if a not in where]
            moved = [0] * ndim
            for a, n in zip(rest + where, shape):
                moved[a] = n
            shape = moved
        axes.append(tuple(a - ndim * int(rng.integers(0, 2)) for a in where))
        return shape

    remap = rng.random() < 0.3
    for core in ins.split(","):
        own = [n if rng.random() < 0.85 else 1 for n in loop]
        own = own[int(rng.integers(0, len(own) + 1)) if rng.random() < 0.3 else 0 :]
        dtype = main if rng.random() < 0.8 else str(rng.choice(["b", "i", "f", ">f8"]))
        args.append(layout(operand(core, own, dtype), dtype))
    loop = np.broadcast_shapes(*[
        tuple(n for i, n in enumerate(a.shape) if i not in {x % a.ndim for x in ax}) for a, ax in zip(args, axes)
    ])
    kwargs = {}
    shape = operand(outs, loop, main)
    if rng.random() < 0.45 or op == "euclidean_pdist":
        kwargs["out"] = layout(shape, str(rng.choice(["d", "d", "f", ">f8", "l", "D"])))
        if rng.random() < 0.05 and op != "euclidean_pdist":  # which trusts the size
            kwargs["out"] = np.zeros((2, *kwargs["out"].shape))
    if remap:
        kwargs["axes"] = axes
        if not outs and rng.random() < 0.5:
            kwargs["axes"] = axes[: len(args)]
    if rng.random() < 0.3:
        kwargs["order"] = str(rng.choice(["C", "F", "A", "K"]))
    if rng.random() < 0.2:
        kwargs["casting"] = str(rng.choice(["safe", "unsafe", "no", "equiv"]))
    if rng.random() < 0.15:
        kwargs["dtype"] = np.dtype(str(rng.choice(["d", "f", "l"])))
    call(op, *args, **kwargs)


for i in range(2400):
    random_call(list(SIGNATURES)[i % len(SIGNATURES)])

# --- axis and keepdims -----------------------------------------------------------------------

a, b, w = (rng.integers(0, 9, s).astype("d") for s in [(2, 3, 4), (2, 3, 4), (2, 3, 4)])
i3 = rng.integers(0, 9, (3, 3, 3))
AXIS = [None, 0, 1, 2, -1, -3, 3, -4]
for op, args in {"inner1d": (a, b), "innerwt": (a, b, w), "cumsum": (a,), "cross1d": (i3, i3), "matmul": (i3, i3),
                 "conv1d_full": (a, b), "euclidean_pdist": (a,), "always_error_gufunc": (a, a[0, 0])}.items():
    for axis in AXIS:
        kwargs = {} if axis is None else {"axis": axis}
        for keepdims in [None, True, False]:
            if keepdims is not None:
                kwargs["keepdims"] = keepdims
            call(op, *args, **kwargs)
            call(op, *args[:-1], args[-1][0], **kwargs)
for shape in [(2, 4), (2, 1, 4), (1, 2, 1, 4), (2, 4, 1), (2, 3, 4), (1, 4), ()]:
    for kwargs in [{}, {"keepdims": True}, {"axis": 1}, {"axis": 1, "keepdims": True}, {"axis": 0, "keepdims": True},
                   {"axes": [1, 1], "keepdims": True}, {"axes": [1, 1, 1], "keepdims": True},
                   {"axes": [1, 1, 0], "keepdims": True}, {"axes": [0, 1, (2,)], "keepdims": True},
                   {"axes": [1, 1, ()]}, {"axes": [1, 1]}]:
        call("inner1d", a, b, out=np.zeros(shape), **kwargs)
        call("inner1d", a, b, **kwargs)
call("inner1d", a, b, axis=0, axes=[0, 0])
call("inner1d", a, b, order="F", keepdims=True, axis=0)
call("inner1d", a, b, where=np.array(True))
call("inner1d", a)
call("cumsum", a, a[0], a)

for axes in [[], [0], [0, 0], [0, 0, ()], [0, 0, 0], [0, 0, (0,)], [(0,), (0,)], [(0, 1), 0], [None, 0], [3, 0], [0, -4],
             [(0,), (5,)], [0, 0, (), 0], [-1, (-2,)], [(), 0]]:
    call("inner1d", a, b, axes=axes)
    call("inner1d", a, b[0], axes=axes)
for axes in [[(0, 1), (0, 1), (0, 1)], [(0, 1), (0, 1)], [(-1, -2), (0, 1), (2, 0)], [(0, 0), (0, 1), (0, 1)],
             [(0, 1), (0, -3), (0, 1)], [(0, 1), 0, (0, 1)], [(0, 1), None, (0, 1)], [(0, 1), (0, 1), 1],
             [(0, 1), (0, 1), (0, 3)], [(0, 1, 2), (0, 1), (0, 1)], [(0, 1), (0, 1), ()], [(0,), (0,), ()],
             [(1, 0), (2, 0), (0, 2)]]:
    call("matrix_multiply", i3, i3, axes=axes)
    call("matmul", i3, i3, axes=axes)
for axes in [[(0,), (0, 1), (0,)], [0, (0, 1), 0], [(-1,), (-2, -1), (-1,)], [(0,), (0,), ()], [1, (0, 1), 1]]:
    call("matmul", i3[0], i3, axes=axes)
    call("matmul", i3[0, 0], i3, axes=axes)
    call("matmul", i3[0, 0], i3[0, 0], axes=axes)

# --- shapes of core dimensions ---------------------------------------------------------------

SHAPES = [(), (1,), (3,), (4,), (0,), (3, 4), (4, 3), (3, 1), (1, 3), (2, 3, 4), (0, 3), (3, 0), (2, 1, 3)]
for op in ["inner1d", "matrix_multiply", "matmul", "cross1d", "conv1d_full"]:
    for s, t in itertools.product(SHAPES, repeat=2):
        call(op, np.ones(s), np.ones(t))
    for out in SHAPES:
        call(op, np.ones((3, 3)), np.ones(3), out=np.zeros(out))
        call(op, np.ones(3), np.ones((3, 3)), out=np.zeros(out))
        call(op, np.ones((4, 3)), np.ones((3, 3)), out=np.zeros(out))
call("euclidean_pdist", a[0])
for n in range(6):
    call("euclidean_pdist", a[0], out=np.zeros(n) if n == 3 else np.zeros((n, 3)))
call("matmul", 2.0, np.ones(3))
call("inner1d", 2.0, 3)
call("inner1d", np.ones(3), 3)
call("inner1d", np.ones((1,) * 64), np.ones((2,) + (1,) * 63))
call("cumsum", np.ones((1,) * 64))
call("matrix_multiply", np.ones((1,) * 64), np.ones((1, 1)))
call("eigh_lo", np.ones((1,) * 64))

# --- two outputs ---------------------------------------------------------------------------------

for loop in [(), (2,), (2, 3), (1, 2), (0, 2), (3, 1, 2)]:
    for n in [0, 1, 2, 3]:
        scale = 2.0 ** rng.integers(0, 4, (*loop, 1, 1))
        m = scale * np.eye(n)
        for order in "CFAK":
            call("eigh_lo", m, order=order)
            call("eigh_lo", np.asfortranarray(m), order=order)
        call("eigh_lo", m.astype("f"), out=(np.zeros((*loop, n)), None))
        call("eigh_lo", m, out=(None, np.zeros((*loop, n, n), "f")), casting="unsafe")
        if loop:
            call("eigh_lo", np.moveaxis(m, (-2, -1), (0, 1)), axes=[(0, 1), -1, (0, 1)])
            call("eigh_lo", np.moveaxis(m, -1, 0), axes=[(-1, 0), 0, (0, -1)])
call("eigh_lo", np.eye(2), out=(np.zeros(3), None))
call("eigh_lo", np.eye(2), out=(np.zeros(2), np.zeros((3, 2))))
call("eigh_lo", np.eye(2), keepdims=True)
call("eigh_lo", np.eye(2), axes=[(0, 1)])

# --- operands in the same memory -----------------------------------------------------------------

for dtype in ["d", "l", "f"]:
    x = rng.integers(0, 9, (4, 4)).astype(dtype)
    for out in [x, x.T, x[::-1], x[:, ::-1]]:
        call("cumsum", x, out=out, casting="unsafe", mutates=("out",))
        call("cumsum", x, out=out, axis=0, casting="unsafe", mutates=("out",))
        call("matrix_multiply", x, x, out=out, casting="unsafe")
        call("matrix_multiply", x, x.T.copy(), out=out, casting="unsafe")
    call("cumsum", x[1:], out=x[:-1], casting="unsafe")
    call("cumsum", x[:-1], out=x[1:], casting="unsafe")
    call("inner1d", x, x, out=x[0], casting="unsafe")
    call("inner1d", x, x[1], out=x[:, 1], casting="unsafe")
    call("inner1d", x, x, out=x[:1], axis=0, keepdims=True, casting="unsafe")
    call("cross1d", x[:, :3], x[::-1, 1:], out=x[:, 1:], casting="unsafe")
big = np.array([[1e200, 1e300], [1.0, 2.0]])
call("inner1d", big, big)
call("inner1d", big, big, out=np.zeros(2, "f"), casting="unsafe")
call("inner1d", big, big, out=big[0])
call("matrix_multiply", big, big, dtype=np.dtype("f"), casting="unsafe")
call("inner1d", np.array(["1", "x"]), np.ones(2), dtype=np.dtype("d"), casting="unsafe")
for v in [np.ones(3), np.ones((2, 3)), np.ones((2, 0)), np.ones((0, 2))]:
    call("always_error", v, v)
    call("always_error_gufunc", v, v[..., 0] if v.shape[-1] else np.ones(2))
    call("always_error_gufunc", v, 1.0, out=np.ones(v.shape[:-1], "f"))
for args in [(np.ones(3, "D"), np.ones(3)), (np.ones(3, "M8[s]"), np.ones(3)), (np.array(["a"]), np.array(["b"]))]:
    call("inner1d", *args)
    call("inner1d", *args, casting="unsafe")

# --- a loop that changes its first operand ---------------------------------------------------------

for i in range(200):
    shape = [int(n) for n in rng.choice([1, 2, 3], int(rng.integers(0, 4)))]
    x = layout(shape, str(rng.choice(["l", "l", "l", "i", "b", ">i8"])))
    other = [n if rng.random() < 0.7 else 1 for n in shape][int(rng.integers(0, len(shape) + 1)) :]
    if rng.random() < 0.3:
        other = [int(n) for n in rng.choice([1, 2, 3], int(rng.integers(0, 4)))]
    call("inplace_add", x, layout(other, str(rng.choice(["l", "l", "i"]))), mutates=(0,))
x = np.arange(16).reshape(4, 4)
call("inplace_add", x[:-1, :-1], np.arange(9).reshape(3, 3), mutates=(0,))
call("inplace_add", x, x, mutates=(0, 1))
call("inplace_add", x, x.T, mutates=(0, 1))
call("inplace_add", x[1:], x[:-1], mutates=(0, 1))
call("inplace_add", x[0], x, mutates=(0, 1))
call("inplace_add", np.array(0), 3, mutates=(0,))
call("inplace_add", np.array(0), np.array([3, 4]), mutates=(0,))
call("inplace_add", np.zeros(3), 1, mutates=(0,))
call("inplace_add", np.zeros(3), 1, axis=0, mutates=(0,))
for mask in (np.array([True, False, True]), np.zeros((0, 3), "?")):
    call("inplace_add", np.arange(3), 2, where=mask, mutates=(0,))
g.save()

# --- products of matrices, whose outputs are copied if they overlap any input -------------------

g = Golden("core", "ufunc_matmul", duplicates="skip")
rng = g.rng


CASES = {
    "matmul": [
        lambda x, out: ((x, x), {"out": out}),
        lambda x, out: ((x, x.T), {"out": out}),
        lambda x, out: ((x, np.arange(4).astype(x.dtype)), {"out": out[1]}),
        lambda x, out: ((x[:3], x[:, :3]), {"out": out[1:, 1:]}),
        lambda x, out: ((x, x), {"axes": [(1, 0), (0, 1), (1, 0)]}),
        lambda x, out: ((x, x), {"dtype": np.dtype("D")}),
    ],
    "matvec": [lambda x, out: ((x, x[0]), {"out": out[0]})],
    "vecmat": [lambda x, out: ((x[:, 1], x), {"out": out[:, 1]})],
    "vecdot": [
        lambda x, out: ((x, x), {"out": out[1]}),
        lambda x, out: ((x, x), {"out": out[:, 1], "axis": 0}),
    ],
}
for name, dtype, order in itertools.product(CASES, "ldfF", "CF"):
    for make in CASES[name]:
        for view in (lambda x: x, lambda x: x.T, lambda x: x[::-1], lambda x: x[:, ::-1]):
            x = np.asarray(rng.integers(0, 9, (4, 4)).astype(dtype), order=order)
            args, kwargs = make(x, view(x))
            g.case(name, getattr(np, name), *args, mutates=("out",) if "out" in kwargs else (), **kwargs)
g.save()
