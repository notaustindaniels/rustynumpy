"""Random calls with the dtypes and ufuncs of the test modules, compared with the real NumPy."""

import os
import pathlib
import pickle
import random
import subprocess
import sys

import pytest
from conftest import np as port
from conftest import package, same


def in_fork(function):
    """The result of a function that runs in a copy of this process."""
    source, target = os.pipe()
    child = os.fork()
    if not child:
        try:
            with open(target, "wb") as file:
                pickle.dump(function(), file)
        finally:
            os._exit(0)
    os.close(target)
    with open(source, "rb") as file:
        data = file.read()
    os.waitpid(child, 0)
    return pickle.loads(data) if data else "crash"


def user_dtype_calls(np, seed, count, objects):
    """Outcomes of ufuncs, casts and assignments with operands of any two dtypes.

    Every call has a process of its own. NumPy keeps the loop of the first call with the same
    classes of operands, even if it depended on the dtype of `out`; the port does not keep these.
    """
    import numpy._core._rational_tests as m
    from shown import observe

    r = random.Random(seed)
    scaled = np.umath._get_sfloat_dtype()()
    kinds = [m.rational, m.rational, m.rational2, scaled, scaled.scaled_by(-2.0), "l", "d", "?", ">i4"]
    kinds += ["O"] * 3 * objects
    names = ["add", "subtract", "multiply", "divide", "less", "equal", "maximum", "logical_or", "hypot"]

    def array(shape, kind):
        size = 1
        for n in shape:
            size *= n
        if kind == "O":
            values = [r.choice([m.rational(1, 2), 3, 2.5]) for _ in range(size)]
        elif isinstance(kind, np.dtype):
            return np.array([float(r.randint(-4, 4)) for _ in range(size)]).view(kind).reshape(shape)
        elif kind in (m.rational, m.rational2):
            values = [m.rational(r.randint(-9, 9), r.randint(1, 9)) for _ in range(size)]
            if kind is m.rational2:
                values = [m.rational2(v) for v in values]
        else:
            values = [r.randint(-3, 3) for _ in range(size)]
        out = np.zeros(size, kind)
        for i, v in enumerate(values):
            out[i] = v
        return out.reshape(shape)

    def plain(x):
        """Scaled floats have no text of their own."""
        if isinstance(x, np.ndarray) and type(x.dtype) is type(scaled):
            return repr(x.dtype), x.shape, x.tobytes()
        return x

    results = []
    for _ in range(count):
        # Scalars have tests of their own.
        shape = tuple(r.randint(0, 3) for _ in range(r.randint(1, 2)))
        kind, other, target = (r.choice(kinds) for _ in range(3))
        a, b, out = array(shape, kind), array(shape, other), array(shape, target)
        mask = array(shape, "?")
        name = r.choice(names)
        f = getattr(np.umath, name)
        a, out = a[:: r.choice([1, -1])], out[:: r.choice([1, -1])]
        casting = r.choice(["same_kind", "unsafe"])
        index = [r.randint(-1, 1) for _ in range(r.randint(0, 3))]
        call = r.randrange(9)

        def go():
            if call == 0:
                return plain(f(a, b))
            if call == 1:
                return plain(f(a, b, out=out, casting=casting))
            if call == 2:
                return plain(f(a, b, out=out, casting=casting, where=mask))
            if call == 3:
                return plain(f.reduce(a, axis=0, keepdims=True))
            if call == 4:
                return plain(f.accumulate(a, axis=-1))
            if call == 5:
                f.at(a, index, 1)
                return plain(a)
            if call == 6:
                return plain(a.astype(out.dtype, casting=casting)), np.can_cast(a.dtype, out.dtype, casting)
            if call == 7:
                out[...] = a
                return plain(out)
            return np.promote_types(a.dtype, b.dtype)

        what = [name, call, *map(str, (a.dtype, b.dtype, out.dtype)), shape, casting, index]
        results.append((what, in_fork(lambda: observe(go))))
    return results


FRESH = """
import pickle, sys, warnings
warnings.simplefilter("ignore", DeprecationWarning)  # about forks of processes with threads
library, *args = map(eval, sys.argv[1:])
import test_testmods_random
if library == "port":
    np = test_testmods_random.port()
else:
    import numpy as np
    np.umath = np._core._multiarray_umath
pickle.dump(test_testmods_random.user_dtype_calls(np, *args), sys.stdout.buffer)
"""


@pytest.mark.parametrize("objects", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_user_dtypes(seed, objects):
    if objects and not port().can_cast("O", "l", "unsafe"):
        pytest.xfail("late: needs F-object")
    here = str(pathlib.Path(__file__).parent)
    results = []
    for library, path in ("port", [str(package().parent), here]), ("real", [here]):
        run = subprocess.run(
            [sys.executable, "-c", FRESH, repr(library), repr(seed), "300", repr(objects)],
            stdout=subprocess.PIPE,
            env=os.environ | {"PYTHONPATH": os.pathsep.join(path)},
            check=True,
        )
        results.append(pickle.loads(run.stdout))
    for ours, theirs in zip(*results, strict=True):
        assert ours == theirs


def overlapping_calls(seed, count):
    """Generalised ufuncs whose operands and output share memory at any offset."""
    import random

    import numpy._core._umath_tests as u
    from shown import observe

    r = random.Random(seed)
    results = []
    for _ in range(count):
        kind = r.choice("dfl")
        memory = np.arange(40).astype(kind)

        def view(*shape):
            size = 1
            for n in shape:
                size *= n
            start = r.randint(0, 40 - size)
            v = memory[start : start + size].reshape(shape)
            return v[::-1] if r.random() < 0.3 else v

        n, k = r.randint(1, 3), r.randint(1, 3)
        name, shapes = r.choice([
            ("inner1d", [(k, n), (k, n), (k,)]),
            ("innerwt", [(k, n), (k, n), (n,), (k,)]),
            ("matrix_multiply", [(2, n), (n, k), (2, k)]),
            ("matmul", [(2, n), (n, k), (2, k)]),
            ("cross1d", [(k, 3), (3,), (k, 3)]),
            ("cumsum", [(k, n), (k, n), (k,)]),
        ])
        *inputs, out = [view(*shape) for shape in shapes]
        given = (inputs.pop(), out) if name == "cumsum" else (out,)
        done = observe(lambda: getattr(u, name)(*inputs, out=given))
        results.append((name, kind, shapes, done, memory.tolist()))
    return results


@pytest.mark.parametrize("seed", range(4))
def test_overlapping_operands(seed):
    same(overlapping_calls, seed, 200)
