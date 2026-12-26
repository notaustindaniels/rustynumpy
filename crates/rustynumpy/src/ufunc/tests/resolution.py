"""Writes `resolution.txt`: what `ufunc.resolve_dtypes` of NumPy 2.5.3 gives.

    python resolution.py > resolution.txt

Every ufunc gets a few random calls that work and a few that do not.
"""

import random

import numpy as np
from numpy._core import umath

assert np.__version__ == "2.5.3"
rng = random.Random(253)

NUMBERS = list("?bBhHiIlLqQefdFD")
UNITS = ["", "[Y]", "[M]", "[W]", "[D]", "[h]", "[s]", "[ms]", "[ns]", "[7s]", "[3M]", "[25us]"]
OTHERS = ["O", "S0", "S5", "U1", "U20", "V8", ">i4", ">f8", ">M8[s]", ">m8[D]", ">U3", "T"]
SCALARS = {int: "int", float: "float", complex: "complex"}

ufuncs = {
    ufunc.__name__: ufunc
    for module in (np, umath, np.strings)
    for ufunc in vars(module).values()
    if isinstance(ufunc, np.ufunc) and ufunc.nargs
}


def random_dtype(like):
    r = rng.random()
    if like is not None and r < 0.4:
        return like
    if r < 0.75:
        return np.dtype(rng.choice(NUMBERS))
    if r < 0.9:
        return np.dtype(rng.choice("mM") + "8" + rng.choice(UNITS))
    return np.dtype(rng.choice(OTHERS))


def text(dtype):
    if dtype is None:
        return "-"
    if isinstance(dtype, type) and dtype in SCALARS:
        return SCALARS[dtype]
    if dtype.char in "qQT":
        return dtype.char
    return dtype.str


def random_call(ufunc):
    dtypes = [None] * ufunc.nargs
    like = None
    for i in range(ufunc.nin):
        if rng.random() < 0.2:
            dtypes[i] = rng.choice(list(SCALARS))
        else:
            dtypes[i] = like = random_dtype(like)
    if rng.random() < 0.15:
        dtypes[-1] = random_dtype(like)
    signature = [None] * ufunc.nargs
    if rng.random() < 0.15:
        signature = [random_dtype(like) if rng.random() < 0.4 else None for _ in dtypes]
    casting = rng.choice(["same_kind"] * 6 + ["safe", "unsafe", "no", "equiv"])
    reduction = ufunc.nin == 2 and ufunc.nout == 1 and rng.random() < 0.15
    if reduction:
        if not ufunc.types or dtypes[1] in SCALARS:
            # NumPy crashes for string ufuncs.
            return random_call(ufunc)
        dtypes[0] = dtypes[2] = signature[2] = None
    return dtypes, signature, casting, reduction


def expected(ufunc, dtypes, signature, casting, reduction):
    arguments = {"casting": casting, "reduction": reduction}
    if any(signature):
        arguments["signature"] = tuple(dtype and type(dtype) for dtype in signature)
    try:
        return True, " ".join(map(text, ufunc.resolve_dtypes(tuple(dtypes), **arguments)))
    except (TypeError, ValueError) as error:
        name = type(error).__name__
        if name.startswith("_UFunc"):
            name = "UFuncTypeError"
        return False, f"{name}: {error}".replace("\n", "\\n")


def write(name, dtypes, signature, casting, reduction, result):
    print(
        name,
        ",".join(map(text, dtypes)),
        ",".join(dtype.char if dtype else "-" for dtype in signature),
        casting,
        "reduce" if reduction else "call",
        result,
        sep=";",
    )


for name, ufunc in sorted(ufuncs.items()):
    wanted = {True: 5, False: 2}
    for _ in range(2000):
        call = random_call(ufunc)
        works, result = expected(ufunc, *call)
        if not wanted[works]:
            continue
        wanted[works] -= 1
        write(name, *call, result)

# Python scalars that become strings.
for name, scalar, string in [("str_len", float, "S"), ("isalpha", int, "U")]:
    for casting in ["unsafe", "equiv"]:
        call = (scalar, None), (np.dtype(string), None), casting, False
        write(name, *call, expected(ufuncs[name], *call)[1])
