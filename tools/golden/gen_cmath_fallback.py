"""Golden records for `cmath::fallback` of `crates/math` (package K-cmath).

Where the C library lacks a complex function, or has a bad one, NumPy uses its own version.
No build for Linux with glibc contains those, so this script compiles them from NumPy's
source with every `HAVE_C...` undefined: point NUMPY_SOURCE at the `numpy` directory of the
source of NumPy 2.5.3. Needs gcc and the headers of Python.

The special and random arguments are those of `gen_math.py`; the results are stored as CRC-32
of blocks of 256 elements.
"""

import ctypes
import pathlib
import runpy
import subprocess
import sysconfig
import tempfile

import gen_math
import golden  # must come before numpy
import numpy as np

UNARY = ["cexp", "clog", "csqrt", "ccos", "csin", "ctan", "ccosh", "csinh", "ctanh",
         "cacos", "casin", "catan", "cacosh", "casinh", "catanh"]  # fmt: skip

# Takes the place of `npy_config.h`: no complex function is available.
CONFIG = """
#define NUMPY_CORE_SRC_COMMON_NPY_CONFIG_H_
#include <Python.h>
#include "numpy/npy_math.h"
#include "numpy/npy_os.h"
#define HAVE_LDOUBLE_INTEL_EXTENDED_16_BYTES_LE 1
"""

DRIVER = """
#include <fenv.h>
static unsigned char errors(void)
{
    int f = fetestexcept(FE_ALL_EXCEPT);
    return (f & FE_DIVBYZERO ? 1 : 0) | (f & FE_OVERFLOW ? 2 : 0)
         | (f & FE_UNDERFLOW ? 4 : 0) | (f & FE_INVALID ? 8 : 0);
}
"""
DRIVER_UNARY = """
void run_{name}(long n, const {t} *x, const {t} *y, {t} *out, unsigned char *flags)
{{
    for (long i = 0; i < n; i++) {{
        feclearexcept(FE_ALL_EXCEPT);
        out[i] = npy_{name}({args});
        flags[i] = errors();
    }}
}}
"""


def build(directory):
    """The library with NumPy's own versions of all functions."""
    core = pathlib.Path(golden.os.environ["NUMPY_SOURCE"]) / "_core"
    template = runpy.run_path(str(core.parent / "_build_utils" / "conv_template.py"))
    source = (core / "src" / "npymath" / "npy_math_complex.c.src").read_text()
    source = CONFIG + template["process_str"](source) + DRIVER
    for name in [*UNARY, "cpow"]:
        args = "x[i], y[i]" if name == "cpow" else "x[i]"
        source += DRIVER_UNARY.format(name=name, t="npy_cdouble", args=args)
        source += DRIVER_UNARY.format(name=name + "f", t="npy_cfloat", args=args)
    (directory / "fallback.c").write_text(source)
    library = directory / "fallback.so"
    include = pathlib.Path(np.get_include())
    # Without vector instructions, whose unused lanes can raise errors.
    subprocess.run(
        ["gcc", "-O2", "-fno-tree-vectorize", "-ffp-contract=off", "-w",
         "-shared", "-fPIC", f"-I{include}", f"-I{core / 'src' / 'npymath'}",
         f"-I{core / 'src' / 'common'}", f"-I{sysconfig.get_path('include')}",
         str(directory / "fallback.c"), str(include.parent / "lib" / "libnpymath.a"), "-lm",
         "-Wl,-Bsymbolic", "-o", str(library)], check=True)  # fmt: skip
    return ctypes.CDLL(str(library))


def call(library, name, x, y=None):
    f = library["run_" + name + ("f" if x.dtype == np.complex64 else "")]
    y = x if y is None else y
    out, flags = np.empty_like(x), np.empty(len(x), np.uint8)
    pointers = [ctypes.c_void_p(a.ctypes.data) for a in (x, y, out, flags)]
    f(ctypes.c_long(len(x)), *pointers)
    return gen_math.quiet(out), flags


def raw_input(record, key, t):
    return np.frombuffer(golden.base64.b64decode(record[key].split(":")[1]), t).copy()


def edges(real):
    """All pairs of numbers close to the limits between the branches of the functions."""
    info = np.finfo(real)
    limits = np.array([
        # The hyperbolic functions and the exponential.
        9, 11, 22, np.log(info.max), 710.47586007394386, 192.69492, 1454.9159319953251,
        # `cacos`, `casinh` and `catanh`.
        1 / info.eps, np.sqrt(6 * info.eps) / 4, np.sqrt(3 * info.eps) / 2, info.eps,
        info.eps / 128, info.eps**2 / 128, 1, 0.6417, 10, 4 * np.sqrt(info.tiny),
        np.sqrt(info.tiny), np.sqrt(info.max) / 4,
        2.0 ** (info.maxexp // 2 - (info.nmant + 1) // 2 - 1), info.max / np.e,
        # `clog` and `csqrt`.
        0.71, 1.73, info.max / 4, info.max / 2, info.max / (1 + np.sqrt(2)), info.tiny,
    ])  # fmt: skip
    x = np.concatenate([limits * (1 - 1e-4), limits, limits * (1 + 1e-4)]).astype(real)
    x, y = gen_math.pairs(x)
    sign = np.random.default_rng(20250104).choice(np.array([-1, 1], real), (2, len(x)))
    return x * sign[0], y * sign[1]


def records(library, t, n):
    base = {r["op"]: r for r in gen_math.complex_records(t, n) if r["op"].startswith("input")}
    x = raw_input(base["input"], "x", t)
    a, b = (raw_input(base["input2"], key, t) for key in "xy")
    r = x.real.dtype.str[1:]
    inputs = {"numpy": ((x,), (a, b))}
    for kind in ("bits", "near", "coarse"):
        c = [gen_math.bulk(r, kind, 61 + i, 4096) for i in range(4)]
        z, w = gen_math.zip_complex(*c[:2]), gen_math.zip_complex(*c[2:])
        inputs[kind] = ((z,), (z, w))
    z = gen_math.zip_complex(*edges(x.real.dtype))
    inputs["edges"] = ((z,), (z, z[::-1].copy()))
    yield {"op": "input", "x": golden.raw(z)}
    for kind, (one, two) in inputs.items():
        for name in [*UNARY, "cpow"]:
            out, flags = call(library, name, *(two if name == "cpow" else one))
            yield {"op": name, "kind": kind, "t": x.dtype.name, "crc": gen_math.digest(out),
                   "flags": gen_math.digest(flags)}  # fmt: skip


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        library = build(pathlib.Path(directory))
        golden.write_records("math", "cmath_fallback_c8", records(library, np.complex64, 1500))
        golden.write_records("math", "cmath_fallback_c16", records(library, np.complex128, 900))
