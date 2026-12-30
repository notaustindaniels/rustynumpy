"""Exercise an installed distribution outside the source tree, without NumPy."""

import sys
import warnings
from importlib.metadata import version

import rustynumpy as np
from rustynumpy import _rust
from rustynumpy._core import _simd

expected = sys.argv[1]
assert version("rustynumpy") == np.__rustynumpy_version__ == expected
assert np.__version__ == "2.5.3"
assert _rust.__file__.endswith((".so", ".pyd"))
assert "numpy" not in sys.modules

# Check the compiled SIMD interface and public dispatch paths on every
# interpreter in the wheel matrix, without a reference package on sys.path.
assert _simd.targets["baseline"] is _simd.baseline
for target in _simd.targets.values():
    if target is not None:
        lanes = target.nlanes_u32
        vec = target.add_u32(target.load_u32(range(lanes)), target.setall_u32(2))
        assert list(vec) == list(range(2, lanes + 2))
info = np.lib.introspect.opt_func_info("^add$", "^float64$")
addition = info["add"]["ddd"]
assert addition["current"] in addition["available"]
values = ["short", "a" * 16, "b" * 255, "c" * 256]
strings = np.array(values, dtype="T")
reverse = strings[::-1].copy()
strings[1] = "longer" * 100
assert reverse.tolist() == values[::-1]
assert "numpy" not in sys.modules

# The example in docs/PYTHON.md.
a = np.array([[2.0, 4.0], [4.0, 8.0], [6.0, 12.0]])
centered = a - a.mean(axis=0)
assert (centered.T @ centered).tolist() == [[8.0, 16.0], [16.0, 32.0]]
assert np.allclose(np.fft.ifft(np.fft.fft(a)), a)
assert np.random.default_rng(123).multivariate_normal([0, 0], np.eye(2), 3).shape == (3, 2)

# Optimized complex reciprocals used to raise a false divide on Apple Silicon.
for dtype in (np.complex64, np.complex128):
    singular = np.array([[1, 2], [2, 4]], dtype=dtype)
    with warnings.catch_warnings(), np.errstate(divide="raise", invalid="ignore"):
        warnings.simplefilter("error")
        assert np.linalg.det(singular) == 0
        assert np.isnan(np.linalg._umath_linalg.inv(singular)).all()
        assert np.isnan(np.linalg._umath_linalg.solve1(singular, np.ones(2, dtype=dtype))).all()
    try:
        np.linalg.inv(singular)
    except np.linalg.LinAlgError as error:
        assert str(error) == "Singular matrix"
    else:
        raise AssertionError("Expected a singular matrix error")
print(f"rustynumpy {expected} on {sys.version.split()[0]} from {_rust.__file__}")
