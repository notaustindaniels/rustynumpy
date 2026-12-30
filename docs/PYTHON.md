# rustynumpy

rustynumpy runs NumPy 2.5.3's Python code on a numerical engine written in Rust.
It provides multidimensional arrays, broadcasting, linear algebra, FFTs, random
numbers and the familiar NumPy interface. To build the unfinished port alongside NumPy, run this in a source checkout.

```sh
python -m pip install .
```

```python
import rustynumpy as np

observations = np.array([[2., 4.], [4., 8.], [6., 12.]])
centered = observations - observations.mean(axis=0)
print(centered.T @ centered)
# [[ 8. 16.]
#  [16. 32.]]
```

## Compatibility

NumPy itself is optional. This package installs under the name `rustynumpy`.
A prebuilt extension that imports `numpy` needs the separate
[compatibility build](https://github.com/notaustindaniels/rustynumpy/blob/main/docs/DOWNSTREAM.md).
The unmodified SciPy 1.18.1, pandas 3.1.2 and matplotlib 3.11.2 wheels
matched the NumPy 2.5.3 test outcomes on Apple Silicon and Linux. Other
uses of the C API may still be incompatible.

To build consumers of the side-by-side package, use `np.get_include()` or
`rustynumpy-config --cflags`. It includes Cython declarations and static math
and random libraries. Run `python -m rustynumpy.f2py` or `rustynumpy-f2py` to
wrap Fortran code. The `longdouble` dtype follows the platform C ABI.
On Arm64, some products round differently from NumPy. Operations on
signaling NaNs or complex infinities can also give different results.

See the [comparison with NumPy's test suite](https://github.com/notaustindaniels/rustynumpy/blob/main/docs/COMPATIBILITY.md)
and the [documented differences](https://github.com/notaustindaniels/rustynumpy/blob/main/docs/DEVIATIONS.md).

## Installation and versions

The wheel targets are standard CPython 3.12, 3.13 and 3.14 on Linux
(glibc 2.28 or newer, x86-64 and Arm64), macOS on Apple Silicon and 64-bit
Windows on x86-64. A build from source needs Rust 1.101 or newer, a system
linker and Python development files.

`np.__rustynumpy_version__` gives the package version. `np.__version__` gives
the NumPy version whose behavior the package targets.

The [Rust library](https://github.com/notaustindaniels/rustynumpy/tree/main/crates/rustynumpy)
uses the same engine without Python.

rustynumpy is an independent project derived from NumPy. The distribution
includes the project license and the notices for third-party code.
