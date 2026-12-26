# The Python package

`python tools/python/assemble.py` makes `build/python/numpy`: the Python files of the NumPy 2.5.3
installed for that interpreter, and links to our library in place of the 19 compiled modules
(`--lib`, `--out`, `--numpy`, and `--copy` for a package without links). One run is enough; the
links always lead to the newest build of the same profile.

    cargo build -p rustynumpy-python
    PYTHONPATH=build/python python -c "import numpy"
    PYTHONPATH=build/python python tools/acceptance/run.py --only _core/tests/test_abc.py
    python -m pytest crates/python/tests    # REAL_NUMPY_PYTHON: interpreter with the official NumPy

`exports.py` records in `exports.json` what the modules of the official NumPy contain.
