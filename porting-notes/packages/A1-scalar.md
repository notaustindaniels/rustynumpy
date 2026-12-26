# A1-scalar: scalar types: arithmetic, constructors, methods, printing, hashing

7 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `_core/tests/test_scalarprint.py`: 5 of 35
* `_core/tests/test_scalar_methods.py`: 1 of 243
* `_core/tests/test_scalarmath.py`: 1 of 1590

## Causes to fix

* **5×** missing, in NumPy passed
    - `_core/tests/test_scalarprint.py::TestRealScalars::test_dragon4_positional_interface[longdouble]`: missing, in NumPy passed
    - `_core/tests/test_scalarprint.py::TestRealScalars::test_dragon4_positional_interface_overflow[100000-longdouble]`: missing, in NumPy passed
    - `_core/tests/test_scalarprint.py::TestRealScalars::test_dragon4_positional_interface_trim[longdouble]`: missing, in NumPy passed
    - `_core/tests/test_scalarprint.py::TestRealScalars::test_dragon4_scientific_interface[longdouble]`: missing, in NumPy passed
* **2×** skipped, in NumPy passed
    - `_core/tests/test_scalar_methods.py::TestAsIntegerRatio::test_roundtrip[longdouble-frac_vals3-exp_vals3]`: skipped, in NumPy passed
    - `_core/tests/test_scalarmath.py::TestConversion::test_int_from_huge_longdouble`: skipped, in NumPy passed
