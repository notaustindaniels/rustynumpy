# Differences from NumPy

Behaviour is meant to be that of NumPy 2.5.3 on 64-bit Linux. What follows is different on
purpose.

* **`longdouble` and `clongdouble` have the precision of `float64` and `complex128`**, as
  with NumPy on Windows and on Macs with Arm processors. They remain types of their own.
  Because the ranges are the same, `np.float64(1) + np.longdouble(1)` is a `float64`, and
  DLPack can export such arrays.
* **`ufunc.at` never writes to read-only arrays.** NumPy does not notice them if there is an
  integer index for every axis.
* **`numpy._core._simd` has no targets.** NumPy tests its layer of portable vector
  instructions through this module. The port has no such layer: its vector code is part of
  the functions that need it, and is tested with them.
* **Accesses outside of arrays raise exceptions** in the few places where NumPy trusts its
  caller, such as `numpy.linalg.lapack_lite`.
