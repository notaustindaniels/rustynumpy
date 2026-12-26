# A0-linalg: numpy.linalg, numpy.fft, matrices

559 tests of NumPy's own suite do something else on the port than on NumPy. Files:

* `linalg/tests/test_linalg.py`: 298 of 472
* `fft/tests/test_pocketfft.py`: 150 of 151
* `matrixlib/tests/test_matrix_linalg.py`: 90 of 120
* `linalg/tests/test_regression.py`: 13 of 16
* `matrixlib/tests/test_defmatrix.py`: 5 of 44
* `fft/tests/test_helper.py`: 1 of 8
* `linalg/tests/test_deprecations.py`: 1 of 1
* `matrixlib/tests/test_interaction.py`: 1 of 23

## Causes to fix

* **131×** NotImplementedError: numpy.linalg._umath_linalg.qr_r_raw is not ported yet
    - `linalg/tests/test_deprecations.py::test_qr_mode_full_future_warning`: _linalg.py:1138: NotImplementedError: numpy.linalg._umath_linalg.qr_r_raw is not ported yet
    - `linalg/tests/test_linalg.py::TestQR::test_mode_all_but_economic`: _linalg.py:1138: NotImplementedError: numpy.linalg._umath_linalg.qr_r_raw is not ported yet
    - `linalg/tests/test_linalg.py::TestQR::test_mode_raw`: _linalg.py:1138: NotImplementedError: numpy.linalg._umath_linalg.qr_r_raw is not ported yet
    - `linalg/tests/test_linalg.py::TestQR::test_qr_empty[0-0]`: _linalg.py:1138: NotImplementedError: numpy.linalg._umath_linalg.qr_r_raw is not ported yet
    - ... and 5 more test functions
* **71×** NotImplementedError: numpy.fft._pocketfft_umath.fft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_all_1d_norm_preserving`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.fft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_axes[fftn]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.fft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_fft`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.fft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_fft2`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.fft is not ported yet
    - ... and 21 more test functions
* **64×** AssertionError at test_linalg.py:408
    - `linalg/tests/test_linalg.py::TestCond::test_generalized_sq_cases`: test_linalg.py:408: AssertionError: In test case: <LinalgCase: single_tile3> Traceback (most recent call last): File "/tmp/claude-0/s/451962231063/scratchpad/judge/build/python/numpy/linalg/tests/test_linalg.py", line 404, in check_cases case.check(self.do) ~~~~~~~~~~^^^^^^^^^ File "/tmp/claude-0/s/
    - `linalg/tests/test_linalg.py::TestCond::test_sq_cases`: test_linalg.py:408: AssertionError: In test case: <LinalgCase: single> Traceback (most recent call last): File "/tmp/claude-0/s/451962231063/scratchpad/judge/build/python/numpy/linalg/tests/test_linalg.py", line 404, in check_cases case.check(self.do) ~~~~~~~~~~^^^^^^^^^ File "/tmp/claude-0/s/451962
    - `linalg/tests/test_linalg.py::TestDet::test_empty_sq_cases`: test_linalg.py:408: AssertionError: In test case: <LinalgCase: 0x0> Traceback (most recent call last): File "/tmp/claude-0/s/451962231063/scratchpad/judge/build/python/numpy/linalg/tests/test_linalg.py", line 404, in check_cases case.check(self.do) ~~~~~~~~~~^^^^^^^^^ File "/tmp/claude-0/s/451962231
    - `linalg/tests/test_linalg.py::TestDet::test_generalized_empty_sq_cases`: test_linalg.py:408: AssertionError: In test case: <LinalgCase: 0x0_tile3> Traceback (most recent call last): File "/tmp/claude-0/s/451962231063/scratchpad/judge/build/python/numpy/linalg/tests/test_linalg.py", line 404, in check_cases case.check(self.do) ~~~~~~~~~~^^^^^^^^^ File "/tmp/claude-0/s/451
    - ... and 60 more test functions
* **58×** NotImplementedError: numpy.linalg._umath_linalg.inv is not ported yet
    - `linalg/tests/test_linalg.py::TestCond::test_basic_nonsvd[False]`: _linalg.py:2013: NotImplementedError: numpy.linalg._umath_linalg.inv is not ported yet
    - `linalg/tests/test_linalg.py::TestCond::test_cond_dtypes[-1-complex128]`: _linalg.py:2013: NotImplementedError: numpy.linalg._umath_linalg.inv is not ported yet
    - `linalg/tests/test_linalg.py::TestInv::test_0_size`: _linalg.py:659: NotImplementedError: numpy.linalg._umath_linalg.inv is not ported yet
    - `linalg/tests/test_linalg.py::TestInv::test_types[complex128]`: _linalg.py:659: NotImplementedError: numpy.linalg._umath_linalg.inv is not ported yet
    - ... and 10 more test functions
* **48×** NotImplementedError: numpy.fft._pocketfft_umath.ifft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_axes[ifftn]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.ifft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_fftn_out_and_s_interaction[ifftn]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.ifft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_identity_long_short_reversed[float32]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.ifft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_ifft2`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.ifft is not ported yet
    - ... and 11 more test functions
* **44×** NotImplementedError: numpy.linalg._umath_linalg.svd is not ported yet
    - `linalg/tests/test_linalg.py::TestCond::test_cond_dtypes[-2-complex128]`: _linalg.py:1850: NotImplementedError: numpy.linalg._umath_linalg.svd is not ported yet
    - `linalg/tests/test_linalg.py::TestCond::test_singular`: _linalg.py:1850: NotImplementedError: numpy.linalg._umath_linalg.svd is not ported yet
    - `linalg/tests/test_linalg.py::TestCond::test_stacked_singular`: _linalg.py:1850: NotImplementedError: numpy.linalg._umath_linalg.svd is not ported yet
    - `linalg/tests/test_linalg.py::TestMatrixRank::test_matrix_rank`: _linalg.py:1850: NotImplementedError: numpy.linalg._umath_linalg.svd is not ported yet
    - ... and 31 more test functions
* **24×** NotImplementedError: numpy.linalg._umath_linalg.cholesky_lo is not ported yet  (also 2 tests of other areas: random)
    - `linalg/tests/test_linalg.py::TestCholesky::test_0_size`: _linalg.py:887: NotImplementedError: numpy.linalg._umath_linalg.cholesky_lo is not ported yet
    - `linalg/tests/test_linalg.py::TestCholesky::test_basic_property[False-complex128-shape0]`: _linalg.py:887: NotImplementedError: numpy.linalg._umath_linalg.cholesky_lo is not ported yet
    - `linalg/tests/test_linalg.py::TestCholesky::test_upper_lower_arg`: _linalg.py:887: NotImplementedError: numpy.linalg._umath_linalg.cholesky_lo is not ported yet
    - `linalg/tests/test_regression.py::TestRegression::test_cholesky_empty_array[False]`: _linalg.py:887: NotImplementedError: numpy.linalg._umath_linalg.cholesky_lo is not ported yet
    - ... and 1 more test functions
* **21×** NotImplementedError: numpy.linalg._umath_linalg.cholesky_up is not ported yet
    - `linalg/tests/test_linalg.py::TestCholesky::test_basic_property[True-complex128-shape0]`: _linalg.py:887: NotImplementedError: numpy.linalg._umath_linalg.cholesky_up is not ported yet
    - `linalg/tests/test_regression.py::TestRegression::test_cholesky_empty_array[True]`: _linalg.py:887: NotImplementedError: numpy.linalg._umath_linalg.cholesky_up is not ported yet
* **16×** NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_even is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_axes[rfftn]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_even is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_fft_out_argument[False-float-0]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_even is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_fftn_out_argument[False-float-None]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_even is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_irfft`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_even is not ported yet
    - ... and 6 more test functions
* **9×** NotImplementedError: numpy.fft._pocketfft_umath.irfft is not ported yet
    - `fft/tests/test_helper.py::TestIRFFTN::test_not_last_axis_success`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.irfft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_hfft_out`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.irfft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_ihfft`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.irfft is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFTThreadSafe::test_irfft`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.irfft is not ported yet
    - ... and 3 more test functions
* **9×** NotImplementedError: numpy.linalg._umath_linalg.lstsq is not ported yet  (also 4 tests of other areas: lib, ma, misc)
    - `linalg/tests/test_linalg.py::TestLstsq::test_empty_a_b[0-0-0]`: _linalg.py:2539: NotImplementedError: numpy.linalg._umath_linalg.lstsq is not ported yet
    - `linalg/tests/test_linalg.py::TestLstsq::test_rcond`: _linalg.py:2539: NotImplementedError: numpy.linalg._umath_linalg.lstsq is not ported yet
    - `linalg/tests/test_regression.py::TestRegression::test_lstsq_complex_larger_rhs`: _linalg.py:2539: NotImplementedError: numpy.linalg._umath_linalg.lstsq is not ported yet
* **8×** NotImplementedError: numpy.linalg._umath_linalg.eigh_lo is not ported yet  (also 2 tests of other areas: random)
    - `linalg/tests/test_linalg.py::TestEigh::test_0_size`: _linalg.py:1654: NotImplementedError: numpy.linalg._umath_linalg.eigh_lo is not ported yet
    - `linalg/tests/test_linalg.py::TestEigh::test_UPLO`: _linalg.py:1654: NotImplementedError: numpy.linalg._umath_linalg.eigh_lo is not ported yet
    - `linalg/tests/test_linalg.py::TestEigh::test_types[complex128]`: _linalg.py:1654: NotImplementedError: numpy.linalg._umath_linalg.eigh_lo is not ported yet
    - `linalg/tests/test_linalg.py::TestSVDHermitian::test_singular`: _linalg.py:1654: NotImplementedError: numpy.linalg._umath_linalg.eigh_lo is not ported yet
    - ... and 1 more test functions
* **7×** NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_odd is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_fftn_out_and_s_interaction[rfftn]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_odd is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_fftn_out_argument[False-float-axes0]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_odd is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_rfft_odd`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_odd is not ported yet
    - `fft/tests/test_pocketfft.py::TestFFT1D::test_s_axes_none[rfftn]`: _pocketfft.py:101: NotImplementedError: numpy.fft._pocketfft_umath.rfft_n_odd is not ported yet
    - ... and 1 more test functions
* **7×** NotImplementedError: numpy.linalg._umath_linalg.eigvalsh_lo is not ported yet  (also 1 tests of other areas: array)
    - `linalg/tests/test_linalg.py::TestEigvalsh::test_0_size`: _linalg.py:1359: NotImplementedError: numpy.linalg._umath_linalg.eigvalsh_lo is not ported yet
    - `linalg/tests/test_linalg.py::TestEigvalsh::test_UPLO`: _linalg.py:1359: NotImplementedError: numpy.linalg._umath_linalg.eigvalsh_lo is not ported yet
    - `linalg/tests/test_linalg.py::TestEigvalsh::test_types[complex128]`: _linalg.py:1359: NotImplementedError: numpy.linalg._umath_linalg.eigvalsh_lo is not ported yet
    - `linalg/tests/test_linalg.py::TestMatrixRank::test_symmetric_rank`: _linalg.py:1359: NotImplementedError: numpy.linalg._umath_linalg.eigvalsh_lo is not ported yet
* **6×** NotImplementedError: numpy.linalg._umath_linalg.det is not ported yet  (also 2 tests of other areas: ufunc)
    - `linalg/tests/test_linalg.py::TestDet::test_0_size`: _linalg.py:2406: NotImplementedError: numpy.linalg._umath_linalg.det is not ported yet
    - `linalg/tests/test_linalg.py::TestDet::test_types[complex128]`: _linalg.py:2406: NotImplementedError: numpy.linalg._umath_linalg.det is not ported yet
    - `linalg/tests/test_linalg.py::TestDet::test_zero`: _linalg.py:2406: NotImplementedError: numpy.linalg._umath_linalg.det is not ported yet
* **6×** NotImplementedError: numpy.linalg._umath_linalg.eig is not ported yet
    - `linalg/tests/test_linalg.py::TestEig::test_0_size`: _linalg.py:1506: NotImplementedError: numpy.linalg._umath_linalg.eig is not ported yet
    - `linalg/tests/test_linalg.py::TestEig::test_types[complex128]`: _linalg.py:1506: NotImplementedError: numpy.linalg._umath_linalg.eig is not ported yet
    - `linalg/tests/test_regression.py::TestRegression::test_eig_build`: _linalg.py:1506: NotImplementedError: numpy.linalg._umath_linalg.eig is not ported yet
* **6×** NotImplementedError: numpy.linalg._umath_linalg.solve is not ported yet
    - `linalg/tests/test_linalg.py::TestSolve::test_0_size`: _linalg.py:463: NotImplementedError: numpy.linalg._umath_linalg.solve is not ported yet
    - `linalg/tests/test_linalg.py::TestSolve::test_0_size_k`: _linalg.py:463: NotImplementedError: numpy.linalg._umath_linalg.solve is not ported yet
    - `linalg/tests/test_linalg.py::TestSolve::test_types[complex128]`: _linalg.py:463: NotImplementedError: numpy.linalg._umath_linalg.solve is not ported yet
* **5×** NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet  (also 5 tests of other areas: lib)
    - `linalg/tests/test_linalg.py::TestEigvals::test_0_size`: _linalg.py:1260: NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet
    - `linalg/tests/test_linalg.py::TestEigvals::test_types[complex128]`: _linalg.py:1260: NotImplementedError: numpy.linalg._umath_linalg.eigvals is not ported yet
* **4×** NotImplementedError: numpy.linalg._umath_linalg.solveN is not ported yet
    - `linalg/tests/test_linalg.py::TestSolve::test_1_d`: _linalg.py:463: NotImplementedError: numpy.linalg._umath_linalg.solve1 is not ported yet
    - `linalg/tests/test_linalg.py::TestTensorsolve::test_tensorsolve_result[shape0]`: _linalg.py:463: NotImplementedError: numpy.linalg._umath_linalg.solve1 is not ported yet
* **2×** NotImplementedError: numpy.linalg._umath_linalg.svd_s is not ported yet
    - `linalg/tests/test_linalg.py::test_pinv_rtol_arg`: _linalg.py:1840: NotImplementedError: numpy.linalg._umath_linalg.svd_s is not ported yet
    - `matrixlib/tests/test_defmatrix.py::TestProperties::test_pinv`: _linalg.py:1840: NotImplementedError: numpy.linalg._umath_linalg.svd_s is not ported yet
* **1×** NotImplementedError: numpy.linalg.lapack_lite.dgeqrf is not ported yet
    - `linalg/tests/test_linalg.py::test_blas64_geqrf_lwork_smoketest`: test_linalg.py:2334: NotImplementedError: numpy.linalg.lapack_lite.dgeqrf is not ported yet

## Causes that another area fixes in this round (leave them alone)

* 11× NotImplementedError: numpy.linalg._umath_linalg.svd_f is not ported yet -> A0-random
* 1× NotImplementedError: DType classes are not ported yet -> A0-lib
