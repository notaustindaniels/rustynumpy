//! Tests of `rustynumpy_math::blas` and `rustynumpy_math::parallel`.
//!
//! Results are compared with straightforward loops on matrices of small
//! integers, where every order of operations gives the exact result, and with
//! OpenBLAS (the BLAS real NumPy uses) through golden records.

#[path = "k_blas/support.rs"]
#[macro_use]
mod support;

#[path = "k_blas/gemm.rs"]
mod gemm;
#[path = "k_blas/golden.rs"]
mod golden;
#[path = "k_blas/level1.rs"]
mod level1;
#[path = "k_blas/level2.rs"]
mod level2;
#[path = "k_blas/level3.rs"]
mod level3;
#[path = "k_blas/parallel.rs"]
mod parallel;
#[path = "k_blas/threads.rs"]
mod threads;
#[path = "k_blas/view.rs"]
mod view;
