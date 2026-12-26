//! The operations of BLAS that NumPy and [`lapack`](crate::lapack) need, for operands
//! with arbitrary strides.
//!
//! What they compute is specified by the reference BLAS, translated to C in
//! `numpy/linalg/lapack_lite/f2c_blas.c`; how they do it is modelled on OpenBLAS. The
//! public functions take raw pointers like the C interface and are generic over the
//! element type. They run on AVX-512, AVX2 with FMA or whatever the compilation target
//! guarantees, which is decided at run time, see [`simd_level`].

pub mod gemm;
pub(crate) mod gemv;
pub(crate) mod level1;
pub(crate) mod level2;
pub(crate) mod level3;
pub(crate) mod scratch;
pub(crate) mod simd;
mod threads;

pub use gemm::{Operand, gemm};
pub use gemv::gemv;
pub use level1::{axpy, dot, iamax, nrm2, rot, scal};
pub use level2::{Diag, Op, Uplo};
pub use level3::{Side, gram, syrk, trmm, trsm};
pub use simd::{SimdLevel, set_simd_level, simd_level};
pub use threads::{num_threads, set_num_threads};
