//! BLAS kernels.

pub mod gemm;
pub(crate) mod level1;
pub(crate) mod level2;
pub(crate) mod level3;
pub(crate) mod scratch;
pub(crate) mod simd;
mod threads;

pub use gemm::{Operand, gemm};
pub use level1::{axpy, dot, iamax, nrm2, rot, scal};
pub use level2::{Diag, Op, Uplo, gemv};
pub use level3::{Side, gram, syrk, trmm, trsm};
pub use simd::{SimdLevel, set_simd_level, simd_level};
pub use threads::{num_threads, set_num_threads};
