//! BLAS level 1-3 kernels on raw pointers with row and column strides
//! (`linalg/lapack_lite/f2c_blas.c` for semantics, OpenBLAS for speed).
//!
//! # Conventions
//! * Element `(i, j)` of a matrix is at `a + i * rsa + j * csa`, with strides in
//!   elements, so row-major, column-major and transposed matrices are the same
//!   call. Strides may be negative, and zero for operands that are only read.
//! * A vector is a pointer to its first element and a stride. For negative
//!   strides this differs from Fortran, whose pointer is to the lowest address.
//! * A zero `beta` overwrites the output without reading it; a zero `alpha`
//!   leaves the other operands unread.
//! * NaN and inf propagate through products with zeros.
//! * Results depend on the instruction set ([`cpu`]) but, apart from the signs of
//!   NaNs, not on the number of threads ([`crate::parallel`]).
//!
//! [`Mat`] and [`Vector`] wrap pointers and strides for code that does a lot of
//! slicing, such as LAPACK.
//!
//! # Safety
//! Every element an operation touches must be in bounds and aligned. Outputs
//! must have distinct elements and must not overlap other operands. Triangles
//! that an operation does not own are neither read nor written, so they may be
//! uninitialised or in use elsewhere.

pub mod cpu;
mod gemm;
mod kernel;
mod level1;
mod level2;
mod level3;
mod scalar;
mod scratch;
mod view;

pub use gemm::gemm;
pub use level1::{
    asum, axpy, copy, dot, dotc, dotu, iamax, nrm2, rot, scal, scal_real, scale_matrix, swap,
};
pub use level2::{gemv, gemv_conj, ger, gerc, geru, hemv, her2, symv, syr2, trmv, trsv};
pub use level3::{hemm, her2k, herk, symm, syr2k, syrk, trmm, trsm};
pub use scalar::{BlasScalar, RealScalar};
pub use view::{Mat, Op, Vector};

/// On which side of `B` the special matrix stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// `A * B`
    Left,
    /// `B * A`
    Right,
}

/// Which triangle of a matrix is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Uplo {
    /// Elements `(i, j)` with `i <= j`.
    Upper,
    /// Elements `(i, j)` with `i >= j`.
    Lower,
}

/// Whether a triangular matrix has ones on its diagonal, which are then not
/// read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Diag {
    /// The diagonal is stored like the rest.
    NonUnit,
    /// The diagonal is one everywhere.
    Unit,
}

/// What to do with a matrix before using it. For real types conjugation does
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trans {
    /// Use it as it is.
    No,
    /// Transpose.
    Trans,
    /// Transpose and conjugate.
    ConjTrans,
    /// Conjugate without transposing, which Fortran BLAS lacks.
    Conj,
}

impl Trans {
    /// True for `Trans` and `ConjTrans`.
    #[inline]
    pub fn is_transposed(self) -> bool {
        matches!(self, Trans::Trans | Trans::ConjTrans)
    }
    /// True for `Conj` and `ConjTrans`.
    #[inline]
    pub fn is_conj(self) -> bool {
        matches!(self, Trans::Conj | Trans::ConjTrans)
    }
    /// The operation followed by a transposition.
    #[inline]
    pub fn transposed(self) -> Trans {
        match self {
            Trans::No => Trans::Trans,
            Trans::Trans => Trans::No,
            Trans::ConjTrans => Trans::Conj,
            Trans::Conj => Trans::ConjTrans,
        }
    }
}

impl Uplo {
    /// The other triangle.
    #[inline]
    pub fn flipped(self) -> Uplo {
        match self {
            Uplo::Upper => Uplo::Lower,
            Uplo::Lower => Uplo::Upper,
        }
    }
}
