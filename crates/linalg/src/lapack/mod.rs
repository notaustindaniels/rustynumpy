//! The LAPACK routines `numpy.linalg` needs (`linalg/lapack_lite`), generic over
//! the scalar type.

pub mod eig_general;
pub mod eig_symmetric;
pub mod factor;
pub mod householder;
pub mod svd;
pub mod util;
