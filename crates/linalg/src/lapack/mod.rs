//! The LAPACK routines `numpy.linalg` needs (`linalg/lapack_lite`), generic over
//! the scalar type.
//!
//! # Conventions
//! They hold for everything below this module.
//!
//! * One function serves all four scalar types and is named without the type
//!   prefix. Where LAPACK has different names for the complex case, the real one
//!   is used: `orgqr` is also `zungqr`, `ormqr` is `zunmqr`, `lansy` stays apart
//!   from `lanhe` because their results differ.
//! * A matrix is a [`Mat`], a vector a [`Vector`]: `Copy` handles over raw memory
//!   that know their dimensions, so `m`, `n`, `lda` and `incx` are no arguments.
//!   LAPACK's layout is `Mat::col_major(ptr, m, n, lda)`, and that is what the
//!   routines are fast for, but every one of them accepts any strides. `a.t()` is
//!   therefore a cheap way to get the row version of a column algorithm.
//! * Functions on views are `unsafe fn`. They need valid, aligned elements
//!   wherever they read or write, and arguments that do not overlap, except where
//!   LAPACK itself passes two parts of one matrix.
//! * Indices are 0-based, pivots included: `ipiv[i]` is the row that was
//!   exchanged with row `i`.
//! * `info` is a `usize` that is returned, not a `Result`, because most routines
//!   leave something useful behind when it is not zero. 0 is success, and `i > 0`
//!   has LAPACK's 1-based meaning (the first zero pivot, the first minor that is
//!   not positive definite, ..). Wrong dimensions are errors of the calling code:
//!   they panic, some of them in debug builds only.
//! * `trans` is `Trans::No` or `Trans::ConjTrans`; real types also take
//!   `Trans::Trans`. Orthogonal factors panic for anything else, as it would not
//!   be the inverse.
//! * Work space is allocated inside. Routines that are called many times in a
//!   loop take a `work: &mut Vec<T>` instead, of any length and content, which
//!   they enlarge as needed. There are no `lwork` queries.
//! * Reduced matrices, reflectors and `tau` are stored as in LAPACK.
//!
//! # Differences from `lapack_lite`
//! The compiled NumPy uses the LAPACK inside of OpenBLAS, which is newer than the
//! `f2c` files. Where the two differ in something visible, the port does what
//! the compiled NumPy does; the functions concerned say so ([`util::lartg`],
//! [`util::ladiv`], [`util::lapy2`], [`util::lassq`], [`util::lange`]).
//!
//! That includes what OpenBLAS does with pivots that are NaN or subnormal and, for
//! small matrices, its rounding errors: they decide whether a matrix is reported as
//! singular or not positive definite ([`factor::getrf`], [`factor::potrf`]).
//!
//! [`Mat`]: rustynumpy_math::blas::Mat
//! [`Vector`]: rustynumpy_math::blas::Vector

pub mod eig_general;
pub mod eig_symmetric;
pub mod factor;
pub mod householder;
pub mod lite;
pub mod svd;
pub mod util;
