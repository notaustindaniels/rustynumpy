//! The generalized ufuncs of `numpy.linalg._umath_linalg` (`umath_linalg.cpp`).
//!
//! They have NumPy's names, signatures and rows of types, and are values of
//! [`UFunc`](rustynumpy_core::ufunc::UFunc), so that `out=`, `axes=`, `signature=` and the rest work.
//! [`crate::basic`] and [`crate::spectral`] call them.
//!
//! # Writing a kernel
//! LAPACK works in place on matrices in column-major order. A kernel therefore
//!
//! 1. gets memory for its work arrays once per call with [`Work`],
//! 2. describes the operands with [`Matrix`] ([`Matrix::vector`] for one core dimension),
//! 3. runs [`each_matrix`], whose closure gets the addresses of the operands of one
//!    matrix, copies the inputs with [`Matrix::load`], calls LAPACK and copies the results with
//!    [`Matrix::store`]. If LAPACK reports a failure it fills the outputs with NaN
//!    ([`Matrix::fill_nan`]) and returns `false`.
//!
//! [`each_matrix`] leaves the floating point status as NumPy does: INVALID if a matrix failed, else
//! nothing, whatever LAPACK may have computed on the way. The public functions turn that INVALID
//! into a `LinAlgError`; whoever calls the ufunc directly gets a warning.

use std::sync::LazyLock;

use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::ufunc::{Identity, LoopDef, LoopFn, UFunc};
use rustynumpy_core::{Element, Error, ErrorKind, Result, TypeNum, c64, c128};
use rustynumpy_math::blas::{BlasScalar, Mat};
use rustynumpy_math::fpe::{self, FpFlags};

/// Declare a ufunc whose kernel is generic over the type of the matrices.
macro_rules! gufuncs {
    ($($(#[$doc:meta])* $name:ident = $text:literal $signature:literal
       [$($types:literal: $kernel:expr),*] $(.$method:ident($arg:expr))*;)*) => {$(
        $(#[$doc])*
        pub static $name: LazyLock<UFunc> = LazyLock::new(|| {
            $crate::gufuncs::build($text, $signature, &[$(($types, $kernel)),*]) $(.$method($arg))*
        });
    )*};
}

pub mod factor;
pub mod spectral;

/// The types LAPACK works with.
pub trait LapackScalar: BlasScalar + Element {
    /// NaN in all components.
    const NAN: Self;
}
impl LapackScalar for f32 {
    const NAN: Self = f32::NAN;
}
impl LapackScalar for f64 {
    const NAN: Self = f64::NAN;
}
impl LapackScalar for c64 {
    const NAN: Self = c64::new(f32::NAN, f32::NAN);
}
impl LapackScalar for c128 {
    const NAN: Self = c128::new(f64::NAN, f64::NAN);
}

/// Memory for the work arrays of a kernel, in elements of one type.
///
/// NumPy raises a `MemoryError` where it cannot get them. That matters because an operand
/// can be a huge matrix without having the memory of one, if it is repeated.
pub struct Work<T>(Vec<T>);

impl<T: LapackScalar> Work<T> {
    /// Memory for matrices with these numbers of rows and columns. It is not initialised.
    pub fn new<const N: usize>(matrices: [(usize, usize); N]) -> Result<Work<T>> {
        let sizes = matrices.iter().map(|&(rows, cols)| rows.checked_mul(cols));
        let size = sizes.into_iter().try_fold(0usize, |sum, n| sum.checked_add(n?));
        let mut memory = Vec::new();
        match size.map(|size| memory.try_reserve_exact(size)) {
            Some(Ok(())) => Ok(Work(memory)),
            _ => Err(Error::new(ErrorKind::Memory, "")),
        }
    }

    /// The matrices, in LAPACK's layout, one behind the other: the same sizes as in
    /// [`Work::new`]. The views stay valid as long as this value.
    pub fn split<const N: usize>(&mut self, matrices: [(usize, usize); N]) -> [Mat<T>; N] {
        let start = self.0.as_mut_ptr();
        let mut used = 0;
        matrices.map(|(rows, cols)| {
            // Views do not read or write by themselves.
            let view = Mat::col_major(start.wrapping_add(used), rows, cols, rows.max(1));
            used += rows * cols;
            assert!(used <= self.0.capacity(), "the work space is too small");
            view
        })
    }
}

/// Rows and columns that [`Matrix::walk`] visits together. Fewer need no such care for the cache.
const TILE: usize = 16;

/// How one matrix of an operand lies in memory: its dimensions, and the distances in bytes
/// between rows and between columns (`struct linearize_data`).
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub row_step: isize,
    pub col_step: isize,
}

impl Matrix {
    /// `steps` are the core steps of an operand with two core dimensions.
    pub fn new(rows: usize, cols: usize, steps: &[isize]) -> Matrix {
        Matrix { rows, cols, row_step: steps[0], col_step: steps[1] }
    }

    /// An operand with a single core dimension, as a matrix with one column.
    pub fn vector(len: usize, step: isize) -> Matrix {
        Matrix { rows: len, cols: 1, row_step: step, col_step: 0 }
    }

    /// The same matrix without its last columns.
    pub fn first_cols(self, cols: usize) -> Matrix {
        Matrix { cols: self.cols.min(cols), ..self }
    }

    /// Call `f` with parts of columns that together are the matrix: the first row, the column, the
    /// number of rows and the distance in bytes of the first element from that of the matrix. The
    /// order is good for the memory of the operand and for that of a work array.
    #[inline(always)]
    fn walk(&self, mut f: impl FnMut(usize, usize, usize, isize)) {
        let mut part = |i: usize, j: usize, len: usize| {
            f(i, j, len, i as isize * self.row_step + j as isize * self.col_step);
        };
        let whole_columns = self.rows <= TILE
            || self.cols <= TILE
            || self.row_step.unsigned_abs() <= self.col_step.unsigned_abs();
        if whole_columns {
            return (0..self.cols).for_each(|j| part(0, j, self.rows));
        }
        for first_col in (0..self.cols).step_by(TILE) {
            for i in (0..self.rows).step_by(TILE) {
                for j in first_col..(first_col + TILE).min(self.cols) {
                    part(i, j, TILE.min(self.rows - i));
                }
            }
        }
    }

    /// Copy a matrix of an operand to a work array (`linearize_matrix`).
    ///
    /// # Safety
    /// `from` points at a matrix of this layout with elements of type `T`, which may be unaligned.
    /// `to` is column-major, has at least as many rows and columns and does not overlap.
    #[inline]
    pub unsafe fn load<T: LapackScalar>(&self, from: *const u8, to: Mat<T>) {
        debug_assert!(to.rows() >= self.rows && to.cols() >= self.cols && to.rs() == 1);
        let (to, ld, step) = (to.ptr(), to.cs(), self.row_step);
        self.walk(|i, j, len, at| {
            let (from, to) = (from.offset(at), to.offset(i as isize + j as isize * ld));
            for k in 0..len {
                *to.add(k) = from.offset(k as isize * step).cast::<T>().read_unaligned();
            }
        });
    }

    /// Copy a work array to a matrix of an operand (`delinearize_matrix`).
    ///
    /// # Safety
    /// As for [`Matrix::load`], with the roles exchanged.
    #[inline]
    pub unsafe fn store<T: LapackScalar>(&self, from: Mat<T>, to: *mut u8) {
        debug_assert!(from.rows() >= self.rows && from.cols() >= self.cols && from.rs() == 1);
        let (from, ld, step) = (from.ptr(), from.cs(), self.row_step);
        self.walk(|i, j, len, at| {
            let (from, to) = (from.offset(i as isize + j as isize * ld), to.offset(at));
            for k in 0..len {
                to.offset(k as isize * step).cast::<T>().write_unaligned(*from.add(k));
            }
        });
    }

    /// Fill a matrix of an operand with one value.
    ///
    /// # Safety
    /// `to` points at a matrix of this layout with elements of type `T`.
    pub unsafe fn fill<T: LapackScalar>(&self, value: T, to: *mut u8) {
        self.walk(|_, _, len, at| {
            for k in 0..len as isize {
                to.offset(at + k * self.row_step).cast::<T>().write_unaligned(value);
            }
        });
    }

    /// What a function leaves of a matrix for which it failed (`nan_matrix`).
    ///
    /// # Safety
    /// As for [`Matrix::fill`].
    #[cold]
    pub unsafe fn fill_nan<T: LapackScalar>(&self, to: *mut u8) {
        self.fill(T::NAN, to);
    }
}

/// Call `f` for each of `n` iterations with the addresses of the operands. `f` returns whether
/// it succeeded. Afterwards the floating point status is INVALID if one failed, here or in
/// an earlier part of the same call, and empty otherwise.
///
/// # Safety
/// The addresses are computed from `args` and `steps`, which are those of a kernel.
#[inline(always)]
pub unsafe fn each_matrix<const N: usize>(
    args: &[*mut u8],
    n: usize,
    steps: &[isize],
    mut f: impl FnMut([*mut u8; N]) -> bool,
) {
    let mut failed = fpe::take().contains(FpFlags::INVALID);
    for i in 0..n {
        let at: [*mut u8; N] =
            std::array::from_fn(|k| args[k].wrapping_offset(i as isize * steps[k]));
        failed |= !f(at);
    }
    fpe::clear();
    if failed {
        fpe::raise(FpFlags::INVALID);
    }
}

/// Fill a work array with an identity matrix.
///
/// # Safety
/// `a` is a valid view.
pub unsafe fn set_identity<T: LapackScalar>(a: Mat<T>) {
    a.fill(T::ZERO, T::ONE);
}

/// The class of a type character of NumPy's tables: `f d F D` or `i`.
fn class(c: char) -> DTypeClass {
    DTypeClass::from(match c {
        'f' => TypeNum::Float,
        'd' => TypeNum::Double,
        'F' => TypeNum::CFloat,
        'D' => TypeNum::CDouble,
        'i' => TypeNum::Int,
        _ => unreachable!("no such type in numpy.linalg"),
    })
}

/// A ufunc of `_umath_linalg`. `rows` are its types as in `ufunc.types` (`"D->Dd"`), in NumPy's
/// order, with their kernels.
pub fn build(name: &str, signature: &str, rows: &[(&str, LoopFn)]) -> UFunc {
    let nin = rows[0].0.find("->").expect("types of a ufunc");
    let nout = rows[0].0.len() - nin - 2;
    let rows = rows.iter().map(|(types, kernel)| {
        LoopDef::new(types.chars().filter(|c| c.is_ascii_alphabetic()).map(class), *kernel)
    });
    UFunc::new(name, nin, nout, Identity::None, Some(signature), rows.collect())
        .expect("a valid ufunc")
}

/// All ufuncs of the module.
pub fn all() -> impl Iterator<Item = &'static UFunc> {
    factor::ALL.iter().chain(&spectral::ALL).map(|f| LazyLock::force(f))
}
