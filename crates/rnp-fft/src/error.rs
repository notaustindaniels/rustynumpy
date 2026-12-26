//! Errors, with the wording and the exception classes NumPy uses.
//!
//! Ported from the exceptions thrown by `numpy/fft/pocketfft/pocketfft_hdronly.h`
//! (translated by `wrap_legacy_cpp_ufunc` in `numpy/fft/_pocketfft_umath.cpp`)
//! and the ones raised by `numpy/fft/_pocketfft.py` and `numpy/fft/_helper.py`.

use core::fmt;

/// The Python exception class an [`FftError`] turns into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorClass {
    /// `RuntimeError`: every C++ exception other than `std::bad_alloc`.
    Runtime,
    /// `MemoryError`: `std::bad_alloc`.
    Memory,
    /// `ValueError`, raised by the Python layer.
    Value,
    /// `numpy.exceptions.AxisError`
    Axis,
    /// `ZeroDivisionError`, raised by `fftfreq` and `rfftfreq`.
    ZeroDivision,
    /// `IndexError`, raised for some of the axes that do not exist.
    Index,
}

/// How NumPy finds out that an axis does not exist, which decides what it raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisCheck {
    /// By `normalize_axis_index`, when it transforms the axis.
    Normalize,
    /// By `numpy.take(shape, axes)`, when it looks up the lengths of all axes
    /// because `s` is not given.
    Take,
    /// By `shape[axis]`, when it looks up one length: because `s` is -1 there, or
    /// for `fftshift` and `ifftshift`.
    Index,
}

/// Why a transform could not be planned or run.
///
/// `Display` gives exactly the text NumPy attaches to its exception, and
/// [`FftError::class`] says which exception that is. Only [`OutOfMemory`] has a
/// text here and none in Python, and there is no counterpart of [`OutOfBounds`].
///
/// [`OutOfMemory`]: FftError::OutOfMemory
/// [`OutOfBounds`]: FftError::OutOfBounds
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FftError {
    /// pocketfft was asked for a plan of length zero.
    ZeroLength,
    /// Work space could not be allocated.
    OutOfMemory,
    /// pocketfft: the shape has no dimensions.
    NoDimensions,
    /// pocketfft: shape and strides have different lengths.
    StrideDimensionMismatch,
    /// pocketfft: an in-place transform with different input and output strides.
    StrideMismatch,
    /// pocketfft: an axis is not smaller than the number of dimensions.
    BadAxis,
    /// pocketfft: an axis was given twice.
    RepeatedAxis,
    /// `numpy.fft` was asked for a transform of fewer than one point.
    InvalidPoints(i64),
    /// `norm` is not one of the three known modes.
    InvalidNorm(String),
    /// `s` and `axes` have different lengths.
    ShapeAxesMismatch,
    /// The output array does not have the shape of the result.
    WrongOutputShape,
    /// An axis is out of bounds.
    AxisOutOfBounds {
        /// The axis as given by the caller.
        axis: i64,
        /// Number of dimensions of the array.
        ndim: usize,
        /// What notices it.
        check: AxisCheck,
    },
    /// `fftfreq` or `rfftfreq` with `n * d == 0`.
    ZeroDivision,
    /// `rfftn` or `irfftn` over no axes at all.
    NoAxes,
    /// Shape, strides and slice length do not fit together. Only the safe Rust
    /// interface can detect this; NumPy has no such error.
    OutOfBounds,
}

impl FftError {
    /// The Python exception class NumPy raises for this error.
    pub fn class(&self) -> ErrorClass {
        match self {
            FftError::ZeroLength
            | FftError::NoDimensions
            | FftError::StrideDimensionMismatch
            | FftError::StrideMismatch
            | FftError::BadAxis
            | FftError::RepeatedAxis => ErrorClass::Runtime,
            FftError::OutOfMemory => ErrorClass::Memory,
            FftError::InvalidPoints(_)
            | FftError::InvalidNorm(_)
            | FftError::ShapeAxesMismatch
            | FftError::WrongOutputShape
            | FftError::OutOfBounds => ErrorClass::Value,
            FftError::AxisOutOfBounds {
                check: AxisCheck::Normalize,
                ..
            } => ErrorClass::Axis,
            FftError::AxisOutOfBounds { .. } | FftError::NoAxes => ErrorClass::Index,
            FftError::ZeroDivision => ErrorClass::ZeroDivision,
        }
    }
}

impl fmt::Display for FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FftError::ZeroLength => f.write_str("zero-length FFT requested"),
            FftError::OutOfMemory => f.write_str("out of memory"),
            FftError::NoDimensions => f.write_str("ndim must be >= 1"),
            FftError::StrideDimensionMismatch => f.write_str("stride dimension mismatch"),
            FftError::StrideMismatch => f.write_str("stride mismatch"),
            FftError::BadAxis => f.write_str("bad axis number"),
            FftError::RepeatedAxis => f.write_str("axis specified repeatedly"),
            FftError::InvalidPoints(n) => {
                write!(f, "Invalid number of FFT data points ({n}) specified.")
            }
            FftError::InvalidNorm(norm) => write!(
                f,
                "Invalid norm value {norm}; should be \"backward\", \"ortho\" or \"forward\"."
            ),
            FftError::ShapeAxesMismatch => f.write_str("Shape and axes have different lengths."),
            FftError::WrongOutputShape => f.write_str("output array has wrong shape."),
            FftError::AxisOutOfBounds { axis, ndim, check } => match check {
                AxisCheck::Normalize => {
                    write!(
                        f,
                        "axis {axis} is out of bounds for array of dimension {ndim}"
                    )
                }
                AxisCheck::Take if *ndim == 0 => {
                    f.write_str("cannot do a non-empty take from an empty axes.")
                }
                AxisCheck::Take => {
                    write!(
                        f,
                        "index {axis} is out of bounds for axis 0 with size {ndim}"
                    )
                }
                AxisCheck::Index => f.write_str("tuple index out of range"),
            },
            FftError::ZeroDivision => f.write_str("float division by zero"),
            FftError::NoAxes => f.write_str("list index out of range"),
            FftError::OutOfBounds => f.write_str("shape and strides do not fit the buffer"),
        }
    }
}

impl std::error::Error for FftError {}
