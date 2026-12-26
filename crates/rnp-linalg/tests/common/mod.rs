//! Random matrices and the straightforward algorithms results are checked with.

#![allow(dead_code)]

use rnp_linalg::{Mat, Scalar};
use rnp_math::Float;

/// Runs a generic test for all element types.
#[macro_export]
macro_rules! for_all_types {
    ($($name:ident),+ $(,)?) => {
        $(#[test]
        fn $name() {
            use rnp_math::{c64, c128};
            let _guard = $crate::common::LEVEL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            $crate::generic::$name::<f32>();
            $crate::generic::$name::<f64>();
            $crate::generic::$name::<c64>();
            $crate::generic::$name::<c128>();
        })+
    };
}

/// Held by each test, because some choose the instruction set, which is a global setting.
pub static LEVEL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.bits() % n as u64) as usize
    }

    /// Uniform between -1 and 1.
    pub fn uniform(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    pub fn scalar<T: Scalar>(&mut self) -> T {
        let (re, im) = (self.uniform(), self.uniform());
        scalar(re, im)
    }

    pub fn matrix<T: Scalar>(&mut self, rows: usize, cols: usize) -> Matrix<T> {
        Matrix::new(rows, cols, |_, _| self.scalar())
    }

    /// A Hermitian matrix.
    pub fn hermitian<T: Scalar>(&mut self, n: usize) -> Matrix<T> {
        let a = self.matrix::<T>(n, n);
        Matrix::new(n, n, |i, j| a.at(i, j) + a.at(j, i).conj())
    }
}

pub fn scalar<T: Scalar>(re: f64, im: f64) -> T {
    T::new(T::Real::from_f64(re), T::Real::from_f64(im))
}

/// Magnitude as `f64`.
pub fn size<T: Scalar>(x: T) -> f64 {
    let (re, im) = (x.re().to_f64(), x.im().to_f64());
    re.hypot(im)
}

/// Rounding unit of the type.
pub fn eps<T: Scalar>() -> f64 {
    T::Real::EPSILON.to_f64()
}

/// A column-major matrix.
#[derive(Clone, PartialEq, Debug)]
pub struct Matrix<T> {
    pub data: Vec<T>,
    pub rows: usize,
    pub cols: usize,
}

impl<T: Scalar> Matrix<T> {
    pub fn new(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> T) -> Matrix<T> {
        let mut data = Vec::with_capacity(rows * cols);
        for j in 0..cols {
            data.extend((0..rows).map(|i| f(i, j)));
        }
        Matrix { data, rows, cols }
    }

    /// From real numbers, row by row.
    pub fn from_rows<const M: usize, const N: usize>(rows: [[f64; N]; M]) -> Matrix<T> {
        Matrix::new(M, N, |i, j| scalar(rows[i][j], 0.0))
    }

    pub fn zeros(rows: usize, cols: usize) -> Matrix<T> {
        Matrix::new(rows, cols, |_, _| T::zero())
    }

    pub fn identity(rows: usize, cols: usize) -> Matrix<T> {
        Matrix::new(rows, cols, |i, j| if i == j { T::one() } else { T::zero() })
    }

    /// A diagonal matrix.
    pub fn diagonal(d: &[T::Real]) -> Matrix<T> {
        Matrix::new(d.len(), d.len(), |i, j| {
            if i == j {
                T::from_real(d[i])
            } else {
                T::zero()
            }
        })
    }

    pub fn view(&mut self) -> Mat<'_, T> {
        Mat::packed(&mut self.data, self.rows, self.cols)
    }

    pub fn at(&self, i: usize, j: usize) -> T {
        self.data[i + j * self.rows]
    }

    pub fn block(&self, i: usize, j: usize, rows: usize, cols: usize) -> Matrix<T> {
        Matrix::new(rows, cols, |k, l| self.at(i + k, j + l))
    }

    pub fn adjoint(&self) -> Matrix<T> {
        Matrix::new(self.cols, self.rows, |i, j| self.at(j, i).conj())
    }

    /// The elements on and above the diagonal.
    pub fn upper(&self) -> Matrix<T> {
        Matrix::new(self.rows, self.cols, |i, j| {
            if i <= j { self.at(i, j) } else { T::zero() }
        })
    }

    /// Multiplies every element by a real number.
    pub fn scaled(&self, k: f64) -> Matrix<T> {
        let k = T::Real::from_f64(k);
        Matrix::new(self.rows, self.cols, |i, j| self.at(i, j).mul_real(k))
    }

    /// The product, by the definition.
    pub fn mul(&self, other: &Matrix<T>) -> Matrix<T> {
        assert_eq!(self.cols, other.rows);
        let mut out = Matrix::zeros(self.rows, other.cols);
        for j in 0..other.cols {
            for k in 0..self.cols {
                let f = other.at(k, j);
                for i in 0..self.rows {
                    out.data[i + j * self.rows] += self.at(i, k) * f;
                }
            }
        }
        out
    }

    /// The largest magnitude of an element.
    pub fn max(&self) -> f64 {
        self.data.iter().map(|&x| size(x)).fold(0.0, f64::max)
    }

    /// The largest magnitude of an element of the difference; NaN if there is one.
    pub fn distance(&self, other: &Matrix<T>) -> f64 {
        assert!(self.rows == other.rows && self.cols == other.cols);
        let differences = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(&x, &y)| size(x - y));
        differences.fold(0.0, |max, x| if x > max || x.is_nan() { x } else { max })
    }

    /// How far the columns are from being orthonormal.
    pub fn orthogonality(&self) -> f64 {
        self.adjoint()
            .mul(self)
            .distance(&Matrix::identity(self.cols, self.cols))
    }
}
