//! Column-major matrices with a padded leading dimension.

use rustynumpy_linalg::lapack::householder::StoreV;
use rustynumpy_linalg::lapack::util::Direct;
use rustynumpy_math::blas::{BlasScalar, Diag, Mat, RealScalar, Side, Trans, Uplo};
use rustynumpy_testkit::raw::{self, Raw, Value};

/// Call a generic function for all four scalar types.
macro_rules! for_each_type {
    ($f:ident $(, $arg:expr)*) => {
        $f::<f32>($($arg),*);
        $f::<f64>($($arg),*);
        $f::<rustynumpy_math::c64>($($arg),*);
        $f::<rustynumpy_math::c128>($($arg),*);
    };
}

/// Call a generic function for all four scalar types with the letter LAPACK has for
/// them.
macro_rules! for_each_letter {
    ($f:ident $(, $arg:expr)*) => {
        $f::<f32>("s" $(, $arg)*);
        $f::<f64>("d" $(, $arg)*);
        $f::<rustynumpy_math::c64>("c" $(, $arg)*);
        $f::<rustynumpy_math::c128>("z" $(, $arg)*);
    };
}

/// SplitMix64, as in `gen_lapack_factor.py`.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in `[-1, 1)`.
    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 2f64.powi(52) - 1.0
    }
    /// Components in `[-1, 1)`.
    pub fn scalar<T: BlasScalar>(&mut self) -> T {
        let re = self.uniform();
        let im = if T::IS_COMPLEX { self.uniform() } else { 0.0 };
        T::from_parts(T::Real::from_f64_real(re), T::Real::from_f64_real(im))
    }
}

/// A matrix with `ld > rows`; what is between the columns must not change.
#[derive(Clone, Debug)]
pub struct Dense<T> {
    pub rows: usize,
    pub cols: usize,
    ld: usize,
    data: Vec<T>,
}

fn padding<T: BlasScalar>() -> T {
    T::from_f64(-987654.0)
}

impl<T: BlasScalar> Dense<T> {
    pub fn new(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> T) -> Self {
        let ld = rows + 3;
        let mut data = vec![padding(); ld * cols + 1];
        for j in 0..cols {
            for i in 0..rows {
                data[i + j * ld] = f(i, j);
            }
        }
        Dense { rows, cols, ld, data }
    }
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Dense::new(rows, cols, |_, _| T::ZERO)
    }
    pub fn eye(rows: usize, cols: usize) -> Self {
        Dense::new(rows, cols, |i, j| if i == j { T::ONE } else { T::ZERO })
    }
    pub fn random(rows: usize, cols: usize, rng: &mut Rng) -> Self {
        Dense::new(rows, cols, |_, _| rng.scalar())
    }
    /// From elements in the order of columns.
    pub fn from_columns(rows: usize, cols: usize, v: &[T]) -> Self {
        assert_eq!(v.len(), rows * cols);
        Dense::new(rows, cols, |i, j| v[i + j * rows])
    }
    pub fn golden(rows: usize, cols: usize, v: &Value) -> Self
    where
        T: Raw,
    {
        Dense::from_columns(rows, cols, &raw::vec(v))
    }
    pub fn at(&self, i: usize, j: usize) -> T {
        assert!(i < self.rows && j < self.cols);
        self.data[i + j * self.ld]
    }
    pub fn set(&mut self, i: usize, j: usize, v: T) {
        assert!(i < self.rows && j < self.cols);
        self.data[i + j * self.ld] = v;
    }
    pub fn mat(&mut self) -> Mat<T> {
        Mat::from_slice(&mut self.data, self.rows, self.cols, self.ld)
    }
    /// For an operand that is only read.
    pub fn view(&self) -> Mat<T> {
        Mat::col_major(self.data.as_ptr().cast_mut(), self.rows, self.cols, self.ld)
    }
    #[track_caller]
    pub fn check_padding(&self) {
        for (p, &v) in self.data.iter().enumerate() {
            let inside = p % self.ld < self.rows && p / self.ld < self.cols;
            assert!(inside || v == padding(), "memory outside of the matrix was changed");
        }
    }
    pub fn map(&self, mut f: impl FnMut(usize, usize, T) -> T) -> Self {
        Dense::new(self.rows, self.cols, |i, j| f(i, j, self.at(i, j)))
    }
    pub fn sub(&self, i: usize, j: usize, rows: usize, cols: usize) -> Self {
        Dense::new(rows, cols, |p, q| self.at(i + p, j + q))
    }
    pub fn t(&self) -> Self {
        Dense::new(self.cols, self.rows, |i, j| self.at(j, i))
    }
    /// The adjoint.
    pub fn h(&self) -> Self {
        Dense::new(self.cols, self.rows, |i, j| self.at(j, i).conj())
    }
    pub fn op(&self, trans: Trans) -> Self {
        match trans {
            Trans::No => self.clone(),
            Trans::Trans => self.t(),
            Trans::ConjTrans => self.h(),
            Trans::Conj => self.map(|_, _, v| v.conj()),
        }
    }
    pub fn upper(&self) -> Self {
        self.map(|i, j, v| if i <= j { v } else { T::ZERO })
    }
    pub fn lower(&self) -> Self {
        self.map(|i, j, v| if i >= j { v } else { T::ZERO })
    }
    /// The lower triangle with ones on the diagonal.
    pub fn unit_lower(&self) -> Self {
        self.map(|i, j, v| {
            if i == j {
                T::ONE
            } else if i > j {
                v
            } else {
                T::ZERO
            }
        })
    }
    pub fn times(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows);
        let mut out = Dense::zeros(self.rows, other.cols);
        // SAFETY: the views belong to live matrices, and `out` is a new one.
        unsafe { out.mat().gemm(T::ONE, self.view(), other.view(), T::ZERO) };
        out
    }
    /// Largest modulus, NaN if there is one.
    pub fn max(&self) -> f64 {
        let mut max = 0.0;
        for j in 0..self.cols {
            for i in 0..self.rows {
                let v = self.at(i, j).abs().to_f64();
                if v > max || v.is_nan() {
                    max = v;
                }
            }
        }
        max
    }
    /// Largest difference, NaN if there is one.
    pub fn distance(&self, other: &Self) -> f64 {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        self.map(|i, j, v| v - other.at(i, j)).max()
    }
}

/// Fail unless every element of `got` is within `limit` of `want`.
#[track_caller]
pub fn assert_near<T: BlasScalar>(
    got: &Dense<T>,
    want: &Dense<T>,
    limit: f64,
    what: impl Fn() -> String,
) {
    got.check_padding();
    let distance = got.distance(want);
    assert!(distance <= limit, "{}: off by {distance:e}, allowed is {limit:e}", what());
}

/// The rounding unit of the type, times `n`.
pub fn units<T: BlasScalar>(n: usize) -> f64 {
    T::Real::EPSILON.to_f64() * n as f64
}

/// The options of LAPACK in golden records.
pub fn uplo(v: &Value) -> Uplo {
    match v.as_str() {
        Some("U") => Uplo::Upper,
        Some("L") => Uplo::Lower,
        _ => panic!("no triangle: {v}"),
    }
}
pub fn side(v: &Value) -> Side {
    match v.as_str() {
        Some("L") => Side::Left,
        Some("R") => Side::Right,
        _ => panic!("no side: {v}"),
    }
}
pub fn trans(v: &Value) -> Trans {
    match v.as_str() {
        Some("N") => Trans::No,
        Some("T") => Trans::Trans,
        Some("C") => Trans::ConjTrans,
        _ => panic!("no transposition: {v}"),
    }
}
pub fn diag(v: &Value) -> Diag {
    match v.as_str() {
        Some("U") => Diag::Unit,
        Some("N") => Diag::NonUnit,
        _ => panic!("no kind of diagonal: {v}"),
    }
}
pub fn direct(v: &Value) -> Direct {
    match v.as_str() {
        Some("F") => Direct::Forward,
        Some("B") => Direct::Backward,
        _ => panic!("no direction: {v}"),
    }
}
pub fn storev(v: &Value) -> StoreV {
    match v.as_str() {
        Some("C") => StoreV::Columnwise,
        Some("R") => StoreV::Rowwise,
        _ => panic!("no storage: {v}"),
    }
}
pub fn size(v: &Value) -> usize {
    v.as_u64().unwrap_or_else(|| panic!("no size: {v}")) as usize
}
pub fn sizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap_or_else(|| panic!("no list: {v}")).iter().map(size).collect()
}
pub fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("no text: {v}"))
}
