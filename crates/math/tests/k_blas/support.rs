//! Matrices with every kind of memory layout, and plain reference loops.

use std::sync::{Mutex, MutexGuard, PoisonError};

use rustynumpy_math::blas::cpu::{self, Level};
use rustynumpy_math::blas::{BlasScalar, RealScalar, Trans};

/// Call a generic test body for all four scalar types.
macro_rules! for_each_type {
    ($f:ident $(, $arg:expr)*) => {
        $f::<f32>($($arg),*);
        $f::<f64>($($arg),*);
        $f::<rustynumpy_math::c64>($($arg),*);
        $f::<rustynumpy_math::c128>($($arg),*);
    };
}

/// Levels with kernels of their own that this machine can run.
pub fn levels() -> Vec<Level> {
    [Level::Base, Level::V3, Level::V4].into_iter().filter(|&l| l <= cpu::detected()).collect()
}

/// Tests that change the number of threads take this lock.
pub fn thread_settings() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn pick<X: Copy>(&mut self, from: &[X]) -> X {
        from[self.below(from.len())]
    }
    /// Integer components in `-4..=4`.
    pub fn int<T: BlasScalar>(&mut self) -> T {
        let mut part = || T::Real::from_f64_real(self.below(9) as f64 - 4.0);
        let re = part();
        T::from_parts(re, part())
    }
    /// Components in `[-1, 1)`.
    pub fn uniform<T: BlasScalar>(&mut self) -> T {
        let mut part = || T::Real::from_f64_real((self.next() >> 11) as f64 / 2f64.powi(52) - 1.0);
        let re = part();
        T::from_parts(re, part())
    }
}

/// A matrix without a memory layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid<T> {
    pub rows: usize,
    pub cols: usize,
    data: Vec<T>,
}

impl<T: BlasScalar> Grid<T> {
    pub fn new(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> T) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for j in 0..cols {
            for i in 0..rows {
                data.push(f(i, j));
            }
        }
        Grid { rows, cols, data }
    }
    pub fn ints(rows: usize, cols: usize, rng: &mut Rng) -> Self {
        Grid::new(rows, cols, |_, _| rng.int())
    }
    pub fn uniform(rows: usize, cols: usize, rng: &mut Rng) -> Self {
        Grid::new(rows, cols, |_, _| rng.uniform())
    }
    pub fn nan(rows: usize, cols: usize) -> Self {
        Grid::new(rows, cols, |_, _| nan())
    }
    pub fn at(&self, i: usize, j: usize) -> T {
        assert!(i < self.rows && j < self.cols);
        self.data[i + j * self.rows]
    }
    pub fn set(&mut self, i: usize, j: usize, v: T) {
        assert!(i < self.rows && j < self.cols);
        self.data[i + j * self.rows] = v;
    }
    pub fn map(&self, mut f: impl FnMut(usize, usize, T) -> T) -> Self {
        Grid::new(self.rows, self.cols, |i, j| f(i, j, self.at(i, j)))
    }
    pub fn op(&self, trans: Trans) -> Self {
        let at = |i, j| if trans.is_transposed() { self.at(j, i) } else { self.at(i, j) };
        let (rows, cols) =
            if trans.is_transposed() { (self.cols, self.rows) } else { (self.rows, self.cols) };
        Grid::new(rows, cols, |i, j| at(i, j).conj_if(trans.is_conj()))
    }
    /// The matrix product, by the definition.
    pub fn times(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows);
        Grid::new(self.rows, other.cols, |i, j| {
            let mut sum = T::ZERO;
            for l in 0..self.cols {
                sum += self.at(i, l) * other.at(l, j);
            }
            sum
        })
    }
    /// `alpha * self + beta * other`, where a zero `beta` hides `other`.
    pub fn combine(&self, alpha: T, beta: T, other: &Self) -> Self {
        self.map(|i, j, v| {
            let v = if alpha == T::ZERO { T::ZERO } else { alpha * v };
            if beta == T::ZERO { v } else { v + beta * other.at(i, j) }
        })
    }
    pub fn bits(&self) -> Vec<(u64, u64)> {
        self.data
            .iter()
            .map(|v| (v.real().to_f64().to_bits(), v.imag().to_f64().to_bits()))
            .collect()
    }
}

pub fn nan<T: BlasScalar>() -> T {
    T::from_parts(T::Real::NAN, T::Real::NAN)
}

/// Marks memory between the elements of a matrix.
fn padding<T: BlasScalar>() -> T {
    T::from_f64(-987654.0)
}

/// How the elements of a matrix are spread over memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    /// Contiguous columns, the given number of elements between them.
    Columns(usize),
    /// Contiguous rows, the given number of elements between them.
    Rows(usize),
    /// Columns or rows that run backwards in memory.
    ReversedColumns,
    ReversedRows,
    /// Forward along columns, but the last column comes first, and vice versa.
    LastColumnFirst,
    LastRowFirst,
    /// No contiguous direction.
    Scattered,
    ScatteredBackwards,
}

pub const LAYOUTS: [Layout; 10] = [
    Layout::Columns(0),
    Layout::Columns(3),
    Layout::Rows(0),
    Layout::Rows(3),
    Layout::ReversedColumns,
    Layout::ReversedRows,
    Layout::LastColumnFirst,
    Layout::LastRowFirst,
    Layout::Scattered,
    Layout::ScatteredBackwards,
];

/// A matrix in memory, surrounded and interspersed with padding.
pub struct Stored<T> {
    buf: Vec<T>,
    start: isize,
    pub rows: usize,
    pub cols: usize,
    pub rs: isize,
    pub cs: isize,
}

impl<T: BlasScalar> Stored<T> {
    pub fn new(grid: &Grid<T>, layout: Layout) -> Self {
        let (m, n) = (grid.rows.max(1) as isize, grid.cols.max(1) as isize);
        let (rs, cs) = match layout {
            Layout::Columns(pad) => (1, m + pad as isize),
            Layout::Rows(pad) => (n + pad as isize, 1),
            Layout::ReversedColumns => (-1, m + 1),
            Layout::ReversedRows => (n + 1, -1),
            Layout::LastColumnFirst => (1, -m - 1),
            Layout::LastRowFirst => (-n - 1, 1),
            Layout::Scattered => (2, 2 * m + 1),
            Layout::ScatteredBackwards => (-2 * n - 1, -2),
        };
        Self::with_strides(grid, rs, cs)
    }

    pub fn with_strides(grid: &Grid<T>, rs: isize, cs: isize) -> Self {
        const MARGIN: isize = 9;
        let ends = [(grid.rows as isize - 1).max(0) * rs, (grid.cols as isize - 1).max(0) * cs];
        let low: isize = ends.iter().map(|&e| e.min(0)).sum();
        let high: isize = ends.iter().map(|&e| e.max(0)).sum();
        let mut stored = Stored {
            buf: vec![padding(); (high - low + 1 + 2 * MARGIN) as usize],
            start: MARGIN - low,
            rows: grid.rows,
            cols: grid.cols,
            rs,
            cs,
        };
        for j in 0..grid.cols {
            for i in 0..grid.rows {
                let p = stored.index(i, j);
                stored.buf[p] = grid.at(i, j);
            }
        }
        stored
    }

    fn index(&self, i: usize, j: usize) -> usize {
        (self.start + i as isize * self.rs + j as isize * self.cs) as usize
    }
    pub fn ptr(&self) -> *const T {
        // SAFETY: `start` is inside of the buffer.
        unsafe { self.buf.as_ptr().offset(self.start) }
    }
    pub fn ptr_mut(&mut self) -> *mut T {
        // SAFETY: as above.
        unsafe { self.buf.as_mut_ptr().offset(self.start) }
    }
    /// The elements. Panics if the padding was changed.
    #[track_caller]
    pub fn load(&self) -> Grid<T> {
        let mut rest = self.buf.clone();
        let grid = Grid::new(self.rows, self.cols, |i, j| {
            std::mem::replace(&mut rest[self.index(i, j)], padding())
        });
        assert!(rest.iter().all(|&v| v == padding()), "memory outside of the matrix was changed");
        grid
    }
}

/// A vector stored with stride `inc`.
pub fn stored_vector<T: BlasScalar>(x: &Grid<T>, inc: isize) -> Stored<T> {
    assert_eq!(x.cols, 1);
    Stored::with_strides(x, inc, 1)
}

/// Fail with the first difference. `NaN` equals only `NaN`; `-0.0` equals `0.0`.
#[track_caller]
pub fn assert_same<T: BlasScalar>(got: &Grid<T>, want: &Grid<T>, what: impl Fn() -> String) {
    assert_eq!((got.rows, got.cols), (want.rows, want.cols));
    let same = |a: T::Real, b: T::Real| a == b || (a.is_nan() && b.is_nan());
    for j in 0..got.cols {
        for i in 0..got.rows {
            let (g, w) = (got.at(i, j), want.at(i, j));
            assert!(
                same(g.real(), w.real()) && same(g.imag(), w.imag()),
                "{}: element ({i}, {j}) is {g:?} instead of {w:?}",
                what()
            );
        }
    }
}

/// Fail if a difference exceeds `limit` units of epsilon.
#[track_caller]
pub fn assert_close<T: BlasScalar>(
    got: &Grid<T>,
    want: &Grid<T>,
    limit: f64,
    what: impl Fn() -> String,
) {
    assert_eq!((got.rows, got.cols), (want.rows, want.cols));
    for j in 0..got.cols {
        for i in 0..got.rows {
            let (g, w) = (got.at(i, j), want.at(i, j));
            let error = (g - w).abs().to_f64() / T::Real::EPSILON.to_f64();
            assert!(
                error <= limit,
                "{}: element ({i}, {j}) is {g:?} instead of {w:?}, off by {error} eps",
                what()
            );
        }
    }
}
