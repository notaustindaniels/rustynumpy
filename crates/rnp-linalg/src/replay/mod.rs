//! Adapters for the old branch's private BLAS and LAPACK tests.
//!
//! The recorded drivers use the ILP64 Fortran calling convention, including
//! mutable arguments and leading dimensions. Work on copies of the actual
//! bytes. No borrowed ndarray memory, pointer arithmetic or foreign BLAS is
//! needed. Only the replay feature compiles this module.

use crate::blas::{Diag, Op, Side, Uplo};
use crate::{Mat, Scalar, Vct};
use rnp_math::{Complex, Float, c64, c128};
use std::cell::{RefCell, RefMut};
use std::ops::{Deref, DerefMut};

mod blas;
mod eigen;
mod factor;
mod steps;
mod svd;
mod symmetric;
mod util;

trait Native: Copy {
    fn read(bytes: &[u8]) -> Self;
    fn write(self, bytes: &mut [u8]);
}

macro_rules! real {
    ($($t:ty),+) => {$(
        impl Native for $t {
            fn read(bytes: &[u8]) -> Self {
                Self::from_ne_bytes(bytes[..size_of::<Self>()].try_into().unwrap())
            }
            fn write(self, bytes: &mut [u8]) {
                bytes[..size_of::<Self>()].copy_from_slice(&self.to_ne_bytes());
            }
        }
    )+};
}
real!(f32, f64, i64);

impl<R: Native> Native for Complex<R> {
    fn read(bytes: &[u8]) -> Self {
        Self::new(R::read(bytes), R::read(&bytes[size_of::<R>()..]))
    }
    fn write(self, bytes: &mut [u8]) {
        self.re.write(bytes);
        self.im.write(&mut bytes[size_of::<R>()..]);
    }
}

struct Buffer<'a, T: Native> {
    raw: RefMut<'a, Vec<u8>>,
    data: Vec<T>,
}

impl<T: Native> Deref for Buffer<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.data
    }
}
impl<T: Native> DerefMut for Buffer<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.data
    }
}
impl<T: Native> Drop for Buffer<'_, T> {
    fn drop(&mut self) {
        for (&v, bytes) in self
            .data
            .iter()
            .zip(self.raw.chunks_exact_mut(size_of::<T>()))
        {
            v.write(bytes);
        }
    }
}

impl<T: Native> Buffer<'_, T> {
    fn mat(&mut self, m: usize, n: usize, ld: usize) -> Mat<'_, T> {
        Mat::new(self, m, n, ld)
    }
    fn op(&mut self, t: Op, m: usize, n: usize, ld: usize) -> Mat<'_, T> {
        if t == Op::N {
            self.mat(m, n, ld)
        } else {
            self.mat(n, m, ld)
        }
    }
    fn vector(&mut self, n: usize, inc: usize) -> Vct<'_, T> {
        if n == 0 {
            Vct::new(&mut self[..0])
        } else {
            self.mat(1, n, inc).row(0)
        }
    }
}

struct Args(Vec<RefCell<Vec<u8>>>);

impl Args {
    fn info(&self, index: usize, value: Result<(), crate::lapack::Error>) {
        use crate::lapack::Error;
        self.set(
            index,
            match value {
                Ok(()) => 0_i64,
                Err(Error::Singular(i)) => (i + 1) as i64,
                Err(Error::NotPositiveDefinite(i) | Error::NoConvergence(i)) => i as i64,
                Err(Error::BadInput) => -1,
            },
        );
    }
    fn get<T: Native>(&self, i: usize) -> T {
        T::read(&self.0[i].borrow())
    }
    fn set<T: Native>(&self, i: usize, x: T) {
        x.write(&mut self.0[i].borrow_mut());
    }
    fn n(&self, i: usize) -> usize {
        usize::try_from(self.get::<i64>(i)).expect("negative dimension")
    }
    fn flag(&self, i: usize) -> u8 {
        self.0[i].borrow()[0].to_ascii_uppercase()
    }
    fn side(&self, i: usize) -> Side {
        match self.flag(i) {
            b'L' => Side::Left,
            b'R' => Side::Right,
            _ => panic!("expected L or R"),
        }
    }
    fn uplo(&self, i: usize) -> Uplo {
        match self.flag(i) {
            b'L' => Uplo::Lower,
            b'U' => Uplo::Upper,
            _ => panic!("expected L or U"),
        }
    }
    fn op(&self, i: usize) -> Op {
        match self.flag(i) {
            b'N' => Op::N,
            b'T' => Op::T,
            b'C' => Op::C,
            _ => panic!("expected N, T or C"),
        }
    }
    fn diag(&self, i: usize) -> Diag {
        match self.flag(i) {
            b'N' => Diag::NonUnit,
            b'U' => Diag::Unit,
            _ => panic!("expected N or U"),
        }
    }
    fn buf<T: Native>(&self, i: usize) -> Buffer<'_, T> {
        let raw = self.0[i].borrow_mut();
        assert!(raw.len().is_multiple_of(size_of::<T>()));
        let data = raw.chunks_exact(size_of::<T>()).map(T::read).collect();
        Buffer { raw, data }
    }
}

fn dispatch<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) -> Option<f64> {
    blas::apply::<T>(name, a)
        .or_else(|| util::apply::<T>(name, a))
        .or_else(|| factor::apply::<T>(name, a))
        .or_else(|| eigen::apply::<T>(name, a))
        .or_else(|| steps::apply::<T>(name, a))
        .or_else(|| symmetric::apply::<T>(name, a))
        .or_else(|| svd::apply::<T>(name, a))
}

/// Invoke one routine on the supplied native-endian arrays. Flag arguments
/// are one byte each and integer arguments are signed 64-bit values.
pub fn run(kind: u8, name: &str, buffers: Vec<Vec<u8>>) -> Option<(f64, Vec<Vec<u8>>)> {
    let args = Args(buffers.into_iter().map(RefCell::new).collect());
    let value = match kind {
        b's' => dispatch::<f32>(name, &args),
        b'd' => dispatch::<f64>(name, &args),
        b'c' => dispatch::<c64>(name, &args),
        b'z' => dispatch::<c128>(name, &args),
        _ => None,
    }?;
    Some((value, args.0.into_iter().map(RefCell::into_inner).collect()))
}
