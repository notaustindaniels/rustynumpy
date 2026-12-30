//! Matrix products for the types that BLAS does not know, and for the shapes and strides
//! that NumPy does not give to BLAS (`@TYPE@_matmul_inner_noblas`).
//!
//! NumPy computes one element of the result after the other, which is slow because it
//! reads the second matrix column by column. Here, whole rows of the result are summed up
//! at the same time. Every element still gets its terms in the same order, so floating
//! point results and flags are the same.

use crate::loops::isa::Body;
use crate::math::{Complex, Float, cmath, f16, fpstatus};
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// The element types, by the way in which NumPy sums up their products.
pub(in crate::loops) trait Term: Copy + 'static {
    /// The type of the sums.
    type Sum: Copy + 'static;
    const ZERO: Self::Sum;
    /// Whether elements are used as they are, that is, `Sum` is `Self` and
    /// [`widen`](Term::widen) does nothing.
    const PLAIN: bool;
    /// Whether the order of the terms does not matter.
    const ANY_ORDER: bool;

    fn widen(self) -> Self::Sum;
    fn narrow(sum: Self::Sum) -> Self;
    /// Whether [`add_product`](Term::add_product) may raise floating point flags that do
    /// not belong to it, because the compiler merges several operations.
    const STRAY_FLAGS: bool = false;

    /// `sum + a * b`
    fn add_product(sum: Self::Sum, a: Self::Sum, b: Self::Sum) -> Self::Sum;
    /// `sum + a * b` for loops that are not vectorised. The flags are always right.
    #[inline(always)]
    fn add_one_product(sum: Self::Sum, a: Self::Sum, b: Self::Sum) -> Self::Sum {
        Self::add_product(sum, a, b)
    }
    /// Whether further terms cannot change the sum.
    #[inline(always)]
    fn is_final(_sum: Self::Sum) -> bool {
        false
    }
}

// Signed integers use these, too. Sums and products wrap, so that makes no difference.
macro_rules! impl_term_for_integers {
    ($($t:ty),*) => {$(
        impl Term for $t {
            type Sum = $t;
            const ZERO: $t = 0;
            const PLAIN: bool = true;
            const ANY_ORDER: bool = true;

            #[inline(always)]
            fn widen(self) -> $t {
                self
            }
            #[inline(always)]
            fn narrow(sum: $t) -> $t {
                sum
            }
            #[inline(always)]
            fn add_product(sum: $t, a: $t, b: $t) -> $t {
                sum.wrapping_add(a.wrapping_mul(b))
            }
        }
    )*};
}
impl_term_for_integers!(u8, u16, u32, u64);

/// An element of a `bool` array, where every byte other than 0 is true.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(in crate::loops) struct Bool(u8);

impl Term for Bool {
    type Sum = u8;
    const ZERO: u8 = 0;
    const PLAIN: bool = false;
    const ANY_ORDER: bool = true;

    #[inline(always)]
    fn widen(self) -> u8 {
        (self.0 != 0) as u8
    }
    #[inline(always)]
    fn narrow(sum: u8) -> Bool {
        Bool(sum)
    }
    #[inline(always)]
    fn add_product(sum: u8, a: u8, b: u8) -> u8 {
        sum | (a & b)
    }
    #[inline(always)]
    fn is_final(sum: u8) -> bool {
        sum != 0
    }
}

impl Term for f16 {
    type Sum = f32;
    const ZERO: f32 = 0.0;
    const PLAIN: bool = false;
    const ANY_ORDER: bool = false;

    #[inline(always)]
    fn widen(self) -> f32 {
        self.to_f32()
    }
    #[inline(always)]
    fn narrow(sum: f32) -> f16 {
        f16::from_f32(sum)
    }
    #[inline(always)]
    fn add_product(sum: f32, a: f32, b: f32) -> f32 {
        sum + a * b
    }
}

macro_rules! impl_term_for_floats {
    ($($t:ty),*) => {$(
        impl Term for $t {
            type Sum = $t;
            const ZERO: $t = <$t as Float>::ZERO;
            const PLAIN: bool = true;
            const ANY_ORDER: bool = false;

            #[inline(always)]
            fn widen(self) -> $t {
                self
            }
            #[inline(always)]
            fn narrow(sum: $t) -> $t {
                sum
            }
            #[inline(always)]
            fn add_product(sum: $t, a: $t, b: $t) -> $t {
                sum + a * b
            }
        }
    )*};
}
impl_term_for_floats!(f32, f64);
rnp_math::extended_only! { impl_term_for_floats!(rnp_math::LongDouble); }

impl<T: Float> Term for Complex<T> {
    type Sum = Complex<T>;
    const ZERO: Complex<T> = Complex {
        re: T::ZERO,
        im: T::ZERO,
    };
    const PLAIN: bool = true;
    const ANY_ORDER: bool = false;
    const STRAY_FLAGS: bool = true;

    #[inline(always)]
    fn widen(self) -> Complex<T> {
        self
    }
    #[inline(always)]
    fn narrow(sum: Complex<T>) -> Complex<T> {
        sum
    }
    #[inline(always)]
    fn add_product(sum: Complex<T>, a: Complex<T>, b: Complex<T>) -> Complex<T> {
        Complex {
            re: sum.re + (a.re * b.re - a.im * b.im),
            im: sum.im + (a.re * b.im + a.im * b.re),
        }
    }
    #[inline(always)]
    fn add_one_product(sum: Complex<T>, a: Complex<T>, b: Complex<T>) -> Complex<T> {
        cmath::add(sum, cmath::multiply(a, b))
    }
}

/// A matrix of `T`, with distances in bytes.
pub(super) struct Matrix<T> {
    pub ptr: *mut u8,
    /// Distance between rows.
    pub rs: isize,
    /// Distance between columns.
    pub cs: isize,
    pub element: PhantomData<T>,
}

impl<T> Clone for Matrix<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Matrix<T> {}

impl<T: Copy> Matrix<T> {
    #[inline(always)]
    pub(super) fn new(ptr: *mut u8, rs: isize, cs: isize) -> Matrix<T> {
        Matrix {
            ptr,
            rs,
            cs,
            element: PhantomData,
        }
    }

    #[inline(always)]
    fn transposed(self) -> Matrix<T> {
        Matrix {
            rs: self.cs,
            cs: self.rs,
            ..self
        }
    }

    #[inline(always)]
    fn at(self, i: usize, j: usize) -> *mut T {
        self.ptr
            .wrapping_offset(i as isize * self.rs + j as isize * self.cs)
            .cast()
    }

    #[inline(always)]
    fn has_contiguous_rows(self) -> bool {
        self.cs == size_of::<T>() as isize
    }
}

/// Products with fewer terms than this are computed one element at a time.
const SMALL: usize = 100;
/// Most columns that are summed up at the same time.
const MAX_COLUMNS: usize = 512;
/// The part of the second matrix that is in use stays below this many bytes if possible,
/// to fit into the L2 cache.
const BLOCK_BYTES: usize = 256 << 10;

/// `C = A * B` for an `m` x `n` matrix `A` and an `n` x `p` matrix `B`.
///
/// # Safety
/// `A` and `B` must be valid for reads and `C` for writes, and `C` must not overlap them.
#[inline(always)]
pub(super) unsafe fn multiply<T: Term, const WIDTH: usize>(
    (m, n, p): (usize, usize, usize),
    a: Matrix<T>,
    b: Matrix<T>,
    c: Matrix<T>,
) {
    // SAFETY: forwarded from the caller.
    unsafe {
        if m.saturating_mul(n).saturating_mul(p) < SMALL {
            return one_by_one((m, n, p), a, b, c);
        }
        let contiguous = a.has_contiguous_rows() && b.transposed().has_contiguous_rows();
        if T::ANY_ORDER && contiguous && (m < 8 || p < 8) {
            return dot_products((m, n, p), a, b, c);
        }
        // C = A * B is the same as C^T = B^T * A^T. The number of operations, with
        // whole vectors for one of the dimensions, plus what it takes to copy a matrix.
        let lanes = (WIDTH / size_of::<T::Sum>()).max(1);
        let cost = |rows: usize, columns: usize, in_place: bool| {
            rows.saturating_mul(columns.div_ceil(lanes))
                .saturating_add(if in_place { 0 } else { columns })
        };
        let in_place = |b: Matrix<T>| T::PLAIN && b.has_contiguous_rows();
        let flags = if T::STRAY_FLAGS {
            fpstatus::take()
        } else {
            fpstatus::FpFlags::NONE
        };
        if cost(m, p, in_place(b)) <= cost(p, m, in_place(a.transposed())) {
            combine_rows::<T, WIDTH>((m, n, p), a, b, c);
        } else {
            let (a, b, c) = (a.transposed(), b.transposed(), c.transposed());
            combine_rows::<T, WIDTH>((p, n, m), b, a, c);
        }
        if T::STRAY_FLAGS {
            if !fpstatus::take().is_empty() {
                // Computing everything once more shows which flags are right.
                one_by_one((m, n, p), a, b, c);
            }
            fpstatus::raise(flags);
        }
    }
}

/// [`multiply`], one element of `C` after the other.
///
/// # Safety
/// As for [`multiply`].
#[inline(always)]
unsafe fn one_by_one<T: Term>(
    (m, n, p): (usize, usize, usize),
    a: Matrix<T>,
    b: Matrix<T>,
    c: Matrix<T>,
) {
    for i in 0..m {
        for j in 0..p {
            let mut sum = T::ZERO;
            for k in 0..n {
                // SAFETY: guaranteed by the caller.
                let (x, y) = unsafe { (a.at(i, k).read(), b.at(k, j).read()) };
                sum = T::add_one_product(sum, x.widen(), y.widen());
                if T::is_final(sum) {
                    break;
                }
            }
            // SAFETY: as above.
            unsafe { c.at(i, j).write(T::narrow(sum)) };
        }
    }
}

/// [`multiply`] for contiguous rows of `A` and columns of `B`.
///
/// # Safety
/// As for [`multiply`].
#[inline(always)]
unsafe fn dot_products<T: Term>(
    (m, n, p): (usize, usize, usize),
    a: Matrix<T>,
    b: Matrix<T>,
    c: Matrix<T>,
) {
    for i in 0..m {
        for j in 0..p {
            // SAFETY: guaranteed by the caller; elements are aligned.
            unsafe {
                let x = std::slice::from_raw_parts(a.at(i, 0), n);
                let y = std::slice::from_raw_parts(b.at(0, j), n);
                c.at(i, j).write(T::narrow(dot(x, y)));
            }
        }
    }
}

/// The sum of the products of two vectors of the same length.
#[inline(always)]
pub(in crate::loops) fn dot<T: Term>(x: &[T], y: &[T]) -> T::Sum {
    const BLOCK: usize = 1024;
    let mut sum = T::ZERO;
    for (x, y) in x.chunks(BLOCK).zip(y.chunks(BLOCK)) {
        for (x, y) in x.iter().zip(y) {
            sum = T::add_one_product(sum, x.widen(), y.widen());
        }
        if T::is_final(sum) {
            break;
        }
    }
    sum
}

/// [`multiply`], where each row of `C` is summed up from the rows of `B`.
///
/// # Safety
/// As for [`multiply`], and no dimension is 0.
#[inline(always)]
unsafe fn combine_rows<T: Term, const WIDTH: usize>(
    (m, n, p): (usize, usize, usize),
    a: Matrix<T>,
    b: Matrix<T>,
    c: Matrix<T>,
) {
    let size = size_of::<T::Sum>();
    let columns = (BLOCK_BYTES / size / n)
        .clamp(4 * WIDTH / size, MAX_COLUMNS)
        .min(p);
    // If B cannot be used as it is, copy a block of columns at a time.
    let mut copy = Vec::<T::Sum>::new();
    let in_place = T::PLAIN && b.has_contiguous_rows();
    if !in_place && copy.try_reserve_exact(n * columns).is_err() {
        // SAFETY: forwarded from the caller.
        return unsafe { one_by_one((m, n, p), a, b, c) };
    }
    let mut sums = [T::ZERO; MAX_COLUMNS];
    for start in (0..p).step_by(columns) {
        let columns = columns.min(p - start);
        // SAFETY: guaranteed by the caller. `sums` and `copy` have room for the elements
        // of one block, and if B is used in place, `Sum` is the type of its elements.
        unsafe {
            let (block, stride) = if in_place {
                (b.at(0, start).cast::<T::Sum>().cast_const(), b.rs)
            } else {
                let to = copy.as_mut_ptr();
                for k in 0..n {
                    copy_row(b.at(k, start), b.cs, to.add(k * columns), columns);
                }
                (to.cast_const(), (columns * size) as isize)
            };
            let row = |k: usize| {
                let ptr = block.wrapping_byte_offset(k as isize * stride);
                std::slice::from_raw_parts(ptr, columns)
            };
            for i in 0..m {
                let sums = &mut sums[..columns];
                sums.fill(T::ZERO);
                let mut k = 0;
                while k + 4 <= n {
                    let x: [T::Sum; 4] = std::array::from_fn(|l| a.at(i, k + l).read().widen());
                    let [y0, y1, y2, y3] = std::array::from_fn(|l| row(k + l));
                    for (j, sum) in sums.iter_mut().enumerate() {
                        let s = T::add_product(*sum, x[0], y0[j]);
                        let s = T::add_product(s, x[1], y1[j]);
                        let s = T::add_product(s, x[2], y2[j]);
                        *sum = T::add_product(s, x[3], y3[j]);
                    }
                    k += 4;
                }
                while k < n {
                    let x = a.at(i, k).read().widen();
                    for (sum, y) in sums.iter_mut().zip(row(k)) {
                        *sum = T::add_product(*sum, x, *y);
                    }
                    k += 1;
                }
                write_row(sums, c.at(i, start), c.cs);
            }
        }
    }
}

/// Copies elements that are `stride` bytes apart.
///
/// # Safety
/// `len` elements must be valid for reads at `from` and for writes at `to`.
#[inline(always)]
unsafe fn copy_row<T: Term>(from: *const T, stride: isize, to: *mut T::Sum, len: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let to = std::slice::from_raw_parts_mut(to.cast::<MaybeUninit<T::Sum>>(), len);
        if stride == size_of::<T>() as isize {
            for (to, from) in to.iter_mut().zip(std::slice::from_raw_parts(from, len)) {
                to.write(from.widen());
            }
        } else {
            for (j, to) in to.iter_mut().enumerate() {
                to.write(
                    from.wrapping_byte_offset(j as isize * stride)
                        .read()
                        .widen(),
                );
            }
        }
    }
}

/// Writes sums to elements that are `stride` bytes apart.
///
/// # Safety
/// As many elements must be valid for writes at `to`.
#[inline(always)]
unsafe fn write_row<T: Term>(sums: &[T::Sum], to: *mut T, stride: isize) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if stride == size_of::<T>() as isize {
            let to = std::slice::from_raw_parts_mut(to.cast::<MaybeUninit<T>>(), sums.len());
            for (to, &sum) in to.iter_mut().zip(sums) {
                to.write(T::narrow(sum));
            }
        } else {
            for (j, &sum) in sums.iter().enumerate() {
                to.wrapping_byte_offset(j as isize * stride)
                    .write(T::narrow(sum));
            }
        }
    }
}

/// The loop of `matmul` for any type.
pub(super) struct Multiply<T>(PhantomData<T>);

impl<T> Multiply<T> {
    pub(super) const NEW: Self = Multiply(PhantomData);
}

impl<T> Clone for Multiply<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Multiply<T> {}

impl<T: Term> Body for Multiply<T> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        let size = (dims[1] as usize, dims[2] as usize, dims[3] as usize);
        for i in 0..dims[0] {
            let operand = |k: usize| args[k].wrapping_offset(i * steps[k]);
            let a = Matrix::new(operand(0), steps[3], steps[4]);
            let b = Matrix::new(operand(1), steps[5], steps[6]);
            let c = Matrix::new(operand(2), steps[7], steps[8]);
            // SAFETY: forwarded from the caller.
            unsafe { multiply::<T, WIDTH>(size, a, b, c) };
        }
    }
}
