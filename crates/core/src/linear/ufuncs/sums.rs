//! Sums of products in the order of the elements: the `noblas` loops of `umath/matmul.c.src`
//! and the `dot` functions of `multiarray/arraytypes.c.src`.

use std::any::TypeId;
use std::marker::PhantomData;
use std::mem::size_of;

use rustynumpy_math::half;

use crate::element::{Complex, Element, f16};
use crate::error::Result;
use crate::loops::kernel::Kernel;
use crate::ufunc::LoopCtx;

/// How to sum the products of elements of type `T`.
pub trait Rule<T>: 'static {
    /// The type of the sum, which may be more precise than the elements.
    type Sum: Copy + 'static;
    /// Is the product `conj(x) * y`?
    const CONJUGATES: bool;
    /// `sum += x * y`
    fn add(sum: Self::Sum, x: T, y: T) -> Self::Sum;
    fn zero() -> Self::Sum;
    fn finish(sum: Self::Sum) -> T;
    /// Can no further product change the sum?
    #[inline(always)]
    fn is_final(_sum: Self::Sum) -> bool {
        false
    }
}

/// `x * y`
pub struct Plain;
/// `conj(x) * y`, where complex numbers are summed in double precision (`vecdot`).
pub struct Conjugate;
/// `conj(x) * y`, summed in the precision of the elements (`vdot`).
pub struct ConjugateNarrow;

/// Sums in the type of the elements: `add` is a closure of sum and factors.
macro_rules! rule {
    ($rule:ty, $t:ty, $conj:expr, $sum:ty, $zero:expr, $add:expr, $finish:expr) => {
        impl Rule<$t> for $rule {
            type Sum = $sum;
            const CONJUGATES: bool = $conj;
            #[inline(always)]
            fn add(sum: $sum, x: $t, y: $t) -> $sum {
                let add: fn($sum, $t, $t) -> $sum = $add;
                add(sum, x, y)
            }
            #[inline(always)]
            fn zero() -> $sum {
                $zero
            }
            #[inline(always)]
            fn finish(sum: $sum) -> $t {
                let finish: fn($sum) -> $t = $finish;
                finish(sum)
            }
        }
    };
}
/// The same rule for all three: there is nothing to conjugate.
macro_rules! real_rules {
    ($($t:ty)*; $sum:ty, $zero:expr, $add:expr, $finish:expr) => {$(
        rule!(Plain, $t, false, $sum, $zero, $add, $finish);
        rule!(Conjugate, $t, false, $sum, $zero, $add, $finish);
        rule!(ConjugateNarrow, $t, false, $sum, $zero, $add, $finish);
    )*};
}
macro_rules! integer_rules {
    ($($t:ty)*) => {$(
        real_rules!($t; $t, 0, |sum, x, y| sum.wrapping_add(x.wrapping_mul(y)), |sum| sum);
    )*};
}
integer_rules!(i8 u8 i16 u16 i32 u32 i64 u64);
real_rules!(f32; f32, 0.0, |sum, x, y| sum + x * y, |sum| sum);
real_rules!(f64; f64, 0.0, |sum, x, y| sum + x * y, |sum| sum);
real_rules!(f16; f32, 0.0, |sum, x, y| sum + half::to_f32(x) * half::to_f32(y), half::from_f32);

macro_rules! bool_rules {
    ($($rule:ty)*) => {$(
        impl Rule<bool> for $rule {
            type Sum = bool;
            const CONJUGATES: bool = false;
            #[inline(always)]
            fn add(sum: bool, x: bool, y: bool) -> bool {
                sum | (x & y)
            }
            #[inline(always)]
            fn zero() -> bool {
                false
            }
            #[inline(always)]
            fn finish(sum: bool) -> bool {
                sum
            }
            #[inline(always)]
            fn is_final(sum: bool) -> bool {
                sum
            }
        }
    )*};
}
bool_rules!(Plain Conjugate ConjugateNarrow);

macro_rules! complex_rules {
    ($($t:ty)*) => {$(
        rule!(Plain, Complex<$t>, false, Complex<$t>, Complex::new(0.0, 0.0),
            |sum, x, y| Complex::new(
                sum.re + (x.re * y.re - x.im * y.im),
                sum.im + (x.re * y.im + x.im * y.re),
            ),
            |sum| sum);
        rule!(ConjugateNarrow, Complex<$t>, true, Complex<$t>, Complex::new(0.0, 0.0),
            |sum, x, y| Complex::new(
                sum.re + (x.re * y.re + x.im * y.im),
                sum.im + (x.re * y.im - x.im * y.re),
            ),
            |sum| sum);
        rule!(Conjugate, Complex<$t>, true, Complex<f64>, Complex::new(0.0, 0.0),
            |sum, x, y| Complex::new(
                sum.re + (x.re * y.re + x.im * y.im) as f64,
                sum.im + (x.re * y.im - x.im * y.re) as f64,
            ),
            |sum| Complex::new(sum.re as $t, sum.im as $t));
    )*};
}
complex_rules!(f32 f64);

/// Elements between two checks whether the sum is final.
const RUN: usize = 1024;

/// The sum of the products of `n` elements.
///
/// # Safety
/// Both operands must be valid for `n` elements at their steps.
#[inline(always)]
pub unsafe fn sum<T: Element, R: Rule<T>>(
    x: *const u8,
    sx: isize,
    y: *const u8,
    sy: isize,
    n: usize,
) -> R::Sum {
    let size = size_of::<T>();
    let mut sum = R::zero();
    for start in (0..n).step_by(RUN) {
        let len = (n - start).min(RUN);
        // SAFETY: element `start` exists.
        let (x, y) = unsafe { (x.offset(start as isize * sx), y.offset(start as isize * sy)) };
        unsafe {
            if sx == size as isize && sy == size as isize {
                for i in 0..len {
                    sum = R::add(sum, T::read(x.add(i * size)), T::read(y.add(i * size)));
                }
            } else {
                for i in 0..len as isize {
                    sum = R::add(sum, T::read(x.offset(i * sx)), T::read(y.offset(i * sy)));
                }
            }
        }
        if R::is_final(sum) {
            break;
        }
    }
    sum
}

/// The matrices of one product: `m` by `n` times `n` by `p`. Steps are in bytes.
#[derive(Clone, Copy)]
pub struct Shape {
    pub m: usize,
    pub n: usize,
    pub p: usize,
    pub a_m: isize,
    pub a_n: isize,
    pub b_n: isize,
    pub b_p: isize,
    pub o_m: isize,
    pub o_p: isize,
}

impl Shape {
    /// From the arguments of a loop of `matmul`.
    #[inline(always)]
    pub fn new(dims: &[usize], steps: &[isize]) -> Shape {
        Shape {
            m: dims[1],
            n: dims[2],
            p: dims[3],
            a_m: steps[3],
            a_n: steps[4],
            b_n: steps[5],
            b_p: steps[6],
            o_m: steps[7],
            o_p: steps[8],
        }
    }
}

/// The operands of iteration `i` of a loop with three.
///
/// Neither here nor in the other loops for small matrices `map` or `from_fn` of arrays are used:
/// the compiler leaves calls of them in functions for a higher CPU level, which take most of the time.
///
/// # Safety
/// The iteration must exist.
#[inline(always)]
pub unsafe fn operands(args: &[*mut u8], steps: &[isize], i: isize) -> [*mut u8; 3] {
    unsafe {
        [args[0].offset(i * steps[0]), args[1].offset(i * steps[1]), args[2].offset(i * steps[2])]
    }
}

/// Loops are compiled separately for sums of up to this many products, which matters to stacks of
/// small matrices.
const UNROLLED: usize = 4;

/// Do the same for constants as for other values of a variable.
macro_rules! unrolled {
    ($n:ident => $loop:expr) => {
        match $n {
            2 => {
                let $n = 2;
                $loop
            }
            3 => {
                let $n = 3;
                $loop
            }
            UNROLLED => {
                let $n = UNROLLED;
                $loop
            }
            $n => $loop,
        }
    };
}

/// One matrix product (`@TYPE@_matmul_inner_noblas`).
///
/// # Safety
/// The operands must be valid for `shape`, and `o` must not overlap `a` or `b`.
#[inline(always)]
pub unsafe fn matrix_product<T: Element, R: Rule<T>>(
    a: *const u8,
    b: *const u8,
    o: *mut u8,
    s: &Shape,
) {
    let size = size_of::<T>() as isize;
    // Adding multiples of the rows of `b` to a row of the result performs the same additions
    // in the same order for every element, and many elements at once.
    let tiny = s.n <= UNROLLED && s.p <= UNROLLED;
    let by_rows = sum_is_element::<T, R>() && s.p > 1 && !tiny && s.b_p == size && s.o_p == size;
    for m in 0..s.m as isize {
        // SAFETY: row `m` exists.
        let (a, o) = unsafe { (a.offset(m * s.a_m), o.offset(m * s.o_m)) };
        if by_rows {
            unsafe { row_product::<T, R>(a, b, o, s) };
            continue;
        }
        for p in 0..s.p as isize {
            unsafe {
                let sum = sum::<T, R>(a, s.a_n, b.offset(p * s.b_p), s.b_n, s.n);
                T::write(o.offset(p * s.o_p), R::finish(sum));
            }
        }
    }
}

/// The matrix products of all iterations of a loop.
///
/// # Safety
/// As for [`matrix_product`].
#[inline(always)]
unsafe fn matrix_products<T: Element, R: Rule<T>>(
    args: &[*mut u8],
    count: usize,
    steps: &[isize],
    shape: &Shape,
) {
    let (n, size) = (shape.n, size_of::<T>() as isize);
    let square = shape.m == n && shape.p == n;
    if square && shape.a_n == size && shape.b_p == size && shape.o_p == size {
        // SAFETY (all three): the matrices have these dimensions.
        match n {
            2 => return unsafe { square_products::<T, R, 2>(args, count, steps, shape) },
            3 => return unsafe { square_products::<T, R, 3>(args, count, steps, shape) },
            4 => return unsafe { square_products::<T, R, 4>(args, count, steps, shape) },
            _ => {}
        }
    }
    unrolled!(n => {
        let shape = Shape { n, ..*shape };
        for i in 0..count as isize {
            unsafe {
                let [a, b, o] = operands(args, steps, i);
                matrix_product::<T, R>(a, b, o, &shape);
            }
        }
    });
}

/// [`matrix_products`] of `N` by `N` matrices with contiguous rows. They fit into registers, which
/// makes stacks of them much quicker. The additions are the same.
///
/// # Safety
/// As for [`matrix_product`].
#[inline(always)]
unsafe fn square_products<T: Element, R: Rule<T>, const N: usize>(
    args: &[*mut u8],
    count: usize,
    steps: &[isize],
    s: &Shape,
) {
    let size = size_of::<T>();
    for i in 0..count as isize {
        // SAFETY: iteration `i` exists.
        unsafe {
            let [a, b, o] = operands(args, steps, i);
            let (a, b) = (read_square::<T, N>(a, s.a_m), read_square::<T, N>(b, s.b_n));
            for (m, a) in a.iter().enumerate() {
                let mut sums = [R::zero(); N];
                for (&x, b) in a.iter().zip(&b) {
                    for p in 0..N {
                        sums[p] = R::add(sums[p], x, b[p]);
                    }
                }
                let o = o.offset(m as isize * s.o_m);
                for (p, sum) in sums.into_iter().enumerate() {
                    T::write(o.add(p * size), R::finish(sum));
                }
            }
        }
    }
}

/// The elements of an `N` by `N` matrix with contiguous rows.
///
/// # Safety
/// `x` must be valid for them.
#[inline(always)]
unsafe fn read_square<T: Element, const N: usize>(x: *const u8, step: isize) -> [[T; N]; N] {
    unsafe {
        let mut elements = [[T::read(x); N]; N];
        for (i, row) in elements.iter_mut().enumerate() {
            let x = x.offset(i as isize * step);
            for (j, element) in row.iter_mut().enumerate() {
                *element = T::read(x.add(j * size_of::<T>()));
            }
        }
        elements
    }
}

/// Do the sums have the type of the elements?
#[inline(always)]
fn sum_is_element<T: Element, R: Rule<T>>() -> bool {
    TypeId::of::<R::Sum>() == TypeId::of::<T>()
}

/// `o = a @ b` for a vector `a` and contiguous rows of `b`, for sums that are elements.
#[inline(always)]
unsafe fn row_product<T: Element, R: Rule<T>>(a: *const u8, b: *const u8, o: *mut u8, s: &Shape) {
    debug_assert!(sum_is_element::<T, R>());
    let size = size_of::<T>();
    unsafe {
        for p in 0..s.p {
            T::write(o.add(p * size), R::finish(R::zero()));
        }
        for n in 0..s.n as isize {
            let x = T::read(a.offset(n * s.a_n));
            let b = b.offset(n * s.b_n);
            for p in 0..s.p {
                let (o, y) = (o.add(p * size), T::read(b.add(p * size)));
                // `T` and `R::Sum` are the same type.
                let sum: R::Sum = std::mem::transmute_copy(&T::read(o));
                T::write(o, R::finish(R::add(sum, x, y)));
            }
        }
    }
}

/// `(m,n),(n,p)->(m,p)`
pub struct MatMul<T, R>(PhantomData<(T, R)>);
impl<T: Element, R: Rule<T>> Kernel for MatMul<T, R> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        unsafe { matrix_products::<T, R>(args, dims[0], steps, &Shape::new(dims, steps)) };
        Ok(())
    }
}

/// `(m,n),(n)->(m)`
pub struct MatVec<T, R>(PhantomData<(T, R)>);
impl<T: Element, R: Rule<T>> Kernel for MatVec<T, R> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (count, m, n) = (dims[0], dims[1], dims[2]);
        let [a_m, a_n, x_n, o_m] = [steps[3], steps[4], steps[5], steps[6]];
        unrolled!(n => for i in 0..count as isize {
            unsafe {
                let [a, x, o] = operands(args, steps, i);
                for j in 0..m as isize {
                    let sum = sum::<T, R>(a.offset(j * a_m), a_n, x, x_n, n);
                    T::write(o.offset(j * o_m), R::finish(sum));
                }
            }
        });
        Ok(())
    }
}

/// `(n),(n,m)->(m)`
pub struct VecMat<T, R>(PhantomData<(T, R)>);
impl<T: Element, R: Rule<T>> Kernel for VecMat<T, R> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let shape = Shape {
            m: 1,
            n: dims[1],
            p: dims[2],
            a_m: 0,
            a_n: steps[3],
            b_n: steps[4],
            b_p: steps[5],
            o_m: 0,
            o_p: steps[6],
        };
        unsafe { matrix_products::<T, R>(args, dims[0], steps, &shape) };
        Ok(())
    }
}

/// `(n),(n)->()`
pub struct VecDot<T, R>(PhantomData<(T, R)>);
impl<T: Element, R: Rule<T>> Kernel for VecDot<T, R> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (count, n) = (dims[0], dims[1]);
        unrolled!(n => for i in 0..count as isize {
            unsafe {
                let [x, y, o] = operands(args, steps, i);
                T::write(o, R::finish(sum::<T, R>(x, steps[3], y, steps[4], n)));
            }
        });
        Ok(())
    }
}

/// Results that [`Correlate`] computes together.
const LAGS: usize = 256;

/// The products of `y` with the parts of `x` that begin at successive elements. Dimensions and
/// steps are those of [`VecDot`], where `x` advances by its core step from one result to the
/// next. Like `small_correlate`, it sums in the order of the elements.
pub struct Correlate<T>(PhantomData<T>);
impl<T: Element> Kernel for Correlate<T>
where
    Plain: Rule<T>,
{
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let size = size_of::<T>();
        let (count, n) = (dims[0], dims[1]);
        let [x, y, o] = [args[0], args[1], args[2]];
        debug_assert!(steps[0] == size as isize && steps[3] == size as isize);
        let mut sums = [<Plain as Rule<T>>::zero(); LAGS];
        for start in (0..count).step_by(LAGS) {
            let len = (count - start).min(LAGS);
            let sums = &mut sums[..len];
            sums.fill(<Plain as Rule<T>>::zero());
            // SAFETY: `x` has `count + n - 1` elements and `y` has `n`.
            unsafe {
                let y = |k: usize| T::read(y.offset(k as isize * steps[4]));
                let blocks = n - n % 4;
                for k in (0..blocks).step_by(4) {
                    let y = [y(k), y(k + 1), y(k + 2), y(k + 3)];
                    let x = x.add((start + k) * size);
                    for (i, sum) in sums.iter_mut().enumerate() {
                        let mut total = *sum;
                        for (j, y) in y.iter().enumerate() {
                            let x = T::read(x.add((i + j) * size));
                            total = <Plain as Rule<T>>::add(total, x, *y);
                        }
                        *sum = total;
                    }
                }
                for k in blocks..n {
                    let (y, x) = (y(k), x.add((start + k) * size));
                    for (i, sum) in sums.iter_mut().enumerate() {
                        *sum = <Plain as Rule<T>>::add(*sum, T::read(x.add(i * size)), y);
                    }
                }
            }
            for (i, sum) in sums.iter().enumerate() {
                // SAFETY: `o` has `count` elements.
                unsafe {
                    let o = o.offset((start + i) as isize * steps[2]);
                    T::write(o, <Plain as Rule<T>>::finish(*sum));
                }
            }
        }
        Ok(())
    }
}
