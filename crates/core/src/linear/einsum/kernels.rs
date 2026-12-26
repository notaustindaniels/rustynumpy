//! Loops that add products to the elements of the result (`multiarray/einsum_sumprod.c.src`).
//!
//! NumPy has loops for several kinds of steps, and they do not add in the same order. So the rounding
//! of a sum depends on the choice of the loop and on the number of elements per call. Vectors have
//! 128 bits here on all machines, as in NumPy, which compiles these loops only once.

use std::marker::PhantomData;
use std::mem::size_of;

use rustynumpy_math::half;
use smallvec::SmallVec;

use crate::dtype::TypeNum;
use crate::element::{Complex, Element, f16};
use crate::error::Result;
use crate::loops::kernel::{Kernel, select};
use crate::object::{BinOp, ObjectRef, runtime};
use crate::ufunc::{LoopCtx, LoopData, LoopFn};
use crate::ufuncs;

/// How the elements of a type are multiplied and added.
trait Arith: 'static {
    type Item: Element;
    /// The type of products and sums.
    type Sum: Copy + 'static;
    const ZERO: Self::Sum;
    fn load(x: Self::Item) -> Self::Sum;
    fn store(x: Self::Sum) -> Self::Item;
    fn add(x: Self::Sum, y: Self::Sum) -> Self::Sum;
    fn mul(x: Self::Sum, y: Self::Sum) -> Self::Sum;
    /// Can no further product change the sum?
    #[inline(always)]
    fn is_final(_: Self::Sum) -> bool {
        false
    }

    /// The sum of `n` contiguous elements (`@name@_sum_of_arr`).
    ///
    /// # Safety
    /// `p` must be valid for them.
    #[inline(always)]
    unsafe fn sum(p: *const u8, n: usize) -> Self::Sum {
        unsafe { single_sum::<Self>(p, n) }
    }
    /// The sum of the products of `n` contiguous elements.
    ///
    /// # Safety
    /// Both operands must be valid for them.
    #[inline(always)]
    unsafe fn dot(p: *const u8, q: *const u8, n: usize) -> Self::Sum {
        unsafe { single_dot::<Self>(p, q, n) }
    }
}

/// Numbers that are multiplied and added in their own type.
struct Plain<T>(PhantomData<T>);

/// Floating point numbers that NumPy adds up with vectors.
struct Vectors<T>(PhantomData<T>);

macro_rules! plain {
    ($wrapper:ident $t:ty; $zero:expr, $add:expr, $mul:expr; $($sums:tt)*) => {
        impl Arith for $wrapper<$t> {
            type Item = $t;
            type Sum = $t;
            const ZERO: $t = $zero;
            #[inline(always)]
            fn load(x: $t) -> $t {
                x
            }
            #[inline(always)]
            fn store(x: $t) -> $t {
                x
            }
            #[inline(always)]
            fn add(x: $t, y: $t) -> $t {
                let add: fn($t, $t) -> $t = $add;
                add(x, y)
            }
            #[inline(always)]
            fn mul(x: $t, y: $t) -> $t {
                let mul: fn($t, $t) -> $t = $mul;
                mul(x, y)
            }
            $($sums)*
        }
    };
}
/// Numbers whose sum does not depend on the order.
macro_rules! exact {
    ($t:ty; $zero:expr, $add:expr, $mul:expr; $($more:tt)*) => {
        plain!(Plain $t; $zero, $add, $mul;
            $($more)*
            #[inline(always)]
            unsafe fn sum(p: *const u8, n: usize) -> Self::Sum {
                unsafe { exact_sum::<Self>(n, |i| at::<Self>(p, i)) }
            }
            #[inline(always)]
            unsafe fn dot(p: *const u8, q: *const u8, n: usize) -> Self::Sum {
                unsafe {
                    exact_sum::<Self>(n, |i| Self::mul(at::<Self>(p, i), at::<Self>(q, i)))
                }
            }
        );
    };
}
macro_rules! integers {
    ($($t:ident)*) => {$(exact!($t; 0, $t::wrapping_add, $t::wrapping_mul;);)*};
}
exact!(bool; false, |x, y| x | y, |x, y| x & y;
    #[inline(always)]
    fn is_final(sum: bool) -> bool {
        sum
    }
);
integers!(i8 u8 i16 u16 i32 u32 i64 u64);
plain!(Vectors f32; 0.0, |x, y| x + y, |x, y| x * y;
    #[inline(always)]
    unsafe fn sum(p: *const u8, n: usize) -> f32 {
        unsafe { vector_sum::<Self, Vector32, 4>(p, n) }
    }
    #[inline(always)]
    unsafe fn dot(p: *const u8, q: *const u8, n: usize) -> f32 {
        unsafe { vector_dot::<Self, Vector32, 4>(p, q, n) }
    }
);
plain!(Vectors f64; 0.0, |x, y| x + y, |x, y| x * y;
    #[inline(always)]
    unsafe fn sum(p: *const u8, n: usize) -> f64 {
        unsafe { vector_sum::<Self, Vector64, 2>(p, n) }
    }
    #[inline(always)]
    unsafe fn dot(p: *const u8, q: *const u8, n: usize) -> f64 {
        unsafe { vector_dot::<Self, Vector64, 2>(p, q, n) }
    }
);
// This is longdouble, which has no vectors in NumPy, so the sums are made in another order.
plain!(Plain f64; 0.0, |x, y| x + y, |x, y| x * y;);
macro_rules! complex {
    ($($t:ty)*) => {$(
        plain!(Plain Complex<$t>; Complex::new(0.0, 0.0),
            |x, y| Complex::new(x.re + y.re, x.im + y.im),
            |x, y| Complex::new(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re););
    )*};
}
complex!(f32 f64);

/// Half precision, calculated in single precision.
struct Half;
impl Arith for Half {
    type Item = f16;
    type Sum = f32;
    const ZERO: f32 = 0.0;
    #[inline(always)]
    fn load(x: f16) -> f32 {
        half::to_f32(x)
    }
    #[inline(always)]
    fn store(x: f32) -> f16 {
        half::from_f32(x)
    }
    #[inline(always)]
    fn add(x: f32, y: f32) -> f32 {
        x + y
    }
    #[inline(always)]
    fn mul(x: f32, y: f32) -> f32 {
        x * y
    }
}

/// Element `i` of a contiguous operand.
///
/// # Safety
/// It must exist.
#[inline(always)]
unsafe fn at<A: Arith + ?Sized>(p: *const u8, i: usize) -> A::Sum {
    unsafe { A::load(A::Item::read(p.add(i * size_of::<A::Item>()))) }
}

/// `*out += x`
///
/// # Safety
/// `out` must be valid for an element.
#[inline(always)]
unsafe fn add_to<A: Arith>(out: *mut u8, x: A::Sum) {
    unsafe { A::Item::write(out, A::store(A::add(x, A::load(A::Item::read(out))))) }
}

/// The sum of `n` numbers that does not depend on the order. The compiler makes vectors of a simple
/// loop more reliably than of one with blocks.
#[inline(always)]
fn exact_sum<A: Arith>(n: usize, x: impl Fn(usize) -> A::Sum) -> A::Sum {
    let mut acc = A::ZERO;
    for i in 0..n {
        acc = A::add(acc, x(i));
    }
    acc
}

/// [`Arith::sum`] one by one.
///
/// # Safety
/// As there.
#[inline(always)]
unsafe fn single_sum<A: Arith + ?Sized>(p: *const u8, n: usize) -> A::Sum {
    // SAFETY: the caller has checked that the elements exist.
    let x = |i| unsafe { at::<A>(p, i) };
    let mut acc = A::ZERO;
    let mut i = 0;
    // The last block of four is added one by one.
    while n - i > 4 {
        acc = A::add(acc, A::add(A::add(x(i), x(i + 1)), A::add(x(i + 2), x(i + 3))));
        i += 4;
    }
    while i < n {
        acc = A::add(acc, x(i));
        i += 1;
    }
    acc
}

/// [`Arith::dot`] one by one.
///
/// # Safety
/// As there.
#[inline(always)]
unsafe fn single_dot<A: Arith + ?Sized>(p: *const u8, q: *const u8, n: usize) -> A::Sum {
    // SAFETY: the caller has checked that the elements exist.
    let product = |i| unsafe { A::mul(at::<A>(p, i), at::<A>(q, i)) };
    let mut acc = A::ZERO;
    let mut i = 0;
    while n - i >= 4 {
        let sum = A::add(A::add(product(i), product(i + 1)), product(i + 2));
        acc = A::add(acc, A::add(sum, product(i + 3)));
        i += 4;
    }
    while i < n {
        acc = A::add(product(i), acc);
        i += 1;
    }
    acc
}

/// A vector of 128 bits.
trait Vector<T, const L: usize>: Copy {
    fn new(x: [T; L]) -> Self;
    fn parts(self) -> [T; L];
    fn add(self, y: Self) -> Self;
    fn mul(self, y: Self) -> Self;
}

#[cfg(target_arch = "x86_64")]
mod vector {
    use std::arch::x86_64::*;
    use std::mem::transmute;

    macro_rules! vector {
        ($t:ty, $l:literal, $v:ty, $add:ident, $mul:ident) => {
            impl super::Vector<$t, $l> for $v {
                #[inline(always)]
                fn new(x: [$t; $l]) -> Self {
                    // SAFETY: both types are plain bits of the same size.
                    unsafe { transmute(x) }
                }
                #[inline(always)]
                fn parts(self) -> [$t; $l] {
                    // SAFETY: as above.
                    unsafe { transmute(self) }
                }
                #[inline(always)]
                fn add(self, y: Self) -> Self {
                    // SAFETY: all processors of this architecture have SSE2.
                    unsafe { $add(self, y) }
                }
                #[inline(always)]
                fn mul(self, y: Self) -> Self {
                    // SAFETY: as above.
                    unsafe { $mul(self, y) }
                }
            }
        };
    }
    vector!(f32, 4, __m128, _mm_add_ps, _mm_mul_ps);
    vector!(f64, 2, __m128d, _mm_add_pd, _mm_mul_pd);
    pub(super) type Vector32 = __m128;
    pub(super) type Vector64 = __m128d;
}
#[cfg(not(target_arch = "x86_64"))]
mod vector {
    impl<T, const L: usize> super::Vector<T, L> for [T; L]
    where
        T: Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
    {
        #[inline(always)]
        fn new(x: [T; L]) -> Self {
            x
        }
        #[inline(always)]
        fn parts(self) -> [T; L] {
            self
        }
        #[inline(always)]
        fn add(self, y: Self) -> Self {
            std::array::from_fn(|k| self[k] + y[k])
        }
        #[inline(always)]
        fn mul(self, y: Self) -> Self {
            std::array::from_fn(|k| self[k] * y[k])
        }
    }
    pub(super) type Vector32 = [f32; 4];
    pub(super) type Vector64 = [f64; 2];
}
use vector::{Vector32, Vector64};

/// `count` elements from number `i` on, and zeros up to `L` elements.
///
/// # Safety
/// They must exist.
#[inline(always)]
unsafe fn first<A: Arith, V: Vector<A::Sum, L>, const L: usize>(
    p: *const u8,
    i: usize,
    count: usize,
) -> V {
    let x = |k| if k < count { unsafe { at::<A>(p, i + k) } } else { A::ZERO };
    V::new(std::array::from_fn(x))
}

/// The sum of the elements of a vector, by halves.
#[inline(always)]
fn horizontal<A: Arith, V: Vector<A::Sum, L>, const L: usize>(v: V) -> A::Sum {
    let v = v.parts();
    match L {
        2 => A::add(v[0], v[1]),
        _ => A::add(A::add(v[0], v[1]), A::add(v[2], v[3])),
    }
}

/// [`Arith::sum`] with vectors of `L` elements.
///
/// # Safety
/// As there.
#[inline(always)]
unsafe fn vector_sum<A: Arith, V: Vector<A::Sum, L>, const L: usize>(
    p: *const u8,
    n: usize,
) -> A::Sum {
    // SAFETY: the caller has checked that the elements exist.
    let x = |i| unsafe { first::<A, V, L>(p, i, L) };
    let mut acc = V::new([A::ZERO; L]);
    let mut i = 0;
    while n - i >= 4 * L {
        let sum = x(i).add(x(i + L)).add(x(i + 2 * L).add(x(i + 3 * L)));
        acc = sum.add(acc);
        i += 4 * L;
    }
    while n - i >= L {
        acc = x(i).add(acc);
        i += L;
    }
    if i < n {
        // SAFETY: as above.
        acc = unsafe { first::<A, V, L>(p, i, n - i) }.add(acc);
    }
    horizontal::<A, V, L>(acc)
}

/// [`Arith::dot`] with vectors of `L` elements.
///
/// # Safety
/// As there.
#[inline(always)]
unsafe fn vector_dot<A: Arith, V: Vector<A::Sum, L>, const L: usize>(
    p: *const u8,
    q: *const u8,
    n: usize,
) -> A::Sum {
    // SAFETY: the caller has checked that the elements exist.
    let product =
        |i, count| unsafe { first::<A, V, L>(p, i, count).mul(first::<A, V, L>(q, i, count)) };
    let mut acc = V::new([A::ZERO; L]);
    let mut i = 0;
    while n - i >= 4 * L {
        let sum = product(i + 2 * L, L).add(product(i + 3 * L, L).add(acc));
        acc = product(i, L).add(product(i + L, L).add(sum));
        i += 4 * L;
    }
    while n - i >= L {
        acc = product(i, L).add(acc);
        i += L;
    }
    if i < n {
        acc = product(i, n - i).add(acc);
    }
    horizontal::<A, V, L>(acc)
}

/// The product of element `i` of all factors, from left to right. `N` is their number, or 0 if
/// it is not known when this is compiled.
///
/// # Safety
/// The element must exist.
#[inline(always)]
unsafe fn product<A: Arith, const N: usize>(
    args: &[*mut u8],
    step: impl Fn(usize) -> isize,
    i: isize,
) -> A::Sum {
    let factor = |k: usize| unsafe { A::load(A::Item::read(args[k].wrapping_offset(i * step(k)))) };
    let mut product = factor(0);
    for k in 1..if N == 0 { args.len() - 1 } else { N } {
        product = A::mul(product, factor(k));
    }
    product
}

/// Up to this many factors have loops of their own.
const FEW: usize = 3;

/// A copy of the first entries, which the compiler can keep in registers.
#[inline(always)]
fn few<T: Copy, const N: usize>(all: &[T], filler: T) -> [T; FEW + 1] {
    let all = &all[..=N];
    // One by one: a copy as a whole has to wait until every single entry has reached the cache.
    std::array::from_fn(|k| if k <= N { all[k] } else { filler })
}

type Marker<A> = PhantomData<fn() -> A>;

/// A loop along the innermost axis.
trait Row: 'static {
    /// # Safety
    /// The operands must be valid for `n` elements at their steps, and `n` must not be 0.
    unsafe fn row(args: &[*mut u8], n: usize, steps: &[isize]);
}

/// The same loop for all rows along the next axis: `dims` has the lengths of both, and `steps` those
/// along a row and then those from row to row. `N` is the number of factors, or 0.
struct Rows<R, const N: usize>(Marker<R>);
impl<R: Row, const N: usize> Kernel for Rows<R, N> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (n, rows) = (dims[0], dims[1]);
        let (steps, outer) = steps.split_at(args.len());
        if N == 0 {
            let mut args: SmallVec<[*mut u8; 8]> = SmallVec::from_slice(args);
            for _ in 0..rows {
                // SAFETY: as described for `call`.
                unsafe { R::row(&args, n, steps) };
                for (p, step) in args.iter_mut().zip(outer) {
                    *p = p.wrapping_offset(*step);
                }
            }
            return Ok(());
        }
        let mut args = few::<_, N>(args, std::ptr::null_mut());
        let (steps, outer) = (few::<_, N>(steps, 0), few::<_, N>(outer, 0));
        for _ in 0..rows {
            // SAFETY: as above.
            unsafe { R::row(&args[..=N], n, &steps[..=N]) };
            for k in 0..=N {
                args[k] = args[k].wrapping_offset(outer[k]);
            }
        }
        Ok(())
    }
}

/// One contiguous operand and one sum.
struct SumOne<A>(Marker<A>);
impl<A: Arith> Row for SumOne<A> {
    #[inline(always)]
    unsafe fn row(args: &[*mut u8], n: usize, _: &[isize]) {
        unsafe { add_to::<A>(args[1], A::sum(args[0], n)) };
    }
}

/// One factor is a single number, the other one is contiguous, and there is one sum.
struct SumScaled<A>(Marker<A>);
impl<A: Arith> Row for SumScaled<A> {
    #[inline(always)]
    unsafe fn row(args: &[*mut u8], n: usize, steps: &[isize]) {
        let (x, p) = if steps[0] == 0 { (args[0], args[1]) } else { (args[1], args[0]) };
        unsafe { add_to::<A>(args[2], A::mul(at::<A>(x, 0), A::sum(p, n))) };
    }
}

/// Two contiguous factors and one sum.
struct Dot<A>(Marker<A>);
impl<A: Arith> Row for Dot<A> {
    #[inline(always)]
    unsafe fn row(args: &[*mut u8], n: usize, _: &[isize]) {
        unsafe { add_to::<A>(args[2], A::dot(args[0], args[1], n)) };
    }
}

/// `N` factors and contiguous sums. Factor `k` is contiguous if bit `k` of `MASK` is set, and a
/// single number otherwise: the compiler has to know this to use vectors.
struct Contiguous<A, const N: usize, const MASK: usize>(Marker<A>);
impl<A: Arith, const N: usize, const MASK: usize> Row for Contiguous<A, N, MASK> {
    #[inline(always)]
    unsafe fn row(args: &[*mut u8], n: usize, _: &[isize]) {
        // SAFETY: there are `n` elements, and at least one.
        unsafe {
            let args = few::<_, N>(args, std::ptr::null_mut());
            let single: [A::Sum; N] = std::array::from_fn(|k| at::<A>(args[k], 0));
            let factor = |k: usize, i: usize| match MASK >> k & 1 {
                0 => single[k],
                _ => at::<A>(args[k], i),
            };
            for i in 0..n {
                let mut product = factor(0, i);
                for k in 1..N {
                    product = A::mul(product, factor(k, i));
                }
                add_to::<A>(args[N].add(i * size_of::<A::Item>()), product);
            }
        }
    }
}

/// `N` factors with any steps, and one sum in the order of the elements.
struct Ordered<A, const N: usize>(Marker<A>);
impl<A: Arith, const N: usize> Row for Ordered<A, N> {
    #[inline(always)]
    unsafe fn row(args: &[*mut u8], n: usize, steps: &[isize]) {
        let mut acc = A::ZERO;
        // SAFETY: there are `n` elements.
        unsafe {
            if N == 0 {
                for i in 0..n as isize {
                    acc = A::add(product::<A, N>(args, |k| steps[k], i), acc);
                    if A::is_final(acc) {
                        break;
                    }
                }
            } else {
                let args = few::<_, N>(args, std::ptr::null_mut());
                let steps = few::<_, N>(steps, 0);
                for i in 0..n as isize {
                    acc = A::add(product::<A, N>(&args, |k| steps[k], i), acc);
                    if A::is_final(acc) {
                        break;
                    }
                }
            }
            add_to::<A>(args[args.len() - 1], acc);
        }
    }
}

/// `N` factors and as many sums as products, with any steps.
struct Each<A, const N: usize>(Marker<A>);
impl<A: Arith, const N: usize> Row for Each<A, N> {
    #[inline(always)]
    unsafe fn row(args: &[*mut u8], n: usize, steps: &[isize]) {
        // SAFETY: there are `n` elements.
        unsafe {
            if N == 0 {
                let last = args.len() - 1;
                for i in 0..n as isize {
                    let out = args[last].wrapping_offset(i * steps[last]);
                    add_to::<A>(out, product::<A, N>(args, |k| steps[k], i));
                }
            } else {
                let args = few::<_, N>(args, std::ptr::null_mut());
                let steps = few::<_, N>(steps, 0);
                for i in 0..n as isize {
                    let out = args[N].wrapping_offset(i * steps[N]);
                    add_to::<A>(out, product::<A, N>(&args, |k| steps[k], i));
                }
            }
        }
    }
}

/// Objects, one product after the other. Elements without an object count as `None`.
unsafe fn objects(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let runtime = runtime();
    let last = args.len() - 1;
    for row in 0..dims[1] as isize {
        for i in 0..dims[0] as isize {
            // SAFETY: element `i` of all operands exists.
            unsafe {
                let element =
                    |k: usize| args[k].wrapping_offset(i * steps[k] + row * steps[args.len() + k]);
                let mut product = ObjectRef::load(element(0));
                for k in 1..last {
                    product = runtime.binary(BinOp::Mul, &product, &ObjectRef::load(element(k)))?;
                }
                let sum = runtime.binary(BinOp::Add, &ObjectRef::load(element(last)), &product)?;
                sum.store(element(last));
            }
        }
    }
    Ok(())
}

/// What the steps of the operands permit.
#[derive(Clone, Copy)]
enum Shape {
    SumOne,
    SumScaled,
    Dot,
    Ordered(usize),
    /// Number of factors, and which of them are contiguous.
    Contiguous(usize, usize),
    Each(usize),
}

/// The loop for a type.
fn select_for<A: Arith>(shape: Shape) -> LoopFn {
    match shape {
        Shape::SumOne => select::<Rows<SumOne<A>, 1>>(),
        Shape::SumScaled => select::<Rows<SumScaled<A>, 2>>(),
        Shape::Dot => select::<Rows<Dot<A>, 2>>(),
        Shape::Ordered(1) => select::<Rows<Ordered<A, 1>, 1>>(),
        Shape::Ordered(2) => select::<Rows<Ordered<A, 2>, 2>>(),
        Shape::Ordered(3) => select::<Rows<Ordered<A, 3>, 3>>(),
        Shape::Ordered(_) => select::<Rows<Ordered<A, 0>, 0>>(),
        Shape::Contiguous(1, 1) => select::<Rows<Contiguous<A, 1, 1>, 1>>(),
        Shape::Contiguous(2, 1) => select::<Rows<Contiguous<A, 2, 1>, 2>>(),
        Shape::Contiguous(2, 2) => select::<Rows<Contiguous<A, 2, 2>, 2>>(),
        Shape::Contiguous(2, 3) => select::<Rows<Contiguous<A, 2, 3>, 2>>(),
        Shape::Contiguous(3, 1) => select::<Rows<Contiguous<A, 3, 1>, 3>>(),
        Shape::Contiguous(3, 2) => select::<Rows<Contiguous<A, 3, 2>, 3>>(),
        Shape::Contiguous(3, 4) => select::<Rows<Contiguous<A, 3, 4>, 3>>(),
        Shape::Contiguous(3, 7) => select::<Rows<Contiguous<A, 3, 7>, 3>>(),
        Shape::Contiguous(nop, _) => select_for::<A>(Shape::Each(nop)),
        Shape::Each(1) => select::<Rows<Each<A, 1>, 1>>(),
        Shape::Each(2) => select::<Rows<Each<A, 2>, 2>>(),
        Shape::Each(3) => select::<Rows<Each<A, 3>, 3>>(),
        Shape::Each(_) => select::<Rows<Each<A, 0>, 0>>(),
    }
}

/// The loop for a dtype and for the steps of the factors and of the result
/// (`get_sum_of_products_function`). There is none for types like dates and strings.
///
/// NumPy's choice only matters for sums. If every product is added to an element of its own, there
/// is only one order.
pub(super) fn select_loop(num: TypeNum, steps: &[isize]) -> Option<LoopFn> {
    let nop = steps.len() - 1;
    let item = num.itemsize() as isize;
    let real = !num.is_complex();
    let shape = match *steps {
        [x, 0] if x == item => Shape::SumOne,
        [0, x, 0] | [x, 0, 0] if x == item && real => Shape::SumScaled,
        [x, y, 0] if x == item && y == item && real => Shape::Dot,
        [.., 0] => Shape::Ordered(nop),
        [ref factors @ .., out]
            if out == item && nop <= FEW && factors.iter().all(|&s| s == 0 || s == item) =>
        {
            let bits = factors.iter().enumerate().map(|(k, s)| usize::from(*s != 0) << k);
            Shape::Contiguous(nop, bits.sum())
        }
        _ => Shape::Each(nop),
    };
    Some(match num {
        TypeNum::Bool => select_for::<Plain<bool>>(shape),
        TypeNum::Byte => select_for::<Plain<i8>>(shape),
        TypeNum::UByte => select_for::<Plain<u8>>(shape),
        TypeNum::Short => select_for::<Plain<i16>>(shape),
        TypeNum::UShort => select_for::<Plain<u16>>(shape),
        TypeNum::Int => select_for::<Plain<i32>>(shape),
        TypeNum::UInt => select_for::<Plain<u32>>(shape),
        TypeNum::Long | TypeNum::LongLong => select_for::<Plain<i64>>(shape),
        TypeNum::ULong | TypeNum::ULongLong => select_for::<Plain<u64>>(shape),
        TypeNum::Half => select_for::<Half>(shape),
        TypeNum::Float => select_for::<Vectors<f32>>(shape),
        TypeNum::Double => select_for::<Vectors<f64>>(shape),
        TypeNum::LongDouble => select_for::<Plain<f64>>(shape),
        TypeNum::CFloat => select_for::<Plain<Complex<f32>>>(shape),
        TypeNum::CDouble | TypeNum::CLongDouble => select_for::<Plain<Complex<f64>>>(shape),
        TypeNum::Object => objects,
        _ => return None,
    })
}

/// Call a loop of [`select_loop`] for one or more rows: `dims` has the length of a row and their
/// number, and `steps` those along a row and then those from row to row.
///
/// # Safety
/// The operands must be valid for these elements, and there must be some. The last one is the
/// result, and does not overlap the others.
pub(super) unsafe fn call(
    func: LoopFn,
    args: &[*mut u8],
    dims: [usize; 2],
    steps: &[isize],
) -> Result<()> {
    let static_data = &LoopData::None;
    let ctx = LoopCtx { ufunc: &ufuncs::VECDOT, dtypes: &[], static_data, data: None };
    unsafe { func(&ctx, args, &dims, steps) }
}
