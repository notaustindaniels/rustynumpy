//! Applies element operations along the inner dimension.
//!
//! These are the counterparts of `UNARY_LOOP_FAST`, `BINARY_LOOP_FAST`,
//! `BINARY_REDUCE_LOOP` and their relatives in `fast_loop_macros.h`. The common
//! memory layouts get loops of their own that the compiler can vectorise:
//! contiguous operands, operands that are a single value (stride 0), and results
//! that replace one of the inputs.
//!
//! # Overlap
//!
//! Inputs may overlap the output in ways other than being identical:
//! `np.add.accumulate` passes the output, one step behind, as the first input. Such
//! calls must see each result before the next element is computed, so everything that
//! is not recognised as harmless goes through loops that access memory strictly in
//! order.

use super::isa::Body;
use crate::math::fpstatus;
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// Whether two blocks of memory have no byte in common.
#[inline(always)]
fn disjoint(p: *const u8, p_len: usize, q: *const u8, q_len: usize) -> bool {
    let (p, q) = (p.addr(), q.addr());
    p + p_len <= q || q + q_len <= p
}

/// `r[i] = f(a[i])` for operands without overlap.
#[inline(always)]
fn write1<A: Copy, R>(a: &[A], r: &mut [MaybeUninit<R>], f: impl Fn(A) -> R) {
    let a = &a[..r.len()];
    for i in 0..r.len() {
        r[i].write(f(a[i]));
    }
}

/// `r[i] = f(a[i], b[i])` for a result that overlaps neither input.
#[inline(always)]
fn write2<A: Copy, B: Copy, R>(a: &[A], b: &[B], r: &mut [MaybeUninit<R>], f: impl Fn(A, B) -> R) {
    let (a, b) = (&a[..r.len()], &b[..r.len()]);
    for i in 0..r.len() {
        r[i].write(f(a[i], b[i]));
    }
}

/// `r[i] = f(r[i])`, reading elements as `A`.
///
/// # Safety
/// The memory of `r` must hold values of type `A`, which must have the size of `R`.
#[inline(always)]
unsafe fn update1<A: Copy, R>(r: &mut [MaybeUninit<R>], f: impl Fn(A) -> R) {
    for x in r {
        // SAFETY: guaranteed by the caller.
        let a = unsafe { x.as_ptr().cast::<A>().read() };
        x.write(f(a));
    }
}

/// `r[i] = f(r[i], b[i])`, reading elements of `r` as `A`.
///
/// # Safety
/// As for [`update1`].
#[inline(always)]
unsafe fn update2<A: Copy, B: Copy, R>(r: &mut [MaybeUninit<R>], b: &[B], f: impl Fn(A, B) -> R) {
    let b = &b[..r.len()];
    for i in 0..r.len() {
        // SAFETY: guaranteed by the caller.
        let a = unsafe { r[i].as_ptr().cast::<A>().read() };
        r[i].write(f(a, b[i]));
    }
}

/// `n` elements of an operand that nothing writes to for the lifetime `'a`.
#[inline(always)]
unsafe fn shared<'a, T>(p: *const u8, n: usize) -> &'a [T] {
    // SAFETY: the callers check that `n` is positive, that the stride is the size of
    // an element and that the result does not overlap. Operands are aligned.
    unsafe { std::slice::from_raw_parts(p.cast(), n) }
}

/// `n` elements of a result, which may not have been initialised yet.
#[inline(always)]
unsafe fn exclusive<'a, T>(p: *mut u8, n: usize) -> &'a mut [MaybeUninit<T>] {
    // SAFETY: as for `shared`.
    unsafe { std::slice::from_raw_parts_mut(p.cast(), n) }
}

/// `r[i] = f(a[i])`, in order.
///
/// # Safety
/// The operands must be valid for `n` elements with the given strides.
#[inline(always)]
pub(super) unsafe fn unary_in_order<A: Copy, R>(
    (mut a, sa): (*const u8, isize),
    (mut r, sr): (*mut u8, isize),
    n: usize,
    f: impl Fn(A) -> R,
) {
    for _ in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe { r.cast::<R>().write(f(a.cast::<A>().read())) };
        a = a.wrapping_offset(sa);
        r = r.wrapping_offset(sr);
    }
}

/// `r[i] = f(a[i], b[i])`, in order.
///
/// # Safety
/// As for [`unary_in_order`].
#[inline(always)]
pub(super) unsafe fn binary_in_order<A: Copy, B: Copy, R>(
    (mut a, sa): (*const u8, isize),
    (mut b, sb): (*const u8, isize),
    (mut r, sr): (*mut u8, isize),
    n: usize,
    f: impl Fn(A, B) -> R,
) {
    for _ in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe {
            r.cast::<R>()
                .write(f(a.cast::<A>().read(), b.cast::<B>().read()))
        };
        a = a.wrapping_offset(sa);
        b = b.wrapping_offset(sb);
        r = r.wrapping_offset(sr);
    }
}

/// `r[i] = f(a[i])`, vectorised if the layout permits.
///
/// # Safety
/// As for [`unary_in_order`].
#[inline(always)]
pub(super) unsafe fn unary<A: Copy, R>(
    (a, sa): (*const u8, isize),
    (r, sr): (*mut u8, isize),
    n: usize,
    f: impl Fn(A) -> R,
) {
    let (size_a, size_r) = (size_of::<A>(), size_of::<R>());
    // SAFETY: the operands are valid according to the caller; the conditions rule out
    // the overlaps that the slices do not permit.
    unsafe {
        if n != 0 && sa == size_a as isize && sr == size_r as isize {
            if disjoint(a, n * size_a, r, n * size_r) {
                return write1::<A, R>(shared(a, n), exclusive(r, n), f);
            }
            if a == r.cast_const() && size_a == size_r {
                return update1::<A, R>(exclusive(r, n), f);
            }
        }
        unary_in_order((a, sa), (r, sr), n, f);
    }
}

/// `r[i] = f(a[i], b[i])`, vectorised if the layout permits.
///
/// If `COMMUTATIVE`, the operands may be exchanged, which saves some code.
///
/// # Safety
/// As for [`unary_in_order`].
#[inline(always)]
pub(super) unsafe fn binary<A: Copy, B: Copy, R, const COMMUTATIVE: bool>(
    (a, sa): (*const u8, isize),
    (b, sb): (*const u8, isize),
    (r, sr): (*mut u8, isize),
    n: usize,
    f: impl Fn(A, B) -> R,
) {
    let (size_a, size_b, size_r) = (size_of::<A>(), size_of::<B>(), size_of::<R>());
    let (mut a, mut sa, mut b, mut sb) = (a, sa, b, sb);
    if COMMUTATIVE && (sa == 0 || b == r.cast_const()) {
        (a, sa, b, sb) = (b, sb, a, sa);
    }
    // SAFETY: the operands are valid according to the caller; the conditions rule out
    // the overlaps that the slices do not permit.
    unsafe {
        if n != 0 && sr == size_r as isize {
            let len = n * size_r;
            let a_replaced = a == r.cast_const() && size_a == size_r;
            let b_replaced = b == r.cast_const() && size_b == size_r;
            if sa == size_a as isize {
                let a_free = disjoint(a, n * size_a, r, len);
                if sb == size_b as isize {
                    let b_free = disjoint(b, n * size_b, r, len);
                    if a_free && b_free {
                        return write2::<A, B, R>(shared(a, n), shared(b, n), exclusive(r, n), f);
                    }
                    if a_replaced && b_free {
                        return update2::<A, B, R>(exclusive(r, n), shared(b, n), f);
                    }
                    if !COMMUTATIVE && b_replaced && a_free {
                        return update2::<B, A, R>(exclusive(r, n), shared(a, n), |b, a| f(a, b));
                    }
                } else if sb == 0 && disjoint(b, size_b, r, len) {
                    let y = b.cast::<B>().read();
                    if a_free {
                        return write1::<A, R>(shared(a, n), exclusive(r, n), |x| f(x, y));
                    }
                    if a_replaced {
                        return update1::<A, R>(exclusive(r, n), |x| f(x, y));
                    }
                }
            } else if !COMMUTATIVE
                && sa == 0
                && sb == size_b as isize
                && disjoint(a, size_a, r, len)
            {
                let x = a.cast::<A>().read();
                if disjoint(b, n * size_b, r, len) {
                    return write1::<B, R>(shared(b, n), exclusive(r, n), |y| f(x, y));
                }
                if b_replaced {
                    return update1::<B, R>(exclusive(r, n), |y| f(x, y));
                }
            }
        }
        binary_in_order((a, sa), (b, sb), (r, sr), n, f);
    }
}

/// Whether the elements of an input and of a result may be processed in any order: they
/// are the same, or share no memory (`!is_mem_overlap`).
#[inline(always)]
pub(super) fn independent<A, R>(
    (a, sa): (*const u8, isize),
    (r, sr): (*mut u8, isize),
    n: usize,
) -> bool {
    let extent = |p: *const u8, stride: isize, size: usize| {
        let reach = (n as isize - 1) * stride;
        (p.wrapping_offset(reach.min(0)), reach.unsigned_abs() + size)
    };
    if n < 2 || (a == r.cast_const() && sa == sr) {
        return true;
    }
    let (a, a_len) = extent(a, sa, size_of::<A>());
    let (r, r_len) = extent(r, sr, size_of::<R>());
    disjoint(a, a_len, r, r_len)
}

/// The value of an input that is the same for all `n` elements of the result, unless the
/// loop overwrites it before the last one is computed.
///
/// # Safety
/// The operands must be valid for `n` elements with the given strides.
#[inline(always)]
pub(super) unsafe fn broadcast_value<B: Copy, R>(
    (b, sb): (*const u8, isize),
    (r, sr): (*mut u8, isize),
    n: usize,
) -> Option<B> {
    if sb != 0 || n == 0 || !independent::<B, R>((b, sb), (r, sr), n) {
        return None;
    }
    // SAFETY: forwarded from the caller.
    Some(unsafe { b.cast::<B>().read() })
}

/// The elements of an input that nothing writes to while the value exists.
pub(super) struct Column<T> {
    ptr: *const u8,
    stride: isize,
    len: usize,
    element: PhantomData<T>,
}

impl<T> Clone for Column<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Column<T> {}

impl<T: Copy> Column<T> {
    /// # Safety
    /// `len` elements that are `stride` bytes apart must stay valid for reading while
    /// the value is in use.
    #[inline(always)]
    pub(super) unsafe fn new(ptr: *const u8, stride: isize, len: usize) -> Column<T> {
        Column {
            ptr,
            stride,
            len,
            element: PhantomData,
        }
    }

    #[inline(always)]
    pub(super) fn len(self) -> usize {
        self.len
    }

    #[inline(always)]
    pub(super) fn stride(self) -> isize {
        self.stride
    }

    /// The element at `i`, which must be less than the length.
    #[inline(always)]
    pub(super) fn get(self, i: usize) -> T {
        debug_assert!(i < self.len);
        // SAFETY: promised to `new`.
        unsafe {
            self.ptr
                .wrapping_offset(i as isize * self.stride)
                .cast::<T>()
                .read()
        }
    }

    /// The elements from `start` on, `len` of them.
    #[inline(always)]
    pub(super) fn part(self, start: usize, len: usize) -> Column<T> {
        debug_assert!(start + len <= self.len);
        Column {
            ptr: self.ptr.wrapping_offset(start as isize * self.stride),
            len,
            ..self
        }
    }

    /// The elements as a slice, if they are contiguous.
    #[inline(always)]
    pub(super) fn as_slice<'a>(self) -> Option<&'a [T]>
    where
        T: 'a,
    {
        if self.stride != size_of::<T>() as isize {
            return None;
        }
        if self.len == 0 {
            return Some(&[]);
        }
        // SAFETY: promised to `new`; the callers do not keep the slice for longer.
        Some(unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.len) })
    }

    /// Combines all elements from the first to the last.
    #[inline(always)]
    pub(super) fn fold<R>(self, init: R, f: impl Fn(R, T) -> R) -> R {
        let mut acc = init;
        if let Some(slice) = self.as_slice() {
            for &x in slice {
                acc = f(acc, x);
            }
        } else {
            for i in 0..self.len {
                acc = f(acc, self.get(i));
            }
        }
        acc
    }
}

/// A function and the way in which a loop applies it.
///
/// `S` is a pair of the strategy, one of the types below, and the signature of `F` as a
/// function pointer type. It is only there to tell the implementations of [`Body`] apart.
pub(super) struct Apply<F, S>(F, PhantomData<S>);

impl<F: Copy, S> Clone for Apply<F, S> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Copy, S> Copy for Apply<F, S> {}

/// Special loops for the common layouts.
pub(super) struct Fast;
/// Like [`Fast`]; the function does not mind if its arguments are exchanged.
pub(super) struct Commutative;
/// One loop for all layouts.
pub(super) struct InOrder;

/// A loop that computes `f(a)`.
#[inline(always)]
pub(super) fn map<A, R, F: Fn(A) -> R>(f: F) -> Apply<F, (Fast, fn(A) -> R)> {
    Apply(f, PhantomData)
}

/// Like [`map`] for functions that do not vectorise.
#[inline(always)]
pub(super) fn map_in_order<A, R, F: Fn(A) -> R>(f: F) -> Apply<F, (InOrder, fn(A) -> R)> {
    Apply(f, PhantomData)
}

/// A loop that computes `f(a, b)`.
#[inline(always)]
pub(super) fn zip<A, B, R, F: Fn(A, B) -> R>(f: F) -> Apply<F, (Fast, fn(A, B) -> R)> {
    Apply(f, PhantomData)
}

/// Like [`zip`] for functions that do not mind if their arguments are exchanged.
#[inline(always)]
pub(super) fn zip_commutative<T, R, F: Fn(T, T) -> R>(
    f: F,
) -> Apply<F, (Commutative, fn(T, T) -> R)> {
    Apply(f, PhantomData)
}

/// Like [`zip`] for functions that do not vectorise.
#[inline(always)]
pub(super) fn zip_in_order<A, B, R, F: Fn(A, B) -> R>(f: F) -> Apply<F, (InOrder, fn(A, B) -> R)> {
    Apply(f, PhantomData)
}

/// Makes a loop out of a function that takes care of everything itself. It gets the
/// arguments of a [`Kernel`](crate::ufunc::Kernel), whose contract it may rely on, and must
/// be `#[inline(always)]`.
///
/// The bounds of the type parameters have to be repeated: `custom!(remainder::<T: Int>)`.
///
/// This is not a function that takes a closure, because the compiler decides by itself
/// whether to inline closures. Those that it does not inline are compiled for the baseline
/// only.
macro_rules! custom {
    ($function:ident::<$($t:ident: $bound:path),+>) => {{
        #[derive(Clone, Copy)]
        struct Custom<$($t),+>(std::marker::PhantomData<($($t,)+)>);

        impl<$($t: $bound + 'static),+> $crate::loops::isa::Body for Custom<$($t),+> {
            #[inline(always)]
            unsafe fn run<const WIDTH: usize>(
                self,
                args: &[*mut u8],
                dims: &[isize],
                steps: &[isize],
            ) {
                // SAFETY: forwarded from the caller.
                unsafe { $function::<$($t),+>(args, dims, steps) }
            }
        }

        Custom::<$($t),+>(std::marker::PhantomData)
    }};
}
pub(super) use custom;

/// A loop that ignores its input and writes `f()`.
#[inline(always)]
pub(super) fn fill<R, F: Fn() -> R>(f: F) -> Apply<F, (Fast, fn() -> R)> {
    Apply(f, PhantomData)
}

impl<R, F> Body for Apply<F, (Fast, fn() -> R)>
where
    R: Copy + 'static,
    F: Fn() -> R + Copy + 'static,
{
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        let (value, n) = ((self.0)(), dims[0] as usize);
        // SAFETY: forwarded from the caller.
        unsafe {
            if n != 0 && steps[1] == size_of::<R>() as isize {
                for x in exclusive::<R>(args[1], n) {
                    x.write(value);
                }
            } else {
                for i in 0..n {
                    args[1]
                        .wrapping_offset(i as isize * steps[1])
                        .cast::<R>()
                        .write(value);
                }
            }
        }
    }
}

/// Implements [`Body`] for a strategy and a number of arguments.
macro_rules! impl_apply {
    ($strategy:ident($($t:ident $i:literal),*) -> $r:literal: $($driver:tt)*) => {
        impl<$($t,)* R, F> Body for Apply<F, ($strategy, fn($($t),*) -> R)>
        where
            $($t: Copy + 'static,)*
            R: Copy + 'static,
            F: Fn($($t),*) -> R + Copy + 'static,
        {
            #[inline(always)]
            unsafe fn run<const WIDTH: usize>(
                self,
                args: &[*mut u8],
                dims: &[isize],
                steps: &[isize],
            ) {
                // SAFETY: forwarded from the caller.
                unsafe {
                    $($driver)*(
                        $((args[$i], steps[$i]),)*
                        (args[$r], steps[$r]),
                        dims[0] as usize,
                        self.0,
                    )
                }
            }
        }
    };
}

impl_apply!(Fast(A 0) -> 1: unary);
impl_apply!(InOrder(A 0) -> 1: unary_in_order);
impl_apply!(Fast(A 0, B 1) -> 2: binary::<A, B, R, false>);
impl_apply!(InOrder(A 0, B 1) -> 2: binary_in_order);

impl<T, R, F> Body for Apply<F, (Commutative, fn(T, T) -> R)>
where
    T: Copy + 'static,
    R: Copy + 'static,
    F: Fn(T, T) -> R + Copy + 'static,
{
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        unsafe {
            binary::<T, T, R, true>(
                (args[0], steps[0]),
                (args[1], steps[1]),
                (args[2], steps[2]),
                dims[0] as usize,
                self.0,
            )
        }
    }
}

/// One loop for all layouts, for functions with two results. Both outputs can be the
/// same array, which then keeps the result that is written last. That is the first one if
/// `FIRST_LAST`: NumPy's loops do this where a C function returns the first result, and
/// stores the second one through a pointer.
pub(super) struct TwoResults<const FIRST_LAST: bool>;
/// Like [`TwoResults`], with a special loop for contiguous operands.
pub(super) struct FastTwoResults<const FIRST_LAST: bool>;

/// A loop that computes both values of `f(a)`.
#[inline(always)]
pub(super) fn map2<const FIRST_LAST: bool, A, R, S, F: Fn(A) -> (R, S)>(
    f: F,
) -> Apply<F, (FastTwoResults<FIRST_LAST>, fn(A) -> (R, S))> {
    Apply(f, PhantomData)
}

/// Like [`map2`] for functions that do not vectorise.
#[inline(always)]
pub(super) fn map2_in_order<const FIRST_LAST: bool, A, R, S, F: Fn(A) -> (R, S)>(
    f: F,
) -> Apply<F, (TwoResults<FIRST_LAST>, fn(A) -> (R, S))> {
    Apply(f, PhantomData)
}

/// A loop that computes both values of `f(a, b)`.
#[inline(always)]
pub(super) fn zip2_in_order<const FIRST_LAST: bool, A, B, R, S, F: Fn(A, B) -> (R, S)>(
    f: F,
) -> Apply<F, (TwoResults<FIRST_LAST>, fn(A, B) -> (R, S))> {
    Apply(f, PhantomData)
}

/// # Safety
/// Both must be good for writes. They may overlap.
#[inline(always)]
unsafe fn write_both<const FIRST_LAST: bool, R, S>(r: (*mut u8, R), s: (*mut u8, S)) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if FIRST_LAST {
            s.0.cast::<S>().write(s.1);
            r.0.cast::<R>().write(r.1);
        } else {
            r.0.cast::<R>().write(r.1);
            s.0.cast::<S>().write(s.1);
        }
    }
}

impl<const FIRST_LAST: bool, A, R, S, F> Body
    for Apply<F, (TwoResults<FIRST_LAST>, fn(A) -> (R, S))>
where
    A: Copy + 'static,
    R: Copy + 'static,
    S: Copy + 'static,
    F: Fn(A) -> (R, S) + Copy + 'static,
{
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // Copies, because the loop could overwrite the arguments for all the compiler knows.
        let mut p: [*mut u8; 3] = std::array::from_fn(|k| args[k]);
        let steps: [isize; 3] = std::array::from_fn(|k| steps[k]);
        for _ in 0..dims[0] {
            // SAFETY: forwarded from the caller.
            unsafe {
                let (r, s) = (self.0)(p[0].cast::<A>().read());
                write_both::<FIRST_LAST, R, S>((p[1], r), (p[2], s));
            }
            for k in 0..3 {
                p[k] = p[k].wrapping_offset(steps[k]);
            }
        }
    }
}

impl<const FIRST_LAST: bool, A, R, S, F> Body
    for Apply<F, (FastTwoResults<FIRST_LAST>, fn(A) -> (R, S))>
where
    A: Copy + 'static,
    R: Copy + 'static,
    S: Copy + 'static,
    F: Fn(A) -> (R, S) + Copy + 'static,
{
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        let n = dims[0] as usize;
        let sizes = [size_of::<A>(), size_of::<R>(), size_of::<S>()];
        let separate = |i: usize, k: usize| disjoint(args[i], n * sizes[i], args[k], n * sizes[k]);
        let contiguous = (0..3).all(|k| steps[k] == sizes[k] as isize);
        // SAFETY: forwarded from the caller; the conditions are those of the slices.
        unsafe {
            if n != 0 && contiguous && separate(0, 1) && separate(0, 2) && separate(1, 2) {
                let a = shared::<A>(args[0], n);
                let (r, s) = (exclusive::<R>(args[1], n), exclusive::<S>(args[2], n));
                for i in 0..n {
                    let (x, y) = (self.0)(a[i]);
                    r[i].write(x);
                    s[i].write(y);
                }
            } else {
                map2_in_order::<FIRST_LAST, _, _, _, _>(self.0).run::<WIDTH>(args, dims, steps);
            }
        }
    }
}

impl<const FIRST_LAST: bool, A, B, R, S, F> Body
    for Apply<F, (TwoResults<FIRST_LAST>, fn(A, B) -> (R, S))>
where
    A: Copy + 'static,
    B: Copy + 'static,
    R: Copy + 'static,
    S: Copy + 'static,
    F: Fn(A, B) -> (R, S) + Copy + 'static,
{
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // As above.
        let mut p: [*mut u8; 4] = std::array::from_fn(|k| args[k]);
        let steps: [isize; 4] = std::array::from_fn(|k| steps[k]);
        for _ in 0..dims[0] {
            // SAFETY: forwarded from the caller.
            unsafe {
                let (r, s) = (self.0)(p[0].cast::<A>().read(), p[1].cast::<B>().read());
                write_both::<FIRST_LAST, R, S>((p[2], r), (p[3], s));
            }
            for k in 0..4 {
                p[k] = p[k].wrapping_offset(steps[k]);
            }
        }
    }
}

/// Whether a binary loop is called to combine all elements of its second input with a
/// single value (`IS_BINARY_REDUCE`).
#[inline(always)]
pub(super) fn is_reduction(args: &[*mut u8], steps: &[isize]) -> bool {
    args[0] == args[2] && steps[0] == 0 && steps[2] == 0
}

/// Another loop, with a separate function for reductions.
pub(super) struct Reduction;

/// Extends a binary loop by a separate function for reductions. That gets the start
/// value and the elements to combine with it.
#[inline(always)]
pub(super) fn reducing<T, L: Body, F: Fn(T, Column<T>) -> T>(
    elementwise: L,
    reduce: F,
) -> Apply<(L, F), (Reduction, fn(T))> {
    Apply((elementwise, reduce), PhantomData)
}

impl<T, L, F> Body for Apply<(L, F), (Reduction, fn(T))>
where
    T: Copy + 'static,
    L: Body,
    F: Fn(T, Column<T>) -> T + Copy + 'static,
{
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        let (elementwise, reduce) = self.0;
        if dims[0] == 0 {
            return;
        }
        // SAFETY: forwarded from the caller. In a reduction the accumulator is not one of
        // the elements that are combined with it.
        unsafe {
            if is_reduction(args, steps) {
                let acc = args[0].cast::<T>();
                *acc = reduce(*acc, Column::new(args[1], steps[1], dims[0] as usize));
            } else {
                elementwise.run::<WIDTH>(args, dims, steps);
            }
        }
    }
}

/// See [`repeating`].
pub(super) struct Repeating<T, L>(L, PhantomData<T>);

impl<T, L: Copy> Clone for Repeating<T, L> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, L: Copy> Copy for Repeating<T, L> {}

/// Extends a binary loop for operands of type `T` by the case that one input is a single
/// value, for functions that the compiler vectorises only for arrays. The value is copied
/// as often as it takes to make an array of it, and then used piece by piece.
#[inline(always)]
pub(super) fn repeating<T, L: Body>(body: L) -> Repeating<T, L> {
    Repeating(body, PhantomData)
}

impl<T: Copy + 'static, L: Body> Body for Repeating<T, L> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        const PIECE: usize = 64;

        let n = dims[0] as usize;
        let size = size_of::<T>() as isize;
        let operand = |k: usize| (args[k].cast_const(), steps[k]);
        let r = (args[2], steps[2]);
        // The numbers of the inputs that are a single value and an array.
        let inputs = match (steps[0] == 0, steps[1] == 0) {
            (true, false) => Some((0, 1)),
            (false, true) => Some((1, 0)),
            _ => None,
        };
        // SAFETY: forwarded from the caller. The loop gets arrays of `len` elements.
        unsafe {
            if let Some((single, array)) = inputs
                && steps[array] == size
                && r.1 == size
                && independent::<T, T>(operand(array), r, n)
                && let Some(value) = broadcast_value::<T, T>(operand(single), r, n)
            {
                let mut values = [const { MaybeUninit::<T>::uninit() }; PIECE];
                for copy in &mut values[..n.min(PIECE)] {
                    copy.write(value);
                }
                for start in (0..n).step_by(PIECE) {
                    let len = PIECE.min(n - start);
                    let mut piece: [*mut u8; 3] =
                        std::array::from_fn(|k| args[k].wrapping_offset(start as isize * size));
                    piece[single] = values.as_mut_ptr().cast();
                    self.0.run::<WIDTH>(&piece, &[len as isize], &[size; 3]);
                }
            } else {
                self.0.run::<WIDTH>(args, dims, steps);
            }
        }
    }
}

/// See [`quiet`].
#[derive(Clone, Copy)]
pub(super) struct Quiet<L>(L);

/// A loop that leaves no floating point flags behind, not even those that were raised
/// before it ran. NumPy's loops do this with `npy_clear_floatstatus_barrier`.
///
/// It matters although most ufuncs that contain such loops never look at the flags,
/// because they do look if an operand has to be converted.
#[inline(always)]
pub(super) fn quiet<L: Body>(body: L) -> Quiet<L> {
    Quiet(body)
}

impl<L: Body> Body for Quiet<L> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        unsafe { self.0.run::<WIDTH>(args, dims, steps) };
        fpstatus::clear();
    }
}

/// See [`preserving_flags`].
#[derive(Clone, Copy)]
pub(super) struct PreservingFlags<L>(L);

/// A loop for integers for which the compiler uses floating point instructions. It leaves
/// the flags as they were.
#[inline(always)]
pub(super) fn preserving_flags<L: Body>(body: L) -> PreservingFlags<L> {
    PreservingFlags(body)
}

impl<L: Body> Body for PreservingFlags<L> {
    #[inline(always)]
    unsafe fn run<const WIDTH: usize>(self, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        // SAFETY: forwarded from the caller.
        fpstatus::suppress(|| unsafe { self.0.run::<WIDTH>(args, dims, steps) });
    }
}
