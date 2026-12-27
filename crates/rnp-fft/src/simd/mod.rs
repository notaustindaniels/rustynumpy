//! The register types the passes are written in.
//!
//! pocketfft's C++ passes are templates over an element type that is either a
//! scalar or a GCC vector holding one value of several independent transforms.
//! This module keeps that idea and adds a second dimension to it: inside a
//! single transform, neighbouring complex numbers are processed together too.
//! A pass is therefore generic over a [`Mode`], which fixes
//!
//! * the element type `E` of the work arrays ([`Elem`]): a float, or a vector
//!   with one lane per transform, and
//! * the registers ([`CVec`]) that walk over those arrays, covering one or more
//!   consecutive complex numbers at a time.
//!
//! Every operation acts on each lane exactly like the scalar C++ code, with the
//! same operands and the same rounding, so results do not depend on the mode.
//! For that reason fused multiply-add is never used, and operations such as
//! [`CVec::addsub`] are spelled out so that even the sign of a zero agrees.

use core::marker::PhantomData;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

/// One real number in a work array: a float, or one per transform of a batch.
pub trait Elem<F>: Copy + 'static {
    /// Number of floats, and of transforms processed together. The type is laid
    /// out like `[F; LANES]`, apart from its alignment.
    const LANES: usize;
    /// `k` in every lane.
    fn splat(k: F) -> Self;
    /// Lanewise sum.
    fn add(self, b: Self) -> Self;
    /// Lanewise difference.
    fn sub(self, b: Self) -> Self;
    /// Lanewise product.
    fn mul(self, b: Self) -> Self;
    /// Lanewise negation.
    fn neg(self) -> Self;
    /// Product with the same number in every lane.
    #[inline(always)]
    fn scale(self, k: F) -> Self {
        self.mul(Self::splat(k))
    }

    /// Reads `LANES` consecutive floats.
    ///
    /// # Safety
    /// They must be readable at `p`.
    #[inline(always)]
    unsafe fn read(p: *const F) -> Self {
        // SAFETY: the type is laid out like an array of `LANES` floats.
        unsafe { p.cast::<Self>().read_unaligned() }
    }
    /// Counterpart of [`Elem::read`].
    ///
    /// # Safety
    /// `LANES` floats must be writable at `p`.
    #[inline(always)]
    unsafe fn write(self, p: *mut F) {
        // SAFETY: as in `read`.
        unsafe { p.cast::<Self>().write_unaligned(self) }
    }

    /// Reads one float per lane, from `p(j)` for lane `j`.
    ///
    /// # Safety
    /// They must be readable. The same goes for the following methods.
    unsafe fn gather1(p: impl Fn(usize) -> *const F) -> Self;
    /// Reads two consecutive floats per lane. The result has one vector for the
    /// first ones and one for the second ones.
    ///
    /// # Safety
    /// See [`Elem::gather1`].
    unsafe fn gather2(p: impl Fn(usize) -> *const F) -> [Self; 2];
    /// Reads four consecutive floats per lane.
    ///
    /// # Safety
    /// See [`Elem::gather1`].
    unsafe fn gather4(p: impl Fn(usize) -> *const F) -> [Self; 4];
    /// [`Elem::gather2`] for pairs that follow one another in memory.
    ///
    /// # Safety
    /// See [`Elem::gather1`].
    unsafe fn read_pairs(p: *const F) -> [Self; 2];
    /// Counterpart of [`Elem::gather1`].
    ///
    /// # Safety
    /// The floats must be writable. The same goes for the following methods.
    unsafe fn scatter1(self, p: impl Fn(usize) -> *mut F);
    /// Counterpart of [`Elem::gather2`].
    ///
    /// # Safety
    /// See [`Elem::scatter1`].
    unsafe fn scatter2(x: [Self; 2], p: impl Fn(usize) -> *mut F);
    /// Counterpart of [`Elem::gather4`].
    ///
    /// # Safety
    /// See [`Elem::scatter1`].
    unsafe fn scatter4(x: [Self; 4], p: impl Fn(usize) -> *mut F);
    /// Counterpart of [`Elem::read_pairs`].
    ///
    /// # Safety
    /// See [`Elem::scatter1`].
    unsafe fn write_pairs(x: [Self; 2], p: *mut F);
}

/// `SLOTS` complex numbers, each occupying two consecutive elements of a work
/// array.
///
/// Pointers always refer to the real part of the first slot. In the comments
/// `(r, i)` stands for the real and imaginary part of every slot.
pub trait CVec<F>: Copy {
    /// Element type of the work array.
    type E: Elem<F>;
    /// Twiddle factors, one per slot.
    type Tw: Copy;
    /// Number of complex numbers held.
    const SLOTS: usize;

    /// Loads consecutive slots.
    ///
    /// # Safety
    /// `2 * SLOTS` elements must be readable at `p`.
    unsafe fn load(p: *const Self::E) -> Self;
    /// Loads slots in descending order: slot `j` comes from `p - 2 * j`.
    ///
    /// # Safety
    /// All these elements must be readable.
    unsafe fn load_rev(p: *const Self::E) -> Self;
    /// Loads spread out slots: slot `j` comes from `p + step * j`.
    ///
    /// # Safety
    /// All these elements must be readable.
    unsafe fn load_step(p: *const Self::E, step: usize) -> Self;
    /// Stores consecutive slots.
    ///
    /// # Safety
    /// `2 * SLOTS` elements must be writable at `p`.
    unsafe fn store(self, p: *mut Self::E);
    /// Counterpart of [`CVec::load_rev`].
    ///
    /// # Safety
    /// All these elements must be writable.
    unsafe fn store_rev(self, p: *mut Self::E);
    /// Counterpart of [`CVec::load_step`].
    ///
    /// # Safety
    /// All these elements must be writable.
    unsafe fn store_step(self, p: *mut Self::E, step: usize);
    /// Loads one twiddle factor per slot from consecutive memory.
    ///
    /// # Safety
    /// `2 * SLOTS` floats must be readable at `p`.
    unsafe fn load_tw(p: *const F) -> Self::Tw;
    /// Loads a single twiddle factor for all slots.
    ///
    /// # Safety
    /// Two floats must be readable at `p`.
    unsafe fn splat_tw(p: *const F) -> Self::Tw;

    /// `a + b`
    fn add(self, b: Self) -> Self;
    /// `a - b`
    fn sub(self, b: Self) -> Self;
    /// `(r * k, i * k)`
    fn scale(self, k: F) -> Self;
    /// `(i, r)`
    fn swap(self) -> Self;
    /// `(-r, i)`
    fn neg_re(self) -> Self;
    /// `(r, -i)`
    fn neg_im(self) -> Self;
    /// `(a.r - b.r, a.i + b.i)`
    fn addsub(self, b: Self) -> Self;
    /// Product with the twiddle factors, conjugated if `FWD` (`special_mul`).
    fn mul_tw<const FWD: bool>(self, w: Self::Tw) -> Self;

    /// `(-i, r)`, the product with the imaginary unit.
    #[inline(always)]
    fn rot90(self) -> Self {
        self.swap().neg_re()
    }
    /// `(i, -r)`, the product with minus the imaginary unit.
    #[inline(always)]
    fn rotm90(self) -> Self {
        self.swap().neg_im()
    }
    /// pocketfft's `ROTX90<fwd>`.
    #[inline(always)]
    fn rotx90<const FWD: bool>(self) -> Self {
        if FWD { self.rotm90() } else { self.rot90() }
    }
    /// `(a.r - b.r, b.i - a.i)`
    #[inline(always)]
    fn sub_conj(self, b: Self) -> Self {
        self.neg_im().addsub(b)
    }
    /// `(a.r + b.r, a.i - b.i)`
    #[inline(always)]
    fn add_conj(self, b: Self) -> Self {
        self.add(b.neg_im())
    }
    /// `(a.i - b.i, b.r - a.r)`
    #[inline(always)]
    fn rot_diff(self, b: Self) -> Self {
        b.neg_im().addsub(self).swap()
    }
}

/// One complex number in split form: a pair of elements.
///
/// With `E = F` this is plain scalar code; with a vector `E` it is one complex
/// number of each transform of a batch.
#[derive(Clone, Copy)]
pub struct Split<E> {
    re: E,
    im: E,
}

impl<F: Copy, E: Elem<F>> CVec<F> for Split<E> {
    type E = E;
    type Tw = (E, E);
    const SLOTS: usize = 1;

    #[inline(always)]
    unsafe fn load(p: *const E) -> Self {
        // SAFETY: guaranteed by the caller.
        unsafe {
            Split {
                re: *p,
                im: *p.add(1),
            }
        }
    }
    #[inline(always)]
    unsafe fn load_rev(p: *const E) -> Self {
        // SAFETY: guaranteed by the caller.
        unsafe { Self::load(p) }
    }
    #[inline(always)]
    unsafe fn load_step(p: *const E, _step: usize) -> Self {
        // SAFETY: guaranteed by the caller.
        unsafe { Self::load(p) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut E) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            *p = self.re;
            *p.add(1) = self.im;
        }
    }
    #[inline(always)]
    unsafe fn store_rev(self, p: *mut E) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.store(p) }
    }
    #[inline(always)]
    unsafe fn store_step(self, p: *mut E, _step: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.store(p) }
    }
    #[inline(always)]
    unsafe fn load_tw(p: *const F) -> (E, E) {
        // SAFETY: guaranteed by the caller.
        unsafe { (E::splat(*p), E::splat(*p.add(1))) }
    }
    #[inline(always)]
    unsafe fn splat_tw(p: *const F) -> (E, E) {
        // SAFETY: guaranteed by the caller.
        unsafe { Self::load_tw(p) }
    }

    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Split {
            re: self.re.add(b.re),
            im: self.im.add(b.im),
        }
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Split {
            re: self.re.sub(b.re),
            im: self.im.sub(b.im),
        }
    }
    #[inline(always)]
    fn scale(self, k: F) -> Self {
        Split {
            re: self.re.scale(k),
            im: self.im.scale(k),
        }
    }
    #[inline(always)]
    fn swap(self) -> Self {
        Split {
            re: self.im,
            im: self.re,
        }
    }
    #[inline(always)]
    fn neg_re(self) -> Self {
        Split {
            re: self.re.neg(),
            im: self.im,
        }
    }
    #[inline(always)]
    fn neg_im(self) -> Self {
        Split {
            re: self.re,
            im: self.im.neg(),
        }
    }
    #[inline(always)]
    fn addsub(self, b: Self) -> Self {
        Split {
            re: self.re.sub(b.re),
            im: self.im.add(b.im),
        }
    }
    #[inline(always)]
    fn mul_tw<const FWD: bool>(self, (wr, wi): (E, E)) -> Self {
        if FWD {
            Split {
                re: self.re.mul(wr).add(self.im.mul(wi)),
                im: self.im.mul(wr).sub(self.re.mul(wi)),
            }
        } else {
            Split {
                re: self.re.mul(wr).sub(self.im.mul(wi)),
                im: self.re.mul(wi).add(self.im.mul(wr)),
            }
        }
    }
}

/// Implements the transposing loads and stores of [`Elem`] lane by lane.
macro_rules! portable_transpose {
    ($f:ty) => {
        #[inline(always)]
        unsafe fn gather1(p: impl Fn(usize) -> *const $f) -> Self {
            let mut x = Self::splat(<$f>::default());
            for j in 0..Self::LANES {
                // SAFETY: guaranteed by the caller.
                unsafe { *(&raw mut x).cast::<$f>().add(j) = *p(j) };
            }
            x
        }
        #[inline(always)]
        unsafe fn gather2(p: impl Fn(usize) -> *const $f) -> [Self; 2] {
            // SAFETY: guaranteed by the caller.
            unsafe { [Self::gather1(&p), Self::gather1(|j| p(j).add(1))] }
        }
        #[inline(always)]
        unsafe fn gather4(p: impl Fn(usize) -> *const $f) -> [Self; 4] {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let ([a, b], [c, d]) = (Self::gather2(&p), Self::gather2(|j| p(j).add(2)));
                [a, b, c, d]
            }
        }
        #[inline(always)]
        unsafe fn read_pairs(p: *const $f) -> [Self; 2] {
            // SAFETY: guaranteed by the caller.
            unsafe { Self::gather2(|j| p.add(2 * j)) }
        }
        #[inline(always)]
        unsafe fn scatter1(self, p: impl Fn(usize) -> *mut $f) {
            for j in 0..Self::LANES {
                // SAFETY: guaranteed by the caller.
                unsafe { *p(j) = *(&raw const self).cast::<$f>().add(j) };
            }
        }
        #[inline(always)]
        unsafe fn scatter2([a, b]: [Self; 2], p: impl Fn(usize) -> *mut $f) {
            // SAFETY: guaranteed by the caller.
            unsafe {
                a.scatter1(&p);
                b.scatter1(|j| p(j).add(1));
            }
        }
        #[inline(always)]
        unsafe fn scatter4([a, b, c, d]: [Self; 4], p: impl Fn(usize) -> *mut $f) {
            // SAFETY: guaranteed by the caller.
            unsafe {
                Self::scatter2([a, b], &p);
                Self::scatter2([c, d], |j| p(j).add(2));
            }
        }
        #[inline(always)]
        unsafe fn write_pairs(x: [Self; 2], p: *mut $f) {
            // SAFETY: guaranteed by the caller.
            unsafe { Self::scatter2(x, |j| p.add(2 * j)) }
        }
    };
}

macro_rules! impl_elem_scalar {
    ($($f:ty)*) => {$(
        impl Elem<$f> for $f {
            const LANES: usize = 1;
            #[inline(always)]
            fn splat(k: $f) -> $f {
                k
            }
            #[inline(always)]
            fn add(self, b: $f) -> $f {
                self + b
            }
            #[inline(always)]
            fn sub(self, b: $f) -> $f {
                self - b
            }
            #[inline(always)]
            fn mul(self, b: $f) -> $f {
                self * b
            }
            #[inline(always)]
            fn neg(self) -> $f {
                -self
            }
            portable_transpose!($f);
        }
    )*};
}
impl_elem_scalar!(f32 f64);
rnp_math::extended_only! {
    use rnp_math::LongDouble;
    impl_elem_scalar!(LongDouble);
}

/// Portable vector for architectures without hand-written registers. The
/// compiler turns the fixed-size loops into vector instructions.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Lanes<F, const N: usize>([F; N]);

#[cfg(not(target_arch = "x86_64"))]
macro_rules! impl_elem_portable {
    ($f:ty, $lanes:literal) => {
        impl Elem<$f> for Lanes<$f, $lanes> {
            const LANES: usize = $lanes;
            #[inline(always)]
            fn splat(k: $f) -> Self {
                Lanes([k; $lanes])
            }
            #[inline(always)]
            fn add(self, b: Self) -> Self {
                Lanes(core::array::from_fn(|j| self.0[j] + b.0[j]))
            }
            #[inline(always)]
            fn sub(self, b: Self) -> Self {
                Lanes(core::array::from_fn(|j| self.0[j] - b.0[j]))
            }
            #[inline(always)]
            fn mul(self, b: Self) -> Self {
                Lanes(core::array::from_fn(|j| self.0[j] * b.0[j]))
            }
            #[inline(always)]
            fn neg(self) -> Self {
                Lanes(core::array::from_fn(|j| -self.0[j]))
            }
            portable_transpose!($f);
        }
    };
}
#[cfg(not(target_arch = "x86_64"))]
impl_elem_portable!(f32, 4);
#[cfg(not(target_arch = "x86_64"))]
impl_elem_portable!(f64, 2);

/// A piece of work that can be compiled for several instruction sets.
///
/// `run` must be `#[inline(always)]`, so that its body ends up in, and is
/// optimised for, the function that enables the instruction set.
pub trait Kernel {
    /// What `run` returns.
    type Out;
    /// Does the work.
    ///
    /// # Safety
    /// Each kernel states its own requirements.
    unsafe fn run(self) -> Self::Out;
}

/// An instruction set.
pub trait Isa {
    /// Runs `kernel` compiled for this instruction set.
    ///
    /// # Safety
    /// The CPU must support it, and the kernel's own requirements must hold.
    unsafe fn call<K: Kernel>(kernel: K) -> K::Out;
}

/// What the crate is compiled for, without any run-time detection.
pub struct Baseline;

impl Isa for Baseline {
    #[inline]
    unsafe fn call<K: Kernel>(kernel: K) -> K::Out {
        #[inline(never)]
        unsafe fn go<K: Kernel>(kernel: K) -> K::Out {
            // SAFETY: guaranteed by the caller.
            unsafe { kernel.run() }
        }
        // SAFETY: guaranteed by the caller.
        unsafe { go(kernel) }
    }
}

/// How work arrays are laid out and which registers walk over them.
pub trait Mode<F>: 'static {
    /// Instruction set the registers need.
    type Isa: Isa;
    /// Mode for batches with the same instruction set.
    type Batch: Mode<F>;
    /// Element type of the work arrays.
    type E: Elem<F>;
    /// The widest register.
    type W: CVec<F, E = Self::E>;
    /// A register of intermediate width, for leftovers of `W`.
    type M: CVec<F, E = Self::E>;
    /// A register with a single slot.
    type O: CVec<F, E = Self::E>;
}

/// Mode for a single transform.
pub struct One<I>(PhantomData<I>);
/// Mode for a batch of transforms, one per lane of the element type.
pub struct Many<I>(PhantomData<I>);

macro_rules! mode {
    ($mode:ty, $f:ty, $isa:ty, $e:ty, $w:ty, $m:ty, $o:ty) => {
        impl Mode<$f> for $mode {
            type Isa = $isa;
            type Batch = Many<$isa>;
            type E = $e;
            type W = $w;
            type M = $m;
            type O = $o;
        }
    };
    ($mode:ty, $f:ty, $isa:ty, $e:ty) => {
        mode!($mode, $f, $isa, $e, Split<$e>, Split<$e>, Split<$e>);
    };
}
#[cfg(target_arch = "x86_64")]
use mode;

#[cfg(not(target_arch = "x86_64"))]
mode!(One<Baseline>, f32, Baseline, f32);
#[cfg(not(target_arch = "x86_64"))]
mode!(One<Baseline>, f64, Baseline, f64);
#[cfg(not(target_arch = "x86_64"))]
mode!(Many<Baseline>, f32, Baseline, Lanes<f32, 4>);
#[cfg(not(target_arch = "x86_64"))]
mode!(Many<Baseline>, f64, Baseline, Lanes<f64, 2>);

rnp_math::extended_only! {
    // Neither SSE nor NEON has a vector long double instruction.
    mode!(One<Baseline>, LongDouble, Baseline, LongDouble);
    mode!(Many<Baseline>, LongDouble, Baseline, LongDouble);
}

/// The body of a loop over consecutive complex numbers.
pub trait Span<F> {
    /// Element type of the work arrays it touches.
    type E: Elem<F>;
    /// Handles the numbers `i .. i + V::SLOTS`.
    ///
    /// # Safety
    /// These numbers must be within the bounds the loop was set up for.
    unsafe fn step<V: CVec<F, E = Self::E>>(&self, i: usize);
}

/// Runs `body` for `start..end`, with the widest registers that fit.
///
/// # Safety
/// `body` must accept every number in the range.
#[inline(always)]
pub unsafe fn for_span<F, M: Mode<F>, S: Span<F, E = M::E>>(start: usize, end: usize, body: S) {
    let mut i = start;
    // SAFETY: each step stays below `end`; the rest is up to the caller.
    unsafe {
        while i + M::W::SLOTS <= end {
            body.step::<M::W>(i);
            i += M::W::SLOTS;
        }
        // The comparisons are between constants, so modes with only one kind of
        // register get a single loop.
        if M::M::SLOTS < M::W::SLOTS {
            while i + M::M::SLOTS <= end {
                body.step::<M::M>(i);
                i += M::M::SLOTS;
            }
        }
        if M::O::SLOTS < M::M::SLOTS {
            while i < end {
                body.step::<M::O>(i);
                i += 1;
            }
        }
    }
}

/// The instruction sets a transform can be compiled for at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    /// See [`Baseline`].
    Baseline,
    /// x86-64 with AVX2.
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Level {
    /// The best level this CPU supports.
    #[inline]
    pub(crate) fn detect() -> Level {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Level::Avx2;
        }
        Level::Baseline
    }

    /// All levels this CPU supports.
    #[cfg(test)]
    pub(crate) fn available() -> Vec<Level> {
        let mut levels = vec![Level::Baseline];
        if Level::detect() != Level::Baseline {
            levels.push(Level::detect());
        }
        levels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::float::FftFloat;
    use crate::scratch::Scratch;

    /// Ordinary numbers, zeros of both signs and infinities.
    fn sample<F: FftFloat>(i: usize) -> F {
        const SAMPLES: [f64; 11] = [
            1.5,
            -0.0,
            3.0,
            0.1,
            f64::INFINITY,
            -7.0,
            0.0,
            -0.3,
            0.7,
            f64::NEG_INFINITY,
            -2.0,
        ];
        F::from_f64(SAMPLES[(i * i + i / 3) % SAMPLES.len()])
    }

    /// Whether the numbers have the same bits or are both NaN.
    #[track_caller]
    fn check<F: FftFloat>(actual: F, expected: F, what: &str) {
        let same = actual == expected && actual.is_sign_negative() == expected.is_sign_negative();
        assert!(
            same || actual.is_nan() && expected.is_nan(),
            "{what}: {actual} {expected}"
        );
    }

    /// `len` elements, and a function to access the floats in them.
    struct Memory<E: Copy> {
        elems: Scratch<E>,
        len: usize,
    }

    impl<E: Copy> Memory<E> {
        fn new<F: FftFloat>(len: usize, seed: usize) -> Memory<E> {
            let mut memory = Memory {
                elems: Scratch::<E>::new(len).unwrap(),
                len,
            };
            let p = memory.elems.as_mut_ptr().cast::<F>();
            for i in 0..len * size_of::<E>() / size_of::<F>() {
                // SAFETY: inside the allocation.
                unsafe { p.add(i).write(sample(seed + i)) };
            }
            memory
        }

        fn floats<F: FftFloat>(&mut self) -> &mut [F] {
            let len = self.len * size_of::<E>() / size_of::<F>();
            // SAFETY: `new` has initialised all of it.
            unsafe { core::slice::from_raw_parts_mut(self.elems.as_mut_ptr().cast(), len) }
        }
    }

    struct CheckElem<F, E>(PhantomData<(F, E)>);

    impl<F: FftFloat, E: Elem<F>> Kernel for CheckElem<F, E> {
        type Out = ();
        #[inline(always)]
        unsafe fn run(self) {
            let lanes = E::LANES;
            assert_eq!(size_of::<E>(), lanes * size_of::<F>());
            let get = |x: E, j: usize| {
                let mut out = [F::ZERO; 8];
                // SAFETY: no type has more than eight lanes.
                unsafe { x.write(out.as_mut_ptr()) };
                out[j]
            };
            let numbers: Vec<F> = (0..64).map(sample).collect();
            let p = numbers.as_ptr();
            // SAFETY: all accesses are inside `numbers` and `out`.
            unsafe {
                let (a, b) = (E::read(p.add(1)), E::read(p.add(20)));
                for j in 0..lanes {
                    let (x, y) = (numbers[1 + j], numbers[20 + j]);
                    check(get(a, j), x, "read");
                    check(get(a.add(b), j), x + y, "add");
                    check(get(a.sub(b), j), x - y, "sub");
                    check(get(a.mul(b), j), x * y, "mul");
                    check(get(a.neg(), j), -x, "neg");
                    check(get(a.scale(y), j), x * y, "scale");
                    check(get(E::splat(y), j), y, "splat");
                }

                // Lines that are not in order.
                let start = |j: usize| (j * 5) % 8 * 7;
                let line = |j: usize| p.add(start(j));
                let (g1, g2, g4) = (E::gather1(line), E::gather2(line), E::gather4(line));
                let pairs = E::read_pairs(p.add(3));
                for j in 0..lanes {
                    check(get(g1, j), numbers[start(j)], "gather1");
                    for i in 0..2 {
                        check(get(g2[i], j), numbers[start(j) + i], "gather2");
                        check(get(pairs[i], j), numbers[3 + 2 * j + i], "read_pairs");
                    }
                    for i in 0..4 {
                        check(get(g4[i], j), numbers[start(j) + i], "gather4");
                    }
                }

                // Nothing but the right numbers may be written.
                let marker = F::from_f64(99.0);
                let scatter = |count: usize, write: &dyn Fn(*mut F)| {
                    let mut out = vec![marker; 64];
                    write(out.as_mut_ptr());
                    for j in 0..8 {
                        for i in 0..7 {
                            let expected = if j < lanes && i < count {
                                sample(start(j) + i)
                            } else {
                                marker
                            };
                            check(out[start(j) + i], expected, "scatter");
                        }
                    }
                };
                scatter(1, &|out| g1.scatter1(|j| out.add(start(j))));
                scatter(2, &|out| E::scatter2(g2, |j| out.add(start(j))));
                scatter(4, &|out| E::scatter4(g4, |j| out.add(start(j))));
                let mut out = vec![marker; 64];
                E::write_pairs(pairs, out.as_mut_ptr().add(3));
                for (i, &x) in out.iter().enumerate() {
                    let written = (3..3 + 2 * lanes).contains(&i);
                    check(x, if written { numbers[i] } else { marker }, "write_pairs");
                }
            }
        }
    }

    struct CheckCVec<F, V>(PhantomData<(F, V)>);

    impl<F: FftFloat, V: CVec<F>> Kernel for CheckCVec<F, V> {
        type Out = ();
        #[inline(always)]
        unsafe fn run(self) {
            const STEP: usize = 6;
            let lanes = V::E::LANES;
            let len = STEP * V::SLOTS + 2;
            let (mut a, mut b) = (
                Memory::<V::E>::new::<F>(len, 0),
                Memory::<V::E>::new::<F>(len, 1000),
            );
            let (pa, pb) = (a.elems.as_mut_ptr(), b.elems.as_mut_ptr());
            // One twiddle factor per slot; finite like all of them.
            let tw: Vec<F> = (0..2 * V::SLOTS)
                .map(|i| F::from_f64(0.3 - 0.2 * i as f64))
                .collect();

            // The number in each slot and lane as a function of the operands and
            // the twiddle factor.
            type Pair<F> = (F, F);
            let expect = |v: V, what: &str, f: &dyn Fn(Pair<F>, Pair<F>, Pair<F>) -> Pair<F>| {
                let mut out = Memory::<V::E>::new::<F>(2 * V::SLOTS, 0);
                // SAFETY: there is room for all slots.
                unsafe { v.store(out.elems.as_mut_ptr()) };
                for slot in 0..V::SLOTS {
                    for lane in 0..lanes {
                        let at = 2 * slot * lanes + lane;
                        let pair = |seed: usize| (sample(seed + at), sample(seed + at + lanes));
                        let w = (tw[2 * slot], tw[2 * slot + 1]);
                        let expected = f(pair(0), pair(1000), w);
                        check(out.floats::<F>()[at], expected.0, what);
                        check(out.floats::<F>()[at + lanes], expected.1, what);
                    }
                }
            };
            // SAFETY: all accesses are inside the arrays.
            unsafe {
                let (x, y) = (V::load(pa), V::load(pb));
                let (w, w0) = (V::load_tw(tw.as_ptr()), V::splat_tw(tw.as_ptr()));
                let k = F::from_f64(0.7);
                expect(x, "load", &|a, _, _| a);
                expect(x.add(y), "add", &|a, b, _| (a.0 + b.0, a.1 + b.1));
                expect(x.sub(y), "sub", &|a, b, _| (a.0 - b.0, a.1 - b.1));
                expect(x.scale(k), "scale", &|a, _, _| (a.0 * k, a.1 * k));
                expect(x.swap(), "swap", &|a, _, _| (a.1, a.0));
                expect(x.neg_re(), "neg_re", &|a, _, _| (-a.0, a.1));
                expect(x.neg_im(), "neg_im", &|a, _, _| (a.0, -a.1));
                expect(x.addsub(y), "addsub", &|a, b, _| (a.0 - b.0, a.1 + b.1));
                expect(x.rot90(), "rot90", &|a, _, _| (-a.1, a.0));
                expect(x.rotm90(), "rotm90", &|a, _, _| (a.1, -a.0));
                expect(x.rotx90::<true>(), "rotx90", &|a, _, _| (a.1, -a.0));
                expect(x.rotx90::<false>(), "rotx90", &|a, _, _| (-a.1, a.0));
                expect(x.sub_conj(y), "sub_conj", &|a, b, _| (a.0 - b.0, b.1 - a.1));
                expect(x.add_conj(y), "add_conj", &|a, b, _| (a.0 + b.0, a.1 - b.1));
                expect(x.rot_diff(y), "rot_diff", &|a, b, _| (a.1 - b.1, b.0 - a.0));
                // `special_mul` of the C++ code.
                expect(x.mul_tw::<false>(w), "mul_tw", &|a, _, w| {
                    (a.0 * w.0 - a.1 * w.1, a.0 * w.1 + a.1 * w.0)
                });
                expect(x.mul_tw::<true>(w), "mul_tw", &|a, _, w| {
                    (a.0 * w.0 + a.1 * w.1, a.1 * w.0 - a.0 * w.1)
                });
                expect(x.mul_tw::<true>(w0), "splat_tw", &|a, _, _| {
                    (a.0 * tw[0] + a.1 * tw[1], a.1 * tw[0] - a.0 * tw[1])
                });

                // Loads and stores that are not consecutive.
                let last = 2 * (V::SLOTS - 1);
                let (rev, step) = (V::load_rev(pa.add(last)), V::load_step(pa, STEP));
                let mut out_rev = Memory::<V::E>::new::<F>(len, 5);
                let mut out_step = Memory::<V::E>::new::<F>(len, 5);
                rev.store_rev(out_rev.elems.as_mut_ptr().add(last));
                step.store_step(out_step.elems.as_mut_ptr(), STEP);
                let mut plain = Memory::<V::E>::new::<F>(2 * V::SLOTS, 0);
                for i in 0..len {
                    let slot_rev = i <= last + 1;
                    let slot_step = i % STEP < 2 && i / STEP < V::SLOTS;
                    for lane in 0..lanes {
                        let at = i * lanes + lane;
                        let source = |copied: bool| sample::<F>(if copied { at } else { at + 5 });
                        check(out_rev.floats::<F>()[at], source(slot_rev), "store_rev");
                        check(out_step.floats::<F>()[at], source(slot_step), "store_step");
                    }
                }
                rev.store(plain.elems.as_mut_ptr());
                for i in 0..2 * V::SLOTS {
                    let from = last - i / 2 * 2 + i % 2;
                    check(
                        plain.floats::<F>()[i * lanes],
                        sample(from * lanes),
                        "load_rev",
                    );
                }
                step.store(plain.elems.as_mut_ptr());
                for i in 0..2 * V::SLOTS {
                    let from = i / 2 * STEP + i % 2;
                    check(
                        plain.floats::<F>()[i * lanes],
                        sample(from * lanes),
                        "load_step",
                    );
                }
            }
        }
    }

    fn check_mode<F: FftFloat, M: Mode<F>>() {
        // SAFETY: the callers make sure that the CPU supports the mode.
        unsafe {
            M::Isa::call(CheckElem::<F, M::E>(PhantomData));
            M::Isa::call(CheckCVec::<F, M::W>(PhantomData));
            M::Isa::call(CheckCVec::<F, M::M>(PhantomData));
            M::Isa::call(CheckCVec::<F, M::O>(PhantomData));
        }
        assert_eq!(M::O::SLOTS, 1);
        assert!(M::W::SLOTS % M::M::SLOTS == 0 && M::M::SLOTS % M::O::SLOTS == 0);
    }

    #[test]
    fn registers_do_scalar_arithmetic() {
        fn check_level<F: FftFloat>(level: Level) {
            match level {
                Level::Baseline => {
                    check_mode::<F, F::One0>();
                    check_mode::<F, F::Many0>();
                }
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => {
                    check_mode::<F, F::One2>();
                    check_mode::<F, F::Many2>();
                }
            }
        }
        for level in Level::available() {
            check_level::<f32>(level);
            check_level::<f64>(level);
        }
    }

    #[test]
    fn spans_are_covered_once() {
        struct Mark<'a>(&'a core::cell::RefCell<Vec<usize>>);
        impl<E: Elem<f32>> Span<f32> for (Mark<'_>, PhantomData<E>) {
            type E = E;
            unsafe fn step<V: CVec<f32, E = E>>(&self, i: usize) {
                self.0.0.borrow_mut().extend(i..i + V::SLOTS);
            }
        }
        for (start, end) in [(0, 0), (3, 3), (0, 1), (1, 20), (2, 9), (5, 100), (4, 3)] {
            let seen = core::cell::RefCell::new(Vec::new());
            // SAFETY: the body accesses no memory.
            unsafe {
                for_span::<f32, <f32 as crate::float::Engine>::One0, _>(
                    start,
                    end,
                    (Mark(&seen), PhantomData::<f32>),
                );
            }
            assert_eq!(seen.into_inner(), (start..end).collect::<Vec<_>>());
        }
    }
}
