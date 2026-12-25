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
        unsafe { Split { re: *p, im: *p.add(1) } }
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
        Split { re: self.re.add(b.re), im: self.im.add(b.im) }
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Split { re: self.re.sub(b.re), im: self.im.sub(b.im) }
    }
    #[inline(always)]
    fn scale(self, k: F) -> Self {
        Split { re: self.re.scale(k), im: self.im.scale(k) }
    }
    #[inline(always)]
    fn swap(self) -> Self {
        Split { re: self.im, im: self.re }
    }
    #[inline(always)]
    fn neg_re(self) -> Self {
        Split { re: self.re.neg(), im: self.im }
    }
    #[inline(always)]
    fn neg_im(self) -> Self {
        Split { re: self.re, im: self.im.neg() }
    }
    #[inline(always)]
    fn addsub(self, b: Self) -> Self {
        Split { re: self.re.sub(b.re), im: self.im.add(b.im) }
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
        }
    )*};
}
impl_elem_scalar!(f32 f64);

/// Portable vector for architectures without hand-written registers. The
/// compiler turns the fixed-size loops into vector instructions.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Lanes<F, const N: usize>([F; N]);

#[cfg(not(target_arch = "x86_64"))]
impl<F: rnp_math::Float, const N: usize> Elem<F> for Lanes<F, N> {
    const LANES: usize = N;
    #[inline(always)]
    fn splat(k: F) -> Self {
        Lanes([k; N])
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
}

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

mode!(One<Baseline>, f32, Baseline, f32);
mode!(One<Baseline>, f64, Baseline, f64);
#[cfg(not(target_arch = "x86_64"))]
mode!(Many<Baseline>, f32, Baseline, Lanes<f32, 4>);
#[cfg(not(target_arch = "x86_64"))]
mode!(Many<Baseline>, f64, Baseline, Lanes<f64, 2>);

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
