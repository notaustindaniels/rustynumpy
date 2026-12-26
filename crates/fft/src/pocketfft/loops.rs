//! Generalised ufunc loops over strided memory: `copy_input`, `copy_output`, `fft_loop`,
//! `rfft_impl` and `irfft_loop` of `fft/_pocketfft_umath.cpp`.
//!
//! The arguments have the layout of a `LoopFn` with signature `(n),()->(m)`: `args` is
//! input, factor, output; `dims` is the number of transforms, `n`, `m`; `steps` holds the
//! byte strides between transforms of the three arguments, then those between the points of
//! input and output.
//!
//! Every transform reads up to `npts` points, pads with zeros if there are fewer, transforms,
//! multiplies by the factor and writes `m` points. Several transforms are done at once with
//! vector instructions if they share the factor; that does not change any bit of the results.
//!
//! # Safety
//!
//! All three functions have the same contract. The pointers and strides must describe
//! memory that is valid for reads (inputs) and writes (output). Nothing has to be aligned.
//! The output must not overlap an input. The one exception is `fft_loop`, whose output may be
//! its input if both have the same strides.

use rustynumpy_core::{Result, bail};

use super::buffer::Scratch;
use super::num::{Cmplx, Real, Value, pairs_mut};
use super::plan::{PocketfftC, PocketfftR, complex_plan, real_plan};
use super::simd::{Job, use_avx2, vectorized};

/// `count` points at a constant distance.
#[derive(Clone, Copy)]
struct Line {
    start: *mut u8,
    step: isize,
    count: usize,
}

impl Line {
    /// Address of point `i`.
    #[inline(always)]
    fn at(self, i: usize) -> *mut u8 {
        self.start.wrapping_offset(self.step.wrapping_mul(i as isize))
    }

    fn is_contiguous<E>(self) -> bool {
        self.step == size_of::<E>() as isize
    }
}

/// One kind of transform. Buffers hold real numbers, or the parts of complex numbers.
trait Transform<T: Real>: Copy {
    /// Buffer length.
    fn len(self) -> usize;
    /// Scratch space for `exec`.
    fn scratch_len(self) -> usize;
    /// Fill all `len()` elements of `buf`; lane `j` comes from `from(j)`. The buffer may be
    /// uninitialised, and it may be the input if both have the same layout.
    unsafe fn load<V: Value<T>>(self, from: impl Fn(usize) -> Line, buf: *mut V);
    fn exec<V: Value<T>>(self, buf: &mut [V], scratch: &mut [V], fct: T);
    /// Write the first `used` lanes of `buf`, lane `j` to `to(j)`.
    unsafe fn store<V: Value<T>>(self, buf: &[V], used: usize, to: impl Fn(usize) -> Line);
    /// If the output can serve as buffer: where the buffer starts in it. Its memory has room
    /// for `len()` numbers there.
    fn in_place(self, to: Line) -> Option<*mut T>;
    /// Complete the output after a transform in place.
    unsafe fn finish_in_place(self, to: Line);
}

/// `ptr` as pointer to `T` if it is aligned.
fn aligned<T>(ptr: *mut u8) -> Option<*mut T> {
    let ptr = ptr.cast::<T>();
    ptr.is_aligned().then_some(ptr)
}

#[derive(Clone, Copy)]
struct ComplexToComplex<'a, T: Real> {
    plan: &'a PocketfftC<T>,
    npts: usize,
    forward: bool,
}

impl<T: Real> Transform<T> for ComplexToComplex<'_, T> {
    fn len(self) -> usize {
        2 * self.npts
    }
    fn scratch_len(self) -> usize {
        2 * self.plan.scratch_len()
    }
    #[inline(always)]
    unsafe fn load<V: Value<T>>(self, from: impl Fn(usize) -> Line, buf: *mut V) {
        load_complex(from, 0, buf, self.npts);
    }
    fn exec<V: Value<T>>(self, buf: &mut [V], scratch: &mut [V], fct: T) {
        self.plan.exec_with(pairs_mut(buf), pairs_mut(scratch), fct, self.forward);
    }
    #[inline(always)]
    unsafe fn store<V: Value<T>>(self, buf: &[V], used: usize, to: impl Fn(usize) -> Line) {
        store_complex(&to, used, 0, buf);
    }
    fn in_place(self, to: Line) -> Option<*mut T> {
        if to.is_contiguous::<Cmplx<T>>() { aligned(to.start) } else { None }
    }
    unsafe fn finish_in_place(self, _: Line) {}
}

/// Read `count` complex points `first..` into `buf`, real part first, and pad with zeros.
#[inline(always)]
unsafe fn load_complex<T: Real, V: Value<T>>(
    from: impl Fn(usize) -> Line,
    first: usize,
    buf: *mut V,
    count: usize,
) {
    let used = from(0).count.saturating_sub(first).min(count);
    for i in 0..used {
        let part = |k: usize| {
            V::from_lanes(|j| from(j).at(first + i).cast::<T>().wrapping_add(k).read_unaligned())
        };
        let (r, im) = (part(0), part(1));
        buf.add(2 * i).write(r);
        buf.add(2 * i + 1).write(im);
    }
    for i in 2 * used..2 * count {
        buf.add(i).write(V::from_lanes(|_| T::ZERO));
    }
}

/// Size of the buffers up to which batches are used in any case, about that of a level 2 cache.
const MAX_BATCH_BYTES: usize = 5 << 19;

/// Number of points that are written for one transform before going to the next: a compromise
/// between long inner loops and good use of the cache.
const BLOCK: usize = 32;

/// Write pairs of parts from `buf` to points `first..`. An odd last element is ignored.
#[inline(always)]
unsafe fn store_complex<T: Real, V: Value<T>>(
    to: &impl Fn(usize) -> Line,
    used: usize,
    first: usize,
    buf: &[V],
) {
    for (block, buf) in buf.chunks(2 * BLOCK).enumerate() {
        for j in 0..used {
            let to = to(j);
            for (i, v) in buf.as_chunks::<2>().0.iter().enumerate() {
                to.at(first + BLOCK * block + i)
                    .cast::<Cmplx<T>>()
                    .write_unaligned(Cmplx::new(v[0].lane(j), v[1].lane(j)));
            }
        }
    }
}

/// Write point `i` of the first `used` lanes.
#[inline(always)]
unsafe fn put_complex<T: Real, V: Value<T>>(
    to: &impl Fn(usize) -> Line,
    used: usize,
    i: usize,
    r: V,
    im: V,
) {
    for j in 0..used {
        to(j).at(i).cast::<Cmplx<T>>().write_unaligned(Cmplx::new(r.lane(j), im.lane(j)));
    }
}

#[derive(Clone, Copy)]
struct RealToComplex<'a, T: Real> {
    plan: &'a PocketfftR<T>,
    npts: usize,
}

impl<T: Real> Transform<T> for RealToComplex<'_, T> {
    fn len(self) -> usize {
        self.npts
    }
    fn scratch_len(self) -> usize {
        self.plan.scratch_len()
    }
    #[inline(always)]
    unsafe fn load<V: Value<T>>(self, from: impl Fn(usize) -> Line, buf: *mut V) {
        let used = from(0).count.min(self.npts);
        for i in 0..used {
            buf.add(i).write(V::from_lanes(|j| from(j).at(i).cast::<T>().read_unaligned()));
        }
        for i in used..self.npts {
            buf.add(i).write(V::from_lanes(|_| T::ZERO));
        }
    }
    fn exec<V: Value<T>>(self, buf: &mut [V], scratch: &mut [V], fct: T) {
        self.plan.exec_with(buf, scratch, fct, true);
    }
    #[inline(always)]
    unsafe fn store<V: Value<T>>(self, buf: &[V], used: usize, to: impl Fn(usize) -> Line) {
        let zero = V::from_lanes(|_| T::ZERO);
        put_complex(&to, used, 0, buf[0], zero);
        if self.npts.is_multiple_of(2) {
            put_complex(&to, used, self.npts / 2, buf[self.npts - 1], zero);
        }
        store_complex(&to, used, 1, &buf[1..]);
    }
    fn in_place(self, to: Line) -> Option<*mut T> {
        // Shifted by one number the spectrum is in place, except for the first real part. The
        // `npts / 2 + 1` complex numbers have at least `npts + 1` parts.
        if to.is_contiguous::<Cmplx<T>>() {
            aligned::<T>(to.start).map(|p| p.wrapping_add(1))
        } else {
            None
        }
    }
    unsafe fn finish_in_place(self, to: Line) {
        let out = to.start.cast::<T>();
        out.write(out.add(1).read());
        out.add(1).write(T::ZERO);
        if self.npts.is_multiple_of(2) {
            out.add(self.npts + 1).write(T::ZERO);
        }
    }
}

#[derive(Clone, Copy)]
struct ComplexToReal<'a, T: Real> {
    plan: &'a PocketfftR<T>,
    npts: usize,
}

impl<T: Real> Transform<T> for ComplexToReal<'_, T> {
    fn len(self) -> usize {
        self.npts
    }
    fn scratch_len(self) -> usize {
        self.plan.scratch_len()
    }
    #[inline(always)]
    unsafe fn load<V: Value<T>>(self, from: impl Fn(usize) -> Line, buf: *mut V) {
        // The imaginary parts of the first and, for even lengths, of the last point are ignored.
        let real = |i: usize| {
            V::from_lanes(|j| {
                let line = from(j);
                // NumPy reads the first point even if there is none.
                if i < line.count { line.at(i).cast::<T>().read_unaligned() } else { T::ZERO }
            })
        };
        let npts = self.npts;
        buf.write(real(0));
        if npts.is_multiple_of(2) {
            buf.add(npts - 1).write(real(npts / 2));
        }
        load_complex(from, 1, buf.add(1), (npts - 1) / 2);
    }
    fn exec<V: Value<T>>(self, buf: &mut [V], scratch: &mut [V], fct: T) {
        self.plan.exec_with(buf, scratch, fct, false);
    }
    #[inline(always)]
    unsafe fn store<V: Value<T>>(self, buf: &[V], used: usize, to: impl Fn(usize) -> Line) {
        for (block, buf) in buf.chunks(BLOCK).enumerate() {
            for j in 0..used {
                let to = to(j);
                for (i, v) in buf.iter().enumerate() {
                    to.at(BLOCK * block + i).cast::<T>().write_unaligned(v.lane(j));
                }
            }
        }
    }
    fn in_place(self, to: Line) -> Option<*mut T> {
        if to.is_contiguous::<T>() { aligned(to.start) } else { None }
    }
    unsafe fn finish_in_place(self, _: Line) {}
}

/// The operands of a loop.
#[derive(Clone, Copy)]
struct Operands {
    count: usize,
    input: Line,
    output: Line,
    factor: *mut u8,
    /// Distance between transforms in input, factor and output.
    outer: [isize; 3],
}

impl Operands {
    fn new(args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Self {
        Operands {
            count: dims[0],
            input: Line { start: args[0], step: steps[3], count: dims[1] },
            output: Line { start: args[2], step: steps[4], count: dims[2] },
            factor: args[1],
            outer: [steps[0], steps[1], steps[2]],
        }
    }

    #[inline(always)]
    fn input(&self, i: usize) -> Line {
        let start = Line { step: self.outer[0], ..self.input }.at(i);
        Line { start, ..self.input }
    }

    #[inline(always)]
    fn output(&self, i: usize) -> Line {
        let start = Line { step: self.outer[2], ..self.output }.at(i);
        Line { start, ..self.output }
    }

    unsafe fn factor<T: Real>(&self, i: usize) -> T {
        let line = Line { start: self.factor, step: self.outer[1], count: self.count };
        line.at(i).cast::<T>().read_unaligned()
    }

    /// Whether NumPy handles an empty transform in the vectorised branch, which does nothing,
    /// instead of the other one, which fails.
    fn ignores_empty_transform<T: Real>(&self, needed: usize) -> bool {
        self.count >= T::NUMPY_VLEN && self.input.count >= needed && self.outer[1] == 0
    }
}

/// Load a batch of transforms.
struct Load<'a, V, X> {
    transform: X,
    ops: &'a Operands,
    first: usize,
    used: usize,
    buf: &'a mut [V],
}

/// Store a batch of transforms.
struct Store<'a, V, X> {
    transform: X,
    ops: &'a Operands,
    first: usize,
    used: usize,
    buf: &'a [V],
}

struct Typed<J, T>(J, std::marker::PhantomData<T>);

impl<T: Real, V: Value<T>, X: Transform<T>> Job for Typed<Load<'_, V, X>, T> {
    #[inline(always)]
    fn run(self) {
        let Load { transform, ops, first, used, buf } = self.0;
        // Unused lanes repeat the last transform: other data could raise floating point errors.
        // SAFETY: the caller of the loop vouches for the operands.
        unsafe { transform.load(|j| ops.input(first + j.min(used - 1)), buf.as_mut_ptr()) }
    }
}

impl<T: Real, V: Value<T>, X: Transform<T>> Job for Typed<Store<'_, V, X>, T> {
    #[inline(always)]
    fn run(self) {
        let Store { transform, ops, first, used, buf } = self.0;
        let to = |j: usize| ops.output(first + j);
        // SAFETY: the caller of the loop vouches for the operands.
        unsafe {
            if used == V::LANES {
                // With a constant the loop over the lanes can be unrolled.
                transform.store(buf, V::LANES, to)
            } else {
                transform.store(buf, used, to)
            }
        }
    }
}

/// Transforms `first..` in batches of `fewest` to `V::LANES`. Returns the number of the first
/// one that is left over.
unsafe fn run_batches<T: Real, V: Value<T>, X: Transform<T>>(
    transform: X,
    ops: &Operands,
    mut first: usize,
    fewest: usize,
) -> Result<usize> {
    if ops.count - first < fewest || ops.outer[1] != 0 {
        return Ok(first);
    }
    // A batch that does not fit into the cache is slower than its transforms one by one, unless
    // these have to walk through memory in strides. The results are the same.
    let bytes = (transform.len() + transform.scratch_len()).saturating_mul(size_of::<V>());
    if bytes > MAX_BATCH_BYTES && use_avx2() && transform.in_place(ops.output(0)).is_some() {
        return Ok(first);
    }
    let fct = ops.factor::<T>(0);
    let mut buf = Scratch::<V>::new::<T>(transform.len())?;
    let mut scratch = Scratch::<V>::new::<T>(transform.scratch_len())?;
    while ops.count - first >= fewest {
        let used = V::LANES.min(ops.count - first);
        let tag = std::marker::PhantomData::<T>;
        vectorized(Typed(Load { transform, ops, first, used, buf: &mut buf[..] }, tag));
        transform.exec(&mut buf[..], &mut scratch[..], fct);
        vectorized(Typed(Store { transform, ops, first, used, buf: &buf[..] }, tag));
        first += used;
    }
    Ok(first)
}

unsafe fn run<T: Real, X: Transform<T>>(transform: X, ops: &Operands) -> Result<()> {
    // A batch that would leave half of the lanes unused moves twice the memory for nothing.
    let fewest = T::Half::LANES + 1;
    let first = if use_avx2() {
        run_batches::<T, T::Wide, X>(transform, ops, 0, fewest)?
    } else {
        run_batches::<T, T::Portable, X>(transform, ops, 0, fewest)?
    };
    let first = run_batches::<T, T::Half, X>(transform, ops, first, 2)?;
    if first == ops.count {
        return Ok(());
    }
    let len = transform.len();
    let mut scratch = Scratch::<T>::new::<T>(transform.scratch_len())?;
    let mut buffer = None;
    for i in first..ops.count {
        let (from, to) = (ops.input(i), ops.output(i));
        let fct = ops.factor::<T>(i);
        if let Some(start) = transform.in_place(to) {
            transform.load(|_| from, start);
            // SAFETY: `load` has initialised the memory, which is aligned, inside the output
            // and not accessed in another way while the slice exists.
            transform.exec(std::slice::from_raw_parts_mut(start, len), &mut scratch[..], fct);
            transform.finish_in_place(to);
        } else {
            let buf = match &mut buffer {
                Some(buf) => buf,
                None => buffer.insert(Scratch::<T>::new::<T>(len)?),
            };
            transform.load(|_| from, buf.as_mut_ptr());
            transform.exec(&mut buf[..], &mut scratch[..], fct);
            transform.store(&buf[..], 1, |_| to);
        }
    }
    Ok(())
}

/// Complex transforms, forward or backward: the loops of the gufuncs `fft` and `ifft`.
///
/// Fails with a `RuntimeError` if `m` is 0 and with a `MemoryError` for lack of memory.
pub unsafe fn fft_loop<T: Real>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    forward: bool,
) -> Result<()> {
    let ops = Operands::new(args, dims, steps);
    let npts = ops.output.count;
    if npts == 0 && ops.ignores_empty_transform::<T>(npts) {
        return Ok(());
    }
    let plan = complex_plan::<T>(npts)?;
    run(ComplexToComplex { plan: &plan, npts, forward }, &ops)
}

/// Transforms of real data to the first half of their spectra: the loops of the gufuncs
/// `rfft_n_even` (`odd` is false, `2 m - 2` points) and `rfft_n_odd` (`2 m - 1` points).
///
/// Errors as in [`fft_loop`] if the number of points is not positive. (NumPy crashes if `m`
/// is 0.)
pub unsafe fn rfft_loop<T: Real>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    odd: bool,
) -> Result<()> {
    let ops = Operands::new(args, dims, steps);
    let Some(npts) = (2 * ops.output.count).checked_sub(if odd { 1 } else { 2 }) else {
        bail!(Runtime, "zero-length FFT requested");
    };
    if npts == 0 && ops.ignores_empty_transform::<T>(npts) {
        return Ok(());
    }
    let plan = real_plan::<T>(npts)?;
    run(RealToComplex { plan: &plan, npts }, &ops)
}

/// Transforms of the first half of Hermitian spectra to `m` real numbers: the loop of the
/// gufunc `irfft`.
///
/// Errors as in [`fft_loop`]. A spectrum without points counts as zeros. (NumPy reads
/// outside of it.)
pub unsafe fn irfft_loop<T: Real>(args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let ops = Operands::new(args, dims, steps);
    let npts = ops.output.count;
    if npts == 0 && ops.ignores_empty_transform::<T>(1) {
        return Ok(());
    }
    let plan = real_plan::<T>(npts)?;
    run(ComplexToReal { plan: &plan, npts }, &ops)
}
