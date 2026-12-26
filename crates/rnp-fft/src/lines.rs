//! Transforms of many lines of strided memory.
//!
//! This is the part `_pocketfft_umath.cpp` and the multi-dimensional functions
//! of `pocketfft_hdronly.h` have in common: collecting the points of a line in
//! contiguous work space, running the plan, and distributing the results. Both
//! sources process a register full of lines together where they can. How lines
//! are grouped does not influence the results, so it is decided purely by speed
//! here:
//!
//! * Transforms run on batches of lines, one per lane of a register, until the work
//!   space becomes too large for the second level cache. The plan works on one
//!   block of the data after the other, so most of the work happens in the first
//!   level cache. Longer transforms run line by line.
//! * If the points of a line are spread out in memory, copying them takes as long as
//!   the transform, or longer: every one is in another cache line, if not in another
//!   page. As other lines tend to have points next to them, several batches are
//!   copied together.

use core::marker::PhantomData;

use rnp_math::Complex;

use crate::error::FftError;
use crate::float::FftFloat;
use crate::plan::{CfftPlan, RfftPlan, scale_into};
use crate::scratch::Scratch;
use crate::simd::{CVec, Elem, Isa, Kernel, Level, Mode};

/// One line of input and output.
#[derive(Clone, Copy)]
pub(crate) struct Line<F> {
    /// First point of the input.
    pub(crate) input: *const u8,
    /// First point of the output.
    pub(crate) output: *mut u8,
    /// Factor to multiply the result by.
    pub(crate) fct: F,
}

/// How the points of every line are laid out.
#[derive(Clone, Copy)]
pub(crate) struct Points {
    /// Number of points in the input. Missing ones are taken to be zero.
    pub(crate) n_in: usize,
    /// Bytes between the points of the input.
    pub(crate) step_in: isize,
    /// Bytes between the points of the output.
    pub(crate) step_out: isize,
}

/// Batches of transforms of contiguous lines are faster than single transforms if
/// these have up to this many numbers. That is where the work space of a batch
/// stops fitting into the second level cache.
const BATCH_LIMIT: usize = 16384;

/// Most numbers per lane of the batches that are copied together. Lines that are
/// not contiguous are transformed in batches as long as there is room for two.
const GROUP_LIMIT: usize = 131072;

/// Size of the blocks of data that the passes of a batch of transforms finish one
/// after the other. There are two buffers, so this is half of what the first level
/// cache should be able to hold.
const BLOCK_BYTES: usize = 16384;

/// Most lines handled at a time.
const MAX_LINES: usize = 64;

/// A few lines, with inputs, outputs and factors in separate arrays.
struct Group<F> {
    len: usize,
    inputs: [*mut u8; MAX_LINES],
    outputs: [*mut u8; MAX_LINES],
    fcts: [F; MAX_LINES],
}

impl<F: FftFloat> Group<F> {
    fn new() -> Group<F> {
        Group {
            len: 0,
            inputs: [core::ptr::null_mut(); MAX_LINES],
            outputs: [core::ptr::null_mut(); MAX_LINES],
            fcts: [F::ONE; MAX_LINES],
        }
    }

    /// Takes the next `len` lines instead of the present ones.
    #[inline]
    fn refill(&mut self, lines: &mut impl Iterator<Item = Line<F>>, len: usize) {
        let mut n = 0;
        for line in lines.take(len.min(MAX_LINES)) {
            self.inputs[n] = line.input.cast_mut();
            self.outputs[n] = line.output;
            self.fcts[n] = line.fct;
            n += 1;
        }
        self.len = n;
    }

    fn input(&self, step: isize) -> Strided<'_> {
        Strided {
            starts: &self.inputs[..self.len],
            step,
        }
    }

    fn output(&self, step: isize) -> Strided<'_> {
        Strided {
            starts: &self.outputs[..self.len],
            step,
        }
    }

    fn fcts(&self) -> &[F] {
        &self.fcts[..self.len]
    }
}

/// The points of several lines in the caller's arrays.
#[derive(Clone, Copy)]
pub(crate) struct Strided<'a> {
    /// First point of every line.
    starts: &'a [*mut u8],
    /// Bytes between the points of a line.
    step: isize,
}

impl Strided<'_> {
    /// Point `i` of line `j`.
    #[inline(always)]
    fn at<T>(&self, j: usize, i: usize) -> *mut T {
        self.starts[j]
            .wrapping_offset(self.step.wrapping_mul(i as isize))
            .cast()
    }

    /// The lines from `lanes * b` on, as many as there are lanes.
    #[inline(always)]
    fn batch(&self, b: usize, lanes: usize) -> Strided<'_> {
        Strided {
            starts: &self.starts[lanes * b..][..lanes],
            step: self.step,
        }
    }

    /// Finds the batches of so many lines whose corresponding points, of `size` bytes
    /// each, follow one another in memory. There is a bit for every batch.
    #[inline(always)]
    fn adjacent_batches(&self, lanes: usize, size: usize) -> u64 {
        let mut adjacent = 0;
        for (b, starts) in self.starts.chunks_exact(lanes).enumerate() {
            let follows = |w: &[*mut u8]| w[0].wrapping_add(size) == w[1];
            adjacent |= u64::from(starts.windows(2).all(follows)) << b;
        }
        adjacent
    }
}

/// Where the points of a line are in the work space: point `b + blocks * m` is at
/// place `length * b + m`. This is what the plans call blocks.
#[derive(Clone, Copy)]
struct Order {
    blocks: usize,
    length: usize,
}

impl Order {
    /// One point after the other.
    const NATURAL: Order = Order {
        blocks: 1,
        length: 0,
    };

    /// `n` points in the given number of blocks.
    fn new(blocks: usize, n: usize) -> Order {
        Order {
            blocks,
            length: n / blocks,
        }
    }

    /// The places of point `start` and the following ones.
    #[inline(always)]
    fn places(self, start: usize) -> Places {
        let Order { blocks, length } = self;
        if blocks == 1 {
            return Places {
                order: self,
                place: start,
                block: 0,
            };
        }
        let block = start % blocks;
        Places {
            order: self,
            place: length * block + start / blocks,
            block,
        }
    }
}

/// See [`Order::places`].
#[derive(Clone, Copy)]
struct Places {
    order: Order,
    /// The next place, and the block it is in.
    place: usize,
    block: usize,
}

impl Places {
    /// Returns one place after the other.
    #[inline(always)]
    fn next(&mut self) -> usize {
        let Order { blocks, length } = self.order;
        let place = self.place;
        self.block += 1;
        if self.block == blocks {
            self.block = 0;
            self.place -= (blocks - 1) * length;
            self.place += 1;
        } else {
            self.place += length;
        }
        place
    }
}

/// Work space for the numbers of one or more batches of lines.
///
/// Every batch has a buffer, whose elements hold one number of each of its lines.
/// Numbers are counted in units of `F`; a complex one takes two. The order applies
/// to numbers if they are real, and to pairs of them otherwise. In the latter case,
/// only the natural order allows something else to come first, that is `at` not to
/// be zero.
///
/// # Safety
/// The methods are unsafe because they access memory: number `at` and the
/// following ones must exist in the buffers, and points `first` to
/// `first + count - 1` of every line in the strided array, which must have as many
/// lines as there are lanes in all buffers.
#[derive(Clone, Copy)]
pub(crate) struct Buffers<'a, E> {
    starts: &'a [*mut E],
    order: Order,
}

impl<E: Copy> Buffers<'_, E> {
    /// Copies complex points into the work space.
    #[inline(always)]
    unsafe fn load_pairs<F: FftFloat>(
        self,
        at: usize,
        from: Strided<'_>,
        first: usize,
        count: usize,
    ) where
        E: Elem<F>,
    {
        let places = self.order.places(0);
        // SAFETY: guaranteed by the caller.
        unsafe { self.load::<F, 2>(at, places, from, first, count) }
    }

    /// Copies real points, or the real parts of complex ones.
    #[inline(always)]
    unsafe fn load_reals<F: FftFloat>(
        self,
        at: usize,
        from: Strided<'_>,
        first: usize,
        count: usize,
    ) where
        E: Elem<F>,
    {
        let places = self.order.places(at);
        // SAFETY: guaranteed by the caller.
        unsafe { self.load::<F, 1>(0, places, from, first, count) }
    }

    /// Sets numbers to zero.
    #[inline(always)]
    unsafe fn clear<F: FftFloat>(self, at: usize, count: usize)
    where
        E: Elem<F>,
    {
        for start in self.starts {
            let mut places = self.order.places(at);
            for _ in 0..count {
                // SAFETY: guaranteed by the caller.
                unsafe { *start.add(places.next()) = E::splat(F::ZERO) };
            }
        }
    }

    /// Changes the sign of a number.
    #[inline(always)]
    unsafe fn negate<F: FftFloat>(self, at: usize)
    where
        E: Elem<F>,
    {
        let place = self.order.places(at).next();
        for start in self.starts {
            // SAFETY: guaranteed by the caller.
            unsafe { *start.add(place) = (*start.add(place)).neg() };
        }
    }

    /// Writes complex points, multiplied by the factor of the line and, if asked,
    /// conjugated.
    #[inline(always)]
    unsafe fn store_pairs<F: FftFloat>(
        self,
        at: usize,
        to: Strided<'_>,
        first: usize,
        count: usize,
        fcts: &[F],
        conj: bool,
    ) where
        E: Elem<F>,
    {
        let places = self.order.places(0);
        // SAFETY: guaranteed by the caller.
        unsafe { self.store::<F, 2>(at, places, to, first, count, fcts, conj) }
    }

    /// Writes real points, multiplied by the factor of the line.
    #[inline(always)]
    unsafe fn store_reals<F: FftFloat>(
        self,
        at: usize,
        to: Strided<'_>,
        first: usize,
        count: usize,
        fcts: &[F],
    ) where
        E: Elem<F>,
    {
        let places = self.order.places(at);
        // SAFETY: guaranteed by the caller.
        unsafe { self.store::<F, 1>(0, places, to, first, count, fcts, false) }
    }

    /// Transposes points of `N` numbers each, 2 for complex and 1 for real ones,
    /// from strided lines to the lanes of the buffers.
    #[inline(always)]
    unsafe fn load<F: FftFloat, const N: usize>(
        self,
        at: usize,
        places: Places,
        from: Strided<'_>,
        first: usize,
        count: usize,
    ) where
        E: Elem<F>,
    {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if from.step == (N * size_of::<F>()) as isize {
                // Contiguous lines gain nothing from being copied together. They
                // would just get into each other's way in the cache.
                for (b, &start) in self.starts.iter().enumerate() {
                    let from = from.batch(b, E::LANES);
                    load_contiguous::<F, E, N>(start, at, places, from, first, count);
                }
            } else if let &[start] = self.starts {
                // Lets the compiler know that there is just one batch.
                load_strided::<F, E, N>(&[start], at, places, from, first, count);
            } else {
                load_strided::<F, E, N>(self.starts, at, places, from, first, count);
            }
        }
    }

    /// Counterpart of [`Buffers::load`]. Multiplies each line by its factor and
    /// changes the sign of every second number if `conj` is set.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn store<F: FftFloat, const N: usize>(
        self,
        at: usize,
        places: Places,
        to: Strided<'_>,
        first: usize,
        count: usize,
        fcts: &[F],
        conj: bool,
    ) where
        E: Elem<F>,
    {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if to.step == (N * size_of::<F>()) as isize {
                for (b, &start) in self.starts.iter().enumerate() {
                    let (to, fcts) = (to.batch(b, E::LANES), &fcts[E::LANES * b..]);
                    store_contiguous::<F, E, N>(start, at, places, to, first, count, fcts, conj);
                }
            } else if let &[start] = self.starts {
                store_strided::<F, E, N>(&[start], at, places, to, first, count, fcts, conj);
            } else {
                store_strided::<F, E, N>(self.starts, at, places, to, first, count, fcts, conj);
            }
        }
    }
}

/// See [`Buffers::load`]. This is for one batch of contiguous lines.
#[inline(always)]
unsafe fn load_contiguous<F: FftFloat, E: Elem<F>, const N: usize>(
    to: *mut E,
    at: usize,
    mut places: Places,
    from: Strided<'_>,
    first: usize,
    count: usize,
) {
    let mut i = 0;
    // SAFETY: guaranteed by the caller.
    unsafe {
        // More than a point can be read at once.
        while i + 4 / N <= count {
            let [x0, x1, x2, x3] = E::gather4(|j| from.at::<F>(j, first + i).cast_const());
            let mut next = [to; 4];
            for next in &mut next[..4 / N] {
                *next = to.add(at + N * places.next());
            }
            if N == 2 {
                next[0].cast::<[E; 2]>().write([x0, x1]);
                next[1].cast::<[E; 2]>().write([x2, x3]);
            } else {
                next[0].write(x0);
                next[1].write(x1);
                next[2].write(x2);
                next[3].write(x3);
            }
            i += 4 / N;
        }
        load_strided::<F, E, N>(&[to], at, places, from, first + i, count - i);
    }
}

/// See [`Buffers::load`]. This is for any batches.
#[inline(always)]
unsafe fn load_strided<F: FftFloat, E: Elem<F>, const N: usize>(
    to: &[*mut E],
    at: usize,
    mut places: Places,
    from: Strided<'_>,
    first: usize,
    count: usize,
) {
    let adjacent = from.adjacent_batches(E::LANES, N * size_of::<F>());
    for i in first..first + count {
        let place = at + N * places.next();
        for (b, to) in to.iter().enumerate() {
            let line = |j: usize| from.at::<F>(E::LANES * b + j, i).cast_const();
            let is_adjacent = adjacent >> b & 1 == 1;
            // SAFETY: guaranteed by the caller.
            unsafe {
                let to = to.add(place);
                if N == 2 {
                    to.cast::<[E; 2]>().write(if is_adjacent {
                        E::read_pairs(line(0))
                    } else {
                        E::gather2(line)
                    });
                } else {
                    to.write(if is_adjacent {
                        E::read(line(0))
                    } else {
                        E::gather1(line)
                    });
                }
            }
        }
    }
}

/// Two elements, multiplied by `k`. The second one changes its sign if `conj`.
///
/// # Safety
/// They must be readable at `p`.
#[inline(always)]
unsafe fn scaled_pair<F: FftFloat, E: Elem<F>>(p: *const E, k: E, conj: bool) -> [E; 2] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let im = (*p.add(1)).mul(k);
        [(*p).mul(k), if conj { im.neg() } else { im }]
    }
}

/// See [`Buffers::store`]. This is for one batch of contiguous lines.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_contiguous<F: FftFloat, E: Elem<F>, const N: usize>(
    from: *mut E,
    at: usize,
    mut places: Places,
    to: Strided<'_>,
    first: usize,
    count: usize,
    fcts: &[F],
    conj: bool,
) {
    let mut i = 0;
    // SAFETY: guaranteed by the caller.
    unsafe {
        let k = E::read(fcts[..E::LANES].as_ptr());
        // More than a point can be written at once.
        while i + 4 / N <= count {
            let mut next = [from; 4];
            for next in &mut next[..4 / N] {
                *next = from.add(at + N * places.next());
            }
            let x = if N == 2 {
                let [x0, x1] = scaled_pair(next[0], k, conj);
                let [x2, x3] = scaled_pair(next[1], k, conj);
                [x0, x1, x2, x3]
            } else {
                let (x0, x1) = ((*next[0]).mul(k), (*next[1]).mul(k));
                let (x2, x3) = ((*next[2]).mul(k), (*next[3]).mul(k));
                [x0, x1, x2, x3]
            };
            E::scatter4(x, |j| to.at::<F>(j, first + i));
            i += 4 / N;
        }
        let (first, count) = (first + i, count - i);
        store_strided::<F, E, N>(&[from], at, places, to, first, count, fcts, conj);
    }
}

/// See [`Buffers::store`]. This is for any batches.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_strided<F: FftFloat, E: Elem<F>, const N: usize>(
    from: &[*mut E],
    at: usize,
    mut places: Places,
    to: Strided<'_>,
    first: usize,
    count: usize,
    fcts: &[F],
    conj: bool,
) {
    let adjacent = to.adjacent_batches(E::LANES, N * size_of::<F>());
    let fcts = &fcts[..E::LANES * from.len()];
    for i in first..first + count {
        let place = at + N * places.next();
        for (b, from) in from.iter().enumerate() {
            let line = |j: usize| to.at::<F>(E::LANES * b + j, i);
            let is_adjacent = adjacent >> b & 1 == 1;
            // SAFETY: guaranteed by the caller.
            unsafe {
                let from = from.add(place);
                let k = E::read(fcts.as_ptr().add(E::LANES * b));
                if N == 2 {
                    let x = scaled_pair(from, k, conj);
                    if is_adjacent {
                        E::write_pairs(x, line(0));
                    } else {
                        E::scatter2(x, line);
                    }
                } else {
                    let x = (*from).mul(k);
                    if is_adjacent {
                        x.write(line(0));
                    } else {
                        x.scatter1(line);
                    }
                }
            }
        }
    }
}

/// A transform that can be applied to several lines at a time.
///
/// The work space of a transform consists of a buffer of `data_len` numbers, in
/// which it finds its input, and another one of `other_len`.
///
/// # Safety
/// The unsafe methods need lines that are valid for the plan and the layout of
/// the points, work space of the size they document that does not overlap them,
/// and a CPU that supports `M::Isa`.
pub(crate) trait Job<F: FftFloat> {
    /// Numbers per point of the output.
    const OUTPUT: usize;
    /// Whether the input and not the output is in blocks if the plan makes any.
    const BLOCKS_OF_INPUT: bool;

    /// Length of the transform.
    fn len(&self) -> usize;
    /// Numbers per transform.
    fn data_len(&self) -> usize;
    /// Numbers of additional work space per transform.
    fn other_len(&self) -> usize;
    /// Whether the points of a line are contiguous in the input and the output.
    fn is_contiguous(&self) -> bool;
    /// Whether batches are faster than vectorised transforms of one line at a time
    /// even if the lines are contiguous. They have to fit into the cache anyway.
    fn prefers_batches(&self) -> bool;
    /// How many blocks the plan should make for all but a few passes to work on at
    /// most `limit` numbers.
    fn blocks(&self, limit: usize) -> usize;

    /// Copies the input into the work space.
    unsafe fn load<E: Elem<F>>(&self, from: Strided<'_>, to: Buffers<'_, E>);
    /// Runs the plan. Returns where the result is.
    unsafe fn run<M: Mode<F>>(&self, blocks: usize, data: *mut M::E, other: *mut M::E)
    -> *mut M::E;
    /// Copies the result to the output.
    unsafe fn store<E: Elem<F>>(&self, from: Buffers<'_, E>, to: Strided<'_>, fcts: &[F]);
    /// Transforms a line if [`Job::is_contiguous`], partly using the output as
    /// work space. `work` has `data_len + other_len` numbers.
    unsafe fn run_contiguous<M: Mode<F, E = F>>(&self, line: Line<F>, work: *mut F);
}

struct Load<'a, F, J, E> {
    job: &'a J,
    from: Strided<'a>,
    to: Buffers<'a, E>,
    _float: PhantomData<F>,
}

struct Store<'a, F, J, E> {
    job: &'a J,
    from: Buffers<'a, E>,
    to: Strided<'a>,
    fcts: &'a [F],
}

impl<F: FftFloat, J: Job<F>, E: Elem<F>> Kernel for Load<'_, F, J, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.job.load(self.from, self.to) }
    }
}

impl<F: FftFloat, J: Job<F>, E: Elem<F>> Kernel for Store<'_, F, J, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.job.store(self.from, self.to, self.fcts) }
    }
}

/// Runs `job` on all lines.
///
/// # Safety
/// The lines must be valid for the job. The output of a line must not overlap
/// any other output, nor any input except its own, which it may share if both
/// have the same layout.
pub(crate) unsafe fn run_lines<F: FftFloat, J: Job<F>>(
    job: &J,
    points: Points,
    lines: impl ExactSizeIterator<Item = Line<F>>,
) -> Result<(), FftError> {
    // SAFETY: the CPU supports the level; the rest is up to the caller.
    unsafe {
        match Level::detect() {
            Level::Baseline => run_lines_with::<F, J, F::One0, F::Many0>(job, points, lines),
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => run_lines_with::<F, J, F::One2, F::Many2>(job, points, lines),
        }
    }
}

/// [`run_lines`] with given modes for one line and for a batch.
///
/// # Safety
/// As for [`run_lines`]; and the CPU must support the modes.
unsafe fn run_lines_with<F: FftFloat, J: Job<F>, One: Mode<F, E = F>, Many: Mode<F>>(
    job: &J,
    points: Points,
    mut lines: impl ExactSizeIterator<Item = Line<F>>,
) -> Result<(), FftError> {
    let data_len = job.data_len();
    let lanes = <Many::E as Elem<F>>::LANES;
    // Which way is faster is a matter of measurement.
    let contiguous = job.is_contiguous();
    let single = contiguous && One::W::SLOTS > 1 && !job.prefers_batches();
    let limit = if contiguous {
        BATCH_LIMIT
    } else {
        GROUP_LIMIT / 2
    };
    if data_len <= limit && !single {
        // It is best for the first level cache to load a batch just before it is
        // transformed. But calling a kernel costs more than that if lines are short,
        // and so do the page tables if every point is in another page.
        let together = data_len <= 16 || job.len() >= 1024 && points.step_in.unsigned_abs() >= 4096;
        let batches = if together || points.step_out != (J::OUTPUT * size_of::<F>()) as isize {
            (GROUP_LIMIT / data_len).min(MAX_LINES / lanes)
        } else {
            1
        };
        let blocks = job.blocks(BLOCK_BYTES / size_of::<Many::E>());
        // SAFETY: guaranteed by the caller.
        unsafe { run_batches::<F, J, Many>(job, points, &mut lines, batches, together, blocks)? };
    }
    if lines.len() == 0 {
        return Ok(());
    }

    if contiguous {
        let len = data_len.checked_add(job.other_len());
        let mut work = Scratch::<F>::new(len.ok_or(FftError::OutOfMemory)?)?;
        for line in lines {
            // SAFETY: guaranteed by the caller.
            unsafe { job.run_contiguous::<One>(line, work.as_mut_ptr()) };
        }
        return Ok(());
    }
    // One or two cache lines of neighbouring points.
    let batches = 64 / size_of::<F>();
    // SAFETY: guaranteed by the caller.
    unsafe { run_batches::<F, J, One>(job, points, &mut lines, batches, true, 1) }
}

/// Transforms batches of lines, one line per lane, while there are enough lines
/// left for one. The results of up to `batches` batches are stored together. Their
/// input is loaded together too, or else just before the transform of each batch.
///
/// # Safety
/// As for [`run_lines`]; and the CPU must support the mode.
unsafe fn run_batches<F: FftFloat, J: Job<F>, M: Mode<F>>(
    job: &J,
    points: Points,
    lines: &mut impl ExactSizeIterator<Item = Line<F>>,
    batches: usize,
    load_together: bool,
    blocks: usize,
) -> Result<(), FftError> {
    let lanes = <M::E as Elem<F>>::LANES;
    let batches = batches.min(lines.len() / lanes);
    if batches == 0 {
        return Ok(());
    }
    let order = Order::new(blocks, job.len());
    let (order_in, order_out) = if J::BLOCKS_OF_INPUT {
        (order, Order::NATURAL)
    } else {
        (Order::NATURAL, order)
    };
    // Buffers whose distance is a large power of two would compete for the same
    // few places in the cache.
    let distance = job.data_len() + (5 * 64usize).div_ceil(size_of::<M::E>());
    let len = distance
        .checked_mul(batches)
        .and_then(|len| len.checked_add(job.other_len()));
    let mut scratch = Scratch::<M::E>::new(len.ok_or(FftError::OutOfMemory)?)?;
    let work = scratch.as_mut_ptr();
    let mut starts = [work; MAX_LINES];
    let mut group = Group::new();
    while lines.len() >= lanes {
        let batches = batches.min(lines.len() / lanes);
        group.refill(lines, batches * lanes);
        // SAFETY: guaranteed by the caller.
        unsafe {
            let mut free = work;
            let starts = &mut starts[..batches];
            for (b, start) in starts.iter_mut().enumerate() {
                *start = work.add(job.other_len() + b * distance);
            }
            let (input, output) = (group.input(points.step_in), group.output(points.step_out));
            let loads = if load_together { batches } else { 1 };
            for (i, starts) in starts.chunks_mut(loads).enumerate() {
                M::Isa::call(Load {
                    job,
                    from: input.batch(i, lanes * loads),
                    to: Buffers {
                        starts,
                        order: order_in,
                    },
                    _float: PhantomData,
                });
                for start in starts {
                    let result = job.run::<M>(blocks, *start, free);
                    if result == free {
                        // The buffer of the data can serve the next batch, for it is
                        // big enough if a plan leaves its result here.
                        debug_assert!(job.other_len() <= job.data_len());
                        free = core::mem::replace(start, result);
                    } else if batches == 1 {
                        *start = result;
                    } else if result != *start {
                        // It would not survive the next batch.
                        core::ptr::copy_nonoverlapping(result, *start, job.data_len());
                    }
                }
            }
            M::Isa::call(Store {
                job,
                from: Buffers {
                    starts,
                    order: order_out,
                },
                to: output,
                fcts: group.fcts(),
            });
        }
    }
    Ok(())
}

/// Complex to complex.
pub(crate) struct C2c<'a, F: FftFloat> {
    pub(crate) plan: &'a CfftPlan<F>,
    pub(crate) points: Points,
    /// Sign of the exponent: negative if true.
    pub(crate) forward: bool,
}

impl<F: FftFloat> Job<F> for C2c<'_, F> {
    const OUTPUT: usize = 2;
    const BLOCKS_OF_INPUT: bool = false;

    fn len(&self) -> usize {
        self.plan.len()
    }
    fn data_len(&self) -> usize {
        2 * self.plan.len()
    }
    fn other_len(&self) -> usize {
        self.plan.work_len()
    }
    fn is_contiguous(&self) -> bool {
        let size = size_of::<Complex<F>>() as isize;
        self.points.step_in == size && self.points.step_out == size
    }
    fn prefers_batches(&self) -> bool {
        // Single transforms do not have to copy anything. That makes up for the
        // shuffling they need, except where they are too short to be vectorised
        // well or too long for the first level cache.
        size_of::<F>() < 8 || !(200..800).contains(&self.plan.len())
    }

    fn blocks(&self, limit: usize) -> usize {
        // A complex number is two numbers here.
        self.plan.blocks(limit / 2)
    }

    #[inline(always)]
    unsafe fn load<E: Elem<F>>(&self, from: Strided<'_>, to: Buffers<'_, E>) {
        let n = self.plan.len();
        let count = n.min(self.points.n_in);
        // SAFETY: guaranteed by the caller.
        unsafe {
            to.load_pairs(0, from, 0, count);
            to.clear(2 * count, 2 * (n - count));
        }
    }
    unsafe fn run<M: Mode<F>>(
        &self,
        blocks: usize,
        data: *mut M::E,
        other: *mut M::E,
    ) -> *mut M::E {
        // SAFETY: guaranteed by the caller.
        unsafe { self.plan.run::<M>(blocks, data, other, self.forward) }
    }
    #[inline(always)]
    unsafe fn store<E: Elem<F>>(&self, from: Buffers<'_, E>, to: Strided<'_>, fcts: &[F]) {
        // SAFETY: guaranteed by the caller.
        unsafe { from.store_pairs(0, to, 0, self.plan.len(), fcts, false) }
    }
    unsafe fn run_contiguous<M: Mode<F, E = F>>(&self, line: Line<F>, work: *mut F) {
        let n = self.plan.len();
        let count = n.min(self.points.n_in);
        // SAFETY: guaranteed by the caller.
        unsafe {
            // Choose the buffers such that the result ends up in the output.
            let out = line.output.cast::<F>();
            let (data, other) = if self.plan.result_in_work() {
                (work, out)
            } else {
                (out, work)
            };
            let input = line.input.cast::<F>();
            if input != data.cast_const() {
                core::ptr::copy(input, data, 2 * count);
            }
            core::ptr::write_bytes(data.add(2 * count), 0, 2 * (n - count));
            let result = self.plan.run::<M>(1, data, other, self.forward);
            M::Isa::call(Scale {
                src: result,
                dst: out,
                n: 2 * n,
                fct: line.fct,
            });
        }
    }
}

/// Real to complex. The input has `plan.len()` points, the output half as many
/// plus one.
pub(crate) struct R2c<'a, F: FftFloat> {
    pub(crate) plan: &'a RfftPlan<F>,
    pub(crate) points: Points,
    /// Sign of the exponent: negative if true.
    pub(crate) forward: bool,
}

impl<F: FftFloat> Job<F> for R2c<'_, F> {
    const OUTPUT: usize = 2;
    const BLOCKS_OF_INPUT: bool = true;

    fn len(&self) -> usize {
        self.plan.len()
    }
    fn data_len(&self) -> usize {
        self.plan.len()
    }
    fn other_len(&self) -> usize {
        self.plan.work_len()
    }
    fn is_contiguous(&self) -> bool {
        self.forward
            && self.points.step_in == size_of::<F>() as isize
            && self.points.step_out == size_of::<Complex<F>>() as isize
    }
    fn prefers_batches(&self) -> bool {
        true
    }

    fn blocks(&self, limit: usize) -> usize {
        self.plan.blocks(limit)
    }

    #[inline(always)]
    unsafe fn load<E: Elem<F>>(&self, from: Strided<'_>, to: Buffers<'_, E>) {
        let n = self.plan.len();
        let count = n.min(self.points.n_in);
        // SAFETY: guaranteed by the caller.
        unsafe {
            to.load_reals(0, from, 0, count);
            to.clear(count, n - count);
        }
    }
    unsafe fn run<M: Mode<F>>(
        &self,
        blocks: usize,
        data: *mut M::E,
        other: *mut M::E,
    ) -> *mut M::E {
        // SAFETY: guaranteed by the caller.
        unsafe { self.plan.run::<M>(blocks, data, other, true) }
    }
    #[inline(always)]
    unsafe fn store<E: Elem<F>>(&self, from: Buffers<'_, E>, to: Strided<'_>, fcts: &[F]) {
        let n = self.plan.len();
        let pairs = (n - 1) / 2;
        // SAFETY: guaranteed by the caller.
        unsafe {
            from.store_reals(0, to, 0, 1, fcts);
            clear_imaginary::<F>(to, 0);
            from.store_pairs(1, to, 1, pairs, fcts, !self.forward);
            if n & 1 == 0 {
                from.store_reals(n - 1, to, n / 2, 1, fcts);
                clear_imaginary::<F>(to, n / 2);
            }
        }
    }
    unsafe fn run_contiguous<M: Mode<F, E = F>>(&self, line: Line<F>, work: *mut F) {
        let n = self.plan.len();
        let count = n.min(self.points.n_in);
        // SAFETY: guaranteed by the caller.
        unsafe {
            // In FFTPACK order, everything but r0 is where it belongs if the
            // spectrum starts at the imaginary part of the first number.
            let out = line.output.cast::<F>();
            let spectrum = out.add(1);
            let (data, other) = if self.plan.result_in_work(true) {
                (work, spectrum)
            } else {
                (spectrum, work)
            };
            core::ptr::copy(line.input.cast::<F>(), data, count);
            core::ptr::write_bytes(data.add(count), 0, n - count);
            let result = self.plan.run::<M>(1, data, other, true);
            M::Isa::call(Scale {
                src: result,
                dst: spectrum,
                n,
                fct: line.fct,
            });
            *out = *spectrum;
            *spectrum = F::ZERO;
            if n & 1 == 0 {
                *out.add(n + 1) = F::ZERO;
            }
        }
    }
}

/// Complex to real. The output has `plan.len()` points. The input would have as
/// many if it did not end after half of them, plus one.
pub(crate) struct C2r<'a, F: FftFloat> {
    pub(crate) plan: &'a RfftPlan<F>,
    pub(crate) points: Points,
    /// Sign of the exponent: negative if true.
    pub(crate) forward: bool,
}

impl<F: FftFloat> C2r<'_, F> {
    /// Number of complex points in the input besides the ones that have to be
    /// real, and how many of them are there.
    fn pairs(&self) -> (usize, usize) {
        let pairs = (self.plan.len() - 1) / 2;
        (pairs, pairs.min(self.points.n_in.saturating_sub(1)))
    }
}

impl<F: FftFloat> Job<F> for C2r<'_, F> {
    const OUTPUT: usize = 1;
    const BLOCKS_OF_INPUT: bool = false;

    fn len(&self) -> usize {
        self.plan.len()
    }
    fn data_len(&self) -> usize {
        self.plan.len()
    }
    fn other_len(&self) -> usize {
        self.plan.work_len()
    }
    fn is_contiguous(&self) -> bool {
        !self.forward
            && self.points.step_in == size_of::<Complex<F>>() as isize
            && self.points.step_out == size_of::<F>() as isize
    }
    fn prefers_batches(&self) -> bool {
        true
    }

    fn blocks(&self, limit: usize) -> usize {
        self.plan.blocks(limit)
    }

    #[inline(always)]
    unsafe fn load<E: Elem<F>>(&self, from: Strided<'_>, to: Buffers<'_, E>) {
        let n = self.plan.len();
        let (pairs, count) = self.pairs();
        // SAFETY: guaranteed by the caller.
        unsafe {
            let load_real = |at: usize, point: usize| {
                if point < self.points.n_in {
                    to.load_reals(at, from, point, 1);
                } else {
                    to.clear(at, 1);
                }
            };
            load_real(0, 0);
            to.load_pairs(1, from, 1, count);
            to.clear(1 + 2 * count, 2 * (pairs - count));
            if self.forward {
                for i in 1..=pairs {
                    to.negate(2 * i);
                }
            }
            if n & 1 == 0 {
                load_real(n - 1, n / 2);
            }
        }
    }
    unsafe fn run<M: Mode<F>>(
        &self,
        blocks: usize,
        data: *mut M::E,
        other: *mut M::E,
    ) -> *mut M::E {
        // SAFETY: guaranteed by the caller.
        unsafe { self.plan.run::<M>(blocks, data, other, false) }
    }
    #[inline(always)]
    unsafe fn store<E: Elem<F>>(&self, from: Buffers<'_, E>, to: Strided<'_>, fcts: &[F]) {
        // SAFETY: guaranteed by the caller.
        unsafe { from.store_reals(0, to, 0, self.plan.len(), fcts) }
    }
    unsafe fn run_contiguous<M: Mode<F, E = F>>(&self, line: Line<F>, work: *mut F) {
        let n = self.plan.len();
        let (pairs, count) = self.pairs();
        // SAFETY: guaranteed by the caller. Every number moves to a lower address
        // if the input is the output, and `copy` allows any overlap.
        unsafe {
            let out = line.output.cast::<F>();
            let (data, other) = if self.plan.result_in_work(false) {
                (work, out)
            } else {
                (out, work)
            };
            let input = line.input.cast::<F>();
            let real_part = |point: usize| {
                if point < self.points.n_in {
                    *input.add(2 * point)
                } else {
                    F::ZERO
                }
            };
            let (first, last) = (real_part(0), real_part(n / 2));
            *data = first;
            core::ptr::copy(input.wrapping_add(2), data.add(1), 2 * count);
            core::ptr::write_bytes(data.add(1 + 2 * count), 0, 2 * (pairs - count));
            if n & 1 == 0 {
                *data.add(n - 1) = last;
            }
            let result = self.plan.run::<M>(1, data, other, false);
            M::Isa::call(Scale {
                src: result,
                dst: out,
                n,
                fct: line.fct,
            });
        }
    }
}

/// Sets the imaginary part of a point of every line to zero.
///
/// # Safety
/// The point must be valid for writes in every line.
#[inline(always)]
unsafe fn clear_imaginary<F: FftFloat>(to: Strided<'_>, point: usize) {
    for j in 0..to.starts.len() {
        // SAFETY: guaranteed by the caller.
        unsafe { *to.at::<F>(j, point).add(1) = F::ZERO };
    }
}

/// See [`scale_into`].
struct Scale<F, E> {
    src: *const E,
    dst: *mut E,
    n: usize,
    fct: F,
}

impl<F: FftFloat, E: Elem<F>> Kernel for Scale<F, E> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        // SAFETY: guaranteed by the caller.
        unsafe { scale_into(self.src, self.dst, self.n, self.fct) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pseudo-random number in `[-1, 1)`.
    fn number<F: FftFloat>(i: usize) -> F {
        let z = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        F::from_f64((z >> 40) as f64 * f64::powi(2.0, -23) - 1.0)
    }

    #[derive(Clone, Copy, Debug)]
    enum Kind {
        C2c,
        R2c,
        C2r,
    }

    /// A kind of transform of so many points.
    #[derive(Clone, Copy, Debug)]
    struct Transform {
        kind: Kind,
        n: usize,
        forward: bool,
    }

    impl Transform {
        fn all(n: usize) -> impl Iterator<Item = Transform> {
            [Kind::C2c, Kind::R2c, Kind::C2r]
                .into_iter()
                .flat_map(move |kind| [true, false].map(|forward| Transform { kind, n, forward }))
        }

        /// Floats per point of the input and the output.
        fn sizes(self) -> (usize, usize) {
            match self.kind {
                Kind::C2c => (2, 2),
                Kind::R2c => (1, 2),
                Kind::C2r => (2, 1),
            }
        }

        /// Points of the input that are used, and points of the output.
        fn points(self) -> (usize, usize) {
            let half = self.n / 2 + 1;
            match self.kind {
                Kind::C2c => (self.n, self.n),
                Kind::R2c => (self.n, half),
                Kind::C2r => (half, self.n),
            }
        }

        /// The result for one line according to the plan alone.
        fn expected<F: FftFloat>(self, input: &[F], fct: F) -> Vec<F> {
            let Transform { kind, n, forward } = self;
            let pairs = (n - 1) / 2;
            let mut input = input.to_vec();
            input.resize(self.sizes().0 * self.points().0, F::ZERO);
            match kind {
                Kind::C2c => {
                    let mut c: Vec<_> = input
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&[re, im]| Complex::new(re, im))
                        .collect();
                    CfftPlan::get(n)
                        .unwrap()
                        .exec(&mut c, fct, forward)
                        .unwrap();
                    c.iter().flat_map(|z| [z.re, z.im]).collect()
                }
                Kind::R2c => {
                    RfftPlan::get(n)
                        .unwrap()
                        .exec(&mut input, fct, true)
                        .unwrap();
                    if !forward {
                        (1..=pairs).for_each(|i| input[2 * i] = -input[2 * i]);
                    }
                    input.insert(1, F::ZERO);
                    input.resize(2 * (n / 2 + 1), F::ZERO);
                    input
                }
                Kind::C2r => {
                    input.remove(1);
                    input.truncate(n);
                    if forward {
                        (1..=pairs).for_each(|i| input[2 * i] = -input[2 * i]);
                    }
                    RfftPlan::get(n)
                        .unwrap()
                        .exec(&mut input, fct, false)
                        .unwrap();
                    input
                }
            }
        }

        /// Runs the transform on lines in memory.
        ///
        /// # Safety
        /// As for [`run_lines`].
        unsafe fn run<F: FftFloat>(self, level: Level, points: Points, lines: Vec<Line<F>>) {
            let Transform { kind, n, forward } = self;
            // SAFETY: guaranteed by the caller.
            unsafe {
                match kind {
                    Kind::C2c => run_at(
                        level,
                        &C2c {
                            plan: &CfftPlan::get(n).unwrap(),
                            points,
                            forward,
                        },
                        points,
                        lines,
                    ),
                    Kind::R2c => run_at(
                        level,
                        &R2c {
                            plan: &RfftPlan::get(n).unwrap(),
                            points,
                            forward,
                        },
                        points,
                        lines,
                    ),
                    Kind::C2r => run_at(
                        level,
                        &C2r {
                            plan: &RfftPlan::get(n).unwrap(),
                            points,
                            forward,
                        },
                        points,
                        lines,
                    ),
                }
            }
        }
    }

    /// # Safety
    /// As for [`run_lines`].
    unsafe fn run_at<F: FftFloat, J: Job<F>>(
        level: Level,
        job: &J,
        points: Points,
        lines: Vec<Line<F>>,
    ) {
        let lines = lines.into_iter();
        // SAFETY: guaranteed by the caller, who also got the level from the CPU.
        unsafe {
            match level {
                Level::Baseline => run_lines_with::<F, J, F::One0, F::Many0>(job, points, lines),
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => run_lines_with::<F, J, F::One2, F::Many2>(job, points, lines),
            }
        }
        .unwrap();
    }

    /// Where the points of several lines are in an array of floats.
    #[derive(Clone, Debug)]
    struct Layout {
        /// First point of every line.
        starts: Vec<usize>,
        step: isize,
        /// Length of the array.
        total: usize,
    }

    impl Layout {
        const COUNT: usize = 6;
        /// Puts every point of a line in another page. That takes too much memory for
        /// it to be among the ways that are combined with each other.
        const PAGES: usize = 6;

        /// Different ways to arrange `lines` lines of `points` points of `size`
        /// floats.
        fn new(way: usize, lines: usize, points: usize, size: usize) -> Layout {
            // At least one point, for otherwise nothing has a place.
            let points = points.max(1);
            let steps = [1, lines, 3, 2, lines + 1, 10, 1024].map(|s| s * size);
            let step = steps[way];
            let extent = step * (points - 1) + size;
            // A gap keeps the lines from being aligned in the same way.
            let distance = [extent + 1, size, size, extent, size, size, size][way];
            let mut starts: Vec<usize> = (0..lines).map(|j| distance * j).collect();
            let mut sign = 1;
            match way {
                // Fill the gaps between the points before going on.
                2 | 5 => {
                    let run = step / size;
                    starts = (0..lines)
                        .map(|j| (j / run) * (extent + run * size) + j % run * size)
                        .collect()
                }
                // Backwards.
                3 => {
                    sign = -1;
                    starts.iter_mut().for_each(|s| *s += step * (points - 1));
                }
                4 => starts.reverse(),
                _ => {}
            }
            Layout {
                total: starts.iter().max().unwrap() + extent + 2 * size,
                starts,
                step: sign * step as isize,
            }
        }

        /// The place of point `i` of line `j`.
        fn at(&self, j: usize, i: usize) -> usize {
            self.starts[j]
                .checked_add_signed(self.step * i as isize)
                .unwrap()
        }
    }

    /// Transforms lines laid out in the given ways. Line `j` gets a factor of its
    /// own.
    fn check<F: FftFloat>(t: Transform, n_in: usize, lines: usize, ways: (usize, usize)) {
        let (size_in, size_out) = t.sizes();
        let n_out = t.points().1;
        let from = Layout::new(ways.0, lines, n_in, size_in);
        let to = Layout::new(ways.1, lines, n_out, size_out);
        let input: Vec<F> = (0..from.total).map(number).collect();
        let fct = |j: usize| F::from_f64(1.0 + j as f64);

        let untouched = F::from_f64(123.0);
        let mut expected = vec![untouched; to.total];
        for j in 0..lines {
            let line: Vec<F> = (0..n_in)
                .flat_map(|i| input[from.at(j, i)..][..size_in].iter().copied())
                .collect();
            let line = &line[..line.len().min(size_in * t.points().0)];
            for (i, x) in t.expected(line, fct(j)).chunks_exact(size_out).enumerate() {
                expected[to.at(j, i)..][..size_out].copy_from_slice(x);
            }
        }

        let bytes = size_of::<F>() as isize;
        let points = Points {
            n_in,
            step_in: from.step * bytes,
            step_out: to.step * bytes,
        };
        for level in Level::available() {
            let mut output = vec![untouched; to.total];
            let p = output.as_mut_ptr();
            let lines = (0..lines)
                .map(|j| Line {
                    input: input[from.starts[j]..].as_ptr().cast(),
                    output: p.wrapping_add(to.starts[j]).cast(),
                    fct: fct(j),
                })
                .collect();
            // SAFETY: the layouts put all points inside the arrays, and those of the
            // output in different places.
            unsafe { t.run(level, points, lines) };
            let same = output
                .iter()
                .zip(&expected)
                .all(|(a, b)| a == b && a.is_sign_negative() == b.is_sign_negative());
            assert!(
                same,
                "{t:?}, {n_in} points, {} lines, {ways:?}, {level:?}",
                from.starts.len()
            );
        }
    }

    fn check_all_layouts<F: FftFloat>(n: usize, lines: impl Fn(usize) -> usize) {
        for t in Transform::all(n) {
            for case in 0..Layout::COUNT * Layout::COUNT {
                let ways = (case / Layout::COUNT, case % Layout::COUNT);
                // Too short, too long, and just right.
                let used = t.points().0;
                let n_in = [used, 1, used / 2, used + 3, used - 1, used, 0][(case + n) % 7];
                check::<F>(t, n_in, lines(case), ways);
            }
        }
    }

    #[test]
    fn short_lines_in_any_layout() {
        // The last two use Bluestein's algorithm, one of them only for complex data.
        for n in (1..=16).chain([
            20, 22, 25, 26, 27, 32, 35, 49, 60, 64, 77, 121, 128, 107, 211,
        ]) {
            // Several groups of batches, single ones, and what is left over.
            let lines = |case: usize| [19, 8, 3, 1, 75, 5, 16][case % 7];
            check_all_layouts::<f32>(n, lines);
            check_all_layouts::<f64>(n, lines);
        }
    }

    /// Batches of these work on one block of the data after the other, with all
    /// kinds of passes before and after that.
    #[test]
    fn long_lines_in_any_layout() {
        for n in [300, 1024, 1155, 1700, 2197] {
            check_all_layouts::<f32>(n, |case| [9, 17, 2][case % 3]);
            check_all_layouts::<f64>(n, |case| [5, 13, 2][case % 3]);
        }
        for ways in [(Layout::PAGES, 0), (Layout::PAGES, Layout::PAGES)] {
            for t in Transform::all(1100) {
                check::<f32>(t, t.points().0, 21, ways);
                check::<f64>(t, t.points().0, 21, ways);
            }
        }
        // Too long for batches of contiguous lines.
        for ways in [(0, 0), (1, 1), (2, 3)] {
            for t in Transform::all(BATCH_LIMIT + 2) {
                check::<f32>(t, t.points().0, 9, ways);
            }
        }
    }

    /// Complex lines may be overwritten by their transforms, whatever the layout,
    /// and contiguous real ones too.
    #[test]
    fn output_in_place_of_the_input() {
        fn check_in_place<F: FftFloat>(t: Transform, lines: usize, way: usize) {
            let (size_in, size_out) = t.sizes();
            let (n_in, n_out) = t.points();
            let size = size_in.max(size_out);
            // The layout has room for the longer of the two.
            let layout = Layout::new(
                way,
                lines,
                (n_in * size_in).max(n_out * size_out).div_ceil(size),
                size,
            );
            let steps = [size_in, size_out].map(|s| match way {
                0 => s as isize,
                _ => layout.step,
            });
            let original: Vec<F> = (0..layout.total).map(number).collect();
            let at = |step: isize, j: usize, i: usize| {
                layout.starts[j]
                    .checked_add_signed(step * i as isize)
                    .unwrap()
            };
            let mut expected = original.clone();
            for j in 0..lines {
                let line: Vec<F> = (0..n_in)
                    .flat_map(|i| original[at(steps[0], j, i)..][..size_in].iter().copied())
                    .collect();
                for (i, x) in t.expected(&line, F::ONE).chunks_exact(size_out).enumerate() {
                    expected[at(steps[1], j, i)..][..size_out].copy_from_slice(x);
                }
            }
            let [step_in, step_out] = steps.map(|s| s * size_of::<F>() as isize);
            for level in Level::available() {
                let mut data = original.clone();
                let p = data.as_mut_ptr();
                let lines = layout.starts.iter().map(|&start| {
                    let p = p.wrapping_add(start).cast::<u8>();
                    Line {
                        input: p,
                        output: p,
                        fct: F::ONE,
                    }
                });
                // SAFETY: the layout puts all points of all lines in different places.
                unsafe {
                    t.run(
                        level,
                        Points {
                            n_in,
                            step_in,
                            step_out,
                        },
                        lines.collect(),
                    )
                };
                assert!(
                    data == expected,
                    "{t:?}, {lines_len} lines, {way}, {level:?}",
                    lines_len = layout.starts.len()
                );
            }
        }
        for n in [1, 2, 3, 4, 7, 10, 24, 53, 64, 107, 300, 1024] {
            for t in Transform::all(n) {
                for lines in [1, 13] {
                    let ways = if matches!(t.kind, Kind::C2c) {
                        0..Layout::COUNT
                    } else {
                        0..1
                    };
                    for way in ways {
                        check_in_place::<f32>(t, lines, way);
                        check_in_place::<f64>(t, lines, way);
                    }
                }
            }
        }
    }

    #[test]
    fn no_lines() {
        for t in Transform::all(12) {
            let points = Points {
                n_in: 12,
                step_in: 8,
                step_out: 8,
            };
            for level in Level::available() {
                // SAFETY: there is no line that could be invalid.
                unsafe { t.run::<f64>(level, points, Vec::new()) };
            }
        }
    }

    #[test]
    fn places_of_blocks() {
        for (blocks, n) in [(1, 7), (1, 12), (2, 12), (3, 12), (4, 12), (12, 12)] {
            let place = |i: usize| n / blocks * (i % blocks) + i / blocks;
            for start in 0..n {
                let mut places = Order::new(blocks, n).places(start);
                for i in start..n {
                    assert_eq!(
                        places.next(),
                        place(i),
                        "{i} from {start}, {blocks} blocks of {n}"
                    );
                }
            }
        }
        let mut places = Order::NATURAL.places(5);
        assert_eq!([places.next(), places.next(), places.next()], [5, 6, 7]);
    }
}
