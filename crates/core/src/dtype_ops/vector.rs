//! Loops over many numbers, compiled for several CPU levels: argmax and argmin
//! (`argfunc.dispatch.c.src`), and finding and counting true elements
//! (`count_nonzero_int` of `item_selection.c`).

use std::marker::PhantomData;
use std::mem::size_of;
use std::sync::LazyLock;

use super::number::{Key, Number};
use crate::error::Result;
use crate::loops::kernel::{Kernel, select};
use crate::ufunc::{LoopCtx, LoopData, LoopFn, table};

/// The loops of one element type. They are called with [`call`].
pub(crate) struct Loops {
    /// Position of the first largest element. `n > 0`.
    pub argmax: LoopFn,
    /// Position of the first smallest element. `n > 0`.
    pub argmin: LoopFn,
    /// Position of the first true element, or `n`.
    pub find: LoopFn,
    /// Number of true elements.
    pub count: LoopFn,
}

impl Loops {
    pub fn new<T: Number>() -> Loops {
        Loops {
            argmax: select::<Arg<T, false>>(),
            argmin: select::<Arg<T, true>>(),
            find: select::<Find<T, true>>(),
            count: select::<Count<T>>(),
        }
    }
}

/// The loop that finds the first `false`.
pub(super) fn find_false() -> LoopFn {
    static LOOP: LazyLock<LoopFn> = LazyLock::new(select::<Find<bool, false>>);
    *LOOP
}

/// Run a loop on `n` elements and return its answer.
///
/// # Safety
/// `p + i * stride` must be readable for `i < n`.
#[inline]
pub(super) unsafe fn call(f: LoopFn, p: *const u8, stride: isize, n: usize) -> Result<usize> {
    // The kernels here do not look at the context.
    let ctx =
        LoopCtx { ufunc: &table::MAXIMUM, dtypes: &[], static_data: &LoopData::None, data: None };
    let mut out = 0usize;
    unsafe { f(&ctx, &[p as *mut u8, &raw mut out as *mut u8], &[n], &[stride, 0]) }?;
    Ok(out)
}

/// Is the vector version of argmax faster for `n` elements at this distance?
#[inline(always)]
pub(super) fn worthwhile<T>(stride: isize, n: usize) -> bool {
    stride == size_of::<T>() as isize && n >= 64 / size_of::<T>()
}

/// Position of the first extremum among `n > 0` keys.
#[inline(always)]
pub(super) fn arg_scalar<K: Key>(n: usize, key: impl Fn(usize) -> K) -> usize {
    let (mut best, mut at) = (key(0), 0);
    if best.is_final() {
        return 0;
    }
    for i in 1..n {
        let k = key(i);
        if k.beats(best) {
            (best, at) = (k, i);
            if k.is_final() {
                break;
            }
        }
    }
    at
}

struct Arg<T, const MIN: bool>(PhantomData<T>);
impl<T: Number, const MIN: bool> Kernel for Arg<T, MIN> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (p, n, s) = (args[0] as *const u8, dims[0], steps[0]);
        unsafe {
            let at = if !T::VECTOR || !worthwhile::<T>(s, n) {
                arg_scalar(n, |i| T::load(p.wrapping_offset(i as isize * s)).key::<MIN>())
            } else {
                // Lanes of at least 256 bytes keep several registers busy; short inputs
                // get lanes of 32 bytes. Fewer than 64 lanes would be unrolled into
                // scalar code. There must not be more lanes than elements.
                match (size_of::<T>(), n >= (256 / size_of::<T>()).max(64)) {
                    (1, true) => scan::<T, MIN, 256>(p, n),
                    (2, true) => scan::<T, MIN, 128>(p, n),
                    (4, true) => scan::<T, MIN, 64>(p, n),
                    (_, true) => scan::<T, MIN, 64>(p, n),
                    (1, false) => scan::<T, MIN, 32>(p, n),
                    (2, false) => scan::<T, MIN, 16>(p, n),
                    (4, false) => scan::<T, MIN, 8>(p, n),
                    (_, false) => scan::<T, MIN, 4>(p, n),
                }
            };
            (args[1] as *mut usize).write(at);
        }
        Ok(())
    }
}

/// Position of the first extremum among `n >= L` contiguous elements.
///
/// Works block by block: only the best key of a block is computed, and the block
/// where the best key of all first appears is searched for it at the end.
#[inline(always)]
unsafe fn scan<T: Number, const MIN: bool, const L: usize>(p: *const u8, n: usize) -> usize {
    let z = size_of::<T>();
    let block = 16 * L;
    unsafe {
        let mut best = T::load(p).key::<MIN>();
        let (mut at, mut i) = (0, 0);
        while i < n && !best.is_final() {
            // The last lanes may overlap what was seen. Nothing there beats `best`.
            let (start, len) = if n - i >= L { (i, (n - i).min(block)) } else { (n - L, L) };
            let k = T::Key::best::<L>(len, |j| T::load(p.add((start + j) * z)).key::<MIN>());
            if k.beats(best) {
                (best, at) = (k, start);
            }
            i = start + len;
        }
        let len = block.min(n - at);
        let key = |i: usize| T::load(p.add((at + i) * z)).key::<MIN>();
        at + if best.is_final() {
            find::<L>(len, |i| key(i).is_final())
        } else {
            find::<L>(len, |i| key(i).is(best))
        }
    }
}

/// The first `i < n` for which `test` is true, or `n`. Tests `L` at a time.
#[inline(always)]
fn find<const L: usize>(n: usize, test: impl Fn(usize) -> bool) -> usize {
    let any = |i: usize, len: usize| (0..len).fold(false, |hit, k| hit | test(i + k));
    let mut i = 0;
    while i + L <= n && !any(i, L) {
        i += L;
    }
    while i + 16 <= n && !any(i, 16) {
        i += 16;
    }
    while i < n && !test(i) {
        i += 1;
    }
    i
}

/// Finds the first element whose truth value is `WANT`.
struct Find<T, const WANT: bool>(PhantomData<T>);
impl<T: Number, const WANT: bool> Kernel for Find<T, WANT> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (p, n, s) = (args[0] as *const u8, dims[0], steps[0]);
        let z = size_of::<T>();
        unsafe {
            let at = if s == z as isize {
                let test = |i: usize| T::load(p.add(i * z)).truth() == WANT;
                match z {
                    1 => find::<128>(n, test),
                    2 => find::<64>(n, test),
                    4 => find::<32>(n, test),
                    _ => find::<16>(n, test),
                }
            } else {
                let mut i = 0;
                while i < n && T::load(p.wrapping_offset(i as isize * s)).truth() != WANT {
                    i += 1;
                }
                i
            };
            (args[1] as *mut usize).write(at);
        }
        Ok(())
    }
}

/// An integer as wide as the elements that are counted, so that one vector of
/// elements updates one vector of counters.
trait Counter: Copy + Default {
    const MAX: usize;
    fn bump(self, by: bool) -> Self;
    fn get(self) -> usize;
}
macro_rules! counters {
    ($($t:ty),*) => {$(
        impl Counter for $t {
            const MAX: usize = <$t>::MAX as usize;
            #[inline(always)]
            fn bump(self, by: bool) -> $t { self.wrapping_add(by as $t) }
            #[inline(always)]
            fn get(self) -> usize { self as usize }
        }
    )*};
}
counters!(u8, u16, u32, u64);

struct Count<T>(PhantomData<T>);
impl<T: Number> Kernel for Count<T> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (p, n, s) = (args[0] as *const u8, dims[0], steps[0]);
        unsafe {
            let count = if s != size_of::<T>() as isize {
                (0..n).map(|i| T::load(p.wrapping_offset(i as isize * s)).truth() as usize).sum()
            } else {
                match size_of::<T>() {
                    1 => count_lanes::<T, u8, 128>(p, n),
                    2 => count_lanes::<T, u16, 64>(p, n),
                    4 => count_lanes::<T, u32, 32>(p, n),
                    _ => count_lanes::<T, u64, 16>(p, n),
                }
            };
            (args[1] as *mut usize).write(count);
        }
        Ok(())
    }
}

/// Number of true elements among `n` contiguous ones.
#[inline(always)]
unsafe fn count_lanes<T: Number, C: Counter, const L: usize>(p: *const u8, n: usize) -> usize {
    let z = size_of::<T>();
    let truth = |i: usize| unsafe { T::load(p.add(i * z)) }.truth();
    let (mut total, mut i) = (0, 0);
    while n - i >= L {
        let mut lanes = [C::default(); L];
        // No lane can overflow within `MAX` rounds.
        let rounds = ((n - i) / L).min(C::MAX);
        for _ in 0..rounds {
            for (k, r) in lanes.iter_mut().enumerate() {
                *r = r.bump(truth(i + k));
            }
            i += L;
        }
        total += lanes.iter().map(|r| r.get()).sum::<usize>();
    }
    total + (i..n).filter(|&i| truth(i)).count()
}
