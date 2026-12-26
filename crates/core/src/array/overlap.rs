//! Do arrays share memory? (`common/mem_overlap.c`, `array_shares_memory_impl`,
//! `lib/_array_utils_impl.py::byte_bounds`)
//!
//! Two strided arrays overlap if a linear equation in the indices has an integer
//! solution within bounds. It is solved exactly, by a depth-first search based on
//! Euclid's algorithm whose effort can be limited: the problem is NP-hard.

use smallvec::SmallVec;

use super::NdArray;
use crate::error::Result;
use crate::{bail, err};

/// Answer of the overlap solvers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Overlap {
    No,
    Yes,
    /// The search was given up after `max_work` steps.
    TooHard,
    /// A coefficient does not fit in 64 bits.
    Overflow,
    /// The equation does not meet the requirements.
    Invalid,
}

/// `a * x` with `0 <= x <= ub`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Term {
    pub a: i64,
    pub ub: i64,
}

type Terms = SmallVec<[Term; 10]>;

/// `(gcd, gamma, epsilon)` with `gamma * a1 + epsilon * a2 == gcd`, for positive
/// arguments. All intermediate values are bounded by the arguments.
fn euclid(mut a1: i64, mut a2: i64) -> (i64, i64, i64) {
    let (mut gamma1, mut gamma2, mut epsilon1, mut epsilon2) = (1, 0, 0, 1);
    loop {
        if a2 <= 0 {
            return (a1, gamma1, epsilon1);
        }
        let r = a1 / a2;
        a1 -= r * a2;
        gamma1 -= r * gamma2;
        epsilon1 -= r * epsilon2;
        if a1 <= 0 {
            return (a2, gamma2, epsilon2);
        }
        let r = a2 / a1;
        a2 -= r * a1;
        gamma2 -= r * gamma1;
        epsilon2 -= r * epsilon1;
    }
}

/// The first `k + 2` terms merged into a single one, with the coefficients that
/// lead back.
#[derive(Clone, Copy)]
struct Merged {
    term: Term,
    gamma: i64,
    epsilon: i64,
}

/// `None` on integer overflow.
fn precompute(terms: &[Term]) -> Option<SmallVec<[Merged; 8]>> {
    let mut merged: SmallVec<[Merged; 8]> = SmallVec::new();
    let mut last = terms[0];
    for (j, t) in terms.iter().enumerate().skip(1) {
        let (gcd, gamma, epsilon) = euclid(last.a, t.a);
        let mut term = Term { a: gcd, ub: 0 };
        if j < terms.len() - 1 {
            let x = last.ub.checked_mul(last.a / gcd)?;
            term.ub = x.checked_add(t.ub.checked_mul(t.a / gcd)?)?;
        }
        merged.push(Merged { term, gamma, epsilon });
        last = term;
    }
    Some(merged)
}

struct Search<'a> {
    terms: &'a [Term],
    merged: &'a [Merged],
    max_work: isize,
    require_nontrivial: bool,
    x: &'a mut [i64],
    count: isize,
}

impl Search<'_> {
    /// Solve for the first `v + 1` variables with right-hand side `b`.
    fn run(&mut self, v: usize, b: i64) -> Overlap {
        if self.max_work >= 0 && self.count >= self.max_work {
            return Overlap::TooHard;
        }
        let first = if v == 1 { self.terms[0] } else { self.merged[v - 2].term };
        let second = self.terms[v];
        let Merged { term: Term { a: gcd, .. }, gamma, epsilon } = self.merged[v - 1];
        if b % gcd != 0 {
            self.count += 1;
            return Overlap::No;
        }
        // All solutions are x1 = x10 + c1 t, x2 = x20 - c2 t with integer t;
        // the bounds on x1 and x2 leave an interval for t.
        let c = b / gcd;
        let (c1, c2) = ((second.a / gcd) as i128, (first.a / gcd) as i128);
        let (x10, x20) = (gamma as i128 * c as i128, epsilon as i128 * c as i128);
        let ceil_div = |a: i128, b: i128| -(-a).div_euclid(b);
        let lo = ceil_div(-x10, c1).max(ceil_div(x20 - second.ub as i128, c2));
        let hi = (first.ub as i128 - x10).div_euclid(c1).min(x20.div_euclid(c2));
        if lo > hi {
            self.count += 1;
            return Overlap::No;
        }
        let narrow = |v: i128| i64::try_from(v).ok();
        let (Some(lo64), Some(hi64)) = (narrow(lo), narrow(hi)) else {
            return Overlap::Overflow;
        };
        let (Some(steps), Some(x1), Some(x2)) =
            (hi64.checked_sub(lo64), narrow(x10 + c1 * lo), narrow(x20 - c2 * lo))
        else {
            return Overlap::Overflow;
        };
        if v == 1 {
            self.x[0] = x1;
            self.x[1] = x2;
            if self.require_nontrivial && self.x.iter().zip(self.terms).all(|(&x, t)| x == t.ub / 2)
            {
                self.count += 1;
                return Overlap::No;
            }
            return Overlap::Yes;
        }
        for t in 0..=steps {
            self.x[v] = x2 - c2 as i64 * t;
            let Some(b2) = second.a.checked_mul(self.x[v]).and_then(|p| b.checked_sub(p)) else {
                return Overlap::Overflow;
            };
            match self.run(v - 1, b2) {
                Overlap::No => {}
                found => return found,
            }
        }
        self.count += 1;
        Overlap::No
    }
}

/// Find integers with `sum(a[i] * x[i]) == b` and `0 <= x[i] <= ub[i]`, where all
/// `a[i] > 0`. The solution is stored in `x`, which has one entry per term.
///
/// `max_work` limits the number of candidates looked at; negative means no limit.
/// With `require_nontrivial` the right-hand side is `sum(a[i] * ub[i] / 2)`
/// instead of `b`, all bounds must be even, and `x[i] == ub[i] / 2` does not
/// count as a solution.
pub fn solve_diophantine(
    terms: &[Term],
    mut b: i64,
    max_work: isize,
    require_nontrivial: bool,
    x: &mut [i64],
) -> Overlap {
    assert_eq!(terms.len(), x.len());
    for t in terms {
        if t.a <= 0 {
            return Overlap::Invalid;
        }
        if t.ub < 0 {
            return Overlap::No;
        }
    }
    if require_nontrivial {
        if terms.iter().any(|t| t.ub % 2 != 0) {
            return Overlap::Invalid;
        }
        let half = |acc: i64, t: &Term| acc.checked_add(t.a.checked_mul(t.ub / 2)?);
        match terms.iter().try_fold(0, half) {
            Some(sum) => b = sum,
            None => return Overlap::Invalid,
        }
    }
    if b < 0 {
        return Overlap::No;
    }
    match terms {
        // Fewer than two variables have the trivial solution only.
        [] | [_] if require_nontrivial => Overlap::No,
        [] if b == 0 => Overlap::Yes,
        [t] if b % t.a == 0 && b / t.a <= t.ub => {
            x[0] = b / t.a;
            Overlap::Yes
        }
        [] | [_] => Overlap::No,
        _ => {
            let Some(merged) = precompute(terms) else {
                return Overlap::Overflow;
            };
            let mut s =
                Search { terms, merged: &merged, max_work, require_nontrivial, x, count: 0 };
            s.run(terms.len() - 1, b)
        }
    }
}

/// Merge terms with equal coefficients, tighten the bounds and drop variables
/// that can only be zero. Whether there is a solution does not change. Fails with
/// `Overflow` if a bound leaves 64 bits.
pub fn diophantine_simplify<A: smallvec::Array<Item = Term>>(
    terms: &mut SmallVec<A>,
    b: i64,
) -> std::result::Result<(), Overlap> {
    if b < 0 || terms.iter().any(|t| t.ub < 0) {
        return Ok(()); // plainly without solution
    }
    terms.sort_by_key(|t| std::cmp::Reverse(t.a));
    let mut overflow = false;
    terms.dedup_by(|t, kept| {
        let same = t.a == kept.a;
        if same {
            let (sum, wrapped) = kept.ub.overflowing_add(t.ub);
            kept.ub = sum;
            overflow |= wrapped;
        }
        same
    });
    terms.retain(|t| {
        // Only `solve_diophantine` rejects coefficients that are not positive.
        if t.a > 0 {
            t.ub = t.ub.min(b / t.a);
        }
        t.ub != 0
    });
    if overflow { Err(Overlap::Overflow) } else { Ok(()) }
}

/// Offsets `[lower, upper)` in bytes, relative to the first element, of the memory
/// that a layout spans. Empty if there are no elements.
pub fn offset_bounds(itemsize: usize, shape: &[usize], strides: &[isize]) -> (isize, isize) {
    if shape.contains(&0) {
        return (0, 0);
    }
    let (mut lower, mut upper) = (0isize, 0isize);
    for (&n, &s) in shape.iter().zip(strides) {
        let reach = s.wrapping_mul(n as isize - 1);
        if reach > 0 {
            upper = upper.wrapping_add(reach);
        } else {
            lower = lower.wrapping_add(reach);
        }
    }
    (lower, upper.wrapping_add(itemsize as isize))
}

/// Half-open range of addresses that contains all elements of `a`.
pub fn memory_extents(a: &NdArray) -> (usize, usize) {
    let (lower, upper) = offset_bounds(a.itemsize(), a.shape(), a.strides());
    let start = a.data_ptr() as usize;
    (start.wrapping_add_signed(lower), start.wrapping_add_signed(upper))
}

/// Addresses of the first byte of `a` and of the byte after its last one
/// (`np.lib.array_utils.byte_bounds`).
pub fn byte_bounds(a: &NdArray) -> (usize, usize) {
    layout_byte_bounds(a.data_ptr() as usize, a.itemsize(), a.shape(), a.strides())
}

/// [`byte_bounds`] of an array that starts at address `start`.
pub(super) fn layout_byte_bounds(
    start: usize,
    itemsize: usize,
    shape: &[usize],
    strides: &[isize],
) -> (usize, usize) {
    let (low, high) = offset_bounds(itemsize, shape, strides);
    (start.wrapping_add_signed(low), start.wrapping_add_signed(high))
}

/// One term per axis with the absolute stride. `Err` if a stride has none.
fn push_axes(a: &NdArray, terms: &mut Terms, skip_empty: bool) -> std::result::Result<(), Overlap> {
    for (&n, &s) in a.shape().iter().zip(a.strides()) {
        if skip_empty && (n <= 1 || s == 0) {
            continue;
        }
        let a = s.checked_abs().ok_or(Overlap::Overflow)?;
        terms.push(Term { a: a as i64, ub: n as i64 - 1 });
    }
    Ok(())
}

fn push_item(a: &NdArray, terms: &mut Terms) {
    if a.itemsize() > 1 {
        terms.push(Term { a: 1, ub: a.itemsize() as i64 - 1 });
    }
}

/// Does any byte belong to an element of `a` and to one of `b`? `max_work` limits
/// the effort: 0 compares the extents only (and answers `TooHard` if they
/// overlap), a negative number means no limit.
pub fn solve_may_share_memory(a: &NdArray, b: &NdArray, max_work: isize) -> Overlap {
    let ((start1, end1), (start2, end2)) = (memory_extents(a), memory_extents(b));
    if !(start1 < end2 && start2 < end1 && start1 < end1 && start2 < end2) {
        return Overlap::No;
    }
    if max_work == 0 {
        return Overlap::TooHard;
    }
    // Counting the indices of one array from its last byte makes all coefficients
    // positive. That can be done with either array; the smaller sum is easier.
    let Ok(rhs) = i64::try_from((end2 - 1 - start1).min(end1 - 1 - start2)) else {
        return Overlap::Overflow;
    };
    let mut terms = Terms::new();
    let axes = push_axes(a, &mut terms, true).and_then(|()| push_axes(b, &mut terms, true));
    push_item(a, &mut terms);
    push_item(b, &mut terms);
    match axes.and_then(|()| diophantine_simplify(&mut terms, rhs)) {
        Ok(()) => {
            let mut x: SmallVec<[i64; 10]> = SmallVec::from_elem(0, terms.len());
            solve_diophantine(&terms, rhs, max_work, false, &mut x)
        }
        Err(e) => e,
    }
}

/// Do two different elements of `a` share memory? See
/// [`solve_may_share_memory`] for `max_work`.
pub fn solve_may_have_internal_overlap(a: &NdArray, max_work: isize) -> Overlap {
    if a.is_c_contiguous() {
        return Overlap::No;
    }
    // Two index vectors with equal sums of a*x; replacing one of them by its
    // distance from the bounds gives sum(a*z) == sum(a*ub) with 0 <= z <= 2 ub,
    // where z == ub means that both are the same.
    let mut terms = Terms::new();
    if let Err(e) = push_axes(a, &mut terms, false) {
        return e;
    }
    push_item(a, &mut terms);
    for t in &terms {
        if t.ub != 0 && (t.ub < 0 || t.a == 0) {
            return if t.ub < 0 { Overlap::No } else { Overlap::Yes };
        }
    }
    terms.retain(|t| t.ub != 0);
    terms.iter_mut().for_each(|t| t.ub *= 2);
    terms.sort_by_key(|t| std::cmp::Reverse(t.a));
    let mut x: SmallVec<[i64; 10]> = SmallVec::from_elem(0, terms.len());
    solve_diophantine(&terms, -1, max_work, true, &mut x)
}

/// May elements of `a` and `b` overlap? True as well if finding out takes more
/// than a single step (`arrays_overlap`).
pub fn arrays_overlap(a: &NdArray, b: &NdArray) -> bool {
    solve_may_share_memory(a, b, 1) != Overlap::No
}

fn check_max_work(max_work: isize) -> Result<()> {
    if max_work < -2 {
        bail!(Value, "Invalid value for max_work");
    }
    Ok(())
}

/// Do `a` and `b` share memory (`np.shares_memory`)? Exact, which can take
/// exponential time for unusual strides. `max_work` (default -1, no limit) bounds
/// the number of candidates tried, after which a `TooHardError` is returned.
pub fn shares_memory(a: &NdArray, b: &NdArray, max_work: Option<isize>) -> Result<bool> {
    let max_work = max_work.unwrap_or(-1);
    check_max_work(max_work)?;
    match solve_may_share_memory(a, b, max_work) {
        Overlap::No => Ok(false),
        Overlap::Yes => Ok(true),
        Overlap::Overflow => Err(err!(Overflow, "Integer overflow in computing overlap")),
        Overlap::TooHard => Err(err!(TooHard, "Exceeded max_work")),
        Overlap::Invalid => Err(err!(Runtime, "Error in computing overlap")),
    }
}

/// Might `a` and `b` share memory (`np.may_share_memory`)? With the default
/// `max_work` of 0 only the ranges of addresses are compared. If there is no
/// answer within `max_work`, it is `true`.
pub fn may_share_memory(a: &NdArray, b: &NdArray, max_work: Option<isize>) -> Result<bool> {
    let max_work = max_work.unwrap_or(0);
    check_max_work(max_work)?;
    match solve_may_share_memory(a, b, max_work) {
        Overlap::No => Ok(false),
        Overlap::Yes | Overlap::Overflow | Overlap::TooHard => Ok(true),
        Overlap::Invalid => Err(err!(Runtime, "Error in computing overlap")),
    }
}

/// May a kernel read and write several items at a time: do `n` items of
/// `itemsize` bytes at `a` and at `b` have no byte in common, or are they the very
/// same items?
#[inline]
pub fn disjoint(
    a: *const u8,
    a_step: isize,
    b: *const u8,
    b_step: isize,
    n: usize,
    itemsize: usize,
) -> bool {
    if n == 0 || (a == b && a_step == b_step) {
        return true;
    }
    let range = |p: *const u8, step: isize| {
        let last = (p as usize).wrapping_add_signed(step.wrapping_mul(n as isize - 1));
        ((p as usize).min(last), (p as usize).max(last).wrapping_add(itemsize))
    };
    let ((a_start, a_end), (b_start, b_end)) = (range(a, a_step), range(b, b_step));
    a_end <= b_start || b_end <= a_start
}
