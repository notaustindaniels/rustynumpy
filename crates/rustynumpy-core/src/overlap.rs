//! Whether strided arrays share memory, and whether operands that do can still
//! be processed in place.
//!
//! Ported from `common/mem_overlap.c` (`np.shares_memory`,
//! `np.may_share_memory`), `common/npy_extint128.h` (replaced by `i128`),
//! `arrays_overlap` in `common/array_assign.c`, and the "trivial iteration"
//! tests in `common/lowlevel_strided_loops.h`.
//!
//! # The solver
//!
//! A byte of an array sits at `data + sum(stride[i] * x[i]) + k` with
//! `0 <= x[i] < shape[i]` and `0 <= k < itemsize`. Two arrays share memory when
//! such expressions can be equal, which rearranges into one linear diophantine
//! equation with positive coefficients and bounded unknowns:
//!
//! ```text
//! a[0] x[0] + ... + a[n-1] x[n-1] == b,    0 <= x[i] <= ub[i]
//! ```
//!
//! Deciding that is NP-hard, but easy for the strides that occur in practice.
//! The solver replaces the first two terms by one whose coefficient is their
//! greatest common divisor, again and again, and then searches the remaining
//! candidates depth first. `max_work` limits how many candidates it looks at:
//! [`MAY_SHARE_EXACT`] sets no limit, and [`MAY_SHARE_BOUNDS`] only compares
//! the address ranges.

use crate::error::{Error, Result};
use crate::raw::RawArray;
use smallvec::{SmallVec, smallvec};

/// `max_work` that compares address ranges only (`NPY_MAY_SHARE_BOUNDS`).
pub const MAY_SHARE_BOUNDS: isize = 0;
/// `max_work` without a limit (`NPY_MAY_SHARE_EXACT`).
pub const MAY_SHARE_EXACT: isize = -1;

/// What a solver found out (`mem_overlap_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlap {
    /// No memory is shared (`MEM_OVERLAP_NO`).
    No,
    /// Memory is shared (`MEM_OVERLAP_YES`).
    Yes,
    /// `max_work` ran out before there was an answer (`MEM_OVERLAP_TOO_HARD`).
    TooHard,
    /// The problem does not fit in 64-bit integers (`MEM_OVERLAP_OVERFLOW`).
    Overflow,
    /// The equation is malformed (`MEM_OVERLAP_ERROR`). Arrays never cause this.
    Error,
}

/// One unknown of the equation (`diophantine_term_t`): its coefficient `a`,
/// which must be positive, and its inclusive upper bound `ub`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Term {
    pub a: i64,
    pub ub: i64,
}

type Terms = SmallVec<[Term; 12]>;

/// Solves `gamma * a1 + epsilon * a2 == gcd(a1, a2)` for positive arguments and
/// returns `(gcd, gamma, epsilon)`.
fn euclid(mut a1: i64, mut a2: i64) -> (i64, i64, i64) {
    debug_assert!(a1 > 0 && a2 > 0);
    let (mut gamma1, mut gamma2) = (1, 0);
    let (mut epsilon1, mut epsilon2) = (0, 1);
    // Everything stays bounded by the arguments, so nothing overflows.
    loop {
        if a2 == 0 {
            return (a1, gamma1, epsilon1);
        }
        let r = a1 / a2;
        a1 -= r * a2;
        gamma1 -= r * gamma2;
        epsilon1 -= r * epsilon2;
        if a1 == 0 {
            return (a2, gamma2, epsilon2);
        }
        let r = a2 / a1;
        a2 -= r * a1;
        gamma2 -= r * gamma1;
        epsilon2 -= r * epsilon1;
    }
}

/// The first terms of the equation merged into one.
#[derive(Clone, Copy)]
struct Reduced {
    /// The merged term. The last one's bound is not needed, and 0.
    term: Term,
    /// `gamma * previous.a + epsilon * next.a == term.a`
    gamma: i64,
    epsilon: i64,
}

/// Merges the terms one after the other (`diophantine_precompute`); `None` when
/// a bound overflows. `terms` has at least two elements.
fn reduce(terms: &[Term]) -> Option<SmallVec<[Reduced; 12]>> {
    let mut steps: SmallVec<[Reduced; 12]> = SmallVec::with_capacity(terms.len() - 1);
    let mut previous = terms[0];
    for (j, next) in terms.iter().enumerate().skip(1) {
        let (gcd, gamma, epsilon) = euclid(previous.a, next.a);
        let mut ub = 0;
        if j < terms.len() - 1 {
            let left = previous.ub.checked_mul(previous.a / gcd)?;
            ub = left.checked_add(next.ub.checked_mul(next.a / gcd)?)?;
        }
        previous = Term { a: gcd, ub };
        steps.push(Reduced {
            term: previous,
            gamma,
            epsilon,
        });
    }
    Some(steps)
}

fn floor_div(a: i128, b: i64) -> i128 {
    a.div_euclid(b as i128)
}

fn ceil_div(a: i128, b: i64) -> i128 {
    -(-a).div_euclid(b as i128)
}

/// Depth-first bounded search (`diophantine_dfs`).
struct Search<'a> {
    terms: &'a [Term],
    steps: &'a [Reduced],
    max_work: isize,
    require_ub_nontrivial: bool,
    x: &'a mut [i64],
    count: isize,
}

impl Search<'_> {
    /// Finds values for the unknowns `0..=v` whose terms add up to `b >= 0`.
    fn run(&mut self, v: usize, b: i64) -> Overlap {
        if self.max_work >= 0 && self.count >= self.max_work {
            return Overlap::TooHard;
        }
        let Term { a: a1, ub: u1 } = match v {
            1 => self.terms[0],
            _ => self.steps[v - 2].term,
        };
        let Term { a: a2, ub: u2 } = self.terms[v];
        let Reduced {
            term: Term { a: gcd, .. },
            gamma,
            epsilon,
        } = self.steps[v - 1];

        if b % gcd != 0 {
            self.count += 1;
            return Overlap::No;
        }
        let c = b / gcd;
        let c1 = a2 / gcd;
        let c2 = a1 / gcd;

        // The candidates are
        //     x1 = gamma*c + c1*t,    0 <= x1 <= u1
        //     x2 = epsilon*c - c2*t,  0 <= x2 <= u2
        // for integers t. Products of two 64-bit numbers leave enough room in
        // 128 bits for the sums.
        let x10 = gamma as i128 * c as i128;
        let x20 = epsilon as i128 * c as i128;
        let t_l = ceil_div(-x10, c1).max(ceil_div(x20 - u2 as i128, c2));
        let t_u = floor_div(u1 as i128 - x10, c1).min(floor_div(x20, c2));
        if t_l > t_u {
            self.count += 1;
            return Overlap::No;
        }
        let (Ok(t_l), Ok(t_u)) = (i64::try_from(t_l), i64::try_from(t_u)) else {
            return Overlap::Overflow;
        };
        let x1 = i64::try_from(x10 + c1 as i128 * t_l as i128);
        let x2 = i64::try_from(x20 - c2 as i128 * t_l as i128);
        let (Ok(x1), Ok(x2), Some(steps)) = (x1, x2, t_u.checked_sub(t_l)) else {
            return Overlap::Overflow;
        };

        if v == 1 {
            self.x[0] = x1;
            self.x[1] = x2;
            if self.require_ub_nontrivial
                && self
                    .terms
                    .iter()
                    .zip(&*self.x)
                    .all(|(term, &x)| x == term.ub / 2)
            {
                self.count += 1;
                return Overlap::No;
            }
            return Overlap::Yes;
        }
        for t in 0..=steps {
            // Cannot overflow: the range of t keeps it within 0..=u2.
            self.x[v] = x2 - c2 * t;
            let Some(rest) = a2
                .checked_mul(self.x[v])
                .and_then(|used| b.checked_sub(used))
            else {
                return Overlap::Overflow;
            };
            let found = self.run(v - 1, rest);
            if found != Overlap::No {
                return found;
            }
        }
        self.count += 1;
        Overlap::No
    }
}

/// Looks for a solution of the equation and stores it in `x`, which must be at
/// least as long as `terms` (`solve_diophantine`).
///
/// With `require_ub_nontrivial`, `b` is ignored and replaced by the value of the
/// left side at `x[i] = ub[i] / 2`, and only other solutions count. All bounds
/// must be even then. This is the form of the question whether an array overlaps
/// itself.
pub fn solve_diophantine(
    terms: &[Term],
    mut b: i64,
    max_work: isize,
    require_ub_nontrivial: bool,
    x: &mut [i64],
) -> Overlap {
    for term in terms {
        if term.a <= 0 {
            return Overlap::Error;
        }
        if term.ub < 0 {
            return Overlap::No;
        }
    }
    if require_ub_nontrivial {
        if terms.iter().any(|term| term.ub % 2 != 0) {
            return Overlap::Error;
        }
        let middle = terms.iter().try_fold(0i64, |sum, term| {
            sum.checked_add(term.a.checked_mul(term.ub / 2)?)
        });
        let Some(middle) = middle else {
            return Overlap::Error;
        };
        b = middle;
    }
    if b < 0 {
        return Overlap::No;
    }
    match terms {
        // With less than two unknowns there is only the trivial solution.
        [] | [_] if require_ub_nontrivial => Overlap::No,
        [] if b == 0 => Overlap::Yes,
        [] => Overlap::No,
        [term] => {
            if b % term.a != 0 || b / term.a > term.ub {
                return Overlap::No;
            }
            x[0] = b / term.a;
            Overlap::Yes
        }
        _ => {
            let Some(steps) = reduce(terms) else {
                return Overlap::Overflow;
            };
            let mut search = Search {
                terms,
                steps: &steps,
                max_work,
                require_ub_nontrivial,
                x,
                count: 0,
            };
            search.run(terms.len() - 1, b)
        }
    }
}

/// Makes the equation smaller without changing whether it has a solution:
/// merges terms with equal coefficients, tightens bounds and drops unknowns that
/// must be 0 (`diophantine_simplify`). `None` on integer overflow.
pub fn simplify<A>(terms: &mut SmallVec<A>, b: i64) -> Option<()>
where
    A: smallvec::Array<Item = Term>,
{
    if b < 0 || terms.iter().any(|term| term.ub < 0) {
        return Some(());
    }
    terms.sort_by_key(|term| std::cmp::Reverse(term.a));
    let mut overflow = false;
    terms.dedup_by(|next, kept| {
        let equal = next.a == kept.a;
        if equal {
            match kept.ub.checked_add(next.ub) {
                Some(ub) => kept.ub = ub,
                None => overflow = true,
            }
        }
        equal
    });
    terms.retain(|term| {
        // A coefficient of 0 is invalid, which `solve_diophantine` reports.
        if term.a != 0 {
            term.ub = term.ub.min(b / term.a);
        }
        term.ub != 0
    });
    (!overflow).then_some(())
}

/// Offsets from the data pointer to the lowest byte of an array and to one past
/// its highest byte (`offset_bounds_from_strides`). Both are 0 when there are no
/// elements.
pub fn offset_bounds(shape: &[isize], strides: &[isize], itemsize: usize) -> (isize, isize) {
    let (mut lower, mut upper) = (0isize, 0isize);
    for (&dim, &stride) in shape.iter().zip(strides) {
        if dim == 0 {
            return (0, 0);
        }
        let reach = stride.wrapping_mul(dim - 1);
        if reach > 0 {
            upper = upper.wrapping_add(reach);
        } else {
            lower = lower.wrapping_add(reach);
        }
    }
    (lower, upper.wrapping_add(itemsize as isize))
}

/// Appends one term per axis (`strides_to_terms`); `None` on integer overflow.
fn strides_to_terms(a: &RawArray, terms: &mut Terms, skip_empty: bool) -> Option<()> {
    for (&dim, &stride) in a.shape.iter().zip(&a.strides) {
        if skip_empty && (dim <= 1 || stride == 0) {
            continue;
        }
        terms.push(Term {
            a: stride.checked_abs()? as i64,
            ub: dim as i64 - 1,
        });
    }
    Some(())
}

/// The bytes within an element are one more axis, with stride 1.
fn itemsize_to_term(a: &RawArray, terms: &mut Terms) {
    if a.itemsize() > 1 {
        terms.push(Term {
            a: 1,
            ub: a.itemsize() as i64 - 1,
        });
    }
}

/// Whether two arrays have a byte in common (`solve_may_share_memory`).
///
/// `max_work` is [`MAY_SHARE_EXACT`] (or another negative number), or
/// [`MAY_SHARE_BOUNDS`], which answers [`Overlap::TooHard`] when the address
/// ranges intersect, or the number of candidate solutions to consider before
/// giving up with that answer. An exact answer can take time exponential in the
/// number of dimensions.
pub fn solve_may_share_memory(a: &RawArray, b: &RawArray, max_work: isize) -> Overlap {
    let (start1, end1) = a.byte_bounds();
    let (start2, end2) = b.byte_bounds();
    if !(start1 < end2 && start2 < end1 && start1 < end1 && start2 < end2) {
        return Overlap::No;
    }
    if max_work == 0 {
        return Overlap::TooHard;
    }

    // Counting up from the lowest address of one array and down from the highest
    // of the other makes all coefficients positive. That is possible in two
    // ways, of which the one with the smaller right-hand side is easier.
    let rhs = (end2 - 1 - start1).min(end1 - 1 - start2);
    let Ok(rhs) = i64::try_from(rhs) else {
        return Overlap::Overflow;
    };
    let mut terms = Terms::new();
    let collected =
        strides_to_terms(a, &mut terms, true).and_then(|()| strides_to_terms(b, &mut terms, true));
    if collected.is_none() {
        return Overlap::Overflow;
    }
    itemsize_to_term(a, &mut terms);
    itemsize_to_term(b, &mut terms);
    if simplify(&mut terms, rhs).is_none() {
        return Overlap::Overflow;
    }
    let mut x: SmallVec<[i64; 12]> = smallvec![0; terms.len()];
    solve_diophantine(&terms, rhs, max_work, false, &mut x)
}

/// Whether two different elements of an array have a byte in common
/// (`solve_may_have_internal_overlap`). `max_work` is as in
/// [`solve_may_share_memory`], except that there is no test of bounds for 0.
pub fn solve_may_have_internal_overlap(a: &RawArray, max_work: isize) -> Overlap {
    if a.is_c_contiguous() {
        return Overlap::No;
    }

    // This needs two different solutions x0 and x1 of sum(a*x) == b, for any b.
    // Substituting z = x0' + x1', where x' is x if the stride is positive and
    // ub - x if it is negative, turns that into
    //     sum(|a|*z) == sum(|a|*ub),  0 <= z <= 2*ub,  z != ub.
    let mut terms = Terms::new();
    if strides_to_terms(a, &mut terms, false).is_none() {
        return Overlap::Overflow;
    }
    itemsize_to_term(a, &mut terms);

    let mut kept = Terms::new();
    for term in terms {
        match term {
            Term { ub: 0, .. } => {}
            Term { ub: ..0, .. } => return Overlap::No,
            Term { a: 0, .. } => return Overlap::Yes,
            Term { a, ub } => kept.push(Term {
                a,
                ub: ub.wrapping_mul(2),
            }),
        }
    }
    // `simplify` could change which solution is the trivial one, so only sort.
    kept.sort_by_key(|term| std::cmp::Reverse(term.a));
    let mut x: SmallVec<[i64; 12]> = smallvec![0; kept.len()];
    solve_diophantine(&kept, -1, max_work, true, &mut x)
}

/// Whether the address ranges of two arrays intersect (`arrays_overlap`), which
/// does not have to mean that they share an element.
pub fn arrays_overlap(a: &RawArray, b: &RawArray) -> bool {
    solve_may_share_memory(a, b, MAY_SHARE_BOUNDS) != Overlap::No
}

fn check_max_work(max_work: isize) -> Result<()> {
    if max_work < -2 {
        return Err(Error::value("Invalid value for max_work"));
    }
    Ok(())
}

/// `np.shares_memory`, where `max_work` defaults to [`MAY_SHARE_EXACT`]. An
/// error when `max_work` is too small to find the answer.
pub fn shares_memory(a: &RawArray, b: &RawArray, max_work: isize) -> Result<bool> {
    check_max_work(max_work)?;
    match solve_may_share_memory(a, b, max_work) {
        Overlap::No => Ok(false),
        Overlap::Yes => Ok(true),
        Overlap::Overflow => Err(Error::overflow("Integer overflow in computing overlap")),
        Overlap::TooHard => Err(Error::too_hard("Exceeded max_work")),
        Overlap::Error => Err(Error::runtime("Error in computing overlap")),
    }
}

/// `np.may_share_memory`, where `max_work` defaults to [`MAY_SHARE_BOUNDS`].
/// True when `max_work` is too small to find the answer.
pub fn may_share_memory(a: &RawArray, b: &RawArray, max_work: isize) -> Result<bool> {
    check_max_work(max_work)?;
    match solve_may_share_memory(a, b, max_work) {
        Overlap::No => Ok(false),
        Overlap::Yes | Overlap::Overflow | Overlap::TooHard => Ok(true),
        Overlap::Error => Err(Error::runtime("Error in computing overlap")),
    }
}

/// Whether one strided loop reaches all elements, in an order given by the
/// memory layout (`PyArray_TRIVIALLY_ITERABLE`).
#[inline]
pub fn trivially_iterable(a: &RawArray) -> bool {
    a.ndim() <= 1 || a.is_c_contiguous() || a.is_f_contiguous()
}

/// The stride of the loop over a [trivially iterable](trivially_iterable) array
/// (`PyArray_PREPARE_TRIVIAL_ITERATION`).
#[inline]
pub fn trivial_stride(a: &RawArray) -> isize {
    debug_assert!(trivially_iterable(a));
    match a.strides[..] {
        [] => 0,
        [stride] => stride,
        _ => a.itemsize() as isize,
    }
}

/// Like [`trivial_stride`] for looping over several arrays at once, where an
/// array of one element is repeated (`PyArray_TRIVIAL_PAIR_ITERATION_STRIDE`).
#[inline]
pub fn trivial_pair_stride(a: &RawArray) -> isize {
    debug_assert!(trivially_iterable(a));
    if a.size() == 1 {
        return 0;
    }
    match a.strides[..] {
        [stride] => stride,
        _ => a.itemsize() as isize,
    }
}

/// Whether two arrays have the same shape and are both C- or both
/// Fortran-contiguous, so that one loop visits corresponding elements
/// (`PyArray_EQUIVALENTLY_ITERABLE_BASE`).
#[inline]
pub fn equivalently_iterable_base(a: &RawArray, b: &RawArray) -> bool {
    a.shape == b.shape
        && ((a.is_c_contiguous() && b.is_c_contiguous())
            || (a.is_f_contiguous() && b.is_f_contiguous()))
}

/// Whether a single loop over two trivially iterable arrays is right although
/// one or both are written to (`PyArray_EQUIVALENTLY_ITERABLE_OVERLAP_OK`): they
/// share no memory, or every element is read before it is overwritten.
///
/// `a_read` and `b_read` say which of the arrays are inputs.
pub fn equivalently_iterable_overlap_ok(
    a: &RawArray,
    b: &RawArray,
    a_read: bool,
    b_read: bool,
) -> bool {
    if a_read && b_read {
        return true;
    }
    let stride_a = trivial_pair_stride(a);
    let stride_b = trivial_pair_stride(b);
    // Working in place is common. The rules below come to the same conclusion.
    let same_view = a.data == b.data && a.shape == b.shape && a.strides == b.strides;
    if same_view && stride_a == stride_b && stride_a != 0 {
        return true;
    }
    if solve_may_share_memory(a, b, 1) == Overlap::No {
        return true;
    }
    // An input is ahead if the loop moves it away from the elements that are
    // written. With a stride of 0 it never is, because the element is reused.
    let ahead = |a: &RawArray, stride_a: isize, b: &RawArray, stride_b: isize| match stride_a {
        1.. => stride_a >= stride_b && a.data >= b.data,
        0 => false,
        _ => stride_a <= stride_b && a.data <= b.data,
    };
    (!a_read || ahead(a, stride_a, b, stride_b)) && (!b_read || ahead(b, stride_b, a, stride_a))
}

/// Both [`equivalently_iterable_base`] and [`equivalently_iterable_overlap_ok`]
/// (`PyArray_EQUIVALENTLY_ITERABLE`).
pub fn equivalently_iterable(a: &RawArray, b: &RawArray, a_read: bool, b_read: bool) -> bool {
    equivalently_iterable_base(a, b) && equivalently_iterable_overlap_ok(a, b, a_read, b_read)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;

    /// Runs the solver like `_multiarray_tests.solve_diophantine`.
    fn solve(a: &[i64], ub: &[i64], b: i64, max_work: isize) -> Result<Vec<i64>, Overlap> {
        let terms: Vec<Term> = a.iter().zip(ub).map(|(&a, &ub)| Term { a, ub }).collect();
        let mut x = vec![0; terms.len()];
        match solve_diophantine(&terms, b, max_work, false, &mut x) {
            Overlap::Yes => Ok(x),
            other => Err(other),
        }
    }

    fn solve_nontrivial(a: &[i64], ub: &[i64]) -> Result<Vec<i64>, Overlap> {
        let terms: Vec<Term> = a.iter().zip(ub).map(|(&a, &ub)| Term { a, ub }).collect();
        let mut x = vec![0; terms.len()];
        match solve_diophantine(&terms, -1, MAY_SHARE_EXACT, true, &mut x) {
            Overlap::Yes => Ok(x),
            other => Err(other),
        }
    }

    /// An array at an address that is never accessed.
    fn view(offset: usize, itemsize: usize, shape: &[isize], strides: &[isize]) -> RawArray {
        let data = std::ptr::without_provenance_mut(0x10000 + offset);
        RawArray::new(data, shape, strides, DType::void(itemsize), true)
    }

    #[test]
    fn equations() {
        assert_eq!(
            solve(&[12, 8, 3, 1], &[5, 6, 7, 2], 101, -1),
            Ok(vec![3, 6, 5, 2])
        );
        assert_eq!(
            solve(&[30, 42, 70, 105], &[9; 4], 1001, -1),
            Ok(vec![0, 3, 2, 7])
        );
        assert_eq!(
            solve(&[30, 42, 70, 105], &[1; 4], 1001, -1),
            Err(Overlap::No)
        );
        assert_eq!(solve(&[30, 42, 70], &[9; 3], 1000, -1), Err(Overlap::No));
        assert_eq!(
            solve(&[12, 8, 3, 1], &[5, 6, 7, 2], 101, 0),
            Err(Overlap::TooHard)
        );
        assert_eq!(solve(&[5], &[3], 10, -1), Ok(vec![2]));
        assert_eq!(solve(&[5], &[3], 20, -1), Err(Overlap::No));
        assert_eq!(solve(&[5], &[3], 11, -1), Err(Overlap::No));
        assert_eq!(solve(&[], &[], 0, -1), Ok(vec![]));
        assert_eq!(solve(&[], &[], 1, -1), Err(Overlap::No));
        assert_eq!(solve(&[-1, 2], &[3, 3], 0, -1), Err(Overlap::Error));
        assert_eq!(solve(&[0], &[3], 0, -1), Err(Overlap::Error));
        assert_eq!(solve(&[1, 2], &[-1, 3], 0, -1), Err(Overlap::No));
    }

    #[test]
    fn large_numbers_in_equations() {
        const MAX: i64 = i64::MAX;
        // Needs 128-bit intermediate values.
        let (a, b) = (MAX / 2, MAX / 2 - 10);
        assert_eq!(solve(&[a, b], &[a, b], 2 * a - 10, -1), Ok(vec![1, 1]));
        assert_eq!(
            solve(&[MAX - 1, MAX - 2, MAX - 3], &[MAX; 3], 5, -1),
            Err(Overlap::Overflow)
        );
    }

    #[test]
    fn nontrivial_solutions() {
        assert_eq!(solve_nontrivial(&[3, 2], &[4, 6]), Ok(vec![0, 6]));
        assert_eq!(solve_nontrivial(&[6, 2], &[30, 4]), Err(Overlap::No));
        assert_eq!(solve_nontrivial(&[1, 2], &[3, 3]), Err(Overlap::Error));
        assert_eq!(solve_nontrivial(&[], &[]), Err(Overlap::No));
        assert_eq!(solve_nontrivial(&[7], &[2]), Err(Overlap::No));
    }

    #[test]
    fn simplification() {
        let run = |a: &[i64], ub: &[i64], b| {
            let mut terms: Terms = a.iter().zip(ub).map(|(&a, &ub)| Term { a, ub }).collect();
            simplify(&mut terms, b).map(|()| terms.iter().map(|t| (t.a, t.ub)).collect::<Vec<_>>())
        };
        assert_eq!(
            run(&[6, 4, 6, 4, 1], &[2, 3, 4, 5, 100], 50),
            Some(vec![(6, 6), (4, 8), (1, 50)])
        );
        assert_eq!(run(&[100, 3, 7], &[5, 0, 9], 50), Some(vec![(7, 7)]));
        assert_eq!(run(&[6, 6], &[i64::MAX; 2], 50), None);
        // Problems without a solution stay as they are.
        assert_eq!(run(&[1, 2], &[-1, 5], 50), Some(vec![(1, -1), (2, 5)]));
        assert_eq!(run(&[1, 2], &[1, 5], -1), Some(vec![(1, 1), (2, 5)]));
        assert_eq!(run(&[0, 2], &[1, 5], 4), Some(vec![(2, 2), (0, 1)]));
    }

    #[test]
    fn shared_memory() {
        // x[:, ::2, ::3] and x[:, ::3, ::2] for x of shape (4, 5, 6).
        let a = view(0, 1, &[4, 3, 2], &[30, 12, 3]);
        let b = view(0, 1, &[4, 2, 3], &[30, 18, 2]);
        assert!(shares_memory(&a, &b, MAY_SHARE_EXACT).unwrap());
        assert!(shares_memory(&a, &b, 5).unwrap());
        for max_work in 0..3 {
            let error = shares_memory(&a, &b, max_work).unwrap_err();
            assert_eq!(error.kind(), crate::ErrorKind::TooHard);
            assert_eq!(error.message(), "Exceeded max_work");
            assert!(may_share_memory(&a, &b, max_work).unwrap());
        }
        let error = may_share_memory(&a, &b, -3).unwrap_err();
        assert_eq!(error.message(), "Invalid value for max_work");

        // Even and odd elements interleave without touching.
        let even = view(0, 8, &[10], &[16]);
        let odd = view(8, 8, &[10], &[16]);
        assert!(arrays_overlap(&even, &odd));
        assert_eq!(solve_may_share_memory(&even, &odd, 1), Overlap::No);
        assert_eq!(
            solve_may_share_memory(&even, &view(9, 8, &[10], &[16]), 1),
            Overlap::Yes
        );
        assert_eq!(
            solve_may_share_memory(&even, &view(152, 8, &[10], &[-16]), 1),
            Overlap::No
        );
        assert_eq!(
            solve_may_share_memory(&even, &view(150, 8, &[10], &[-16]), 1),
            Overlap::Yes
        );

        // Nothing is shared without elements or without bytes.
        assert!(!arrays_overlap(&even, &view(8, 8, &[0], &[8])));
        assert!(!arrays_overlap(&even, &view(8, 0, &[3], &[0])));
        let far = view(0, 1, &[3], &[isize::MIN]);
        assert_eq!(solve_may_have_internal_overlap(&far, -1), Overlap::Overflow);
    }

    #[test]
    fn internal_overlap() {
        let check = |itemsize, shape: &[isize], strides: &[isize], max_work| {
            solve_may_have_internal_overlap(&view(500, itemsize, shape, strides), max_work)
        };
        assert_eq!(check(8, &[3, 4], &[16, 4], -1), Overlap::Yes);
        assert_eq!(check(4, &[3, 4], &[16, 4], -1), Overlap::No);
        assert_eq!(check(4, &[3, 4], &[12, 4], -1), Overlap::Yes);
        assert_eq!(check(4, &[3, 4], &[-12, 4], -1), Overlap::Yes);
        assert_eq!(check(1, &[3, 0], &[0, 1], -1), Overlap::No);
        assert_eq!(check(1, &[3, 1], &[0, 1], -1), Overlap::Yes);
        assert_eq!(check(2, &[5, 4, 3], &[7, 3, 20], -1), Overlap::Yes);
        assert_eq!(check(2, &[5, 4, 3], &[7, 3, 20], 1), Overlap::TooHard);
        assert_eq!(check(1, &[3, 3], &[3, 2], -1), Overlap::No);
        assert_eq!(check(1, &[20, 30, 40], &[60, 35, 48], 1), Overlap::Yes);
    }

    #[test]
    fn overlapping_operands_in_one_loop() {
        let f8 = |offset, shape: &[isize], strides: &[isize]| view(offset, 8, shape, strides);
        let ok = |a: &RawArray, b: &RawArray| equivalently_iterable_overlap_ok(a, b, true, false);
        let all = f8(0, &[9], &[8]);
        let next = f8(8, &[9], &[8]);
        assert!(ok(&all, &all) && ok(&next, &all) && !ok(&all, &next));
        assert!(equivalently_iterable_overlap_ok(&all, &next, true, true));
        assert!(equivalently_iterable_overlap_ok(&all, &next, false, true));
        // Backwards, the input has to be at the lower address.
        let (high, low) = (f8(80, &[9], &[-8]), f8(72, &[9], &[-8]));
        assert!(ok(&low, &high) && !ok(&high, &low));
        // The input has to move at least as fast.
        assert!(ok(&f8(0, &[9], &[16]), &all) && !ok(&all, &f8(0, &[9], &[16])));
        // A repeated input would be overwritten.
        assert!(!ok(&f8(0, &[9], &[0]), &all) && !ok(&f8(0, &[1], &[8]), &all));
        assert!(ok(&f8(8, &[], &[]), &f8(0, &[1], &[8])));

        let square = f8(0, &[3, 3], &[24, 8]);
        assert!(equivalently_iterable(&square, &square, true, false));
        assert!(!equivalently_iterable(
            &square,
            &square.reversed(),
            true,
            false
        ));
        assert!(!equivalently_iterable(&square, &all, true, false));
        assert_eq!(trivial_stride(&square), 8);
        assert_eq!(trivial_stride(&f8(0, &[1], &[-24])), -24);
        assert_eq!(trivial_pair_stride(&f8(0, &[1], &[-24])), 0);
    }
}
