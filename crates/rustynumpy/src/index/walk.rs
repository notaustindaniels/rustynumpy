//! Visiting several strided operands in the order `nditer` visits them.
//!
//! Indexing exposes that order: when an index names the same element twice, the
//! value assigned last wins, and of several indices that are out of bounds the
//! one visited first is reported. New arrays are laid out to match it as well.
//! This is the part of `nditer_constr.c` that decides it, without the buffering,
//! which indexing does by itself.

use crate::dims::Dims;
use smallvec::SmallVec;

/// Axes of the iteration, innermost first.
pub(super) type AxisPerm = SmallVec<[usize; 4]>;

/// The order of axes for `order='K'` (`npyiter_find_best_axis_ordering`):
/// smallest strides innermost, C order where the operands do not care or
/// disagree. `strides` holds one list per operand, with 0 for axes that the
/// operand is broadcast along and for axes of length 1.
pub(super) fn keep_order<'a>(
    ndim: usize,
    strides: impl Iterator<Item = &'a [isize]> + Clone,
) -> AxisPerm {
    let mut perm: AxisPerm = (0..ndim).rev().collect();
    for i in 1..ndim {
        let axis = perm[i];
        let mut position = i;
        for j in (0..i).rev() {
            let (mut ambiguous, mut swap) = (true, false);
            for op in strides.clone() {
                let (this, other) = (op[axis].unsigned_abs(), op[perm[j]].unsigned_abs());
                if this != 0 && other != 0 {
                    // In a conflict between operands C order wins, so any of
                    // them can veto the swap but only the first can ask for it.
                    swap = other > this && (ambiguous || swap);
                    ambiguous = false;
                }
            }
            match (ambiguous, swap) {
                (true, _) => {}
                (false, true) => position = j,
                (false, false) => break,
            }
        }
        perm[position..=i].rotate_right(1);
    }
    perm
}

/// Strides of a new array without gaps whose axes are ordered in memory like
/// `perm` (`NpyIter_CreateCompatibleStrides`).
pub(super) fn compatible_strides(perm: &[usize], shape: &[isize], itemsize: isize) -> Dims {
    let mut strides = Dims::from_elem(0, shape.len());
    let mut stride = itemsize;
    for &axis in perm {
        strides[axis] = stride;
        stride = stride.wrapping_mul(shape[axis]);
    }
    strides
}

/// Nested loops over several operands. Each step hands out a run along the
/// innermost axis; adjacent axes are merged where all operands allow it.
pub(super) struct Walk {
    nops: usize,
    /// Innermost axis first, never empty.
    shape: Dims,
    index: Dims,
    /// The strides of all operands along the first axis, then along the next.
    strides: SmallVec<[isize; 12]>,
    ptrs: SmallVec<[*mut u8; 4]>,
}

/// Where an operand's data starts and its strides along each axis.
pub(super) type Operand<'a> = (*mut u8, &'a [isize]);

impl Walk {
    /// Loops over `shape` with the axes nested as `perm` says. `flip` tells
    /// which axes run backwards.
    pub fn new(
        shape: &[isize],
        perm: &[usize],
        flip: impl Fn(usize) -> bool,
        ops: &[Operand<'_>],
    ) -> Walk {
        let mut walk = Walk {
            nops: ops.len(),
            shape: Dims::new(),
            index: Dims::new(),
            strides: SmallVec::new(),
            ptrs: ops.iter().map(|op| op.0).collect(),
        };
        for &axis in perm {
            let len = shape[axis];
            if len == 1 {
                continue;
            }
            let start = walk.strides.len();
            let flipped = flip(axis);
            for (ptr, (_, strides)) in walk.ptrs.iter_mut().zip(ops) {
                let stride = strides[axis];
                if flipped {
                    *ptr = ptr.wrapping_offset(stride.wrapping_mul(len - 1));
                }
                walk.strides.push(if flipped { -stride } else { stride });
            }
            let merges = start > 0 && {
                let inner_len = walk.shape[walk.shape.len() - 1];
                let (inner, outer) = walk.strides[start - ops.len()..].split_at(ops.len());
                inner
                    .iter()
                    .zip(outer)
                    .all(|(i, o)| i.wrapping_mul(inner_len) == *o)
            };
            if merges {
                walk.strides.truncate(start);
                *walk.shape.last_mut().expect("an axis to merge with") *= len;
            } else {
                walk.shape.push(len);
            }
        }
        if walk.shape.is_empty() {
            walk.shape.push(1);
            walk.strides.resize(ops.len(), 0);
        }
        walk.index.resize(walk.shape.len(), 0);
        walk
    }

    /// Loops in C order.
    pub fn c_order(shape: &[isize], ops: &[Operand<'_>]) -> Walk {
        let perm: AxisPerm = (0..shape.len()).rev().collect();
        Walk::new(shape, &perm, |_| false, ops)
    }

    /// Loops in the order `nditer` picks for `order='K'`, judging by `keys`,
    /// which are the strides of the operands NumPy would iterate over. Unless
    /// `keep_direction` is set, axes that no operand walks upwards in memory are
    /// reversed (`npyiter_flip_negative_strides`).
    pub fn keep_order(
        shape: &[isize],
        keys: &[&[isize]],
        keep_direction: bool,
        ops: &[Operand<'_>],
    ) -> Walk {
        let perm = keep_order(shape.len(), keys.iter().copied());
        let downwards = |axis: usize| {
            !keep_direction
                && keys.iter().all(|key| key[axis] <= 0)
                && keys.iter().any(|key| key[axis] < 0)
        };
        Walk::new(shape, &perm, downwards, ops)
    }

    /// Whether there is nothing to visit. [`run`](Self::run) may only be used if
    /// there is.
    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }

    /// Whether a single run covers everything.
    pub fn is_one_run(&self) -> bool {
        self.shape.len() == 1
    }

    /// The current run: a pointer and a stride for each operand, and the number
    /// of elements.
    #[inline]
    pub fn run(&self) -> (&[*mut u8], &[isize], usize) {
        (
            &self.ptrs,
            &self.strides[..self.nops],
            self.shape[0] as usize,
        )
    }

    /// Goes to the next run. False when there is none; the loops are then back
    /// at the first one.
    #[inline]
    pub fn advance(&mut self) -> bool {
        for axis in 1..self.shape.len() {
            let strides = &self.strides[axis * self.nops..][..self.nops];
            self.index[axis] += 1;
            if self.index[axis] < self.shape[axis] {
                for (ptr, stride) in self.ptrs.iter_mut().zip(strides) {
                    *ptr = ptr.wrapping_offset(*stride);
                }
                return true;
            }
            self.index[axis] = 0;
            for (ptr, stride) in self.ptrs.iter_mut().zip(strides) {
                *ptr = ptr.wrapping_offset(-stride.wrapping_mul(self.shape[axis] - 1));
            }
        }
        false
    }

    /// Moves operand `op` by a number of bytes without changing the position.
    #[inline]
    pub fn shift(&mut self, op: usize, bytes: isize) {
        self.ptrs[op] = self.ptrs[op].wrapping_offset(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offsets of operand 0 in visiting order.
    fn visit(mut walk: Walk) -> Vec<isize> {
        let mut out = vec![];
        if walk.is_empty() {
            return out;
        }
        loop {
            let (ptrs, strides, n) = walk.run();
            out.extend((0..n as isize).map(|i| ptrs[0] as isize + i * strides[0]));
            if !walk.advance() {
                return out;
            }
        }
    }

    #[test]
    fn axes_follow_the_memory_layout() {
        // np.nditer(np.arange(6).reshape(2, 3).T, order='K') walks memory.
        assert_eq!(keep_order(2, [&[8, 24][..]].into_iter()).as_slice(), [0, 1]);
        assert_eq!(keep_order(2, [&[24, 8][..]].into_iter()).as_slice(), [1, 0]);
        // Two operands that disagree: C order wins, whichever comes first.
        assert_eq!(
            keep_order(2, [&[8, 24][..], &[24, 8][..]].into_iter()).as_slice(),
            [1, 0]
        );
        assert_eq!(
            keep_order(2, [&[24, 8][..], &[8, 24][..]].into_iter()).as_slice(),
            [1, 0]
        );
        // An operand that is broadcast along an axis has no say about it.
        assert_eq!(
            keep_order(2, [&[8, 0][..], &[8, 24][..]].into_iter()).as_slice(),
            [0, 1]
        );
    }

    #[test]
    fn negative_strides_are_walked_backwards_unless_told_otherwise() {
        let key = [-8isize];
        let op = [(16 as *mut u8, &key[..])];
        assert_eq!(
            visit(Walk::keep_order(&[3], &[&key], false, &op)),
            [0, 8, 16]
        );
        assert_eq!(
            visit(Walk::keep_order(&[3], &[&key], true, &op)),
            [16, 8, 0]
        );
        // One operand walking upwards keeps the direction for all.
        assert_eq!(
            visit(Walk::keep_order(&[3], &[&key, &[8]], false, &op)),
            [16, 8, 0]
        );
    }

    #[test]
    fn merged_and_nested_loops() {
        let walk = |shape: &[isize], strides: &[isize]| {
            Walk::c_order(shape, &[(std::ptr::null_mut(), strides)])
        };
        assert!(walk(&[2, 1, 3], &[24, 0, 8]).is_one_run());
        assert!(!walk(&[2, 3], &[32, 8]).is_one_run());
        assert_eq!(visit(walk(&[2, 3], &[32, 8])), [0, 8, 16, 32, 40, 48]);
        assert_eq!(
            visit(walk(&[2, 2, 2], &[1, 2, 4])),
            [0, 4, 2, 6, 1, 5, 3, 7]
        );
        assert_eq!(visit(walk(&[], &[])), [0]);
        assert!(walk(&[2, 0], &[8, 8]).is_empty());
    }

    #[test]
    fn advancing_past_the_end_starts_over() {
        let mut walk = Walk::c_order(&[2, 2], &[(std::ptr::null_mut(), &[100, 8])]);
        assert!(walk.advance());
        assert!(!walk.advance());
        assert_eq!(walk.run().0[0] as isize, 0);
    }
}
