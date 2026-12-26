//! The order and direction in which axes are walked, and merging them
//! (`nditer_constr.c`, `nditer_api.c`).

use super::state::{ItFlags, State, identity};
use super::{IterFlags, reduction_axis};
use crate::flags::Order;
use crate::raw::RawArray;

/// Which axis of the operand (with `op_axes`: of the iterator) became iterator
/// axis `axis`, and whether it is walked backwards
/// (`npyiter_undo_iter_axis_perm`). `ndim` is the number of dimensions of the
/// operand or iterator. Negative for axes an operand with fewer dimensions
/// does not have.
#[inline]
pub(super) fn original_axis(perm: &[i8], axis: usize, ndim: usize) -> (isize, bool) {
    let p = perm[axis] as isize;
    // The iterator counts axes from the last one.
    if p < 0 {
        (ndim as isize + p, true)
    } else {
        (ndim as isize - p - 1, false)
    }
}

/// Takes the mark for reductions off an entry of `op_axes`
/// (`npyiter_get_op_axis`).
#[inline]
pub(super) fn split_op_axis(axis: i32) -> (i32, bool) {
    if axis >= reduction_axis(-1) {
        (axis - reduction_axis(0), true)
    } else {
        (axis, false)
    }
}

impl State {
    /// Sets the strides of the flat index (`npyiter_compute_index_strides`). Must
    /// run before axes are reordered.
    pub(super) fn compute_index_strides(&mut self, flags: IterFlags) {
        if self.itersize == 1 {
            return;
        }
        let mut stride = 1isize;
        let mut set = |axis: usize| {
            let shape = self.axes.shape(axis);
            self.axes.strides_mut(axis)[self.nop] = if shape == 1 { 0 } else { stride };
            stride = stride.wrapping_mul(shape);
        };
        if flags.contains(IterFlags::C_INDEX) {
            (0..self.ndim).for_each(&mut set);
        } else if flags.contains(IterFlags::F_INDEX) {
            (0..self.ndim).rev().for_each(&mut set);
        }
    }

    /// Applies an order of iteration chosen by the caller
    /// (`npyiter_apply_forced_iteration_order`).
    pub(super) fn apply_forced_order(&mut self, order: Order) {
        let reverse = match order {
            Order::Keep => return,
            Order::C => false,
            Order::F => true,
            Order::Any => self.arrays().all(RawArray::is_f_contiguous),
        };
        self.itflags |= ItFlags::FORCEDORDER;
        if reverse && self.ndim > 1 {
            self.reverse_axes();
        }
    }

    fn reverse_axes(&mut self) {
        for axis in 0..self.ndim / 2 {
            self.axes.swap(axis, self.ndim - 1 - axis);
        }
        self.perm.reverse();
        self.itflags.set(ItFlags::IDENTPERM, false);
    }

    /// Sorts the axes by the size of the strides
    /// (`npyiter_find_best_axis_ordering`).
    ///
    /// Where operands disagree, C order wins. Strides of 0 have no say, so this
    /// is not a total order: it has to be NumPy's insertion sort.
    pub(super) fn find_best_axis_order(&mut self) {
        let mut permuted = false;
        for i in 1..self.ndim {
            let axis = self.perm[i];
            let mut insert_at = i;
            let strides = &self.axes.strides(axis as usize)[..self.nop];
            for j in (0..i).rev() {
                let others = self.axes.strides(self.perm[j] as usize);
                let mut ambiguous = true;
                let mut before = false;
                for (&stride, &other) in strides.iter().zip(others) {
                    if stride != 0 && other != 0 {
                        if other.wrapping_abs() <= stride.wrapping_abs() {
                            before = false;
                        } else if ambiguous {
                            before = true;
                        }
                        ambiguous = false;
                    }
                }
                if !ambiguous {
                    if !before {
                        break;
                    }
                    insert_at = j;
                }
            }
            if insert_at != i {
                self.perm[insert_at..=i].rotate_right(1);
                permuted = true;
            }
        }
        if permuted {
            self.axes.permute(&self.perm);
            self.itflags.set(ItFlags::IDENTPERM, false);
        }
    }

    /// Walks axes backwards that no operand walks upwards in memory
    /// (`npyiter_flip_negative_strides`).
    pub(super) fn flip_negative_strides(&mut self) {
        let nstrides = self.nstrides();
        let mut flipped = false;
        for axis in 0..self.ndim {
            let strides = &self.axes.strides(axis)[..self.nop];
            if strides.iter().any(|&s| s > 0) || !strides.iter().any(|&s| s < 0) {
                continue;
            }
            let last = self.axes.shape(axis) - 1;
            for (offset, stride) in self
                .base_offsets
                .iter_mut()
                .zip(&mut self.axes.strides_mut(axis)[..nstrides])
            {
                *offset = offset.wrapping_add(last.wrapping_mul(*stride));
                *stride = stride.wrapping_neg();
            }
            self.perm[axis] = -1 - self.perm[axis];
            flipped = true;
        }
        if flipped {
            for i in 0..nstrides {
                self.reset_ptrs[i] = self.reset_ptrs[i].wrapping_offset(self.base_offsets[i]);
                self.data_ptrs[i] = self.reset_ptrs[i];
            }
            self.itflags.set(ItFlags::NEGPERM, true);
            self.itflags.set(ItFlags::IDENTPERM, false);
        }
    }

    /// Merges neighbouring axes that all operands walk with a single stride
    /// (`npyiter_coalesce_axes`). The original axes cannot be recovered from
    /// this, so a multi-index is no longer available.
    pub(super) fn coalesce_axes(&mut self) {
        self.itflags = self
            .itflags
            .without(ItFlags::IDENTPERM | ItFlags::HASMULTIINDEX);
        let nstrides = self.nstrides();
        let mut last = 0;
        for axis in 1..self.ndim {
            let (shape0, shape1) = (self.axes.shape(last), self.axes.shape(axis));
            let strides0 = &self.axes.strides(last)[..nstrides];
            let strides1 = &self.axes.strides(axis)[..nstrides];
            let mergeable = strides0.iter().zip(strides1).all(|(&s0, &s1)| {
                shape0 == 1 && s0 == 0 || shape1 == 1 && s1 == 0 || s0.wrapping_mul(shape0) == s1
            });
            if mergeable {
                self.axes.set_shape(last, shape0.wrapping_mul(shape1));
                for i in 0..nstrides {
                    if self.axes.strides(last)[i] == 0 {
                        self.axes.strides_mut(last)[i] = self.axes.strides(axis)[i];
                    }
                }
            } else {
                last += 1;
                if last != axis {
                    self.axes.move_axes(axis, axis + 1, last);
                }
            }
        }
        if last + 1 < self.ndim {
            self.ndim = last + 1;
            self.perm = identity(self.ndim);
        }
    }

    /// Lets operand `iop` walk another array of the same shape
    /// (`npyiter_replace_axisdata`). `ndim` is the number of dimensions the
    /// operand has from the iterator's point of view.
    pub(super) fn replace_axes(
        &mut self,
        iop: usize,
        array: &RawArray,
        ndim: usize,
        op_axes: Option<&[i32]>,
    ) {
        let mut offset = 0isize;
        for axis in 0..self.ndim {
            let (i, flipped) = match op_axes {
                Some(op_axes) => {
                    let (i, flipped) = original_axis(&self.perm, axis, self.ndim);
                    (split_op_axis(op_axes[i as usize]).0 as isize, flipped)
                }
                None => original_axis(&self.perm, axis, ndim),
            };
            if i < 0 {
                continue;
            }
            let (shape, stride) = (array.shape[i as usize], array.strides[i as usize]);
            // Broadcast axes keep their stride of 0.
            if shape != 1 {
                self.axes.strides_mut(axis)[iop] = if flipped {
                    offset = offset.wrapping_add(stride.wrapping_mul(shape - 1));
                    stride.wrapping_neg()
                } else {
                    stride
                };
            }
        }
        let start = array.data.wrapping_offset(offset);
        self.reset_ptrs[iop] = start;
        self.base_offsets[iop] = offset;
        self.data_ptrs[iop] = start;
    }
}
