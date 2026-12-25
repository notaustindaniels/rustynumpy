//! Loop nests over strided operands: the engine under every elementwise
//! operation.
//!
//! A [`LoopNest`] takes N operands already broadcast to a common shape, picks a
//! cache friendly axis order, merges axes that are contiguous for every operand
//! and hands the longest possible one-dimensional runs to an inner loop.

use smallvec::SmallVec;

use crate::error::Result;

/// How much freedom a [`LoopNest`] has over iteration order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NestOrder {
    /// Any order may be used: axes are sorted by stride and negative strides
    /// are flipped (NumPy's `K` order iteration).
    Any,
    /// Elements are visited in C order of the given shape; only adjacent axes
    /// are merged.
    C,
}

/// A coalesced loop nest over `nop` operands.
pub struct LoopNest {
    nop: usize,
    size: usize,
    /// Extents, innermost first; no extents of 1. Empty for a single element.
    dims: SmallVec<[usize; 4]>,
    /// `strides[d * nop + op]`, same axis order as `dims`.
    strides: SmallVec<[isize; 16]>,
    ptrs: SmallVec<[*mut u8; 4]>,
}

/// Axis order (outermost first) in which NumPy's iterator would walk `shape`
/// for operands with the given strides: stable sort by decreasing absolute
/// stride, where any operand that prefers the current order wins ties.
///
/// Outputs allocated with `order='K'` use this permutation.
pub fn best_axis_order(shape: &[usize], strides: &[&[isize]]) -> SmallVec<[usize; 4]> {
    let ndim = shape.len();
    let mut perm: SmallVec<[usize; 4]> = (0..ndim).collect();
    // Insertion sort on the innermost-first list, as npyiter does, because the
    // comparison is not transitive and results must match NumPy's exactly.
    perm.reverse();
    for i in 1..ndim {
        let ax_i = perm[i];
        let mut pos = i;
        for j in (0..i).rev() {
            let ax_j = perm[j];
            let mut ambiguous = true;
            let mut should_swap = false;
            for st in strides {
                let (a, b) = (st[ax_i].unsigned_abs(), st[ax_j].unsigned_abs());
                if a != 0 && b != 0 {
                    if b <= a {
                        should_swap = false;
                    } else if ambiguous {
                        should_swap = true;
                    }
                    ambiguous = false;
                }
            }
            if !ambiguous {
                if should_swap {
                    pos = j;
                } else {
                    break;
                }
            }
        }
        if pos != i {
            perm.remove(i);
            perm.insert(pos, ax_i);
        }
    }
    perm.reverse();
    perm
}

impl LoopNest {
    /// Build a nest. Every operand is `(data pointer, strides)` with one stride
    /// per axis of `shape` (0 for broadcast axes).
    pub fn new(shape: &[usize], ops: &[(*mut u8, &[isize])], order: NestOrder) -> LoopNest {
        let nop = ops.len();
        let size = shape.iter().product();
        let mut nest = LoopNest {
            nop,
            size,
            dims: SmallVec::new(),
            strides: SmallVec::new(),
            ptrs: ops.iter().map(|o| o.0).collect(),
        };
        if size == 0 {
            return nest;
        }

        let perm: SmallVec<[usize; 4]> = match order {
            NestOrder::Any if shape.len() > 1 => {
                let st: SmallVec<[&[isize]; 4]> = ops.iter().map(|o| o.1).collect();
                best_axis_order(shape, &st)
            }
            _ => (0..shape.len()).collect(),
        };

        for &ax in perm.iter().rev() {
            let n = shape[ax];
            if n == 1 {
                continue;
            }
            let mut st: SmallVec<[isize; 4]> = ops.iter().map(|o| o.1[ax]).collect();
            if order == NestOrder::Any && st.iter().all(|&s| s <= 0) && st.iter().any(|&s| s < 0) {
                for (p, s) in nest.ptrs.iter_mut().zip(st.iter_mut()) {
                    *p = p.wrapping_offset(*s * (n as isize - 1));
                    *s = -*s;
                }
            }
            // Merge into the previous (inner) axis when contiguous everywhere.
            if let Some(&inner) = nest.dims.last() {
                let base = (nest.dims.len() - 1) * nop;
                if (0..nop).all(|k| nest.strides[base + k] * inner as isize == st[k]) {
                    *nest.dims.last_mut().unwrap() = inner * n;
                    continue;
                }
            }
            nest.dims.push(n);
            nest.strides.extend_from_slice(&st);
        }
        nest
    }

    /// Total number of elements.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Number of axes left after merging.
    pub fn depth(&self) -> usize {
        self.dims.len()
    }

    /// If the whole nest is one run, its `(pointers, strides, length)`.
    pub fn as_single_run(&self) -> Option<(&[*mut u8], &[isize], usize)> {
        (self.dims.len() == 1).then(|| (&self.ptrs[..], &self.strides[..], self.dims[0]))
    }

    /// Call `inner(pointers, strides, count)` for every innermost run.
    ///
    /// # Safety
    /// The operands described at construction must be valid for whatever
    /// `inner` does with them.
    #[inline]
    pub unsafe fn run(
        &self,
        mut inner: impl FnMut(&[*mut u8], &[isize], usize) -> Result<()>,
    ) -> Result<()> {
        if self.size == 0 {
            return Ok(());
        }
        let nop = self.nop;
        if self.dims.is_empty() {
            let zeros: SmallVec<[isize; 8]> = SmallVec::from_elem(0, nop);
            return inner(&self.ptrs, &zeros, 1);
        }
        let n = self.dims[0];
        let (st0, outer) = self.strides.split_at(nop);
        if self.dims.len() == 1 {
            return inner(&self.ptrs, st0, n);
        }
        let mut ptrs = self.ptrs.clone();
        let mut idx: SmallVec<[usize; 4]> = SmallVec::from_elem(0, self.dims.len() - 1);
        'outer: loop {
            inner(&ptrs, st0, n)?;
            for (d, i) in idx.iter_mut().enumerate() {
                let st = &outer[d * nop..(d + 1) * nop];
                *i += 1;
                if *i < self.dims[d + 1] {
                    for (p, s) in ptrs.iter_mut().zip(st) {
                        *p = p.wrapping_offset(*s);
                    }
                    continue 'outer;
                }
                for (p, s) in ptrs.iter_mut().zip(st) {
                    *p = p.wrapping_offset(-*s * (*i as isize - 1));
                }
                *i = 0;
            }
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn visit(shape: &[usize], st: &[isize], order: NestOrder) -> Vec<usize> {
        let mut out = vec![];
        let nest = LoopNest::new(shape, &[(1000 as *mut u8, st)], order);
        unsafe {
            nest.run(|p, s, n| {
                for i in 0..n {
                    out.push((p[0] as isize + s[0] * i as isize - 1000) as usize);
                }
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(out.len(), nest.size());
        out
    }

    #[test]
    fn contiguous_collapses_to_one_run() {
        let nest = LoopNest::new(&[2, 3, 4], &[(8 as *mut u8, &[12, 4, 1])], NestOrder::C);
        assert_eq!(nest.depth(), 1);
        assert_eq!(visit(&[2, 3, 4], &[12, 4, 1], NestOrder::C), (0..24).collect::<Vec<_>>());
    }

    #[test]
    fn any_order_walks_memory_forward() {
        // Fortran order and reversed axes still come out as 0..24.
        assert_eq!(visit(&[2, 3, 4], &[1, 2, 6], NestOrder::Any), (0..24).collect::<Vec<_>>());
        let nest = LoopNest::new(&[2, 3], &[(15 as *mut u8, &[-3, -1])], NestOrder::Any);
        assert_eq!(nest.depth(), 1);
        assert_eq!(nest.as_single_run().unwrap().0[0] as usize, 10);
    }

    #[test]
    fn c_order_is_preserved() {
        assert_eq!(visit(&[2, 3], &[1, 2], NestOrder::C), vec![0, 2, 4, 1, 3, 5]);
    }

    #[test]
    fn scalar_and_empty() {
        assert_eq!(visit(&[], &[], NestOrder::Any), vec![0]);
        assert_eq!(visit(&[1, 1], &[5, 7], NestOrder::Any), vec![0]);
        assert!(visit(&[3, 0], &[5, 7], NestOrder::Any).is_empty());
    }
}
