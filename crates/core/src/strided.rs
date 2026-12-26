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
    /// The caller cannot observe the order. The nest may visit elements in any
    /// order that is fast, including short axes tiled into long inner runs.
    Any,
    /// Exactly the order of NumPy's iterator for `order='K'`: axes sorted by
    /// stride, negative strides flipped.
    K,
    /// `K` without flipping negative strides: NumPy's order for reductions and
    /// whenever its iterator allocates an output. Floating point sums depend on
    /// it bit for bit.
    KNoFlip,
    /// `K` for the strides of this operand alone: NumPy's order for assignments, which goes by the
    /// destination. Elements that are written twice show it.
    Like(usize),
    /// Elements are visited in C order of the given shape; only adjacent axes
    /// are merged.
    C,
}

/// A coalesced loop nest over `nop` operands.
pub struct LoopNest {
    nop: usize,
    size: usize,
    /// Swap the two innermost axes and walk them in tiles.
    tile: bool,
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
                // To the iterator an axis of length one has no stride.
                if a != 0 && b != 0 && shape[ax_i] != 1 && shape[ax_j] != 1 {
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

/// Are the elements surely apart from each other? Quick, and right for all arrays that were not
/// made with invented strides.
pub(crate) fn elements_apart(shape: &[usize], strides: &[isize], itemsize: usize) -> bool {
    let axes = shape.iter().zip(strides).filter(|(n, _)| **n != 1);
    let mut axes: SmallVec<[(usize, usize); 4]> =
        axes.map(|(&n, s)| (s.unsigned_abs(), n)).collect();
    // From the inside of a C-contiguous array, which is in order then.
    axes.reverse();
    axes.sort_by_key(|axis| axis.0);
    let mut reach = itemsize;
    axes.iter().all(|&(stride, n)| {
        let apart = stride >= reach;
        reach = reach.saturating_add(stride.saturating_mul(n.saturating_sub(1)));
        apart
    })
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
            tile: false,
            dims: SmallVec::new(),
            strides: SmallVec::new(),
            ptrs: ops.iter().map(|o| o.0).collect(),
        };
        if size == 0 {
            return nest;
        }

        let perm: SmallVec<[usize; 4]> = match order {
            NestOrder::Any | NestOrder::K | NestOrder::KNoFlip if shape.len() > 1 => {
                let st: SmallVec<[&[isize]; 4]> = ops.iter().map(|o| o.1).collect();
                best_axis_order(shape, &st)
            }
            // `PyArray_CreateSortedStridePerm`
            NestOrder::Like(op) => {
                let mut perm: SmallVec<[usize; 4]> = (0..shape.len()).collect();
                perm.sort_by_key(|&ax| std::cmp::Reverse(ops[op].1[ax].unsigned_abs()));
                perm
            }
            _ => (0..shape.len()).collect(),
        };

        for &ax in perm.iter().rev() {
            let n = shape[ax];
            if n == 1 {
                continue;
            }
            let mut st: SmallVec<[isize; 4]> = ops.iter().map(|o| o.1[ax]).collect();
            let flip = match order {
                NestOrder::Any | NestOrder::K => {
                    st.iter().all(|&s| s <= 0) && st.iter().any(|&s| s < 0)
                }
                NestOrder::Like(op) => st[op] < 0,
                NestOrder::KNoFlip | NestOrder::C => false,
            };
            if flip {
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
        nest.tile = order == NestOrder::Any
            && nest.dims.len() >= 2
            && nest.dims[0] <= 8
            && nest.dims[1] >= 64;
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

    /// Extents and strides (`strides[d * operands + op]`) of the merged axes, innermost
    /// first, and the pointers of the first iteration. No axes for a single element.
    pub(crate) fn layout(&self) -> (&[usize], &[isize], &[*mut u8]) {
        (&self.dims, &self.strides, &self.ptrs)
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
        if self.tile {
            return unsafe { self.run_tiled(inner) };
        }
        let mut ptrs = self.ptrs.clone();
        let mut idx: SmallVec<[usize; 4]> = SmallVec::from_elem(0, self.dims.len() - 1);
        'outer: loop {
            inner(&ptrs, st0, n)?;
            for (d, i) in idx.iter_mut().enumerate() {
                let st = &outer[d * nop..(d + 1) * nop];
                *i += 1;
                if *i < self.dims[d + 1] {
                    advance(&mut ptrs, st);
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

    /// Runs along axis 1 in tiles, once per index of the short axis 0.
    unsafe fn run_tiled(
        &self,
        mut inner: impl FnMut(&[*mut u8], &[isize], usize) -> Result<()>,
    ) -> Result<()> {
        const TILE: usize = 256;
        let nop = self.nop;
        let (n0, n1) = (self.dims[0], self.dims[1]);
        let (st0, rest) = self.strides.split_at(nop);
        let (st1, outer) = rest.split_at(nop);
        let mut base = self.ptrs.clone();
        let mut idx: SmallVec<[usize; 4]> = SmallVec::from_elem(0, self.dims.len() - 2);
        'outer: loop {
            let mut i = 0;
            while i < n1 {
                let c = TILE.min(n1 - i);
                let mut ptrs = base.clone();
                for (p, s) in ptrs.iter_mut().zip(st1) {
                    *p = p.wrapping_offset(*s * i as isize);
                }
                for _ in 0..n0 {
                    inner(&ptrs, st1, c)?;
                    advance(&mut ptrs, st0);
                }
                i += c;
            }
            for (d, i) in idx.iter_mut().enumerate() {
                let st = &outer[d * nop..(d + 1) * nop];
                *i += 1;
                if *i < self.dims[d + 2] {
                    advance(&mut base, st);
                    continue 'outer;
                }
                for (p, s) in base.iter_mut().zip(st) {
                    *p = p.wrapping_offset(-*s * (*i as isize - 1));
                }
                *i = 0;
            }
            return Ok(());
        }
    }
}

/// Step every operand pointer; the common operand counts are unrolled.
#[inline(always)]
fn advance(ptrs: &mut [*mut u8], st: &[isize]) {
    match (ptrs, st) {
        ([a, b], [x, y]) => {
            *a = a.wrapping_offset(*x);
            *b = b.wrapping_offset(*y);
        }
        ([a, b, c], [x, y, z]) => {
            *a = a.wrapping_offset(*x);
            *b = b.wrapping_offset(*y);
            *c = c.wrapping_offset(*z);
        }
        (ptrs, st) => {
            for (p, s) in ptrs.iter_mut().zip(st) {
                *p = p.wrapping_offset(*s);
            }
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
    fn first_operand_decides() {
        let ops: [(*mut u8, &[isize]); 2] = [(9 as *mut u8, &[1, -3]), (90 as *mut u8, &[-30, 5])];
        let nest = LoopNest::new(&[3, 2], &ops, NestOrder::Like(0));
        let mut seen = vec![];
        // SAFETY: the pointers are only compared.
        unsafe {
            nest.run(|p, s, n| {
                let at = |k: usize, i: usize| p[k].wrapping_offset(i as isize * s[k]) as usize;
                seen.extend((0..n).map(|i| (at(0, i), at(1, i))));
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(seen, [(6, 95), (7, 65), (8, 35), (9, 90), (10, 60), (11, 30)]);
    }

    #[test]
    fn tiled_order_visits_everything_once() {
        let mut v = visit(&[2, 1000, 3], &[3000, 3, 1], NestOrder::Any);
        assert_eq!(v.len(), 6000);
        let nest = LoopNest::new(&[2, 1000, 3], &[(8 as *mut u8, &[6000, 6, 1])], NestOrder::Any);
        assert!(nest.tile);
        v = visit(&[2, 1000, 3], &[6000, 6, 1], NestOrder::Any);
        let mut want = visit(&[2, 1000, 3], &[6000, 6, 1], NestOrder::C);
        assert_ne!(v, want);
        v.sort_unstable();
        want.sort_unstable();
        assert_eq!(v, want);
        assert_eq!(visit(&[2], &[-1], NestOrder::K), vec![(-1isize) as usize, 0]);
        assert_eq!(visit(&[2], &[-1], NestOrder::KNoFlip), vec![0, (-1isize) as usize]);
    }

    #[test]
    fn order_of_one_operand() {
        let ops = [(100 as *mut u8, &[3isize, -1][..]), (200 as *mut u8, &[-1, 5][..])];
        let runs = |order| {
            let nest = LoopNest::new(&[2, 3], &ops, order);
            let mut out = vec![];
            unsafe {
                nest.run(|p, s, n| {
                    out.push((p[0] as usize, p[1] as usize, s[0], s[1], n));
                    Ok(())
                })
                .unwrap();
            }
            out
        };
        assert_eq!(runs(NestOrder::Like(0)), [(98, 210, 1, -5, 3), (101, 209, 1, -5, 3)]);
        let columns = [(103, 199, -3, 1, 2), (102, 204, -3, 1, 2), (101, 209, -3, 1, 2)];
        assert_eq!(runs(NestOrder::Like(1)), columns);
    }

    #[test]
    fn elements_that_are_apart() {
        assert!(elements_apart(&[2, 3, 4], &[96, 32, 8], 8));
        assert!(elements_apart(&[2, 3, 4], &[-8, 16, 48], 8));
        assert!(elements_apart(&[1, 3], &[0, 8], 8));
        assert!(!elements_apart(&[2, 3], &[0, 8], 8));
        assert!(!elements_apart(&[2, 3], &[16, 8], 8));
        assert!(!elements_apart(&[3], &[4], 8));
    }

    #[test]
    fn scalar_and_empty() {
        assert_eq!(visit(&[], &[], NestOrder::Any), vec![0]);
        assert_eq!(visit(&[1, 1], &[5, 7], NestOrder::Any), vec![0]);
        assert!(visit(&[3, 0], &[5, 7], NestOrder::Any).is_empty());
    }
}
