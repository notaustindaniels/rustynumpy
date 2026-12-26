//! The elements that belong to one combination of positions (the "subspace" of `mapping.c`).

use crate::error::Result;
use crate::strided::{LoopNest, NestOrder};

/// Walk over a part of an array together with the elements of another one, again and again
/// from other places.
pub(crate) struct PairNest {
    nest: LoopNest,
    /// First elements for which `nest` was made.
    from: [*mut u8; 2],
    /// Pointers, steps and length if there is a single run.
    single: Option<Run>,
}

type Run = ([*mut u8; 2], [isize; 2], usize);

impl PairNest {
    /// `ops`: the first element and the strides of both sides.
    pub fn new(shape: &[usize], ops: [(*mut u8, &[isize]); 2], order: NestOrder) -> PairNest {
        let nest = LoopNest::new(shape, &ops, order);
        let single = nest.as_single_run().map(|(p, s, n)| ([p[0], p[1]], [s[0], s[1]], n));
        PairNest { nest, from: [ops[0].0, ops[1].0], single }
    }

    /// Call `f` with pointers, steps and length for all runs, where the first elements are
    /// at `to`.
    ///
    /// # Safety
    /// `f` may use what it is given only as described by the shape and strides.
    #[inline(always)]
    pub unsafe fn run(
        &self,
        to: [*mut u8; 2],
        mut f: impl FnMut([*mut u8; 2], [isize; 2], usize) -> Result<()>,
    ) -> Result<()> {
        let shift = |p: &[*mut u8], k: usize| {
            to[k].wrapping_add((p[k] as usize).wrapping_sub(self.from[k] as usize))
        };
        if let Some((p, steps, n)) = &self.single {
            return f([shift(p, 0), shift(p, 1)], *steps, *n);
        }
        // SAFETY: passed on to the caller.
        unsafe { self.nest.run(|p, s, n| f([shift(p, 0), shift(p, 1)], [s[0], s[1]], n)) }
    }
}
