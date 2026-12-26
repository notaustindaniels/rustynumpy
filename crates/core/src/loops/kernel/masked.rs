//! Kernels under a `where=` mask (`generic_masked_strided_loop` in
//! `array_method.c`).

use smallvec::SmallVec;

use crate::error::Result;

/// A boolean mask along one axis.
#[derive(Clone, Copy, Debug)]
pub struct Mask {
    pub ptr: *const u8,
    /// Byte step from one element to the next.
    pub step: isize,
}

impl Mask {
    /// Length of the run of elements from `i` on that are `value`.
    ///
    /// # Safety
    /// The mask must be readable for `n` elements.
    #[inline]
    unsafe fn run(self, mut i: usize, n: usize, value: bool) -> usize {
        let start = i;
        if self.step == 0 {
            return if unsafe { *self.ptr != 0 } == value { n - i } else { 0 };
        }
        if self.step == 1 {
            // Eight equal bytes at a time; other true bytes than 1 take the slow way.
            let word = if value { 0x0101_0101_0101_0101u64 } else { 0 };
            while i + 8 <= n && unsafe { (self.ptr.add(i) as *const u64).read_unaligned() } == word
            {
                i += 8;
            }
        }
        while i < n && unsafe { *self.ptr.wrapping_offset(i as isize * self.step) != 0 } == value {
            i += 1;
        }
        i - start
    }
}

/// Call `inner(pointers, count)` for every run of elements that the mask selects.
///
/// # Safety
/// `mask` must be readable for `n` elements, and the operands must be valid for
/// what `inner` does with them.
#[inline]
pub unsafe fn run_masked(
    mask: Mask,
    ptrs: &[*mut u8],
    steps: &[isize],
    n: usize,
    mut inner: impl FnMut(&[*mut u8], usize) -> Result<()>,
) -> Result<()> {
    let mut at: SmallVec<[*mut u8; 8]> = SmallVec::from_slice(ptrs);
    let mut i = 0;
    loop {
        i += unsafe { mask.run(i, n, false) };
        if i >= n {
            return Ok(());
        }
        let len = unsafe { mask.run(i, n, true) };
        for ((at, p), s) in at.iter_mut().zip(ptrs).zip(steps) {
            *at = p.wrapping_offset(i as isize * s);
        }
        inner(&at, len)?;
        i += len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_cover_the_selected_elements() {
        let bits: Vec<u8> =
            (0..200u32).map(|i| ((i * i) % 7 < 4) as u8 * (1 + i as u8 % 3)).collect();
        let mut runs = vec![vec![1u8; 40], vec![0; 40], bits.clone()];
        runs.push([vec![1; 17], vec![0; 9], vec![1; 3]].concat());
        for m in runs {
            for step in [1usize, 3] {
                let n = m.len().div_ceil(step);
                let mask = Mask { ptr: m.as_ptr(), step: step as isize };
                let mut seen = vec![];
                unsafe {
                    run_masked(mask, &[std::ptr::null_mut()], &[2], n, |p, len| {
                        assert!(len > 0);
                        seen.extend((0..len).map(|k| p[0] as usize / 2 + k));
                        Ok(())
                    })
                    .unwrap();
                }
                let want: Vec<usize> = (0..n).filter(|i| m[i * step] != 0).collect();
                assert_eq!(seen, want);
            }
        }
        let one = 1u8;
        let mut calls = 0;
        let mask = Mask { ptr: &one, step: 0 };
        unsafe {
            run_masked(mask, &[], &[], 9, |_, n| {
                calls += n;
                Ok(())
            })
        }
        .unwrap();
        assert_eq!(calls, 9);
    }
}
