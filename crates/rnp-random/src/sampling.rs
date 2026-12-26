//! Shuffling and sampling from a finite population.
//!
//! Ported from `choice`, `shuffle`, `permutation` and `permuted` in
//! `numpy/random/_generator.pyx` and `numpy/random/mtrand.pyx`.

use std::mem::MaybeUninit;

use crate::bitgen::BitGen;
use crate::bounded::{gen_mask, random_bounded_fill, random_bounded_uint64, random_interval};
use crate::constraints::kahan_sum;
use crate::error::{RandomError, Result};

// ---------------------------------------------------------------------------
// Shuffling
// ---------------------------------------------------------------------------

/// Shuffles `data` in place, like the method `shuffle` of `Generator` and
/// `RandomState`.
pub fn shuffle<T, B: BitGen + ?Sized>(bitgen: &mut B, data: &mut [T]) {
    shuffle_with(bitgen, data.len(), |i, j| data.swap(i, j));
}

/// Shuffles `n` items of any kind, given a function that swaps two of them.
///
/// `swap(i, j)` is called for `i` from `n - 1` down to 1 with a random `j <= i`,
/// also if `i == j`.
#[inline]
pub fn shuffle_with<B: BitGen + ?Sized>(
    bitgen: &mut B,
    n: usize,
    mut swap: impl FnMut(usize, usize),
) {
    for i in (1..n).rev() {
        let j = random_interval(bitgen, i as u64) as usize;
        swap(i, j);
    }
}

/// Shuffles `n` items of `itemsize` bytes that start `stride` bytes apart
/// (`_shuffle_raw`): one-dimensional arrays for `shuffle`, or one lane of an
/// array for `permuted`.
///
/// # Safety
/// For each `i < n`, the `itemsize` bytes at `data.offset(i * stride)` must be
/// valid for reads and writes. They need neither be aligned nor initialised.
pub unsafe fn shuffle_raw<B: BitGen + ?Sized>(
    bitgen: &mut B,
    n: usize,
    itemsize: usize,
    stride: isize,
    data: *mut u8,
) {
    /// Copies of constant size are much faster than calls of `memcpy`.
    ///
    /// # Safety
    /// As for `shuffle_raw` with `itemsize == SIZE`.
    unsafe fn sized<const SIZE: usize, B: BitGen + ?Sized>(
        bitgen: &mut B,
        n: usize,
        stride: isize,
        data: *mut u8,
    ) {
        shuffle_with(bitgen, n, |i, j| {
            // SAFETY: both indices are less than n. `MaybeUninit` moves padding
            // and pointers without looking at them.
            unsafe {
                let a = data.offset(i as isize * stride);
                let b = data.offset(j as isize * stride);
                let a = a.cast::<MaybeUninit<[u8; SIZE]>>();
                let b = b.cast::<MaybeUninit<[u8; SIZE]>>();
                let tmp = b.read_unaligned();
                b.write_unaligned(a.read_unaligned());
                a.write_unaligned(tmp);
            }
        });
    }

    // SAFETY: the contract is passed on for the matching item size.
    unsafe {
        match itemsize {
            1 => return sized::<1, B>(bitgen, n, stride, data),
            2 => return sized::<2, B>(bitgen, n, stride, data),
            4 => return sized::<4, B>(bitgen, n, stride, data),
            8 => return sized::<8, B>(bitgen, n, stride, data),
            16 => return sized::<16, B>(bitgen, n, stride, data),
            _ => {}
        }
    }
    let mut buffer = vec![MaybeUninit::<u8>::uninit(); itemsize];
    let tmp = buffer.as_mut_ptr().cast::<u8>();
    shuffle_with(bitgen, n, |i, j| {
        // SAFETY: both indices are less than n, and `tmp` has room for one item.
        // The items may overlap, but not with `tmp`.
        unsafe {
            let a = data.offset(i as isize * stride);
            let b = data.offset(j as isize * stride);
            tmp.copy_from_nonoverlapping(b, itemsize);
            b.copy_from(a, itemsize);
            a.copy_from_nonoverlapping(tmp, itemsize);
        }
    });
}

/// The integers `0..n` in random order, like the method `permutation` of
/// `Generator` and `RandomState`.
pub fn permutation<B: BitGen + ?Sized>(bitgen: &mut B, n: usize) -> Vec<i64> {
    let mut items: Vec<i64> = (0..n as i64).collect();
    shuffle(bitgen, &mut items);
    items
}

/// Shuffles the items from `first` on, each with a partner from all of `data`
/// (`_shuffle_int`). Draws with Lemire's method, unlike [`shuffle`].
fn shuffle_tail<B: BitGen + ?Sized>(bitgen: &mut B, first: usize, data: &mut [i64]) {
    for i in (first..data.len()).rev() {
        let j = random_bounded_uint64(bitgen, 0, i as u64, false) as usize;
        data.swap(i, j);
    }
}

// ---------------------------------------------------------------------------
// Choice
// ---------------------------------------------------------------------------

/// By how much the sum of the probabilities `p` of `choice` may differ from one
/// if they are given in double precision: `sqrt(f64::EPSILON)`.
pub const P_TOLERANCE_F64: f64 = 1.4901161193847656e-08;

/// Like [`P_TOLERANCE_F64`] for probabilities converted from `f32`.
///
/// NumPy rounds the difference to the type of `p` before it compares it with
/// the square root of the machine epsilon. This is the largest double that
/// passes.
pub const P_TOLERANCE_F32: f64 = 0.00034526699164416636;

/// Like [`P_TOLERANCE_F32`] for probabilities converted from `f16`.
pub const P_TOLERANCE_F16: f64 = 0.0312652587890625;

/// The keyword arguments of `choice`.
///
/// ```
/// # use rnp_random::ChoiceOptions;
/// let unique = ChoiceOptions { replace: false, ..Default::default() };
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ChoiceOptions<'a> {
    /// Whether an item can be drawn more than once.
    pub replace: bool,
    /// The probability of each item, uniform if `None`.
    pub p: Option<&'a [f64]>,
    /// Whether items drawn without replacement must come in random order. Turn
    /// this off for speed. Has no effect together with `p` or in `RandomState`,
    /// where the order is always random.
    pub shuffle: bool,
    /// How far the sum of `p` may be off, see [`P_TOLERANCE_F64`].
    pub p_tolerance: f64,
}

impl Default for ChoiceOptions<'_> {
    fn default() -> Self {
        ChoiceOptions {
            replace: true,
            p: None,
            shuffle: true,
            p_tolerance: P_TOLERANCE_F64,
        }
    }
}

/// The error messages of `choice`, which the two classes word differently.
struct Messages {
    empty: &'static str,
    p_size: &'static str,
    p_nan: &'static str,
    p_negative: &'static str,
    p_sum: &'static str,
    too_large: &'static str,
}

static GENERATOR: Messages = Messages {
    empty: "a must be a positive integer unless no samples are taken",
    p_size: "a and p must have same size",
    p_nan: "Probabilities contain NaN",
    p_negative: "Probabilities are not non-negative",
    p_sum: "Probabilities do not sum to 1. See Notes section of docstring for more information.",
    too_large: "Cannot take a larger sample than population when replace is False",
};

static RANDOM_STATE: Messages = Messages {
    empty: "a must be greater than 0 unless no samples are taken",
    p_size: "'a' and 'p' must have same size",
    p_nan: "probabilities contain NaN",
    p_negative: "probabilities are not non-negative",
    p_sum: "probabilities do not sum to 1",
    too_large: "Cannot take a larger sample than population when 'replace=False'",
};

/// `Generator.choice` for the population `0..pop_size`: fills `out` with random
/// items of it.
pub fn choice<B: BitGen + ?Sized>(
    bitgen: &mut B,
    pop_size: usize,
    options: &ChoiceOptions,
    out: &mut [i64],
) -> Result<()> {
    check_choice(pop_size, options, out.len(), &GENERATOR)?;
    match (options.replace, options.p) {
        (_, Some(p)) => choice_with_p(bitgen, p, options.replace, out),
        (true, None) => {
            if let Some(max) = pop_size.checked_sub(1) {
                random_bounded_fill(bitgen, 0, max as i64, false, out);
            }
            Ok(())
        }
        (false, None) => {
            choice_unique(bitgen, pop_size, options.shuffle, out);
            Ok(())
        }
    }
}

/// `RandomState.choice` for the population `0..pop_size`: fills `out` with
/// random items of it.
pub fn legacy_choice<B: BitGen + ?Sized>(
    bitgen: &mut B,
    pop_size: usize,
    options: &ChoiceOptions,
    out: &mut [i64],
) -> Result<()> {
    check_choice(pop_size, options, out.len(), &RANDOM_STATE)?;
    match (options.replace, options.p) {
        (_, Some(p)) => choice_with_p(bitgen, p, options.replace, out),
        (true, None) => {
            if let Some(max) = pop_size.checked_sub(1) {
                random_bounded_fill(bitgen, 0, max as i64, true, out);
            }
            Ok(())
        }
        (false, None) => {
            let items = permutation(bitgen, pop_size);
            out.copy_from_slice(&items[..out.len()]);
            Ok(())
        }
    }
}

fn check_choice(
    pop_size: usize,
    options: &ChoiceOptions,
    size: usize,
    messages: &Messages,
) -> Result<()> {
    let fail = |message| Err(RandomError::value(message));
    if pop_size == 0 && size != 0 {
        return fail(messages.empty);
    }
    if let Some(p) = options.p {
        if p.len() != pop_size {
            return fail(messages.p_size);
        }
        let sum = kahan_sum(p);
        if sum.is_nan() {
            return fail(messages.p_nan);
        }
        if p.iter().any(|&p| p < 0.0) {
            return fail(messages.p_negative);
        }
        if (sum - 1.0).abs() > options.p_tolerance {
            return fail(messages.p_sum);
        }
    }
    if !options.replace && size > pop_size {
        return fail(messages.too_large);
    }
    Ok(())
}

/// Checks that `size` different items can be chosen with the probabilities `p`.
pub fn check_nonzero_count(p: &[f64], size: usize) -> Result<()> {
    if p.iter().filter(|&&p| p > 0.0).count() < size {
        return Err(RandomError::value("Fewer non-zero entries in p than size"));
    }
    Ok(())
}

/// Non-uniform choice by inversion of the cumulative distribution.
fn choice_with_p<B: BitGen + ?Sized>(
    bitgen: &mut B,
    p: &[f64],
    replace: bool,
    out: &mut [i64],
) -> Result<()> {
    let mut cdf = Vec::with_capacity(p.len());
    if replace {
        cumulate(p, &mut cdf);
        for x in out {
            *x = invert(&cdf, bitgen.next_f64()) as i64;
        }
        return Ok(());
    }

    check_nonzero_count(p, out.len())?;
    // Draw as many items as are missing, drop those that occur more than once
    // and start over with the probabilities of the others.
    let mut p = p.to_vec();
    let mut found = 0;
    while found < out.len() {
        cumulate(&p, &mut cdf);
        let missing = out.len() - found;
        for _ in 0..missing {
            let item = invert(&cdf, bitgen.next_f64());
            if p[item] != 0.0 {
                p[item] = 0.0;
                out[found] = item as i64;
                found += 1;
            }
        }
    }
    Ok(())
}

/// The cumulative sums of `p`, divided by their total.
fn cumulate(p: &[f64], cdf: &mut Vec<f64>) {
    let mut sum = 0.0;
    cdf.clear();
    cdf.extend(p.iter().map(|&p| {
        sum += p;
        sum
    }));
    for x in cdf {
        *x /= sum;
    }
}

/// `cdf.searchsorted(u, side="right")`. Never yields an item of probability
/// zero, because such an item does not raise the cumulative distribution.
#[inline]
fn invert(cdf: &[f64], u: f64) -> usize {
    cdf.partition_point(|&c| c <= u)
}

/// Uniform choice without replacement. `out` must not be longer than `pop_size`.
fn choice_unique<B: BitGen + ?Sized>(
    bitgen: &mut B,
    pop_size: usize,
    shuffle: bool,
    out: &mut [i64],
) {
    let size = out.len();
    // This is a heuristic tuning.
    let cutoff = if shuffle { 50 } else { 20 };
    if pop_size > 10000 && size > pop_size / cutoff {
        // Shuffle the tail of the population.
        let mut items: Vec<i64> = (0..pop_size as i64).collect();
        shuffle_tail(bitgen, (pop_size - size).max(1), &mut items);
        out.copy_from_slice(&items[pop_size - size..]);
        return;
    }

    // Floyd's algorithm, with an open addressing hash set. Its size is the
    // smallest power of 2 larger than 1.2 * size.
    const EMPTY: u64 = u64::MAX;
    let mask = gen_mask((1.2 * size as f64) as u64) as usize;
    let mut set = vec![EMPTY; mask + 1];
    for (x, j) in out.iter_mut().zip(pop_size - size..pop_size) {
        let mut value = random_bounded_uint64(bitgen, 0, j as u64, false);
        let mut slot = value as usize & mask;
        while set[slot] != EMPTY && set[slot] != value {
            slot = (slot + 1) & mask;
        }
        if set[slot] == value {
            // Drawn before, so insert j instead.
            value = j as u64;
            slot = j & mask;
            while set[slot] != EMPTY {
                slot = (slot + 1) & mask;
            }
        }
        set[slot] = value;
        *x = value as i64;
    }
    if shuffle {
        shuffle_tail(bitgen, 1, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pcg64, SplitMix64};

    #[test]
    fn tolerances() {
        assert_eq!(P_TOLERANCE_F64, f64::EPSILON.sqrt());
        // The largest doubles that do not exceed the root after rounding.
        let root = f32::EPSILON.sqrt();
        assert!(P_TOLERANCE_F32 as f32 <= root);
        assert!(P_TOLERANCE_F32.next_up() as f32 > root);
        let half_ulp = 2f64.powi(-5 - 11);
        assert_eq!(P_TOLERANCE_F16, 2f64.powi(-5) + half_ulp);
    }

    /// All ways to shuffle must agree, whatever the size and the stride.
    #[test]
    fn raw_shuffles_agree() {
        for itemsize in 0..20usize {
            for gap in [0usize, 1, 5] {
                for n in [0usize, 1, 2, 7, 100] {
                    let step = itemsize + gap;
                    let original: Vec<u8> = (0..n * step).map(|i| (i * 31 % 251) as u8).collect();
                    let mut order: Vec<usize> = (0..n).collect();
                    shuffle(&mut Pcg64::new(9), &mut order);

                    for reverse in [false, true] {
                        let mut data = original.clone();
                        let (start, stride) = if reverse && n > 0 {
                            ((n - 1) * step, -(step as isize))
                        } else {
                            (0, step as isize)
                        };
                        let first = data.as_mut_ptr().wrapping_add(start);
                        // SAFETY: the items lie within `data`.
                        unsafe { shuffle_raw(&mut Pcg64::new(9), n, itemsize, stride, first) };
                        for (i, &source) in order.iter().enumerate() {
                            let at = |i: usize| {
                                let position = if reverse { n - 1 - i } else { i };
                                position * step..(position + 1) * step
                            };
                            let (item, rest) = data[at(i)].split_at(itemsize);
                            assert_eq!(item, &original[at(source)][..itemsize]);
                            // The bytes between the items stay.
                            assert_eq!(rest, &original[at(i)][itemsize..]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unique_choices_are_unique() {
        let mut bitgen = SplitMix64::new(3);
        for (pop_size, size) in [(1, 1), (10, 10), (1000, 400), (10001, 201), (20000, 20000)] {
            for shuffle in [true, false] {
                for legacy in [true, false] {
                    let options = ChoiceOptions {
                        replace: false,
                        shuffle,
                        ..Default::default()
                    };
                    let mut out = vec![-1; size];
                    if legacy {
                        legacy_choice(&mut bitgen, pop_size, &options, &mut out).unwrap();
                    } else {
                        choice(&mut bitgen, pop_size, &options, &mut out).unwrap();
                    }
                    out.sort();
                    out.dedup();
                    assert_eq!(out.len(), size);
                    assert!(out.iter().all(|&x| (0..pop_size as i64).contains(&x)));
                }
            }
        }
    }

    #[test]
    fn tiny_probabilities_are_reachable() {
        let mut out = [0; 3];
        let options = ChoiceOptions {
            replace: false,
            p: Some(&[1.0, 0.0, 5e-324, 1e-300]),
            ..Default::default()
        };
        choice(&mut Pcg64::new(1), 4, &options, &mut out).unwrap();
        assert_eq!(out, [0, 3, 2]);
        let error = choice(&mut Pcg64::new(1), 4, &options, &mut [0; 4]).unwrap_err();
        assert_eq!(error.message(), "Fewer non-zero entries in p than size");
    }
}
