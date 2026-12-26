//! The unstable sort and selection of the C++ standard library that NumPy is
//! built with.
//!
//! `x86-simd-sort` hands arrays that contain NaN, and arrays on which its pivots
//! keep failing, to `std::sort` and `std::nth_element`. The standard does not say
//! where these leave equal elements, but the outcome is visible in the result of
//! `argsort` and in the order of signed zeros. The functions here therefore make
//! the same moves as GCC's libstdc++, which NumPy's Linux builds use: Musser's
//! introsort and introselect with a median of the second, middle and last element
//! as pivot, a cut-off of 16 elements and a depth limit of `2 * floor(log2(n))`.
//! This is an independent implementation of those algorithms.
//!
//! The loops of the standard library rely on a strict weak order to stay within the
//! array. Here, `less` may say anything, because another thread can change the keys
//! that `argsort` compares. The checks never matter if the order is consistent.

/// Ranges up to this length are left to the final insertion sort.
const CUTOFF: usize = 16;

/// `2 * floor(log2(n))` for `n > 0`.
#[inline]
fn depth_limit(n: usize) -> u32 {
    2 * n.ilog2()
}

/// `std::sort`.
pub(crate) fn sort<T: Copy>(v: &mut [T], less: &impl Fn(T, T) -> bool) {
    if v.is_empty() {
        return;
    }
    introsort(v, depth_limit(v.len()), less);
    insertion_sort(v, less);
}

/// `std::nth_element`.
pub(crate) fn select<T: Copy>(mut v: &mut [T], mut nth: usize, less: &impl Fn(T, T) -> bool) {
    if nth >= v.len() {
        return;
    }
    let mut depth = depth_limit(v.len());
    while v.len() > 3 {
        if depth == 0 {
            // Collect the nth + 1 smallest elements in a heap. Its root is the
            // largest of them.
            smallest_to_heap(v, nth + 1, less);
            v.swap(0, nth);
            return;
        }
        depth -= 1;
        let cut = split(v, less);
        if cut <= nth {
            v = &mut v[cut..];
            nth -= cut;
        } else {
            v = &mut v[..cut];
        }
    }
    insertion_sort(v, less);
}

/// Splits until every range has at most [`CUTOFF`] elements.
fn introsort<T: Copy>(mut v: &mut [T], mut depth: u32, less: &impl Fn(T, T) -> bool) {
    while v.len() > CUTOFF {
        if depth == 0 {
            heapsort(v, less);
            return;
        }
        depth -= 1;
        let cut = split(v, less);
        let (low, high) = v.split_at_mut(cut);
        introsort(high, depth, less);
        v = low;
    }
}

/// Moves the median of three to the front and partitions the rest around it.
/// Returns the start of the upper part, which is not 0.
///
/// The slice needs at least three elements.
#[inline(always)]
fn split<T: Copy>(v: &mut [T], less: &impl Fn(T, T) -> bool) -> usize {
    let (a, b, c) = (1, v.len() / 2, v.len() - 1);
    let median = if less(v[a], v[b]) {
        if less(v[b], v[c]) {
            b
        } else if less(v[a], v[c]) {
            c
        } else {
            a
        }
    } else if less(v[a], v[c]) {
        a
    } else if less(v[b], v[c]) {
        c
    } else {
        b
    };
    v.swap(0, median);

    // Of the three candidates, one that is not less than the pivot and one that is not
    // greater remain in the range. They stop the first pass of the inner loops, and the
    // exchanged elements all later ones, unless the order is inconsistent.
    let pivot = v[0];
    let mut low = 1;
    let mut high = v.len();
    loop {
        // SAFETY: `1 <= low < high <= v.len()` whenever an element is read.
        unsafe {
            while low < high && less(*v.get_unchecked(low), pivot) {
                low += 1;
            }
            high -= 1;
            while low < high && less(pivot, *v.get_unchecked(high)) {
                high -= 1;
            }
        }
        if low >= high {
            return low;
        }
        v.swap(low, high);
        low += 1;
    }
}

/// Stable insertion sort.
fn insertion_sort<T: Copy>(v: &mut [T], less: &impl Fn(T, T) -> bool) {
    for i in 1..v.len() {
        // SAFETY: `j <= i < v.len()`, and `j > 0` where the element before it is used.
        unsafe {
            let x = *v.get_unchecked(i);
            let mut j = i;
            while j > 0 && less(x, *v.get_unchecked(j - 1)) {
                *v.get_unchecked_mut(j) = *v.get_unchecked(j - 1);
                j -= 1;
            }
            *v.get_unchecked_mut(j) = x;
        }
    }
}

/// Puts `x` into the max-heap `heap`, whose element at `hole` is vacant while the
/// subtrees below it are heaps.
///
/// The hole first sinks to the bottom along the larger children, and `x` then
/// rises from there. That takes fewer comparisons than sifting `x` down, and it
/// orders ties differently.
fn fill_hole<T: Copy>(heap: &mut [T], mut hole: usize, x: T, less: &impl Fn(T, T) -> bool) {
    let top = hole;
    loop {
        let right = 2 * hole + 2;
        let child = if right < heap.len() {
            if less(heap[right], heap[right - 1]) {
                right - 1
            } else {
                right
            }
        } else if right == heap.len() {
            right - 1
        } else {
            break;
        };
        heap[hole] = heap[child];
        hole = child;
    }
    while hole > top {
        let parent = (hole - 1) / 2;
        if !less(heap[parent], x) {
            break;
        }
        heap[hole] = heap[parent];
        hole = parent;
    }
    heap[hole] = x;
}

/// Makes `v[..middle]` a max-heap of the `middle` smallest elements.
fn smallest_to_heap<T: Copy>(v: &mut [T], middle: usize, less: &impl Fn(T, T) -> bool) {
    let (heap, rest) = v.split_at_mut(middle);
    for parent in (0..middle / 2).rev() {
        let x = heap[parent];
        fill_hole(heap, parent, x, less);
    }
    for x in rest {
        if less(*x, heap[0]) {
            let y = core::mem::replace(x, heap[0]);
            fill_hole(heap, 0, y, less);
        }
    }
}

fn heapsort<T: Copy>(v: &mut [T], less: &impl Fn(T, T) -> bool) {
    let n = v.len();
    smallest_to_heap(v, n, less);
    for last in (1..n).rev() {
        let x = v[last];
        v[last] = v[0];
        fill_hole(&mut v[..last], 0, x, less);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(n: usize, modulus: u32) -> Vec<u32> {
        let mut x = 2463534242u32;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x % modulus
            })
            .collect()
    }

    #[test]
    fn sorts() {
        for n in (0..70).chain([500, 3000]) {
            for modulus in [1, 3, 50, u32::MAX] {
                let v = random(n, modulus);
                let mut expected = v.clone();
                expected.sort();
                let mut a = v.clone();
                sort(&mut a, &|x, y| x < y);
                assert_eq!(a, expected);
                let mut a = v.clone();
                heapsort(&mut a, &|x, y| x < y);
                assert_eq!(a, expected);
            }
        }
    }

    /// Another thread can change the keys of `argsort`.
    #[test]
    fn stays_in_bounds_without_an_order() {
        for n in [2, 3, 17, 40, 1000] {
            for modulus in [2, 3, 5] {
                let answers = core::cell::Cell::new(1u32);
                let less = |_, _| {
                    let mut x = answers.get();
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    answers.set(x);
                    !x.is_multiple_of(modulus)
                };
                let expected = Vec::from_iter(0..n);
                for always in [None, Some(true), Some(false)] {
                    let less = |a, b| always.unwrap_or_else(|| less(a, b));
                    let mut a = expected.clone();
                    sort(&mut a, &less);
                    a.sort();
                    assert_eq!(a, expected);
                    select(&mut a, n / 3, &less);
                    a.sort();
                    assert_eq!(a, expected);
                }
            }
        }
    }

    #[test]
    fn selects() {
        for n in [1, 2, 3, 4, 5, 17, 100, 1000] {
            for modulus in [1, 3, 50, u32::MAX] {
                let v = random(n, modulus);
                let mut sorted = v.clone();
                sorted.sort();
                for nth in (0..n).step_by(n / 50 + 1) {
                    let mut a = v.clone();
                    select(&mut a, nth, &|x, y| x < y);
                    assert_eq!(a[nth], sorted[nth]);
                    assert!(a[..nth].iter().all(|&x| x <= a[nth]));
                    assert!(a[nth..].iter().all(|&x| x >= a[nth]));
                    let mut a = v.clone();
                    smallest_to_heap(&mut a, nth + 1, &|x, y| x < y);
                    assert_eq!(a[0], sorted[nth]);
                    a.sort();
                    assert_eq!(a, sorted);
                }
            }
        }
    }
}
