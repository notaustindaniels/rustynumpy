//! A list that can grow while others read it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

/// Items are never moved, exchanged or removed, so that references to them stay valid for as
/// long as the list lives, and reading needs no lock.
///
/// This is what registries of things that may be added at any time, but never go away, are made
/// of: user-defined dtypes and the loops of ufuncs.
pub(crate) struct AppendOnly<T> {
    /// Segment `i` has room for `FIRST << i` items.
    segments: [OnceLock<Box<[OnceLock<T>]>>; SEGMENTS],
    len: AtomicUsize,
    /// Held while an item is added.
    growing: Mutex<()>,
}

const FIRST: usize = 8;

/// Enough for four billion items.
const SEGMENTS: usize = 29;

/// The segment of an item, and its place there.
#[inline]
const fn locate(index: usize) -> (usize, usize) {
    let shifted = index + FIRST;
    let segment = (shifted.ilog2() - FIRST.ilog2()) as usize;
    (segment, shifted - (FIRST << segment))
}

impl<T> AppendOnly<T> {
    pub const fn new() -> AppendOnly<T> {
        AppendOnly {
            segments: [const { OnceLock::new() }; SEGMENTS],
            len: AtomicUsize::new(0),
            growing: Mutex::new(()),
        }
    }

    pub fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        let (segment, place) = locate(index);
        self.segments.get(segment)?.get()?[place].get()
    }

    /// Adds an item, made by a function that is told the index it will have, and returns that.
    /// The function must not add items to the same list.
    pub fn push_with(&self, make: impl FnOnce(usize) -> T) -> usize {
        let _guard = self.growing.lock().unwrap_or_else(PoisonError::into_inner);
        let index = self.len.load(Ordering::Relaxed);
        let (segment, place) = locate(index);
        let segment = self.segments[segment]
            .get_or_init(|| (0..FIRST << segment).map(|_| OnceLock::new()).collect());
        let is_new = segment[place].set(make(index)).is_ok();
        debug_assert!(is_new, "places after the end are empty");
        self.len.store(index + 1, Ordering::Release);
        index
    }

    pub fn push(&self, item: T) -> usize {
        self.push_with(|_| item)
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        (0..self.len()).map_while(|index| self.get(index))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        let segments = self.segments.iter_mut().filter_map(OnceLock::get_mut);
        segments.flat_map(|segment| segment.iter_mut().filter_map(OnceLock::get_mut))
    }
}

impl<T> Default for AppendOnly<T> {
    fn default() -> Self {
        AppendOnly::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_follow_each_other() {
        let mut expected = (0, 0);
        for index in 0..10_000 {
            assert_eq!(locate(index), expected);
            expected.1 += 1;
            if expected.1 == FIRST << expected.0 {
                expected = (expected.0 + 1, 0);
            }
        }
    }

    #[test]
    fn items_stay_where_they_are() {
        let mut list = AppendOnly::new();
        assert!(list.get(0).is_none() && list.iter().next().is_none());
        assert_eq!(list.push("first".to_string()), 0);
        let first = list.get(0).unwrap();
        for i in 1..1000 {
            assert_eq!(list.push_with(|index| index.to_string()), i);
        }
        assert_eq!(first, "first");
        assert!(std::ptr::eq(first, list.get(0).unwrap()));
        assert_eq!((list.len(), list.get(1000)), (1000, None));
        assert!(
            list.iter()
                .skip(1)
                .enumerate()
                .all(|(i, item)| *item == (i + 1).to_string())
        );

        list.iter_mut().for_each(|item| item.push('!'));
        assert_eq!(list.get(999).unwrap(), "999!");
        assert_eq!(list.iter_mut().count(), 1000);
    }

    #[test]
    fn can_be_read_while_it_grows() {
        let list = &AppendOnly::new();
        std::thread::scope(|scope| {
            for thread in 0..3 {
                scope.spawn(move || {
                    for i in 0..500 {
                        let index = list.push((thread, i));
                        assert_eq!(list.get(index), Some(&(thread, i)));
                    }
                });
            }
            scope.spawn(|| {
                let mut seen = 0;
                while seen < 1500 {
                    let count = list.iter().count();
                    assert!(count >= seen);
                    seen = count;
                }
            });
        });
        for thread in 0..3 {
            let own = list.iter().filter(|item| item.0 == thread);
            assert!(own.map(|item| item.1).eq(0..500));
        }
    }
}
