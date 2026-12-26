//! A map that only grows (`npy_hashtable.c`).

use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering};

/// A key of a [`OnceMap`].
pub trait Key: Eq + Send + Sync {
    /// A number in which most keys differ. It need not be spread evenly.
    fn digest(&self) -> u64;
}

impl Key for u128 {
    #[inline]
    fn digest(&self) -> u64 {
        *self as u64 ^ (*self >> 64) as u64
    }
}

/// A map whose entries are neither changed nor removed (`PyArrayIdentityHash`).
/// Ufuncs remember in it which method belongs to the dtypes of a call.
///
/// Any number of threads can use it at once, and readers never wait: entries are
/// immutable, linked into their bucket with one atomic operation, and live as
/// long as the map. The number of buckets is fixed, which is good for hundreds of
/// entries.
pub struct OnceMap<K: Key, V: Send + Sync> {
    buckets: OnceLock<Buckets<K, V>>,
}

type Buckets<K, V> = Box<[AtomicPtr<Entry<K, V>>; BUCKETS]>;

const BUCKETS: usize = 64;

struct Entry<K, V> {
    key: K,
    value: V,
    next: *mut Entry<K, V>,
}

#[inline]
fn bucket(key: &impl Key) -> usize {
    // Fibonacci hashing: the multiplier spreads all bits to the top ones.
    (key.digest().wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - BUCKETS.trailing_zeros())) as usize
}

impl<K: Key, V: Send + Sync> OnceMap<K, V> {
    /// The value of a key (`PyArrayIdentityHash_GetItem`).
    #[inline]
    pub fn get(&self, key: &K) -> Option<&V> {
        let first = self.buckets.get()?[bucket(key)].load(Ordering::Acquire);
        // SAFETY: the start of a bucket.
        unsafe { self.find(first, ptr::null(), key) }
    }

    /// The value of a key, which becomes `value` if it has none yet
    /// (`PyArrayIdentityHash_SetItemDefault`). If several threads add the same
    /// key at once, all of them get the value of the first.
    pub fn get_or_insert(&self, key: K, value: V) -> &V {
        let buckets = self
            .buckets
            .get_or_init(|| Box::new([const { AtomicPtr::new(ptr::null_mut()) }; BUCKETS]));
        let head = &buckets[bucket(&key)];
        let mut next = head.load(Ordering::Acquire);
        // SAFETY: the start of a bucket.
        if let Some(found) = unsafe { self.find(next, ptr::null(), &key) } {
            return found;
        }
        let entry = Box::into_raw(Box::new(Entry { key, value, next }));
        // SAFETY: the entry stays invisible to others until the exchange works, and
        // is then left alone until the map is dropped.
        unsafe {
            while let Err(newer) =
                head.compare_exchange(next, entry, Ordering::AcqRel, Ordering::Acquire)
            {
                // Others were faster. They may have added the same key.
                if let Some(found) = self.find(newer, next, &(*entry).key) {
                    drop(Box::from_raw(entry));
                    return found;
                }
                next = newer;
                (*entry).next = next;
            }
            &(*entry).value
        }
    }

    /// Searches a list from `entry` on, up to but without `end`.
    ///
    /// # Safety
    /// `entry` must be an entry of this map or null, and `end` one that comes later
    /// in the same list, or null.
    #[inline]
    unsafe fn find(
        &self,
        mut entry: *const Entry<K, V>,
        end: *const Entry<K, V>,
        key: &K,
    ) -> Option<&V> {
        while entry != end {
            // SAFETY: entries are only freed with the map, and not changed after they
            // were published. Every list ends with a null pointer.
            let current = unsafe { &*entry };
            if current.key == *key {
                return Some(&current.value);
            }
            entry = current.next;
        }
        None
    }
}

impl<K: Key, V: Send + Sync> Default for OnceMap<K, V> {
    fn default() -> Self {
        OnceMap {
            buckets: OnceLock::new(),
        }
    }
}

impl<K: Key, V: Send + Sync> Drop for OnceMap<K, V> {
    fn drop(&mut self) {
        let Some(buckets) = self.buckets.get_mut() else {
            return;
        };
        for head in buckets.iter_mut() {
            let mut entry = *head.get_mut();
            while !entry.is_null() {
                // SAFETY: every entry was made by `Box::into_raw`, and is in one list.
                entry = unsafe { Box::from_raw(entry) }.next;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn the_first_value_stays() {
        const KEYS: u128 = 1000;
        const THREADS: usize = 4;
        let map = OnceMap::<u128, Arc<usize>>::default();
        assert_eq!(map.get(&0), None);
        let start = Barrier::new(THREADS);
        let results: Vec<Vec<_>> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..THREADS)
                .map(|value| {
                    let (map, start) = (&map, &start);
                    scope.spawn(move || {
                        start.wait();
                        (0..KEYS)
                            .map(|key| map.get_or_insert(key, Arc::new(value)).clone())
                            .collect()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect()
        });
        let values: Vec<_> = (0..KEYS)
            .map(|key| map.get(&key).unwrap().clone())
            .collect();
        for (key, value) in values.iter().enumerate() {
            assert!(results.iter().all(|all| Arc::ptr_eq(&all[key], value)));
        }
        assert_eq!(map.get(&KEYS), None);
        assert_eq!(**map.get_or_insert(KEYS, Arc::new(7)), 7);
        drop((map, results));
        // Everything else was dropped, also the values that came too late.
        assert!(values.iter().all(|value| Arc::strong_count(value) == 1));
    }

    #[test]
    fn keys_in_the_same_bucket() {
        #[derive(PartialEq, Eq)]
        struct Same(u32);
        impl Key for Same {
            fn digest(&self) -> u64 {
                1
            }
        }
        let map = OnceMap::default();
        for key in 0..20 {
            assert_eq!(*map.get_or_insert(Same(key), key * 2), key * 2);
            assert_eq!(*map.get_or_insert(Same(key), 99), key * 2);
        }
        assert!((0..20).all(|key| map.get(&Same(key)) == Some(&(key * 2))));
        assert_eq!(map.get(&Same(20)), None);
    }
}
