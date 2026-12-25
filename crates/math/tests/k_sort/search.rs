//! `np.searchsorted`.

use rustynumpy_math::sorting::*;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::Checker;

use crate::data::{build, combine, digest, item_size, typed};
use crate::string::{self, Chars};
use crate::{identity, seed_of, text, with_dtype};

/// Items spread out in memory with a step of `step` bytes, at an odd address.
struct Spread {
    memory: Vec<u8>,
    start: usize,
    step: isize,
}

impl Spread {
    fn new(items: &[u8], size: usize, step: isize) -> Self {
        let n = items.len() / size;
        let width = step.unsigned_abs();
        let start = 1 + if step < 0 { n.saturating_sub(1) * width } else { 0 };
        let mut memory = vec![0xAA; 1 + n.max(1) * width + size];
        for (i, item) in items.chunks_exact(size).enumerate() {
            let at = start.wrapping_add_signed(i as isize * step);
            memory[at..at + size].copy_from_slice(item);
        }
        Spread { memory, start, step }
    }
    fn ptr(&self) -> *const u8 {
        unsafe { self.memory.as_ptr().add(self.start) }
    }
    fn mut_ptr(&mut self) -> *mut u8 {
        unsafe { self.memory.as_mut_ptr().add(self.start) }
    }
    fn gather(&self, size: usize, n: usize) -> Vec<u8> {
        let at = |i: usize| self.start.wrapping_add_signed(i as isize * self.step);
        (0..n).flat_map(|i| self.memory[at(i)..at(i) + size].to_vec()).collect()
    }
}

/// One search, by default with contiguous arrays.
struct Query<'a> {
    side: Side,
    size: usize,
    arr: &'a [u8],
    keys: &'a [u8],
    sorter: Option<&'a [i64]>,
}

impl Query<'_> {
    /// Hash of the result, 0 if the sorter is bad. `steps` are the steps of the
    /// array, the keys, the sorter and the output.
    fn run(
        &self,
        steps: [isize; 4],
        search: &dyn Fn(
            Side,
            &Spread,
            usize,
            &Spread,
            usize,
            Option<&Spread>,
            *mut u8,
            isize,
        ) -> bool,
    ) -> u64 {
        let (n, m) = (self.arr.len() / self.size, self.keys.len() / self.size);
        let arr = Spread::new(self.arr, self.size, steps[0]);
        let keys = Spread::new(self.keys, self.size, steps[1]);
        let sorter = self.sorter.map(|s| Spread::new(crate::data::bytes_of(s), 8, steps[2]));
        let mut out = Spread::new(&vec![0xFF; 8 * m], 8, steps[3]);
        let step = out.step;
        if !search(self.side, &arr, n, &keys, m, sorter.as_ref(), out.mut_ptr(), step) {
            return 0;
        }
        digest(&out.gather(8, m))
    }
}

fn numbers<T: SortKey>(query: &Query, steps: [isize; 4]) -> u64 {
    query.run(steps, &|side, a, n, k, m, sorter, out, out_step| unsafe {
        match sorter {
            None => {
                searchsorted::<T>(side, a.ptr(), a.step, n, k.ptr(), k.step, m, out, out_step);
                true
            }
            Some(s) => argsearchsorted::<T>(
                side,
                a.ptr(),
                a.step,
                n,
                k.ptr(),
                k.step,
                m,
                s.ptr(),
                s.step,
                out,
                out_step,
            )
            .is_ok(),
        }
    })
}

fn strings<C: Chars>(query: &Query, steps: [isize; 4]) -> u64 {
    let size = query.size;
    query.run(steps, &|side, a, n, k, m, sorter, out, out_step| unsafe {
        match sorter {
            None => {
                string::searchsorted::<C>(
                    side,
                    size,
                    a.ptr(),
                    a.step,
                    n,
                    k.ptr(),
                    k.step,
                    m,
                    out,
                    out_step,
                );
                true
            }
            Some(s) => string::argsearchsorted::<C>(
                side,
                size,
                a.ptr(),
                a.step,
                n,
                k.ptr(),
                k.step,
                m,
                s.ptr(),
                s.step,
                out,
                out_step,
            )
            .is_ok(),
        }
    })
}

fn stable_order(dtype: &str, a: &[u8]) -> Vec<i64> {
    fn of_numbers<T: SortKey>(a: &[u8]) -> Vec<i64> {
        let v = typed::<T>(a);
        let mut idx = identity(v.len());
        atimsort(&v, &mut idx, false).unwrap();
        idx
    }
    fn of_strings<C: Chars>(a: &[u8], size: usize) -> Vec<i64> {
        let mut idx = identity(a.len() / size);
        let n = idx.len();
        unsafe { string::atimsort::<C>(a.as_ptr(), idx.as_mut_ptr(), n, size, false) }.unwrap();
        idx
    }
    with_dtype!(dtype, of_numbers::<_>(a), of_strings::<_>(a, item_size(dtype)))
}

#[test]
fn searches() {
    let mut check = Checker::new("searches");
    for record in golden_records!("k_sort_search") {
        let (dtype, pattern) = (text(&record, "dtype"), text(&record, "pattern"));
        let size = item_size(dtype);
        // input, sorted, unsorted, sorter, bad_sorter
        let mut found = [0u64; 5];
        for n in (0..70).chain([100, 127, 128, 129, 1000]) {
            let a = build(dtype, pattern, n, seed_of(dtype, pattern, n));
            let m = n % 23 + 3;
            let order = stable_order(dtype, &a);
            let take = |order: &[i64]| -> Vec<u8> {
                order.iter().flat_map(|&i| a[i as usize * size..][..size].to_vec()).collect()
            };
            let sorted = take(&order);
            let mut keys = build(dtype, pattern, m, seed_of(dtype, pattern, n) + 5);
            keys.extend_from_slice(&a[..m.min(n) * size]);
            keys.extend_from_slice(&sorted[..m.min(n) * size]);
            found[0] = combine(found[0], digest(&keys));
            for side in [Side::Left, Side::Right] {
                let mut search = |slot: usize, arr: &[u8], sorter: Option<&[i64]>| {
                    let query = Query { side, size, arr, keys: &keys, sorter };
                    let run = |steps| {
                        with_dtype!(dtype, numbers::<_>(&query, steps), strings::<_>(&query, steps))
                    };
                    let s = size as isize;
                    let result = run([s, s, 8, 8]);
                    let strided = run([-2 * s, 3 * s + 1, -16, 24]);
                    assert_eq!(result, strided, "{dtype} {pattern} {n}: steps matter");
                    found[slot] = combine(found[slot], result);
                };
                search(1, &sorted, None);
                search(2, &a, None);
                search(3, &a, Some(&order));
                if n > 0 {
                    for bad in [n as i64, -1] {
                        let mut sorter = order.clone();
                        sorter[n / 3] = bad;
                        search(4, &a, Some(&sorter));
                    }
                }
            }
        }
        for (name, found) in
            ["input", "sorted", "unsorted", "sorter", "bad_sorter"].iter().zip(found)
        {
            check.check(format!("{found:016x}") == text(&record, name), || {
                format!("{name}: {dtype} {pattern}")
            });
        }
    }
    check.finish();
}

/// The first item of the sorter is looked at even without keys.
#[test]
fn searches_without_keys() {
    let (arr, keys, bad) = ([1.0f64, 2.0], [0f64; 0], [5i64, 5]);
    let mut out = [7i64];
    unsafe {
        let (arr, keys) = (arr.as_ptr().cast(), keys.as_ptr().cast());
        let out = out.as_mut_ptr().cast();
        searchsorted::<f64>(Side::Left, arr, 8, 2, keys, 8, 0, out, 8);
        let result = argsearchsorted::<f64>(
            Side::Left,
            arr,
            8,
            2,
            keys,
            8,
            0,
            bad.as_ptr().cast(),
            8,
            out,
            8,
        );
        assert_eq!(result, Err(SorterOutOfRange));
        // An empty array needs no sorter.
        let one = [1.0f64];
        let result = argsearchsorted::<f64>(
            Side::Right,
            arr,
            8,
            0,
            one.as_ptr().cast(),
            8,
            1,
            bad.as_ptr().cast(),
            8,
            out,
            8,
        );
        assert_eq!(result, Ok(()));
    }
    assert_eq!(out, [0]);
}
