//! placeholder
use crate::error::{NoMemory, SortKind};
use crate::introsort::{heapsort, introsort};
use crate::key::SortKey;
use crate::select::{PivotStack, inexact, select};
use crate::seq::{Indices, Values, infallible};
use crate::timsort::{MergePolicy, timsort};

pub fn sort<T: SortKey>(v: &mut [T], kind: SortKind, descending: bool) -> Result<(), NoMemory> {
    unsafe {
        if descending { sort_impl::<T, true>(v.as_mut_ptr(), v.len(), kind) } else { sort_impl::<T, false>(v.as_mut_ptr(), v.len(), kind) }
    }
}

unsafe fn sort_impl<T: SortKey, const DESC: bool>(v: *mut T, n: usize, kind: SortKind) -> Result<(), NoMemory> {
    let mut s = Values::<T, DESC>::new(v);
    unsafe {
        match kind {
            SortKind::Quick => infallible(introsort::<_, false>(&mut s, n)),
            SortKind::Heap => infallible(heapsort(&mut s, 0, n)),
            SortKind::Stable => return timsort(&mut s, n, MergePolicy::Power).map_err(|_| NoMemory),
        }
    }
    Ok(())
}

pub fn argsort<T: SortKey>(v: &[T], perm: &mut [isize], kind: SortKind, descending: bool) -> Result<(), NoMemory> {
    assert_eq!(v.len(), perm.len());
    for (i, p) in perm.iter_mut().enumerate() { *p = i as isize; }
    unsafe {
        if descending { argsort_impl::<T, true>(v.as_ptr(), perm.as_mut_ptr(), v.len(), kind) } else { argsort_impl::<T, false>(v.as_ptr(), perm.as_mut_ptr(), v.len(), kind) }
    }
}

unsafe fn argsort_impl<T: SortKey, const DESC: bool>(v: *const T, p: *mut isize, n: usize, kind: SortKind) -> Result<(), NoMemory> {
    let mut s = Indices::<T, DESC>::new(p, v);
    unsafe {
        match kind {
            SortKind::Quick => infallible(introsort::<_, false>(&mut s, n)),
            SortKind::Heap => infallible(heapsort(&mut s, 0, n)),
            SortKind::Stable => return timsort(&mut s, n, MergePolicy::Power).map_err(|_| NoMemory),
        }
    }
    Ok(())
}

pub fn partition<T: SortKey>(v: &mut [T], kth: &[usize]) {
    let mut stack = PivotStack::new();
    let n = v.len();
    for &k in kth {
        assert!(k < n);
        unsafe { select(&mut Values::<T, false>::new(v.as_mut_ptr()), 0, n as isize, k as isize, Some(&mut stack), inexact(T::KIND)); }
    }
}

pub fn argpartition<T: SortKey>(v: &[T], perm: &mut [isize], kth: &[usize]) {
    assert_eq!(v.len(), perm.len());
    for (i, p) in perm.iter_mut().enumerate() { *p = i as isize; }
    let mut stack = PivotStack::new();
    let n = v.len();
    for &k in kth {
        assert!(k < n);
        unsafe { select(&mut Indices::<T, false>::new(perm.as_mut_ptr(), v.as_ptr()), 0, n as isize, k as isize, Some(&mut stack), inexact(T::KIND)); }
    }
}
