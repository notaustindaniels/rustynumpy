//! Which algorithm sorts which dtype (the tables of `multiarray/arraytypes.c.src`,
//! `npysort/npysort_methods.cpp`, `common/npy_partition.h`, `common/npy_sort.c`), and the
//! rules for comparisons that fail (`OBJECT_compare`, `VOID_compare`).

use std::cmp::Ordering;

use rustynumpy_math::sorting as math;
use rustynumpy_math::sorting::string::{Bytes, Ucs4};
use rustynumpy_math::sorting::{SortKey, generic, string};

use crate::bail;
use crate::dtype::{DType, Field, TypeNum};
use crate::dtype_ops::{self, SortOrder};
use crate::error::{Error, Result};

/// Run `$body` with `$T` bound to the type whose order the elements of a dtype have.
macro_rules! with_sort_key {
    ($num:expr, $T:ident => $body:expr, _ => $other:expr) => {{
        use $crate::dtype::TypeNum as N;
        match $num {
            // Any byte is possible in memory, and all of them are ordered.
            N::Bool => {
                type $T = u8;
                $body
            }
            N::DateTime => {
                type $T = rustynumpy_math::sorting::Datetime;
                $body
            }
            N::TimeDelta => {
                type $T = rustynumpy_math::sorting::Timedelta;
                $body
            }
            N::CFloat => {
                type $T = $crate::element::c64;
                $body
            }
            N::CDouble | N::CLongDouble => {
                type $T = $crate::element::c128;
                $body
            }
            num => $crate::with_integer_type!(
                num,
                $T => $body,
                _ => $crate::with_float_type!(num, $T => $body, _ => $other)
            ),
        }
    }};
}
pub(super) use with_sort_key;

/// What to do with a lane.
#[derive(Clone, Copy)]
pub(super) enum Task<'a> {
    Sort {
        kind: math::SortKind,
        descending: bool,
    },
    /// Bring the elements at these positions into place. They are inside of the lane
    /// and in increasing order.
    Partition(&'a [usize]),
    /// The stable sorts of `np.lexsort`, which differ from others in the algorithm for
    /// `StringDType`.
    Lexsort,
}

impl Task<'_> {
    /// The task as a sort in ascending order; `None` for a partition.
    fn as_sort(self) -> Option<(math::SortKind, bool)> {
        match self {
            Task::Sort { kind, descending } => Some((kind, descending)),
            Task::Lexsort => Some((math::SortKind::Stable, false)),
            Task::Partition(_) => None,
        }
    }
}

/// `fn(data, n, task)`
type SortNumbers = unsafe fn(*mut u8, usize, Task) -> Result<()>;
/// `fn(data, idx, n, task)`
type ArgSortNumbers = unsafe fn(*const u8, *mut i64, usize, Task) -> Result<()>;

/// The sorts for one dtype.
pub(super) enum Kernel<'a> {
    Numbers(SortNumbers, ArgSortNumbers),
    Bytes(usize),
    Ucs4(usize),
    /// Everything that is sorted by comparing items one by one.
    Items(&'a DType),
}

impl<'a> Kernel<'a> {
    /// The sorts for elements of `dtype`, which has to be in native byte order unless it
    /// is structured.
    pub(super) fn new(dtype: &'a DType) -> Kernel<'a> {
        debug_assert!(!dtype.is_swapped());
        let size = dtype.itemsize();
        with_sort_key!(
            dtype.num(),
            T => Kernel::Numbers(sort_numbers::<T>, argsort_numbers::<T>),
            _ => match dtype.num() {
                TypeNum::String => Kernel::Bytes(size),
                TypeNum::Unicode => Kernel::Ucs4(size),
                _ => Kernel::Items(dtype),
            }
        )
    }

    /// Sort or partition `n` contiguous elements.
    ///
    /// The result says whether a comparison failed. The elements are sorted as far as
    /// NumPy sorts them in this case; none is lost.
    ///
    /// # Safety
    /// `data` must point to `n` initialised elements, aligned for the dtype, that nothing
    /// else uses. Items with references must be in private memory.
    pub(super) unsafe fn sort(&self, data: *mut u8, n: usize, task: Task) -> Result<()> {
        unsafe {
            match *self {
                Kernel::Numbers(sort, _) => sort(data, n, task),
                Kernel::Bytes(size) => sort_strings::<Bytes>(data, n, size, task),
                Kernel::Ucs4(size) => sort_strings::<Ucs4>(data, n, size, task),
                Kernel::Items(dtype) => {
                    let mut items = Items::new(dtype, task)?;
                    let size = dtype.itemsize();
                    let sorted = match task.as_sort() {
                        None => {
                            let cmp = &mut |a, b| Ok::<_, Error>(items.compare(a, b));
                            generic::quicksort(data, n, size, cmp)
                        }
                        Some((math::SortKind::Stable, _)) if dtype.num() == TypeNum::VString => {
                            let cmp = &mut |a, b| Ok::<_, Error>(items.compare(a, b));
                            generic::mergesort(data, n, size, cmp)
                        }
                        Some((kind, _)) => {
                            let cmp = &mut |a, b| Ok::<_, Error>(items.compare(a, b));
                            generic::sort(kind, data, n, size, cmp)
                        }
                    };
                    items.error.map_or(sorted, Err)
                }
            }
        }
    }

    /// The same for `n` indices into `data`, which must be valid.
    ///
    /// # Safety
    /// `data` must point to `n` initialised elements, aligned for the dtype, and `idx` to
    /// `n` indices that nothing else uses.
    pub(super) unsafe fn argsort(
        &self,
        data: *const u8,
        idx: *mut i64,
        n: usize,
        task: Task,
    ) -> Result<()> {
        unsafe {
            match *self {
                Kernel::Numbers(_, argsort) => argsort(data, idx, n, task),
                Kernel::Bytes(size) => argsort_strings::<Bytes>(data, idx, n, size, task),
                Kernel::Ucs4(size) => argsort_strings::<Ucs4>(data, idx, n, size, task),
                Kernel::Items(dtype) => {
                    // Nobody sees the indices if a comparison fails, so it can end here.
                    let order = order_for(dtype, task)?;
                    let cmp = &mut |a, b| order.compare(a, b);
                    let size = dtype.itemsize();
                    match task {
                        Task::Partition(_) => generic::aquicksort(data, idx, n, size, cmp),
                        Task::Lexsort => generic::atimsort(data, idx, n, size, cmp),
                        Task::Sort { kind: math::SortKind::Stable, .. }
                            if dtype.num() == TypeNum::VString =>
                        {
                            generic::amergesort(data, idx, n, size, cmp)
                        }
                        Task::Sort { kind, .. } => generic::argsort(kind, data, idx, n, size, cmp),
                    }
                }
            }
        }
    }
}

/// See [`Kernel::sort`].
unsafe fn sort_numbers<T: SortKey>(data: *mut u8, n: usize, task: Task) -> Result<()> {
    // SAFETY: the caller has aligned numbers for us alone, and no code outside of the
    // kernels runs before they are sorted.
    let v = unsafe { std::slice::from_raw_parts_mut(data.cast::<T>(), n) };
    match task {
        Task::Partition(kths) => math::partition(v, kths),
        Task::Sort { kind, descending } => math::sort_kernel::<T>(kind, descending)(v)?,
        Task::Lexsort => math::sort_kernel::<T>(math::SortKind::Stable, false)(v)?,
    }
    Ok(())
}

/// See [`Kernel::argsort`].
unsafe fn argsort_numbers<T: SortKey>(
    data: *const u8,
    idx: *mut i64,
    n: usize,
    task: Task,
) -> Result<()> {
    // SAFETY: as in `sort_numbers`; the indices are not part of the data.
    let (v, idx) = unsafe {
        (std::slice::from_raw_parts(data.cast::<T>(), n), std::slice::from_raw_parts_mut(idx, n))
    };
    match task {
        Task::Partition(kths) => math::argpartition(v, idx, kths),
        Task::Sort { kind, descending } => math::argsort_kernel::<T>(kind, descending)(v, idx)?,
        Task::Lexsort => math::argsort_kernel::<T>(math::SortKind::Stable, false)(v, idx)?,
    }
    Ok(())
}

unsafe fn sort_strings<C: string::Chars>(
    data: *mut u8,
    n: usize,
    size: usize,
    task: Task,
) -> Result<()> {
    unsafe {
        match task.as_sort() {
            Some((kind, descending)) => string::sort_kernel::<C>(kind)(data, n, size, descending)?,
            None => string::quicksort::<C>(data, n, size, false)?,
        }
    }
    Ok(())
}

unsafe fn argsort_strings<C: string::Chars>(
    data: *const u8,
    idx: *mut i64,
    n: usize,
    size: usize,
    task: Task,
) -> Result<()> {
    unsafe {
        match task.as_sort() {
            Some((kind, descending)) => {
                string::argsort_kernel::<C>(kind)(data, idx, n, size, descending)?
            }
            None => string::aquicksort::<C>(data, idx, n, size, false)?,
        }
    }
    Ok(())
}

/// The order of the elements for the task: some dtypes have one for sorting alone.
fn order_for<'a>(dtype: &'a DType, task: Task) -> Result<SortOrder<'a>> {
    match (task, dtype_ops::sort_loop_order(dtype)) {
        (Task::Sort { .. }, Some(order)) => Ok(order),
        _ => dtype_ops::require_order(dtype),
    }
}

/// Order of items while they are sorted in place.
///
/// NumPy cannot stop a sort in progress. After an error objects count as equal and the
/// sort goes on with all that can still be compared; the resulting order can be seen in the
/// array. No object is asked again.
struct Items<'a> {
    dtype: &'a DType,
    order: SortOrder<'a>,
    error: Option<Error>,
    /// The parts of an item that are not objects, each as a dtype of its own.
    rest: Vec<DType>,
}

impl<'a> Items<'a> {
    fn new(dtype: &'a DType, task: Task) -> Result<Items<'a>> {
        let order = order_for(dtype, task)?;
        Ok(Items { dtype, order, error: None, rest: vec![] })
    }

    /// # Safety
    /// Both pointers must hold initialised items.
    #[inline]
    unsafe fn compare(&mut self, a: *const u8, b: *const u8) -> Ordering {
        if self.error.is_none() {
            match unsafe { self.order.compare(a, b) } {
                Ok(order) => return order,
                Err(e) => {
                    self.error = Some(e);
                    parts(self.dtype, 0, self.dtype.itemsize(), &mut self.rest);
                }
            }
        }
        for part in &self.rest {
            // SAFETY: a part describes some of the memory of an item.
            let order = dtype_ops::sort_order(part).map(|o| unsafe { o.compare(a, b) });
            if let Some(Ok(order @ (Ordering::Less | Ordering::Greater))) = order {
                return order;
            }
        }
        Ordering::Equal
    }
}

/// Append the parts of `dtype` that are not objects, seen from an item of `size` bytes that
/// has the dtype at `offset`.
fn parts(dtype: &DType, offset: usize, size: usize, out: &mut Vec<DType>) {
    match dtype.fields() {
        _ if dtype.num() == TypeNum::Object => {}
        Some(fields) => fields.iter().for_each(|f| parts(&f.dtype, offset + f.offset, size, out)),
        None if dtype.itemsize() == size => out.push(dtype.clone()),
        None => {
            let field = Field { name: "f0".into(), title: None, dtype: dtype.clone(), offset };
            // SAFETY: the field was found inside of the item.
            out.push(unsafe { DType::struct_unchecked(vec![field], size, 1, false) });
        }
    }
}

/// Does NumPy look for errors after each lane? It does not for `StringDType`: all lanes are
/// sorted before the error is raised.
pub(super) fn stops_at_errors(dtype: &DType) -> bool {
    match (dtype.num(), dtype.fields()) {
        (TypeNum::Object | TypeNum::User, _) => true,
        (_, Some(fields)) => fields.iter().any(|f| stops_at_errors(&f.dtype)),
        _ => dtype.subarray_parts().is_some_and(|(base, _)| stops_at_errors(base)),
    }
}

/// Fails if `np.sort` or `np.argsort` (`missing` is the error of the one that asks) cannot
/// sort `dtype`.
pub(super) fn require_sort(dtype: &DType, descending: bool, missing: fn() -> Error) -> Result<()> {
    match dtype.num() {
        TypeNum::VString if descending => bail!(Runtime, "unsupported sort kind"),
        TypeNum::User if dtype_ops::sort_loop_order(dtype).is_some() => {
            if descending {
                bail!(Runtime, "unsupported sort kind")
            } else {
                Ok(())
            }
        }
        TypeNum::Object | TypeNum::Void | TypeNum::User => {
            dtype_ops::require_order(dtype)?;
            if descending { Err(missing()) } else { Ok(()) }
        }
        _ => Ok(()),
    }
}
