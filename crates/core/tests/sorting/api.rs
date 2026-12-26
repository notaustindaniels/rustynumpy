//! What a comparison with NumPy does not show: the forms of arguments, memory, and layouts on
//! which NumPy crashes.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rustynumpy_core::args::IntoNewShape;
use rustynumpy_core::create::array;
use rustynumpy_core::sorting::{
    PartitionOpts, SearchSide, SearchsortedOpts, SelectKind, SortKind, SortOpts, argpartition,
    argpartition_with, argsort, lexsort, partition, partition_with, searchsorted,
    searchsorted_with, sort, sort_with,
};
use rustynumpy_core::strings::vstring::{self, Element};
use rustynumpy_core::{Axis, DType, NdArray, Result, s};

thread_local!(static ALLOCATIONS: Cell<usize> = const { Cell::new(0) });

struct Counting;

// SAFETY: the system allocator does the work.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations<R>(f: impl FnOnce() -> R) -> (usize, R) {
    let before = ALLOCATIONS.get();
    let result = f();
    (ALLOCATIONS.get() - before, result)
}

fn ints(a: &NdArray) -> Vec<i64> {
    a.to_vec::<i64>().unwrap()
}

/// Small arrays need no memory but that of the result.
#[test]
fn small_arrays_do_not_allocate() -> Result<()> {
    let a = array([5.0, 3.0, 9.0, 1.0, 2.0, 8.0, 7.0, 0.0, 6.0, 4.0])?;
    let grid = a.reshape((2, 5))?;
    // The memory of small arrays is recycled.
    for _ in 0..2 {
        argsort(&a, -1)?;
        sort(&a, -1)?;
    }
    let (result, _) = allocations(|| NdArray::zeros(10, DType::I64));
    let (used, idx) = allocations(|| argsort(&a, -1));
    assert_eq!(ints(&idx?), [7, 3, 4, 1, 9, 0, 8, 6, 5, 2]);
    assert!(used <= result, "argsort: {used} allocations, the result needs {result}");
    let (copy, _) = allocations(|| a.copy());
    let (used, _) = allocations(|| sort(&a, -1));
    assert!(used <= copy, "sort: {used} allocations, the copy needs {copy}");
    let (used, _) = allocations(|| searchsorted(&a, &a));
    assert!(used <= result, "searchsorted: {used} allocations, the result needs {result}");
    for a in [&a, &grid] {
        let (used, sorted) = allocations(|| a.sort(-1));
        sorted?;
        assert_eq!(used, 0);
    }
    Ok(())
}

#[test]
fn forms_of_arguments() -> Result<()> {
    let a = array([4i64, 1, 3, 2, 0])?;
    let expected = ints(&partition(&a, [1i64, 3], -1)?);
    for p in [
        partition(&a, [3, 1], 0)?,
        partition(&a, vec![1usize, 3], -1)?,
        partition(&a, &array([1u8, 3])?, Axis::One(-1))?,
        partition(&a, array([-2, 1])?, None)?,
        partition_with(&a, [1, 3], -1, &PartitionOpts::default())?,
        partition_with(
            &a,
            [1, 3],
            -1,
            &PartitionOpts { kind: SelectKind::Introselect, ..Default::default() },
        )?,
    ] {
        assert_eq!(ints(&p), expected);
    }
    let idx = argpartition(&a, 2usize, -1)?;
    assert_eq!(ints(&argpartition_with(&a, 2, 0, &PartitionOpts::default())?), ints(&idx));
    for (key, place) in [(3.5, 4), (0.0, 0), (9.0, 5)] {
        assert_eq!(ints(&searchsorted(&sort(&a, -1)?, key)?), [place]);
    }
    let words = array(["ant", "bee", "cat"])?;
    assert_eq!(ints(&words.searchsorted("bee")?), [1]);
    let right = SearchsortedOpts { side: SearchSide::Right, ..Default::default() };
    assert_eq!(ints(&searchsorted_with(&words, vec!["bee", "a"], &right)?), [2, 0]);
    let sorter = Some(argsort(&a, -1)?);
    let opts = SearchsortedOpts { sorter, ..Default::default() };
    assert_eq!(ints(&a.searchsorted_with(&a, &opts)?), [4, 1, 3, 2, 0]);
    assert_eq!(searchsorted(&a, 1)?.ndim(), 0);
    Ok(())
}

#[test]
fn options() -> Result<()> {
    assert_eq!(SortKind::default(), SortKind::Quicksort);
    assert_eq!("merge".parse::<SortKind>()?, SortKind::Mergesort);
    assert_eq!("right".parse::<SearchSide>()?, SearchSide::Right);
    // The method sorts every view of the memory.
    let a = array([[3, 1, 2], [9, 7, 8]])?;
    let opts = SortOpts { descending: Some(true), stable: Some(false), ..Default::default() };
    a.i(1)?.sort_with(0, &opts)?;
    assert_eq!(ints(&a), [3, 1, 2, 9, 8, 7]);
    a.t().sort(0)?;
    assert_eq!(ints(&a), [1, 2, 3, 7, 8, 9]);
    Ok(())
}

/// Lanes with a step of zero are sorted, too, as far as that is possible.
#[test]
fn repeated_memory() -> Result<()> {
    let row = array([3i64, 1, 2])?;
    let rows = row.broadcast_to((4, 3))?;
    assert_eq!(ints(&sort(&rows, 1)?), [1, 2, 3].repeat(4));
    assert_eq!(ints(&argsort(&rows, 0)?.i(s![.., 0])?), [0, 1, 2, 3]);
    assert_eq!(ints(&row), [3, 1, 2]);
    Ok(())
}

fn strings(words: &[&str], shape: impl IntoNewShape) -> Result<NdArray> {
    let a = NdArray::zeros(words.len(), DType::VSTRING)?;
    for (i, word) in words.iter().enumerate() {
        // SAFETY: an element of the array.
        unsafe { Element::new(Some(word)).store(a.ptr_at(&[i])?) };
    }
    a.reshape(shape)
}

fn texts(a: &NdArray) -> Vec<String> {
    let a = a.ravel().unwrap();
    // SAFETY: the elements exist.
    let text = |i| unsafe { vstring::get(a.ptr_at(&[i]).unwrap()).unwrap() }.to_owned();
    (0..a.size()).map(text).collect()
}

/// Sorting moves long strings to other places and copies none of them.
#[test]
fn strings_are_moved() -> Result<()> {
    let words: Vec<String> =
        (0..60).map(|i| format!("{:02} is a rather long text", i * 7 % 60)).collect();
    let words: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    let mut sorted = words.clone();
    sorted.sort();
    let odd: Vec<&str> = words.iter().skip(1).step_by(2).copied().collect();
    let mut expected = vec![""; 60];
    for (i, w) in sorted.iter().filter(|w| odd.contains(w)).enumerate() {
        expected[2 * i + 1] = w;
    }
    words.iter().enumerate().step_by(2).for_each(|(i, w)| expected[i] = w);
    for kind in [SortKind::Quicksort, SortKind::Stable] {
        let opts = SortOpts { kind: Some(kind), ..Default::default() };
        let a = strings(&words, 60)?;
        let (used, result) = allocations(|| a.sort_with(-1, &opts));
        result?;
        assert_eq!(texts(&a), sorted);
        assert!(used < 5, "{used} allocations");
        let a = strings(&words, (30, 2))?;
        let (used, result) = allocations(|| a.i(s![.., 1])?.sort_with(-1, &opts));
        result?;
        assert_eq!(texts(&a), expected);
        assert!(used < 7, "{used} allocations");
        let (used, idx) = allocations(|| a.argsort_with(0, &opts));
        assert_eq!(ints(&idx?.i(s![.., 1])?), (0..30).collect::<Vec<_>>());
        assert!(used < 10, "{used} allocations");
        assert_eq!(texts(&a), expected);
    }
    let a = strings(&words, 60)?;
    a.partition(30, 0)?;
    assert_eq!(texts(&a), sorted);
    Ok(())
}

/// NumPy crashes if it has to copy strings of variable length to compare them.
#[test]
fn lexsort_of_scattered_strings() -> Result<()> {
    let words = ["pear", "", "a word of more than fifteen characters", "apple", "fig", "apple"];
    let a = strings(&words, words.len())?;
    let expected = ints(&lexsort(&[&a], -1)?);
    assert_eq!(expected, [1, 2, 3, 5, 4, 0]);
    let grid = NdArray::zeros((6, 2), a.dtype())?;
    for column in [0, 1] {
        grid.i(s![.., column])?.assign(&a)?;
        assert_eq!(ints(&lexsort(&[grid.i(s![.., column])?], -1)?), expected);
    }
    let both = lexsort(&[&grid, &grid], 0)?;
    assert_eq!(ints(&both.i(s![.., 1])?), expected);
    Ok(())
}

/// A stable sort of dates of all byte orders gives the order of the integers behind them.
#[test]
fn dates_are_integers() -> Result<()> {
    let ticks = array([5i64, i64::MIN, -3, 300, 5, 0])?;
    let dates = ticks.view_dtype("M8[D]")?;
    assert_eq!(ints(&sort(&dates, -1)?.view_dtype("i8")?)[..5], [-3, 0, 5, 5, 300]);
    assert_eq!(ints(&argsort(&dates, -1)?)[5], 1);
    let opts = SortOpts { descending: Some(true), ..Default::default() };
    let down = sort_with(&dates, -1, &opts)?.view_dtype("i8")?;
    assert_eq!(ints(&down), [300, 5, 5, 0, -3, i64::MIN]);
    Ok(())
}
