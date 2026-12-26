//! Sorting and searching (`PyArray_Sort`, `PyArray_ArgSort`, `PyArray_Partition`, `PyArray_LexSort`
//! and `PyArray_SearchSorted` of `multiarray/item_selection.c`, the methods in `multiarray/methods.c`,
//! the functions in `_core/fromnumeric.py`, and `sort_complex` of `lib/_function_base_impl.py`).
//!
//! The sort functions return a sorted copy, the method [`NdArray::sort`] sorts in place. All of
//! them take the axis as an argument, which is -1 by default in NumPy.
//!
//! NaN and NaT come last in ascending and in descending order. Complex numbers are ordered by
//! their real parts, then by their imaginary parts.

mod kernel;
mod lanes;
mod lexsort;
mod search;

use std::str::FromStr;

use rustynumpy_math::sorting::{self as math, OutOfMemory};
use smallvec::SmallVec;

pub use lexsort::lexsort;
pub use search::{SearchSide, SearchsortedOpts, searchsorted, searchsorted_with};

use crate::args::{Axis, Order};
use crate::array::NdArray;
use crate::create::{IntoArray, asarray};
use crate::dtype::{DType, Field, TypeNum};
use crate::error::{Error, Result};
use crate::{bail, dtype_ops, err, pytext};
use kernel::{Task, require_sort};
use lanes::{argsort_lanes, sort_lanes};

impl From<OutOfMemory> for Error {
    fn from(_: OutOfMemory) -> Error {
        err!(Memory, "")
    }
}

/// `repr` of a `str`, for messages.
fn python_repr(text: &str) -> String {
    pytext::repr_str(&text.chars().map(u32::from).collect::<Vec<_>>())
}

// --------------------------------------------------------------------- //
// Options
// --------------------------------------------------------------------- //

/// Sorting algorithm (`kind=`).
///
/// Only the first letter counts when it is parsed: `"q"`, `"heap"` and `"MERGE"` are valid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SortKind {
    /// `"quicksort"`: introsort, or something faster that gives the same result. Not stable.
    #[default]
    Quicksort,
    /// `"heapsort"`: the same as `"quicksort"` since NumPy 2.5.
    Heapsort,
    /// `"mergesort"`: the same as `"stable"`.
    Mergesort,
    /// `"stable"`: equal elements keep their order. Timsort, or radix sort for integers of at
    /// most 16 bits.
    Stable,
}

impl FromStr for SortKind {
    type Err = Error;
    fn from_str(s: &str) -> Result<SortKind> {
        Ok(match s.as_bytes().first() {
            Some(b'q' | b'Q') => SortKind::Quicksort,
            Some(b'h' | b'H') => SortKind::Heapsort,
            Some(b'm' | b'M') => SortKind::Mergesort,
            Some(b's' | b'S') => SortKind::Stable,
            _ => bail!(
                Value,
                "sort kind must be one of 'quick', 'heap', or 'stable' (got {})",
                python_repr(s)
            ),
        })
    }
}

/// Selection algorithm (`kind=` of `np.partition`). There is only one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SelectKind {
    /// `"introselect"`
    #[default]
    Introselect,
}

impl FromStr for SelectKind {
    type Err = Error;
    fn from_str(s: &str) -> Result<SelectKind> {
        match s {
            "introselect" => Ok(SelectKind::Introselect),
            _ => bail!(Value, "select kind must be 'introselect' (got {})", python_repr(s)),
        }
    }
}

/// Options of [`sort_with`] and [`argsort_with`].
#[derive(Clone, Debug, Default)]
pub struct SortOpts {
    /// Cannot be combined with `stable` and `descending`.
    pub kind: Option<SortKind>,
    /// Names of the fields of a structured array in the order in which they are compared.
    /// Fields that are not mentioned decide ties, in the order of the dtype.
    pub order: Option<Vec<String>>,
    /// Whether equal elements have to keep their order.
    pub stable: Option<bool>,
    /// Largest elements first, but NaN and NaT still last. Not available for objects,
    /// structured arrays and `StringDType`.
    pub descending: Option<bool>,
    #[doc(hidden)]
    pub __more: (),
}

impl SortOpts {
    fn task(&self) -> Result<(math::SortKind, bool)> {
        if self.kind.is_some() && (self.stable.is_some() || self.descending.is_some()) {
            bail!(
                Value,
                "`kind` and keyword parameters can't be provided at the same time. \
                 Use only one of them."
            );
        }
        let kind = match self.kind {
            Some(SortKind::Mergesort | SortKind::Stable) => math::SortKind::Stable,
            None if self.stable == Some(true) => math::SortKind::Stable,
            _ => math::SortKind::Quick,
        };
        Ok((kind, self.descending == Some(true)))
    }
}

/// Options of [`partition_with`] and [`argpartition_with`].
#[derive(Clone, Debug, Default)]
pub struct PartitionOpts {
    /// The algorithm.
    pub kind: SelectKind,
    /// See [`SortOpts::order`].
    pub order: Option<Vec<String>>,
    #[doc(hidden)]
    pub __more: (),
}

/// The dtype with its fields in the order in which they are to be compared.
fn compared_dtype(dtype: &DType, order: Option<&[String]>) -> Result<DType> {
    let Some(names) = order else { return Ok(dtype.clone()) };
    let Some(fields) = dtype.fields() else {
        bail!(Value, "Cannot specify order when the array has no fields.");
    };
    let mut rest: Vec<&Field> = fields.iter().collect();
    let mut sorted: Vec<Field> = Vec::with_capacity(fields.len());
    for name in names {
        match rest.iter().position(|f| f.name == *name) {
            Some(i) => sorted.push(rest.remove(i).clone()),
            None if sorted.iter().any(|f| f.name == *name) => {
                bail!(Value, "duplicate field name: {name}")
            }
            None => bail!(Value, "unknown field name: {name}"),
        }
    }
    sorted.extend(rest.into_iter().cloned());
    // SAFETY: the same fields as before.
    Ok(unsafe { DType::struct_unchecked(sorted, dtype.itemsize(), dtype.alignment(), false) })
}

// --------------------------------------------------------------------- //
// Methods
// --------------------------------------------------------------------- //

impl NdArray {
    /// Sort the array in place along an axis: `a.sort(axis)`.
    ///
    /// ```
    /// use rustynumpy_core::create::array;
    /// let a = array([[3, 1], [0, 2]])?;
    /// a.sort(-1)?;
    /// assert_eq!(a.to_vec::<i64>()?, [1, 3, 0, 2]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn sort(&self, axis: impl Into<Axis>) -> Result<()> {
        self.sort_with(axis, &SortOpts::default())
    }

    /// `a.sort(axis, kind, order, stable=stable, descending=descending)`
    ///
    /// If objects cannot be compared, the array keeps all its elements in some order.
    pub fn sort_with(&self, axis: impl Into<Axis>, opts: &SortOpts) -> Result<()> {
        let axis = integer(axis.into())?;
        let (kind, descending) = opts.task()?;
        let order = compared_dtype(self.dtype(), opts.order.as_deref())?;
        let axis = axis.single(self.ndim())?;
        self.require_writeable("sort array")?;
        require_sort(&order, descending, dtype_ops::no_sort_function)?;
        sort_lanes(self, axis, &order, Task::Sort { kind, descending })
    }

    /// Indices that would sort the array along an axis: `a.argsort(axis)`. Without an axis
    /// they refer to the flattened array.
    pub fn argsort(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.argsort_with(axis, &SortOpts::default())
    }

    /// `a.argsort(axis, kind, order, stable=stable, descending=descending)`
    pub fn argsort_with(&self, axis: impl Into<Axis>, opts: &SortOpts) -> Result<NdArray> {
        let axis = integer_or_none(axis.into())?;
        let (kind, descending) = opts.task()?;
        let order = compared_dtype(self.dtype(), opts.order.as_deref())?;
        require_sort(&order, descending, dtype_ops::no_argsort_function)?;
        let (a, axis) = self.check_axis(&axis)?;
        argsort_lanes(&a, axis, &order, Task::Sort { kind, descending })
    }

    /// Rearrange the array in place so that the element that belongs at position `kth` of the
    /// sorted array is there, with no larger ones before and no smaller ones after it:
    /// `a.partition(kth, axis)`. `kth` can be a list of positions.
    pub fn partition(&self, kth: impl IntoArray, axis: impl Into<Axis>) -> Result<()> {
        self.partition_with(kth, axis, &PartitionOpts::default())
    }

    /// `a.partition(kth, axis, kind, order)`
    pub fn partition_with(
        &self,
        kth: impl IntoArray,
        axis: impl Into<Axis>,
        opts: &PartitionOpts,
    ) -> Result<()> {
        let axis = integer(axis.into())?;
        let SelectKind::Introselect = opts.kind;
        let order = compared_dtype(self.dtype(), opts.order.as_deref())?;
        let kth = positions(kth)?;
        let axis = axis.single(self.ndim())?;
        self.require_writeable("partition array")?;
        dtype_ops::require_order(&order)?;
        let kths = Positions::new(&kth, self, axis)?;
        sort_lanes(self, axis, &order, Task::Partition(&kths.0))
    }

    /// Indices that would partition the array along an axis, or the flattened array:
    /// `a.argpartition(kth, axis)`
    pub fn argpartition(&self, kth: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
        self.argpartition_with(kth, axis, &PartitionOpts::default())
    }

    /// `a.argpartition(kth, axis, kind, order)`
    pub fn argpartition_with(
        &self,
        kth: impl IntoArray,
        axis: impl Into<Axis>,
        opts: &PartitionOpts,
    ) -> Result<NdArray> {
        let axis = integer_or_none(axis.into())?;
        let SelectKind::Introselect = opts.kind;
        let order = compared_dtype(self.dtype(), opts.order.as_deref())?;
        let kth = positions(kth)?;
        dtype_ops::require_order(&order)?;
        let (a, axis) = self.check_axis(&axis)?;
        let kths = Positions::new(&kth, &a, axis)?;
        argsort_lanes(&a, axis, &order, Task::Partition(&kths.0))
    }

    /// The array and axis that functions with `axis=None` work on (`PyArray_CheckAxis`): no
    /// axis, or no dimensions, stand for the flattened array.
    fn check_axis(&self, axis: &Axis) -> Result<(NdArray, usize)> {
        let a = if self.ndim() == 0 || (axis.is_none() && self.ndim() != 1) {
            self.ravel()?
        } else {
            self.clone()
        };
        let axis = if axis.is_none() { 0 } else { axis.single(a.ndim())? };
        Ok((a, axis))
    }
}

/// Fails unless `axis` is an integer.
fn integer(axis: Axis) -> Result<Axis> {
    if !matches!(axis, Axis::One(_)) {
        axis.single(0)?;
    }
    Ok(axis)
}

fn integer_or_none(axis: Axis) -> Result<Axis> {
    if axis.is_none() { Ok(axis) } else { integer(axis) }
}

// --------------------------------------------------------------------- //
// Positions for partitions
// --------------------------------------------------------------------- //

fn positions(kth: impl IntoArray) -> Result<NdArray> {
    let kth = asarray(kth)?;
    if kth.ndim() > 1 {
        bail!(Value, "object too deep for desired array");
    }
    Ok(kth)
}

/// Positions inside of an axis, in increasing order (`partition_prep_kth_array`).
struct Positions(SmallVec<[usize; 4]>);

impl Positions {
    fn new(kth: &NdArray, a: &NdArray, axis: usize) -> Result<Positions> {
        if kth.dtype().num().is_bool() {
            bail!(Value, "Booleans unacceptable as partition index");
        }
        if !kth.dtype().num().is_integer() {
            bail!(Type, "Partition index must be integer");
        }
        let n = a.shape()[axis] as i64;
        let mut out = SmallVec::with_capacity(kth.size());
        for mut k in kth.astype(DType::I64)?.to_vec::<i64>()? {
            if k < 0 {
                k += n;
            }
            if a.size() == 0 {
                // Nobody is going to look at them.
                continue;
            }
            if k < 0 || k >= n {
                bail!(Value, "kth(={k}) out of bounds ({n})");
            }
            out.push(k as usize);
        }
        out.sort_unstable();
        Ok(Positions(out))
    }
}

// --------------------------------------------------------------------- //
// Functions
// --------------------------------------------------------------------- //

/// The array to sort in place for a function that returns a sorted copy, and the axis.
fn sorted_copy(a: &NdArray, axis: Axis) -> Result<(NdArray, Axis)> {
    Ok(match axis {
        Axis::None => (a.flatten()?, Axis::One(-1)),
        axis => (a.copy_order(Order::K)?, axis),
    })
}

/// Sorted copy of an array along an axis: `np.sort(a, axis)`. Without an axis the array is
/// flattened first.
///
/// ```
/// use rustynumpy_core::{create::array, sorting::sort};
/// let a = array([[3, 1], [0, 2]])?;
/// assert_eq!(sort(&a, -1)?.to_vec::<i64>()?, [1, 3, 0, 2]);
/// assert_eq!(sort(&a, None)?.to_vec::<i64>()?, [0, 1, 2, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn sort(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    sort_with(a, axis, &SortOpts::default())
}

/// `np.sort(a, axis, kind, order, stable=stable, descending=descending)`
///
/// ```
/// use rustynumpy_core::{create::array, sorting::{SortOpts, sort_with}};
/// let a = array([2.0, f64::NAN, 7.0])?;
/// let opts = SortOpts { descending: Some(true), ..Default::default() };
/// assert_eq!(sort_with(&a, -1, &opts)?.to_vec::<f64>()?[..2], [7.0, 2.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn sort_with(a: &NdArray, axis: impl Into<Axis>, opts: &SortOpts) -> Result<NdArray> {
    let (out, axis) = sorted_copy(a, axis.into())?;
    out.sort_with(axis, opts)?;
    Ok(out)
}

/// Indices that would sort an array: `np.argsort(a, axis)`; see [`NdArray::argsort`].
///
/// ```
/// use rustynumpy_core::{create::array, sorting::argsort};
/// assert_eq!(argsort(&array(["c", "a", "b"])?, -1)?.to_vec::<i64>()?, [1, 2, 0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn argsort(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    a.argsort(axis)
}

/// `np.argsort(a, axis, kind, order, stable=stable, descending=descending)`
pub fn argsort_with(a: &NdArray, axis: impl Into<Axis>, opts: &SortOpts) -> Result<NdArray> {
    a.argsort_with(axis, opts)
}

/// Partitioned copy of an array: `np.partition(a, kth, axis)`; see [`NdArray::partition`].
/// Without an axis the array is flattened first.
///
/// ```
/// use rustynumpy_core::{create::array, sorting::partition};
/// let smallest = partition(&array([7, 1, 5, 2, 9])?, 1, -1)?;
/// assert_eq!(smallest.to_vec::<i64>()?[..2], [1, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn partition(a: &NdArray, kth: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    partition_with(a, kth, axis, &PartitionOpts::default())
}

/// `np.partition(a, kth, axis, kind, order)`
pub fn partition_with(
    a: &NdArray,
    kth: impl IntoArray,
    axis: impl Into<Axis>,
    opts: &PartitionOpts,
) -> Result<NdArray> {
    let (out, axis) = sorted_copy(a, axis.into())?;
    out.partition_with(kth, axis, opts)?;
    Ok(out)
}

/// Indices that would partition an array: `np.argpartition(a, kth, axis)`; see
/// [`NdArray::argpartition`].
pub fn argpartition(a: &NdArray, kth: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    a.argpartition(kth, axis)
}

/// `np.argpartition(a, kth, axis, kind, order)`
pub fn argpartition_with(
    a: &NdArray,
    kth: impl IntoArray,
    axis: impl Into<Axis>,
    opts: &PartitionOpts,
) -> Result<NdArray> {
    a.argpartition_with(kth, axis, opts)
}

/// Sorted copy of an array as complex numbers: `np.sort_complex(a)`. Integers of at most 16
/// bits become `complex64`, other real numbers `complex128`.
///
/// ```
/// use rustynumpy_core::{DType, create::array, sorting::sort_complex};
/// assert_eq!(sort_complex(&array([5, 3])?)?.dtype(), &DType::C128);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn sort_complex(a: &NdArray) -> Result<NdArray> {
    let out = sort(a, -1)?;
    let num = out.dtype().num();
    out.astype(match num {
        _ if num.is_complex() => return Ok(out),
        TypeNum::Byte | TypeNum::Short | TypeNum::UByte | TypeNum::UShort => DType::C64,
        TypeNum::LongDouble => DType::CLONGDOUBLE,
        _ => DType::C128,
    })
}
