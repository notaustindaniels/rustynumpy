//! Shuffling, permutations and drawing from a population: what `Generator` and `RandomState` have in
//! common.

use std::collections::HashSet;
use std::mem::MaybeUninit;
use std::ptr;

use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyEllipsis, PyInt, PyList, PyTuple};
use rustynumpy_core::args::{Casting, Dims, Order, Strides, normalize_axis_index};
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::cast::cast_error;
use rustynumpy_core::dtype::{DType, TypeNum, can_cast_dtypes};
use rustynumpy_core::warnings::Category;
use rustynumpy_random::dist::{bounded_u64, interval, kahan_sum};

use super::arrays::{index, is_integer, numpy, space};
use super::common::new_output;
use super::convert::{self, Walk, elements};
use super::source::{Bits, Source};
use crate::runtime::imports::Import;
use crate::runtime::{Object, OrRaise, args, warnings};
use crate::{array, coerce};

/// `normalize_axis_index(axis, ndim)`
pub fn normalize_axis(axis: Option<&Object<'_>>, ndim: usize) -> PyResult<usize> {
    let axis = axis.map_or(Ok(0), |axis| args::int(axis).map(|axis| axis as isize))?;
    normalize_axis_index(axis, ndim, None).or_raise()
}

// ---------------------------------------------------------------------------------------------
// swapping memory

/// `n` elements with a distance of `stride` bytes.
struct Elements {
    data: *mut u8,
    n: usize,
    stride: isize,
    itemsize: usize,
}

impl Elements {
    /// Fisher and Yates's shuffle, down to position `first` (`_shuffle_raw`).
    ///
    /// # Safety
    /// The elements must be valid, and nothing else may use them. They can hold references, as no
    /// Python code sees the array in between.
    unsafe fn shuffle(&self, bits: &mut Bits, first: usize) {
        /// Swaps through a buffer whose size is known.
        ///
        /// # Safety
        /// `a` and `b` must have `N` valid bytes.
        #[inline(always)]
        unsafe fn swap<const N: usize>(a: *mut u8, b: *mut u8) {
            // SAFETY: as promised. The two can be the same element. Bytes of references stay what they
            // are, as nothing is known about the type of the buffer.
            unsafe {
                let old = a.cast::<MaybeUninit<[u8; N]>>().read();
                ptr::copy(b, a, N);
                b.cast::<MaybeUninit<[u8; N]>>().write(old);
            }
        }
        // SAFETY: both places are elements.
        unsafe {
            match self.itemsize {
                8 => self.swap_all(bits, first, |a, b| swap::<8>(a, b)),
                4 => self.swap_all(bits, first, |a, b| swap::<4>(a, b)),
                2 => self.swap_all(bits, first, |a, b| swap::<2>(a, b)),
                1 => self.swap_all(bits, first, |a, b| swap::<1>(a, b)),
                16 => self.swap_all(bits, first, |a, b| swap::<16>(a, b)),
                itemsize => {
                    let mut buffer = vec![0u8; itemsize];
                    let buffer = buffer.as_mut_ptr();
                    self.swap_all(bits, first, |a, b| {
                        ptr::copy_nonoverlapping(a, buffer, itemsize);
                        ptr::copy(b, a, itemsize);
                        ptr::copy_nonoverlapping(buffer, b, itemsize);
                    });
                }
            }
        }
    }

    #[inline(always)]
    fn swap_all(&self, bits: &mut Bits, first: usize, swap: impl Fn(*mut u8, *mut u8)) {
        let at = |i: usize| self.data.wrapping_offset(i as isize * self.stride);
        for i in (first..self.n).rev() {
            let j = interval(bits, i as u64) as usize;
            swap(at(j), at(i));
        }
    }
}

/// Shuffle an array with one dimension that is not empty, whatever it contains.
fn shuffle_elements(source: &Source, py: Python<'_>, array: &NdArray) -> PyResult<()> {
    let elements = Elements {
        data: array.data_ptr(),
        n: array.size(),
        stride: array.strides()[0],
        itemsize: array.itemsize(),
    };
    // SAFETY: the elements of a writeable array.
    source.draw(py, |bits| unsafe { elements.shuffle(bits, 1) })
}

// ---------------------------------------------------------------------------------------------
// shuffle

static SEQUENCE: Import = Import::new("collections.abc", "Sequence");

/// How the two classes differ.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Generator,
    RandomState,
}

/// `shuffle(x, axis)`
pub fn shuffle<'py>(
    source: &Source,
    kind: Kind,
    x: &Object<'py>,
    axis: Option<&Object<'py>>,
) -> PyResult<()> {
    let py = x.py();
    let n = x.len()?;
    let Some(array) = array::extract(x) else { return shuffle_items(source, x, n, axis) };
    if !array.flags().contains(ArrayFlags::WRITEABLE) {
        return Err(PyValueError::new_err("array is read-only"));
    }
    let axis = match kind {
        Kind::Generator => normalize_axis(axis, array.ndim())?,
        Kind::RandomState => 0,
    };
    if array.size() == 0 {
        return Ok(());
    }
    if array::is_exact(x) {
        if array.ndim() == 1 {
            return shuffle_elements(source, py, &array);
        }
        return shuffle_rows(source, py, &array.swapaxes(0, axis as isize).or_raise()?);
    }
    if kind == Kind::RandomState && array.ndim() == 1 && array.dtype().num() == TypeNum::Object {
        warnings::warn(
            py,
            Category::User,
            "Shuffling a one dimensional array subclass containing objects gives incorrect results \
             for most array subclasses.  Please use the new random number API instead: \
             https://numpy.org/doc/stable/reference/random/index.html\nThe new API fixes this issue. \
             This version will not be fixed due to stability guarantees of the API.",
        )?;
    }
    // Subclasses can have more to swap than their memory.
    let x = match kind {
        Kind::Generator => x.call_method1(intern!(py, "swapaxes"), (0, axis))?,
        Kind::RandomState => x.clone(),
    };
    let ellipsis = PyEllipsis::get(py);
    let row = |i: usize| -> PyResult<Object<'py>> {
        match kind {
            Kind::Generator => Ok((i, ellipsis).into_pyobject(py)?.into_any()),
            Kind::RandomState => Ok(i.into_pyobject(py)?.into_any()),
        }
    };
    // An array of the same class.
    let buffer = x.get_item((0, ellipsis))?.call_method0(intern!(py, "copy"))?;
    let n = x.len()?;
    source.locked(py, |bits| {
        for i in (1..n).rev() {
            let j = interval(bits, i as u64) as usize;
            if i != j {
                buffer.set_item(ellipsis, x.get_item(row(j)?)?)?;
                x.set_item(row(j)?, x.get_item(row(i)?)?)?;
                x.set_item(row(i)?, &buffer)?;
            }
        }
        Ok(())
    })
}

/// Shuffle an array along its first axis.
fn shuffle_rows(source: &Source, py: Python<'_>, array: &NdArray) -> PyResult<()> {
    let shape = Dims::from_slice(&array.shape()[1..]);
    let strides = Strides::from_slice(&array.strides()[1..]);
    let row = |i: usize| {
        let offset = i as isize * array.strides()[0];
        array.view_layout(offset, shape.clone(), strides.clone()).or_raise()
    };
    let buffer = NdArray::zeros(&shape[..], array.dtype()).or_raise()?;
    source.locked(py, |bits| {
        for i in (1..array.shape()[0]).rev() {
            let j = interval(bits, i as u64) as usize;
            if i != j {
                let (a, b) = (row(i)?, row(j)?);
                buffer.assign(&b).or_raise()?;
                b.assign(&a).or_raise()?;
                a.assign(&buffer).or_raise()?;
            }
        }
        Ok(())
    })
}

/// Shuffle any object with items.
fn shuffle_items<'py>(
    source: &Source,
    x: &Object<'py>,
    n: usize,
    axis: Option<&Object<'py>>,
) -> PyResult<()> {
    let py = x.py();
    if !x.is_instance_of::<PyList>() && !x.is_instance(SEQUENCE.get(py)?)? {
        let message = format!(
            "you are shuffling a '{}' object which is not a subclass of 'Sequence'; `shuffle` is \
             not guaranteed to behave correctly. E.g., non-numpy array/tensor objects with view \
             semantics may contain duplicates after shuffling.",
            x.get_type().name()?.to_string_lossy()
        );
        warnings::warn(py, Category::User, &message)?;
    }
    if axis.map_or(Ok(false), |axis| axis.ne(0))? {
        let message = "Axis argument is only supported on ndarray objects";
        return Err(PyNotImplementedError::new_err(message));
    }
    source.locked(py, |bits| {
        for i in (1..n).rev() {
            let j = interval(bits, i as u64) as usize;
            if let Ok(list) = x.cast_exact::<PyList>() {
                let (a, b) = (list.get_item(j)?, list.get_item(i)?);
                list.set_item(i, a)?;
                list.set_item(j, b)?;
                continue;
            }
            let (a, b) = (x.get_item(j)?, x.get_item(i)?);
            x.set_item(i, a)?;
            x.set_item(j, b)?;
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------------------------
// permutation, permuted

/// `permutation(x, axis)`
pub fn permutation<'py>(
    slf: &Object<'py>,
    kind: Kind,
    x: &Object<'py>,
    axis: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    // Classes derived from the generators can have an own way to shuffle.
    let shuffle = intern!(py, "shuffle");
    if is_integer(x)? {
        // The common type of `uint64` and `int64` is `float64`.
        let is_u64 = !x.is_instance_of::<PyInt>()
            && coerce::to_array(x, None)?.dtype().is_equivalent(&DType::U64);
        let numbers = match index(x)?.extract::<i64>() {
            Ok(n) if !is_u64 => array::new(py, arange(n.max(0) as usize)?)?,
            _ => numpy(py, "arange")?.call1((x,))?,
        };
        slf.call_method1(shuffle, (&numbers,))?;
        return Ok(numbers);
    }
    let array = coerce::to_array(x, None)?;
    if kind == Kind::RandomState && array.ndim() == 0 {
        return Err(PyIndexError::new_err("x must be an integer or at least 1-dimensional"));
    }
    let axis = match kind {
        Kind::Generator => normalize_axis(axis, array.ndim())?,
        Kind::RandomState => 0,
    };
    if array.ndim() == 1 {
        // The elements of a list are in a new array already.
        let owned = x.is_exact_instance_of::<PyList>() || x.is_exact_instance_of::<PyTuple>();
        let copy = if owned { array } else { array.copy_order(Order::K).or_raise()? };
        let copy = array::new(py, copy)?;
        slf.call_method1(shuffle, (&copy,))?;
        return Ok(copy);
    }
    let order = array::new(py, arange(array.shape()[axis])?)?;
    slf.call_method1(shuffle, (&order,))?;
    let mut places: Vec<Object<'py>> =
        (0..axis).map(|_| pyo3::types::PySlice::full(py).into_any()).collect();
    places.push(order);
    // The axes after it need no place of their own.
    array::new(py, array)?.get_item(PyTuple::new(py, places)?)
}

/// `np.arange(n, dtype=np.int64)`
fn arange(n: usize) -> PyResult<NdArray> {
    Ok(NdArray::from_vec(numbers(n)?))
}

/// The numbers below `n`.
fn numbers(n: usize) -> PyResult<Vec<i64>> {
    let mut made = space(n)?;
    made.extend(0..n as i64);
    Ok(made)
}

/// `Generator.permuted(x, axis=axis, out=out)`
pub fn permuted<'py>(
    slf: &Object<'py>,
    source: &Source,
    x: &Object<'py>,
    axis: Option<&Object<'py>>,
    out: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = x.py();
    let x = coerce::to_array(x, None)?;
    let out = match out {
        None => array::new(py, x.copy_order(Order::K).or_raise()?)?,
        Some(out) => {
            if !array::is_exact(out) {
                return Err(PyTypeError::new_err("out must be a numpy array"));
            }
            array::require_writeable(out, "out")?;
            let to = array::this(out).handle();
            if to.shape() != x.shape() {
                return Err(PyValueError::new_err("out must have the same shape as x"));
            }
            if !x.dtype().is_same(to.dtype())
                && !can_cast_dtypes(x.dtype(), to.dtype(), Casting::Safe)
            {
                let error = cast_error(x.dtype(), to.dtype(), Casting::Safe, x.ndim() == 0);
                return Err(error).or_raise();
            }
            to.assign(&x).or_raise()?;
            out.clone()
        }
    };
    let to = array::this(&out).handle();
    let Some(axis) = axis else {
        // Classes derived from `Generator` can have an own way to shuffle.
        let shuffle = |array: Object<'py>| slf.call_method1(intern!(py, "shuffle"), (array,));
        if to.ndim() <= 1 {
            shuffle(out.clone())?;
        } else if to.is_c_contiguous() || to.is_f_contiguous() {
            shuffle(array::new(py, to.ravel_order(Order::A).or_raise()?)?)?;
        } else {
            let copy = to.copy_order(Order::C).or_raise()?;
            shuffle(array::new(py, copy.ravel().or_raise()?)?)?;
            to.assign(&copy).or_raise()?;
        }
        return Ok(out);
    };
    let axis = normalize_axis(Some(axis), to.ndim())?;
    if to.size() == 0 {
        return Ok(out);
    }
    let (n, stride) = (to.shape()[axis], to.strides()[axis]);
    let mut shape = Dims::from_slice(to.shape());
    shape[axis] = 1;
    let starts = to.view_layout(0, shape.clone(), Strides::from_slice(to.strides())).or_raise()?;
    let mut walk = Walk::new(&shape, [&starts]);
    source.draw(py, |bits| {
        while let Some([data]) = walk.next() {
            // SAFETY: one line of a writeable array.
            unsafe { Elements { data, n, stride, itemsize: to.itemsize() }.shuffle(bits, 0) };
        }
    })?;
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// probabilities

/// What `choice` says about wrong probabilities.
pub struct Messages {
    pub dimensions: &'static str,
    pub size: &'static str,
    pub nan: &'static str,
    pub negative: &'static str,
    pub sum: &'static str,
}

/// Read and check the argument `p` of `choice` for a population of `n`.
pub fn probabilities(p: &Object<'_>, n: i128, messages: &Messages) -> PyResult<Vec<f64>> {
    let error = |message| Err(PyValueError::new_err(message));
    p.len()?;
    let epsilon = match array::extract(p).map(|p| p.dtype().num()) {
        Some(TypeNum::Half) => 2f64.powi(-10),
        Some(TypeNum::Float) => f32::EPSILON as f64,
        _ => f64::EPSILON,
    };
    let array = convert::to_array(p, &DType::F64, Casting::Safe)?;
    if array.ndim() != 1 {
        return error(messages.dimensions);
    }
    if array.size() as i128 != n {
        return error(messages.size);
    }
    let p: Vec<f64> = elements(&array).collect();
    let sum = kahan_sum(&p);
    if sum.is_nan() {
        return error(messages.nan);
    }
    if p.iter().any(|&p| p < 0.0) {
        return error(messages.negative);
    }
    if (sum - 1.0).abs() > epsilon.sqrt() {
        return error(messages.sum);
    }
    Ok(p)
}

/// The cumulative distribution for probabilities, as `cdf.searchsorted(x, side="right")` uses it.
struct Cumulative(Vec<f64>);

impl Cumulative {
    fn new(p: &[f64]) -> Cumulative {
        let mut sum = 0.0;
        let mut made: Vec<f64> = p
            .iter()
            .map(|p| {
                sum += p;
                sum
            })
            .collect();
        made.iter_mut().for_each(|value| *value /= sum);
        Cumulative(made)
    }
    fn find(&self, x: f64) -> usize {
        self.0.partition_point(|&value| value <= x)
    }
}

/// The index that belongs to each uniform number.
pub fn indices(p: &[f64], uniform: &Object<'_>) -> PyResult<NdArray> {
    let uniform = convert::to_array(uniform, &DType::F64, Casting::Safe)?;
    let cumulative = Cumulative::new(p);
    let found = elements(&uniform).map(|x| cumulative.find(x) as i64).collect();
    NdArray::from_shape_vec(uniform.shape(), found).or_raise()
}

/// An array of `size` different indices with the dimensions `shape`. `uniform(n)` draws `n` numbers.
pub fn different_indices<'py>(
    mut p: Vec<f64>,
    size: usize,
    shape: &Object<'py>,
    mut uniform: impl FnMut(usize) -> PyResult<Object<'py>>,
) -> PyResult<Object<'py>> {
    if p.iter().filter(|&&p| p > 0.0).count() < size {
        return Err(PyValueError::new_err("Fewer non-zero entries in p than size"));
    }
    let (result, target) = new_output::<i64>(shape.py(), &convert::shape(shape)?)?;
    let mut found = space(size)?;
    while found.len() < size {
        let x = uniform(size - found.len())?;
        let x = convert::to_array(&x, &DType::F64, Casting::Safe)?;
        let cumulative = Cumulative::new(&p);
        let mut new = HashSet::new();
        for x in elements(&x) {
            let i = cumulative.find(x);
            let Some(p) = p.get_mut(i) else {
                return Err(PyIndexError::new_err(format!(
                    "index {i} is out of bounds for axis 0 with size {}",
                    p.len()
                )));
            };
            if new.insert(i) && found.len() < size {
                found.push(i as i64);
                *p = 0.0;
            }
        }
    }
    // SAFETY: a new array.
    unsafe { target.slice() }.copy_from_slice(&found);
    Ok(result)
}

/// The array for the argument `a` of `choice`, and `operator.index(a.item())` if it has no
/// dimensions.
pub fn population<'py>(a: &Object<'py>) -> PyResult<(NdArray, Option<Object<'py>>)> {
    let array = coerce::to_array(a, None)?;
    if array.ndim() != 0 {
        return Ok((array, None));
    }
    if a.is_exact_instance_of::<PyInt>() {
        return Ok((array, Some(a.clone())));
    }
    let item = array::new(a.py(), array.clone())?.call_method0(intern!(a.py(), "item"))?;
    Ok((array, Some(index(&item)?)))
}

/// The size of a population, as far as it matters: no array has more than `i128::MAX` elements.
pub fn count(size: &Object<'_>) -> PyResult<i128> {
    match size.extract::<i128>() {
        Ok(size) => Ok(size),
        Err(_) if size.lt(0)? => Ok(i128::MIN),
        Err(_) => Ok(i128::MAX),
    }
}

/// `a[index]` as an array without dimensions, for `size=()`.
pub fn single<'py>(py: Python<'py>, a: NdArray, index: &Object<'py>) -> PyResult<Object<'py>> {
    let result = NdArray::zeros((), a.dtype()).or_raise()?;
    let item = array::new(py, a)?.get_item(index)?;
    coerce::copy_object(&result, &item)?;
    array::new(py, result)
}

/// `count` different integers below `population`, in random order if `shuffle` is set.
pub fn different_integers(
    bits: &mut Bits,
    population: usize,
    count: usize,
    shuffle: bool,
) -> PyResult<Vec<i64>> {
    let first = population - count;
    // Where the methods are equally fast.
    let cutoff = if shuffle { 50 } else { 20 };
    if population > 10_000 && count > population / cutoff {
        // The last steps of a shuffle.
        let mut all = numbers(population)?;
        shuffle_integers(bits, &mut all, first.max(1));
        all.drain(..first);
        all.shrink_to_fit();
        return Ok(all);
    }
    // Floyd's method with a hash table that is at least 1.2 times as large as the sample.
    const FREE: u64 = u64::MAX;
    let mask = match (1.2 * count as f64) as u64 {
        0 => 0,
        size => u64::MAX >> size.leading_zeros(),
    };
    let mut table = space(mask as usize + 1)?;
    table.resize(mask as usize + 1, FREE);
    // Returns whether the value was added.
    let mut add = |value: u64| {
        let mut place = value & mask;
        while table[place as usize] != FREE && table[place as usize] != value {
            place = (place + 1) & mask;
        }
        let new = table[place as usize] == FREE;
        table[place as usize] = value;
        new
    };
    let mut found = space(count)?;
    for j in first as u64..population as u64 {
        let value = bounded_u64(bits, 0, j, false);
        let value = if add(value) {
            value
        } else {
            add(j);
            j
        };
        found.push(value as i64);
    }
    if shuffle {
        shuffle_integers(bits, &mut found, 1);
    }
    Ok(found)
}

/// `_shuffle_int`
fn shuffle_integers(bits: &mut Bits, values: &mut [i64], first: usize) {
    for i in (first..values.len()).rev() {
        values.swap(bounded_u64(bits, 0, i as u64, false) as usize, i);
    }
}
