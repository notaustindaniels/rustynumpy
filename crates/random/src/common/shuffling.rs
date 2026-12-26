//! Shuffling and drawing from a population: what `Generator` and `RandomState` have in common.

use std::collections::HashSet;
use std::mem::MaybeUninit;
use std::ptr;

use rustynumpy_core::args::{Dims, Strides};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::bail;
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::error::Result;

use super::argument::SizeArg;
use super::arith::space;
use super::draws::{Drawn, Stream, Target};
use super::walk::{Walk, elements};
use crate::BitSource;
use crate::dist::{bounded_u64, interval, kahan_sum};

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
    /// The elements must be valid, and nothing else may use them. They can hold references, as
    /// nobody sees the array in between.
    unsafe fn shuffle<B: BitSource + ?Sized>(&self, bits: &mut B, first: usize) {
        /// Swaps through a buffer whose size is known.
        ///
        /// # Safety
        /// `a` and `b` must have `N` valid bytes.
        #[inline(always)]
        unsafe fn swap<const N: usize>(a: *mut u8, b: *mut u8) {
            // SAFETY: as promised. The two can be the same element. Bytes of references stay what
            // they are, as nothing is known about the type of the buffer.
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
                    let mut buffer = vec![MaybeUninit::<u8>::uninit(); itemsize];
                    let buffer = buffer.as_mut_ptr().cast::<u8>();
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
    fn swap_all<B: BitSource + ?Sized>(
        &self,
        bits: &mut B,
        first: usize,
        swap: impl Fn(*mut u8, *mut u8),
    ) {
        let at = |i: usize| self.data.wrapping_offset(i as isize * self.stride);
        for i in (first..self.n).rev() {
            let j = interval(bits, i as u64) as usize;
            swap(at(j), at(i));
        }
    }
}

/// Shuffle an array along one of its axes in place, whatever it contains.
///
/// Panics if there is no such axis.
pub fn shuffle_array<S: Stream>(stream: &S, array: &NdArray, axis: usize) -> Result<()> {
    if !array.is_writeable() {
        bail!(Value, "array is read-only");
    }
    let (n, stride) = (array.shape()[axis], array.strides()[axis]);
    if array.size() == 0 {
        return Ok(());
    }
    if array.ndim() == 1 {
        let (data, itemsize) = (array.data_ptr(), array.itemsize());
        let elements = Elements { data, n, stride, itemsize };
        // SAFETY: the elements of a writeable array.
        return stream.draw(|bits| unsafe { elements.shuffle(bits, 1) });
    }
    // The other axes in the order of `array.swapaxes(0, axis)[i]`.
    let mut shape = Dims::from_slice(array.shape());
    let mut strides = Strides::from_slice(array.strides());
    shape.swap(0, axis);
    strides.swap(0, axis);
    shape.remove(0);
    strides.remove(0);
    let row = |i: usize| array.view_layout(i as isize * stride, shape.clone(), strides.clone());
    let buffer = NdArray::zeros(&shape[..], array.dtype())?;
    shuffle_with(stream, n, |j, i| {
        if i != j {
            let (a, b) = (row(i)?, row(j)?);
            buffer.assign(&b)?;
            b.assign(&a)?;
            a.assign(&buffer)?;
        }
        Ok(())
    })
}

/// Shuffle `n` things that `swap` exchanges, with the lock held. It is called for each position
/// from the last to the second one, with that of another thing or the same one as first argument.
pub fn shuffle_with<S: Stream>(
    stream: &S,
    n: usize,
    mut swap: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    stream.locked(|bits| {
        for i in (1..n).rev() {
            swap(interval(bits, i as u64) as usize, i)?;
        }
        Ok(())
    })
}

/// Shuffle each line along an axis on its own.
///
/// Panics if there is no such axis.
pub fn permute_lines<S: Stream>(stream: &S, array: &NdArray, axis: usize) -> Result<()> {
    if !array.is_writeable() {
        bail!(Value, "array is read-only");
    }
    let (n, stride) = (array.shape()[axis], array.strides()[axis]);
    if array.size() == 0 {
        return Ok(());
    }
    let mut shape = Dims::from_slice(array.shape());
    shape[axis] = 1;
    let starts = array.view_layout(0, shape.clone(), Strides::from_slice(array.strides()))?;
    let mut walk = Walk::new(&shape, [&starts]);
    stream.draw(|bits| {
        while let Some([data]) = walk.next() {
            let line = Elements { data, n, stride, itemsize: array.itemsize() };
            // SAFETY: one line of a writeable array.
            unsafe { line.shuffle(bits, 0) };
        }
    })
}

/// What `choice` says about wrong probabilities.
#[derive(Clone, Copy, Debug)]
pub struct ChoiceMessages {
    /// There is more than one dimension, or none.
    pub dimensions: &'static str,
    /// There are too many or too few.
    pub size: &'static str,
    /// One is NaN.
    pub nan: &'static str,
    /// One is negative.
    pub negative: &'static str,
    /// The sum is not 1.
    pub sum: &'static str,
}

/// Check the probabilities of `choice`, an array of `float64`, for a population of `n`. `given` is
/// the dtype that they had before: the sum has to be as precise.
pub fn check_probabilities(
    p: &NdArray,
    given: Option<&DType>,
    n: i128,
    messages: &ChoiceMessages,
) -> Result<Vec<f64>> {
    let epsilon = match given.map(DType::num) {
        Some(TypeNum::Half) => 2f64.powi(-10),
        Some(TypeNum::Float) => f32::EPSILON as f64,
        _ => f64::EPSILON,
    };
    if p.ndim() != 1 {
        bail!(Value, "{}", messages.dimensions);
    }
    if p.size() as i128 != n {
        bail!(Value, "{}", messages.size);
    }
    let p: Vec<f64> = elements(p).collect();
    let sum = kahan_sum(&p);
    if sum.is_nan() {
        bail!(Value, "{}", messages.nan);
    }
    if p.iter().any(|&p| p < 0.0) {
        bail!(Value, "{}", messages.negative);
    }
    if (sum - 1.0).abs() > epsilon.sqrt() {
        bail!(Value, "{}", messages.sum);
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

/// The index that belongs to each uniform number of an array of `float64`.
pub fn indices(p: &[f64], uniform: &NdArray) -> Result<NdArray> {
    let cumulative = Cumulative::new(p);
    let found = elements(uniform).map(|x| cumulative.find(x) as i64).collect();
    NdArray::from_shape_vec(uniform.shape(), found)
}

/// An array of `count` different indices with the dimensions `size`. `uniform(n)` draws `n`
/// numbers of type `float64`.
pub fn different_indices(
    mut p: Vec<f64>,
    count: usize,
    size: Option<&dyn SizeArg>,
    mut uniform: impl FnMut(usize) -> Result<NdArray>,
) -> Result<NdArray> {
    if p.iter().filter(|&&p| p > 0.0).count() < count {
        bail!(Value, "Fewer non-zero entries in p than size");
    }
    let shape = size.map_or_else(|| Ok(Dims::new()), SizeArg::dims)?;
    let target = Target::<i64>::zeros(&shape)?;
    let mut found = space(count)?;
    while found.len() < count {
        let x = uniform(count - found.len())?;
        let cumulative = Cumulative::new(&p);
        let mut new = HashSet::new();
        for x in elements(&x) {
            let i = cumulative.find(x);
            let n = p.len();
            let Some(p) = p.get_mut(i) else {
                bail!(Index, "index {i} is out of bounds for axis 0 with size {n}");
            };
            if new.insert(i) && found.len() < count {
                found.push(i as i64);
                *p = 0.0;
            }
        }
    }
    // SAFETY: a new array.
    unsafe { target.slice() }.copy_from_slice(&found);
    Ok(Drawn::into_array(target.into_drawn()))
}

/// `count` different integers below `population`, in random order if `shuffle` is set. `count`
/// must not be larger.
pub fn different_integers<B: BitSource + ?Sized>(
    bits: &mut B,
    population: usize,
    count: usize,
    shuffle: bool,
) -> Result<Vec<i64>> {
    let first = population - count;
    // Where the methods are equally fast.
    let cutoff = if shuffle { 50 } else { 20 };
    if population > 10_000 && count > population / cutoff {
        // The last steps of a shuffle.
        let mut all = space(population)?;
        all.extend(0..population as i64);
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
fn shuffle_integers<B: BitSource + ?Sized>(bits: &mut B, values: &mut [i64], first: usize) {
    for i in (first..values.len()).rev() {
        values.swap(bounded_u64(bits, 0, i as u64, false) as usize, i);
    }
}
