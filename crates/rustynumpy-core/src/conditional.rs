//! Choosing between two arrays, element by element: `np.where` with three arguments
//! (`PyArray_Where`).

use crate::alloc::Allocated;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use crate::raw::RawArray;
use crate::transfer::{self, Request, Transfer};

/// A new array with the elements of `x` where the condition is true, and those of `y`
/// elsewhere. The arrays are broadcast against each other, and the elements are cast to
/// `dtype`, which should be able to hold both. As the dtype of arrays it cannot be a subarray.
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn choose(
    condition: &RawArray,
    x: &RawArray,
    y: &RawArray,
    dtype: &DType,
) -> Result<Allocated> {
    if dtype.has_subarray() {
        let message = format!("the elements of an array cannot be of type {dtype}");
        return Err(Error::type_(message));
    }
    let copy_bits = match dtype.itemsize() {
        _ if dtype.has_refs() => None,
        1 => Some(choose_bits::<u8> as BitLoop),
        2 => Some(choose_bits::<u16> as BitLoop),
        4 => Some(choose_bits::<u32> as BitLoop),
        8 => Some(choose_bits::<u64> as BitLoop),
        16 => Some(choose_bits::<u128> as BitLoop),
        _ => None,
    };
    let input = |array: &RawArray, aligned: OpFlags, dtype: &DType| IterOperand {
        array: Some(array.clone()),
        flags: OpFlags::READONLY | aligned,
        dtype: Some(dtype.clone()),
    };
    // Other elements are cast on their way to the result, and only those that are chosen.
    let read_as = |array: &RawArray| match copy_bits {
        Some(_) => dtype.clone(),
        None => array.dtype.clone(),
    };
    let operands = [
        IterOperand {
            array: None,
            flags: OpFlags::WRITEONLY | OpFlags::ALLOCATE | OpFlags::NO_SUBTYPE,
            dtype: Some(dtype.clone()),
        },
        input(condition, OpFlags::default(), &DType::boolean()),
        input(x, OpFlags::ALIGNED, &read_as(x)),
        input(y, OpFlags::ALIGNED, &read_as(y)),
    ];
    let flags = IterFlags::EXTERNAL_LOOP
        | IterFlags::BUFFERED
        | IterFlags::REFS_OK
        | IterFlags::ZEROSIZE_OK;
    // SAFETY: the caller vouches for the arrays, which outlive the iterator.
    let mut iter = unsafe {
        let options = IterOptions::default();
        NdIter::new(&operands, flags, Order::Keep, Casting::Unsafe, options)?
    };
    let transfers = match copy_bits {
        Some(_) => None,
        None => {
            let result = &iter.operand(0).expect("an allocated operand").dtype;
            let find = |array: &RawArray| transfer::find(&Request::new(&array.dtype, result));
            Some((find(x)?, find(y)?))
        }
    };
    if iter.iter_size() > 0 {
        loop {
            let args = iter.data_ptrs().first_chunk().expect("four operands");
            let steps = iter.inner_strides().first_chunk().expect("four operands");
            let n = iter.inner_size() as usize;
            // SAFETY: the iterator points to that many elements of the dtypes above. The
            // result does not overlap the others.
            unsafe {
                match (&copy_bits, &transfers) {
                    (Some(choose), _) => choose(args, steps, n),
                    (None, Some((from_x, from_y))) => {
                        choose_runs(args, steps, n, &**from_x, &**from_y)?
                    }
                    (None, None) => unreachable!("found above"),
                }
            }
            if !iter.iternext()? {
                break;
            }
        }
    }
    let result = iter.take_allocated(0).expect("an allocated operand");
    iter.close()?;
    Ok(result)
}

/// Fills the first operand for the condition in the second one, from the last two.
type BitLoop = unsafe fn(args: &[*mut u8; 4], steps: &[isize; 4], n: usize);

/// For elements that can be copied bit by bit.
///
/// # Safety
/// The operands must be valid for reads and writes.
unsafe fn choose_bits<T: Copy>(args: &[*mut u8; 4], steps: &[isize; 4], n: usize) {
    let size = size_of::<T>() as isize;
    // Constant distances let the compiler use vectors.
    let steps = match *steps {
        [out, 1, x, y] if out == size && x == size && y == size => {
            // SAFETY: forwarded.
            return unsafe { choose_bits_at::<T>(args, [size, 1, size, size], n) };
        }
        [out, 1, x, 0] if out == size && x == size => {
            // SAFETY: forwarded.
            return unsafe { choose_bits_at::<T>(args, [size, 1, size, 0], n) };
        }
        [out, 1, 0, y] if out == size && y == size => {
            // SAFETY: forwarded.
            return unsafe { choose_bits_at::<T>(args, [size, 1, 0, size], n) };
        }
        steps => steps,
    };
    // SAFETY: forwarded.
    unsafe { choose_bits_at::<T>(args, steps, n) }
}

/// # Safety
/// See [`choose_bits`].
#[inline(always)]
unsafe fn choose_bits_at<T: Copy>(args: &[*mut u8; 4], steps: [isize; 4], n: usize) {
    let [out, condition, x, y] = *args;
    for i in 0..n as isize {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let x = x.offset(i * steps[2]).cast::<T>().read_unaligned();
            let y = y.offset(i * steps[3]).cast::<T>().read_unaligned();
            let chosen = if *condition.offset(i * steps[1]) != 0 {
                x
            } else {
                y
            };
            out.offset(i * steps[0]).cast::<T>().write_unaligned(chosen);
        }
    }
}

/// For elements that are cast, a run at a time.
///
/// # Safety
/// The operands must be valid for reads and writes, and have the dtypes that the
/// transfers were made for.
unsafe fn choose_runs(
    args: &[*mut u8; 4],
    steps: &[isize; 4],
    n: usize,
    from_x: &dyn Transfer,
    from_y: &dyn Transfer,
) -> Result<()> {
    let at = |operand: usize, i: usize| args[operand].wrapping_offset(i as isize * steps[operand]);
    // SAFETY: guaranteed by the caller.
    let is_true = |i: usize| unsafe { *at(1, i) != 0 };
    let mut start = 0;
    while start < n {
        let chosen = is_true(start);
        let len = (start + 1..n)
            .position(|i| is_true(i) != chosen)
            .map_or(n - start, |more| more + 1);
        let (transfer, operand) = if chosen { (from_x, 2) } else { (from_y, 3) };
        // SAFETY: guaranteed by the caller.
        unsafe {
            transfer.run(
                at(operand, start),
                steps[operand],
                at(0, start),
                steps[0],
                len,
            )?;
        }
        start += len;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::Element;

    fn array<T: Element + Copy>(shape: &[isize], values: &[T]) -> Allocated {
        let array = Allocated::uninit(shape, DType::of::<T>(), Order::C).unwrap();
        assert_eq!(array.raw().size(), values.len());
        // SAFETY: a contiguous array with as many elements.
        unsafe {
            let to = array.raw().data.cast::<T>();
            to.copy_from_nonoverlapping(values.as_ptr(), values.len());
        }
        array
    }

    fn values<T: Element + Copy>(array: &Allocated) -> Vec<T> {
        let raw = array.raw();
        assert!(raw.is_c_contiguous() && raw.dtype == DType::of::<T>());
        // SAFETY: a contiguous array of this type.
        unsafe { std::slice::from_raw_parts(raw.data.cast::<T>(), raw.size()) }.to_vec()
    }

    #[test]
    fn no_subarrays() {
        let numbers = array::<i64>(&[1], &[1]);
        let dtype = DType::subarray(DType::of::<i32>(), &[0]).unwrap();
        // SAFETY: the arrays are readable.
        let error = unsafe { choose(&numbers, &numbers, &numbers, &dtype).unwrap_err() };
        let message = "the elements of an array cannot be of type ('<i4', (0,))";
        assert_eq!(error.message(), message);
    }

    #[test]
    fn broadcasts_and_casts() {
        let condition = array::<i64>(&[2, 1], &[0, 5]);
        let x = array::<i32>(&[3], &[1, 2, 3]);
        let y = array::<f64>(&[], &[0.5]);
        // SAFETY: the arrays are readable.
        let result = unsafe { choose(&condition, &x, &y, &DType::of::<f64>()).unwrap() };
        assert_eq!(&result.raw().shape[..], [2, 3]);
        assert_eq!(values::<f64>(&result), [0.5, 0.5, 0.5, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn long_arrays() {
        let n = 20_000;
        let condition: Vec<i64> = (0..n).map(|i| i % 3).collect();
        let x: Vec<i64> = (0..n).collect();
        let y: Vec<i64> = (0..n).map(|i| -i).collect();
        let shape = [n as isize];
        // SAFETY: the arrays are readable.
        let result = unsafe {
            choose(
                &array(&shape, &condition),
                &array(&shape, &x),
                &array(&shape, &y),
                &DType::of::<i64>(),
            )
        };
        let expected: Vec<i64> = (0..n).map(|i| if i % 3 != 0 { i } else { -i }).collect();
        assert_eq!(values::<i64>(&result.unwrap()), expected);
    }

    #[test]
    fn text_of_different_lengths() {
        let text = |items: &[&str], size: usize| {
            let dtype = DType::builtin(crate::dtype::TypeNum::String).with_itemsize(size);
            let array = Allocated::zeros(&[items.len() as isize], dtype, Order::C).unwrap();
            for (i, item) in items.iter().enumerate() {
                // SAFETY: the items fit.
                unsafe {
                    let to = array.raw().data.add(i * size);
                    to.copy_from_nonoverlapping(item.as_ptr(), item.len());
                }
            }
            array
        };
        let condition = array::<i64>(&[4], &[1, 1, 0, 1]);
        let (x, y) = (
            text(&["a", "bc", "d", "ef"], 2),
            text(&["one", "two", "six", "ten"], 3),
        );
        // SAFETY: the arrays are readable.
        let result = unsafe { choose(&condition, &x, &y, &y.raw().dtype).unwrap() };
        // SAFETY: twelve bytes.
        let bytes = unsafe { std::slice::from_raw_parts(result.raw().data, 12) };
        assert_eq!(bytes, b"a\0\0bc\0sixef\0");
    }

    #[test]
    fn nothing_to_choose_from() {
        let none = array::<f64>(&[0], &[]);
        // SAFETY: the arrays are readable.
        let result = unsafe { choose(&none, &none, &none, &none.raw().dtype).unwrap() };
        assert_eq!(&result.raw().shape[..], [0]);
    }
}
