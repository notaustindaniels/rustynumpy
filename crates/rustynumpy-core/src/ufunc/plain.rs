//! A short cut for the calls that are most common in calculations with small arrays.

use super::{Loop, LoopFlags, Ufunc, dispatch};
use crate::alloc::Allocated;
use crate::dims::product;
use crate::dtype::DTypeClass;
use crate::error::Result;
use crate::errstate;
use crate::flags::{ArrayFlags, Order};
use crate::raw::View;
use std::ptr::null_mut;

/// An operand for [`call_plain`].
pub struct PlainInput<'a> {
    /// A number does not have axes.
    pub view: View<'a>,
    /// The class of the dtype, or the one that a Python number had before it was converted.
    pub class: DTypeClass,
}

/// What [`call_plain`] has done.
#[derive(Debug)]
pub enum PlainCall {
    /// Nothing: something else has to be done first, or no earlier call has found the loop.
    /// Then [`prepare`](super::exec::prepare) can do it, with the same result.
    Refused,
    /// The results are in the output.
    Stored,
    New(Allocated),
}

/// Calls a ufunc for one or two operands that a loop can use as they are: aligned, with exactly
/// its dtypes, and of the same shape, except for single numbers. Arrays have one axis, or no
/// gaps between their elements in C order. This holds for the output as well if there is one. It
/// may be one of the inputs, but must not share memory with them in any other way.
///
/// # Safety
/// The inputs must be readable, the output writeable, and the current thread may use the host.
pub unsafe fn call_plain(
    ufunc: &Ufunc,
    inputs: &[PlainInput<'_>],
    output: Option<View<'_>>,
) -> Result<PlainCall> {
    let nin = inputs.len();
    if !(1..=2).contains(&nin)
        || (ufunc.nin, ufunc.nout) != (nin, 1)
        || ufunc.signature.is_some()
        || !ufunc.op_flags.is_empty()
    {
        return Ok(PlainCall::Refused);
    }
    let classes = inputs.iter().map(|input| Some(input.class)).chain([None]);
    let method = match dispatch::known_method(ufunc, classes) {
        Some(method) if method.inspect.is_none() && method.defaults.len() == nin + 1 => method,
        _ => return Ok(PlainCall::Refused),
    };
    let dtypes = &method.defaults[..];
    if !dtypes.iter().all(|dtype| dtype.num().is_numeric()) {
        return Ok(PlainCall::Refused);
    }

    let mut shape: &[isize] = &[];
    let mut args = [null_mut(); 3];
    let mut steps = [0; 3];
    let views = inputs.iter().map(|input| &input.view).chain(&output);
    for (i, (view, dtype)) in views.zip(dtypes).enumerate() {
        if !view.dtype.ptr_eq(dtype) || !view.flags.contains(ArrayFlags::ALIGNED) {
            return Ok(PlainCall::Refused);
        }
        args[i] = view.data;
        steps[i] = match *view.strides {
            // The number is repeated.
            [] if i < nin => continue,
            [stride] => stride,
            [_, _, ..] if view.flags.contains(ArrayFlags::C_CONTIGUOUS) => {
                dtype.itemsize() as isize
            }
            _ => return Ok(PlainCall::Refused),
        };
        if shape.is_empty() {
            shape = view.shape;
        } else if shape != view.shape {
            return Ok(PlainCall::Refused);
        }
    }
    if shape.is_empty() {
        return Ok(PlainCall::Refused);
    }
    let count = product(shape);
    let result = if output.is_none() {
        let new = Allocated::uninit(shape, dtypes[nin].clone(), Order::C)?;
        args[nin] = new.raw().data;
        steps[nin] = dtypes[nin].itemsize() as isize;
        PlainCall::New(new)
    } else {
        let run = |i: usize| Run {
            data: args[i],
            step: steps[i],
            count,
            itemsize: dtypes[i].itemsize(),
        };
        let output = run(nin);
        if !output.is_disjoint() || !(0..nin).all(|i| run(i).allows(&output)) {
            return Ok(PlainCall::Refused);
        }
        // A single element shared with an input has a pair stride of zero.
        // NumPy uses the iterator here, even for an otherwise contiguous array.
        // A vector loop can round differently or lose an invalid-operation flag.
        if count == 1
            && (output.step < output.itemsize as isize || args[..nin].contains(&output.data))
        {
            return Ok(PlainCall::Refused);
        }
        // A backwards output also takes the iterator path. When none of the
        // inputs advances, it flips this axis before choosing the inner loop.
        if count > 1 && output.step < 0 && steps[..nin].iter().all(|&step| step <= 0) {
            for i in 0..=nin {
                args[i] = args[i].wrapping_offset(steps[i].wrapping_mul(count - 1));
                steps[i] = steps[i].wrapping_neg();
            }
        }
        PlainCall::Stored
    };
    if count == 0 {
        return Ok(result);
    }
    let inner = Loop::new(ufunc, method, dtypes, &steps.map(Some)[..=nin])?;
    let check = !inner.flags().contains(LoopFlags::NO_FP_ERRORS);
    errstate::checked(&ufunc.name, check, || {
        // SAFETY: the operands have `count` elements at these distances, of the loop's dtypes
        // and aligned. Nothing is written that is read later.
        unsafe { inner.call(dtypes, &args[..=nin], &[count], &steps[..=nin]) }
    })?;
    Ok(result)
}

/// Elements at equal distances.
struct Run {
    data: *mut u8,
    step: isize,
    count: isize,
    itemsize: usize,
}

impl Run {
    /// Whether no element shares memory with another one.
    fn is_disjoint(&self) -> bool {
        self.count < 2 || self.step.unsigned_abs() >= self.itemsize
    }

    /// The first address, and the one after the last.
    fn bounds(&self) -> (usize, usize) {
        let last = (self.step * (self.count - 1).max(0)).unsigned_abs();
        let first = self.data as usize;
        let start = if self.step < 0 { first - last } else { first };
        (start, start + last + self.itemsize)
    }

    /// Whether a loop may write to `output` while it reads these elements: if the memory is
    /// different, or if each result only replaces what it was made of.
    fn allows(&self, output: &Run) -> bool {
        if (self.data, self.step) == (output.data, output.step) {
            return self.is_disjoint();
        }
        let ((start, end), (output_start, output_end)) = (self.bounds(), output.bounds());
        end <= output_start || output_end <= start
    }
}
