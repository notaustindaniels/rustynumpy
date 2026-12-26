//! `np.choose` (`PyArray_Choose` in `multiarray/item_selection.c`,
//! `PyArray_ConvertToCommonType` in `multiarray/convert_datatype.c`).

use smallvec::SmallVec;

use super::mode::wrap_around;
use super::{ClipMode, Sequence, overlap, positions};
use crate::args::{Casting, Order, Strides};
use crate::array::NdArray;
use crate::array::broadcast;
use crate::cast::{cast_error, equiv_types};
use crate::create::{IntoArray, asarray};
use crate::dtype::{ResultArg, can_cast_dtypes, result_type};
use crate::error::Result;
use crate::index::advanced::kernels::Mover;
use crate::operand::Operand;
use crate::strided::{LoopNest, NestOrder};
use crate::{bail, err};

/// Optional arguments of [`choose_with`].
#[derive(Clone, Debug, Default)]
pub struct ChooseOpts {
    /// Array for the result. It must have the right shape.
    pub out: Option<NdArray>,
    /// What to do with numbers for which there is no choice.
    pub mode: ClipMode,
    #[doc(hidden)]
    pub __more: (),
}

/// Pick each element from one of the choices: that whose number is in `a`. All arrays are
/// broadcast against each other. `choices` is a list of up to 63 arrays and numbers, or an
/// array whose first axis counts the choices.
pub fn choose(a: impl IntoArray, choices: impl Into<Sequence>) -> Result<NdArray> {
    choose_with(a, choices, &ChooseOpts::default())
}

/// `np.choose(a, choices, out, mode)`
pub fn choose_with(
    a: impl IntoArray,
    choices: impl Into<Sequence>,
    opts: &ChooseOpts,
) -> Result<NdArray> {
    let choices = common_type(choices.into())?;
    let index = positions(asarray(a)?, Casting::Safe)?;
    let shapes: Vec<&[usize]> = choices.iter().chain([&index]).map(|a| a.shape()).collect();
    let shape = broadcast(&shapes)?;
    let dtype = choices[0].dtype();
    // SAFETY: all elements are written below.
    let new = || unsafe { NdArray::uninit(shape.clone(), dtype, Order::C) };
    let out = match &opts.out {
        None => new()?,
        Some(out) => {
            if out.shape() != &shape[..] {
                bail!(Type, "choose: invalid shape for output array.");
            }
            out.require_writeable("output array")?;
            // An error must leave `out` as it was.
            let copy = opts.mode == ClipMode::Raise
                || overlap(out, &index)
                || choices.iter().any(|c| overlap(out, c))
                || !equiv_types(dtype, out.dtype());
            if copy { new()? } else { out.clone() }
        }
    };

    let out_strides = Strides::from_slice(out.strides());
    let strides_of = |a: &NdArray| a.broadcast_strides(&shape).expect("shapes were broadcast");
    let strides: SmallVec<[Strides; 6]> = choices.iter().chain([&index]).map(strides_of).collect();
    // Without strides of its own, `out` would be written as if it were contiguous. NumPy
    // does that, and writes to memory between or behind the elements.
    let mut ops: SmallVec<[(*mut u8, &[isize]); 8]> =
        choices.iter().chain([&index]).zip(&strides).map(|(a, s)| (a.data_ptr(), &s[..])).collect();
    ops.push((out.data_ptr(), &out_strides));
    let n = choices.len();
    let mover = Mover::new(dtype, out.dtype())?;
    let count = n as isize;
    let nest = LoopNest::new(&shape, &ops, NestOrder::C);
    // SAFETY: elements of the arrays. `out` does not overlap with the others.
    unsafe {
        nest.run(|p, s, len| {
            let at = |k: usize, i: usize| p[k].wrapping_offset(i as isize * s[k]);
            for i in 0..len {
                let k = (at(n, i) as *const isize).read();
                let k = match opts.mode {
                    _ if (0..count).contains(&k) => k,
                    ClipMode::Raise => bail!(Value, "invalid entry in choice array"),
                    ClipMode::Wrap => wrap_around(k, count),
                    ClipMode::Clip => k.clamp(0, count - 1),
                };
                mover.gather(at(k as usize, i), &[0], at(n + 1, i), 0)?;
            }
            Ok(())
        })?
    };
    match &opts.out {
        None => Ok(out),
        Some(given) => {
            if out.data_ptr() != given.data_ptr() {
                given.assign(&out)?;
            }
            Ok(given.clone())
        }
    }
}

impl NdArray {
    /// `a.choose(choices)`: see [`choose`].
    pub fn choose(&self, choices: impl Into<Sequence>) -> Result<NdArray> {
        choose(self, choices)
    }

    /// `a.choose(choices, out, mode)`: see [`choose`].
    pub fn choose_with(&self, choices: impl Into<Sequence>, opts: &ChooseOpts) -> Result<NdArray> {
        choose_with(self, choices, opts)
    }
}

/// The items as arrays of one dtype.
fn common_type(choices: Sequence) -> Result<Vec<NdArray>> {
    let of_array = matches!(choices, Sequence::Array(_));
    let items = choices.items().ok_or_else(|| err!(Type, "iteration over a 0-d array"))?;
    if items.is_empty() {
        bail!(Value, "0-length sequence.");
    }
    if of_array {
        return items.iter().map(Operand::to_array).collect();
    }
    let dtype = result_type(items.iter().map(ResultArg::from))?;
    // Which of several equivalent dtypes the result has depends on the first array.
    let convert = |item: &Operand| match item.to_array()? {
        a if equiv_types(a.dtype(), &dtype)
            && (a.dtype().is_same(&dtype)
                || a.is_c_contiguous() && a.is_aligned() && a.is_writeable()) =>
        {
            Ok(a)
        }
        // Strings of fixed width have a common dtype with `StringDType`, but no safe cast to it.
        a if matches!(item, Operand::Array(_))
            && !can_cast_dtypes(a.dtype(), &dtype, Casting::Safe) =>
        {
            Err(cast_error(a.dtype(), &dtype, Casting::Safe, a.ndim() == 0))
        }
        a => a.astype(&dtype),
    };
    items.iter().map(convert).collect()
}
