//! `np.where` (`PyArray_Where` in `multiarray/multiarraymodule.c`).

use smallvec::SmallVec;

use super::{check_iteration, nonzero};
use crate::args::{Casting, Strides};
use crate::array::NdArray;
use crate::array::{broadcast_operands, can_cast};
use crate::bail;
use crate::cast::{CastOpts, get_cast};
use crate::create::{IntoArray, asarray, number_for};
use crate::dtype::{DType, ResultArg, result_type};
use crate::error::Result;
use crate::errstate;
use crate::index::advanced::kernels::{Element, with_element};
use crate::operand::Operand;
use crate::strided::{LoopNest, NestOrder};
use crate::ufunc::buffer::{Access, BufferedNest, BufferedOp, BufferedOpts};

/// Optional arguments of [`where_with`]: both or none.
#[derive(Clone, Debug, Default)]
pub struct WhereOpts {
    /// Elements for which the condition is true.
    pub x: Option<Operand>,
    /// All others.
    pub y: Option<Operand>,
    #[doc(hidden)]
    pub __more: (),
}

/// What [`where_with`] returns.
#[derive(Clone, Debug)]
pub enum Where {
    /// Elements of `x` and `y`.
    Array(NdArray),
    /// Without `x` and `y`: the positions where the condition is true, as from
    /// [`nonzero`].
    Positions(Vec<NdArray>),
}

/// Elements of `x` where `condition` is true, and those of `y` elsewhere. All three are
/// broadcast against each other. See [`nonzero`] for `np.where(condition)`.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::index::funcs::where_;
/// let a = NdArray::from_vec(vec![1.5, -2.0]);
/// let positive = NdArray::from_vec(vec![true, false]);
/// assert_eq!(where_(&positive, &a, 0)?.to_vec::<f64>()?, [1.5, 0.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn where_(
    condition: impl IntoArray,
    x: impl Into<Operand>,
    y: impl Into<Operand>,
) -> Result<NdArray> {
    select(&asarray(condition)?, &x.into(), &y.into())
}

/// `np.where(condition, x, y)` with `x` and `y` that may be missing.
pub fn where_with(condition: impl IntoArray, opts: &WhereOpts) -> Result<Where> {
    let condition = asarray(condition)?;
    match (&opts.x, &opts.y) {
        (None, None) => nonzero(&condition).map(Where::Positions),
        (Some(x), Some(y)) => select(&condition, x, y).map(Where::Array),
        _ => bail!(Value, "either both or neither of x and y should be given"),
    }
}

fn select(condition: &NdArray, x: &Operand, y: &Operand) -> Result<NdArray> {
    let dtype = result_type([ResultArg::from(x), ResultArg::from(y)])?;
    let to_array = |v: &Operand| match v {
        Operand::Array(a) => Ok(a.clone()),
        Operand::Weak(v) => number_for(v, &dtype, Casting::Safe),
    };
    let (x, y) = (to_array(x)?, to_array(y)?);
    if condition.dtype().has_fields() && !can_cast(condition.dtype(), &DType::BOOL, Casting::Unsafe)
    {
        bail!(
            Type,
            "Iterator operand 1 dtype could not be cast from {:?} to dtype('bool') according to \
             the rule 'unsafe'",
            condition.dtype()
        );
    }
    let shape = broadcast_operands(&[condition.shape(), x.shape(), y.shape()])?;
    check_iteration(&shape)?;
    let strides = |a: &NdArray| a.broadcast_strides(&shape).expect("shapes were broadcast");
    let st: [Strides; 3] = [strides(condition), strides(&x), strides(&y)];
    let like: SmallVec<[&[isize]; 3]> = st.iter().map(|s| &s[..]).collect();
    // SAFETY: all elements are written below.
    let out = unsafe { NdArray::uninit_k_order(&shape, &dtype, &like)? };

    let size = dtype.itemsize();
    let plain = !dtype.is_refcounted() && matches!(size, 1 | 2 | 4 | 8 | 16);
    let bool = DType::BOOL;
    if plain && condition.dtype() == &bool && x.dtype() == &dtype && y.dtype() == &dtype {
        let arrays = [&out, condition, &x, &y];
        let steps = [out.strides(), &st[0], &st[1], &st[2]];
        let ops: [_; 4] = std::array::from_fn(|i| (arrays[i].data_ptr(), steps[i]));
        let nest = LoopNest::new(&shape, &ops, NestOrder::Any);
        // SAFETY: the operands are elements of the arrays, and `out` is new.
        unsafe {
            nest.run(|p, s, n| {
                let (ptrs, steps) = ([p[0], p[1], p[2], p[3]], [s[0], s[1], s[2], s[3]]);
                with_element!(size, T => blend::<T>(ptrs, steps, n));
                Ok(())
            })?;
        }
        return Ok(out);
    }
    let ops = [
        operand(&out, out.strides(), &dtype, Access::Write),
        operand(condition, &st[0], &bool, Access::Read),
        operand(&x, &st[1], if plain { &dtype } else { x.dtype() }, Access::Read),
        operand(&y, &st[2], if plain { &dtype } else { y.dtype() }, Access::Read),
    ];
    let bufsize = errstate::current()?.bufsize;
    let opts = BufferedOpts { order: NestOrder::KNoFlip, bufsize, grow_inner: false, mask: None };
    let mut nest = BufferedNest::new(&shape, &ops, opts)?;
    // SAFETY: the operands are elements of the arrays, and `out` is new.
    unsafe {
        if !plain {
            let x_copy = get_cast(x.dtype(), &dtype, CastOpts::default())?;
            let y_copy = get_cast(y.dtype(), &dtype, CastOpts::default())?;
            nest.run(|run| {
                for i in 0..run.n as isize {
                    let at = |k: usize| run.ptrs[k].wrapping_offset(i * run.steps[k]);
                    let (copy, from) =
                        if *at(1) != 0 { (&x_copy, at(2)) } else { (&y_copy, at(3)) };
                    copy.call(from, 0, at(0), 0, 1)?;
                }
                Ok(())
            })?;
            return Ok(out);
        }
        nest.run(|run| {
            let steps = [run.steps[0], run.steps[1], run.steps[2], run.steps[3]];
            let ptrs = [run.ptrs[0], run.ptrs[1], run.ptrs[2], run.ptrs[3]];
            with_element!(size, T => blend::<T>(ptrs, steps, run.n));
            Ok(())
        })?;
    }
    Ok(out)
}

fn operand<'a>(
    a: &'a NdArray,
    strides: &'a [isize],
    loop_dtype: &'a DType,
    access: Access,
) -> BufferedOp<'a> {
    BufferedOp {
        ptr: a.data_ptr(),
        strides,
        aligned: a.is_aligned(),
        dtype: a.dtype(),
        loop_dtype,
        access,
        masked: false,
        reduces: false,
    }
}

/// `out = condition ? x : y` for plain elements.
#[inline(always)]
unsafe fn blend<T: Element>(ptrs: [*mut u8; 4], steps: [isize; 4], n: usize) {
    let size = size_of::<T>() as isize;
    // SAFETY (all blocks): valid according to the caller; bytes need no alignment.
    macro_rules! run {
        ($x:expr, $y:expr) => {
            for i in 0..n {
                let flag = unsafe { *ptrs[1].add(i) != 0 };
                let (x, y): (T, T) = ($x(i), $y(i));
                unsafe { (ptrs[0] as *mut T).add(i).write_unaligned(T::select(flag, x, y)) };
            }
        };
    }
    let (px, py) = (ptrs[2] as *const T, ptrs[3] as *const T);
    if n > 0 && steps[0] == size && steps[1] == 1 {
        // These become vector code.
        match (steps[2], steps[3]) {
            (sx, sy) if (sx, sy) == (size, size) => {
                return run!(|i| unsafe { px.add(i).read_unaligned() }, |i| unsafe {
                    py.add(i).read_unaligned()
                });
            }
            (sx, 0) if sx == size => {
                let y = unsafe { py.read_unaligned() };
                return run!(|i| unsafe { px.add(i).read_unaligned() }, |_| y);
            }
            (0, sy) if sy == size => {
                let x = unsafe { px.read_unaligned() };
                return run!(|_| x, |i| unsafe { py.add(i).read_unaligned() });
            }
            (0, 0) => {
                let (x, y) = unsafe { (px.read_unaligned(), py.read_unaligned()) };
                return run!(|_| x, |_| y);
            }
            _ => {}
        }
    }
    for i in 0..n as isize {
        let at = |k: usize| ptrs[k].wrapping_offset(i * steps[k]);
        unsafe {
            let from = if *at(1) != 0 { at(2) } else { at(3) };
            (at(0) as *mut T).write_unaligned((from as *const T).read_unaligned());
        }
    }
}
