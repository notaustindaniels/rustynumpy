//! Operands whose axes do not simply line up from the right: the `op_axes` of NumPy's
//! iterator (`npyiter_fill_axisdata`, `npyiter_new_temp_array` in
//! `multiarray/nditer_constr.c`).

use smallvec::SmallVec;

use crate::args::{Dims, Strides};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::DType;
use crate::error::Result;
use crate::strided::best_axis_order;

/// What an axis of the iteration is for an operand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::ufunc) enum OpAxis {
    /// This axis of the operand.
    Own(usize),
    /// The operand does not have it and is repeated.
    New,
    /// The operand is reduced along it. It is an axis of length 1 of the operand, or
    /// does not exist there.
    Reduced(Option<usize>),
}

impl OpAxis {
    fn own(self) -> Option<usize> {
        match self {
            OpAxis::Own(axis) | OpAxis::Reduced(Some(axis)) => Some(axis),
            _ => None,
        }
    }
    /// The number that NumPy uses.
    fn code(self) -> isize {
        const REDUCTION: isize = 1 << 30;
        match self {
            OpAxis::Own(axis) => axis as isize,
            OpAxis::New => -1,
            OpAxis::Reduced(Some(axis)) => REDUCTION + axis as isize,
            OpAxis::Reduced(None) => REDUCTION - 1,
        }
    }
}

/// An operand of the iteration.
pub(in crate::ufunc) struct IterOp<'a> {
    /// Shape and strides; `None` for an output that will be allocated.
    pub layout: Option<(&'a [usize], &'a [isize])>,
    /// One entry per axis of the iteration; `None` if the axes line up from the right.
    pub axes: Option<&'a [OpAxis]>,
    pub reads: bool,
    pub writes: bool,
    /// The operand must have the shape of the iteration.
    pub no_broadcast: bool,
}

impl<'a> IterOp<'a> {
    pub fn input(a: &'a NdArray, axes: Option<&'a [OpAxis]>) -> IterOp<'a> {
        let layout = Some((a.shape(), a.strides()));
        IterOp { layout, axes, reads: true, writes: false, no_broadcast: false }
    }
    pub fn output(a: Option<&'a NdArray>, axes: Option<&'a [OpAxis]>) -> IterOp<'a> {
        let layout = a.map(|a| (a.shape(), a.strides()));
        IterOp { layout, axes, reads: true, writes: true, no_broadcast: true }
    }
}

/// The common shape and how the operands run along it.
pub(in crate::ufunc) struct AxisData {
    pub shape: Dims,
    /// Strides of every operand per axis of the iteration; 0 where it is repeated, has a
    /// single element or is not allocated yet.
    pub strides: SmallVec<[Strides; 4]>,
    /// Which operands are written and repeated.
    pub reduces: SmallVec<[bool; 4]>,
    /// Number of steps; `None` if there are too many.
    pub size: Option<usize>,
}

impl AxisData {
    /// Order of the axes that `order='K'` gives, outermost first.
    pub fn k_order(&self) -> SmallVec<[usize; 4]> {
        if self.shape.len() < 2 {
            return (0..self.shape.len()).collect();
        }
        let strides: SmallVec<[&[isize]; 4]> = self.strides.iter().map(|s| &s[..]).collect();
        best_axis_order(&self.shape, &strides)
    }

    /// The axes along which no operand goes forward, but some go backward. NumPy's iterator
    /// turns them around if all operands are given (`npyiter_flip_negative_strides`).
    /// Copies of operands do not count, so this has to be called before [`Self::replace`].
    pub fn backward(&self) -> SmallVec<[bool; 4]> {
        let steps = |d: usize| self.strides.iter().map(move |s| s[d]);
        (0..self.shape.len()).map(|d| steps(d).all(|s| s <= 0) && steps(d).any(|s| s < 0)).collect()
    }

    /// Let operand `op` run along `array`.
    pub fn replace(&mut self, op: usize, array: &NdArray, axes: Option<&[OpAxis]>) {
        let ndim = self.shape.len();
        for d in 0..ndim {
            let own = match axes {
                Some(axes) => axes[d].own(),
                None => (d + array.ndim()).checked_sub(ndim),
            };
            if let Some(axis) = own
                && array.shape()[axis] != 1
            {
                self.strides[op][d] = array.strides()[axis];
            }
        }
    }
}

/// Text of a shape in which negative entries are new axes (`convert_shape_to_string`).
fn shape_text(shape: &[isize]) -> String {
    let entries: SmallVec<[String; 4]> = shape
        .iter()
        .skip_while(|n| **n < 0)
        .map(|n| if *n < 0 { "newaxis".to_owned() } else { n.to_string() })
        .collect();
    // The comma of a tuple with one entry depends on the axes left out, too.
    match shape {
        [n] if *n >= 0 => format!("({n},)"),
        _ => format!("({})", entries.join(",")),
    }
}

fn plain_text(shape: &[usize]) -> String {
    let shape: SmallVec<[isize; 4]> = shape.iter().map(|n| *n as isize).collect();
    shape_text(&shape)
}

/// Shape of an operand along the axes of the iteration.
fn remapped(own: &[usize], axes: impl Iterator<Item = isize>) -> SmallVec<[isize; 4]> {
    axes.map(|i| own.get(i as usize).map_or(-1, |n| *n as isize)).collect()
}

#[cold]
fn broadcast_error(ops: &[IterOp], given: Option<&[Option<usize>]>) -> crate::error::Error {
    let mut text = String::new();
    let mapped = ops.iter().any(|op| op.axes.is_some());
    for op in ops {
        let Some((own, _)) = op.layout else { continue };
        text += &plain_text(own);
        if let Some(axes) = op.axes {
            let along = axes.iter().map(|a| a.own().map_or(-1, |i| i as isize));
            text += "->";
            text += &shape_text(&remapped(own, along));
        }
        text += " ";
    }
    let requested = given.map_or(String::new(), |shape| {
        let shape: SmallVec<[isize; 4]> =
            shape.iter().map(|n| n.map_or(-1, |n| n as isize)).collect();
        format!(" and requested shape {}", shape_text(&shape))
    });
    let kind = if mapped { "remapped shapes [original->remapped]:" } else { "shapes" };
    crate::err!(Value, "operands could not be broadcast together with {kind} {text}{requested}")
}

#[cold]
fn different_error(op: &IterOp, shape: &[usize]) -> crate::error::Error {
    let own = op.layout.map_or(&[][..], |(own, _)| own);
    let output = if op.reads && !op.writes { "" } else { "output " };
    // NumPy goes through the axes in reverse here.
    let mapped = op.axes.map_or(String::new(), |axes| {
        let axes = axes.iter().rev().map(|a| a.code());
        format!(" [remapped to {}]", shape_text(&remapped(own, axes)))
    });
    let (own, shape) = (plain_text(own), plain_text(shape));
    crate::err!(
        Value,
        "non-broadcastable {output}operand with shape {own}{mapped} doesn't match the broadcast \
         shape {shape}"
    )
}

/// Broadcast the operands over `ndim` axes. `given` holds the lengths that are known
/// already. `reduce_ok`: outputs may be repeated.
pub(in crate::ufunc) fn fill_axis_data(
    ops: &[IterOp],
    ndim: usize,
    given: Option<&[Option<usize>]>,
    reduce_ok: bool,
) -> Result<AxisData> {
    let mut shape: Dims = match given {
        Some(given) => given.iter().map(|n| n.unwrap_or(1)).collect(),
        None => Dims::from_elem(1, ndim),
    };
    for (iop, op) in ops.iter().enumerate() {
        let Some((own, _)) = op.layout else { continue };
        let mut join = |d: usize, n: usize| {
            if shape[d] == 1 {
                shape[d] = n;
            }
            shape[d] == n || n == 1
        };
        let fits = match op.axes {
            None if own.len() > ndim => {
                bail!(Value, "input operand has more dimensions than allowed by the axis remapping")
            }
            None => own.iter().enumerate().all(|(i, &n)| join(i + ndim - own.len(), n)),
            Some(axes) => {
                let mut fits = true;
                for (d, axis) in axes.iter().enumerate() {
                    let Some(axis) = axis.own() else { continue };
                    let Some(&n) = own.get(axis) else {
                        bail!(
                            Value,
                            "Iterator input op_axes[{iop}][{}] (=={axis}) is not a valid axis of \
                             op[{iop}], which has {} dimensions ",
                            ndim - d - 1,
                            own.len()
                        );
                    };
                    fits = join(d, n);
                    if !fits {
                        break;
                    }
                }
                fits
            }
        };
        if !fits {
            return Err(broadcast_error(ops, given));
        }
    }
    let stretched = |given: &[Option<usize>]| {
        given.iter().zip(&shape).any(|(given, n)| *given == Some(1) && *n != 1)
    };
    if given.is_some_and(stretched) {
        return Err(broadcast_error(ops, given));
    }

    let mut data = AxisData {
        strides: ops.iter().map(|_| Strides::from_elem(0, ndim)).collect(),
        reduces: SmallVec::from_elem(false, ops.len()),
        size: shape.iter().try_fold(1isize, |all, &n| all.checked_mul(n as isize)).map(|n| n as _),
        shape,
    };
    for back in 0..ndim {
        let d = ndim - back - 1;
        let length = data.shape[d];
        for (iop, op) in ops.iter().enumerate() {
            let (axis, name) = match op.axes {
                None => match op.layout {
                    None => continue,
                    Some((own, _)) => {
                        let axis = own.len().checked_sub(back + 1);
                        if length == 1 && axis.is_none() && op.no_broadcast {
                            return Err(different_error(op, &data.shape));
                        }
                        (axis, back as isize)
                    }
                },
                Some(axes) => match axes[d] {
                    OpAxis::Reduced(axis) => {
                        data.reduces[iop] = true;
                        if let (Some(axis), Some((own, _))) = (axis, op.layout)
                            && own[axis] != 1
                        {
                            bail!(
                                Value,
                                "operand was set up as a reduction along axis {axis}, but the \
                                 length of the axis is {} (it has to be 1)",
                                own[axis]
                            );
                        }
                        continue;
                    }
                    other => (other.own(), other.code()),
                },
            };
            if length == 1 {
                continue;
            }
            match (axis, op.layout) {
                (Some(axis), Some((own, strides))) if own[axis] != 1 => {
                    data.strides[iop][d] = strides[axis];
                    continue;
                }
                // Strides are known after the allocation.
                (Some(_), None) => continue,
                (Some(_), Some(_)) | (None, Some(_)) if op.no_broadcast && !is_new(op, d) => {
                    return Err(different_error(op, &data.shape));
                }
                _ => {}
            }
            if op.writes {
                if !reduce_ok {
                    bail!(
                        Value,
                        "output operand requires a reduction along dimension {name}, but the \
                         reduction is not enabled. The dimension size of 1 does not match the \
                         expected output shape."
                    );
                }
                if !op.reads {
                    bail!(
                        Value,
                        "output operand requires a reduction, but is flagged as write-only, not \
                         read-write"
                    );
                }
                data.reduces[iop] = true;
            }
        }
    }
    Ok(data)
}

/// Was the operand told to be repeated along this axis?
fn is_new(op: &IterOp, d: usize) -> bool {
    op.axes.is_some_and(|axes| axes[d] == OpAxis::New)
}

/// Memory for an operand, contiguous in the order of the iteration. `order` lists the
/// axes of the iteration, outermost first. `own` is the shape of the operand if it is
/// known; axes that take no part in the iteration become the innermost ones.
///
/// # Safety
/// See [`NdArray::uninit`].
pub(in crate::ufunc) unsafe fn new_temp_array(
    data: &AxisData,
    order: &[usize],
    axes: Option<&[OpAxis]>,
    own: Option<&[usize]>,
    dtype: &DType,
) -> Result<NdArray> {
    let ndim = data.shape.len();
    let own_ndim = match (own, axes) {
        (Some(own), _) => own.len(),
        (None, Some(axes)) => axes.iter().filter(|a| a.own().is_some()).count(),
        (None, None) => ndim,
    };
    let mut shape = Dims::from_elem(1, own_ndim);
    // Innermost first. An axis that takes no part has no place yet.
    let mut inner: SmallVec<[usize; 4]> = SmallVec::new();
    for &d in order.iter().rev() {
        let axis = match axes {
            Some(axes) => axes[d].own(),
            None => (d + own_ndim).checked_sub(ndim),
        };
        let Some(axis) = axis else { continue };
        inner.push(axis);
        if axes.is_none_or(|axes| !matches!(axes[d], OpAxis::Reduced(_))) {
            shape[axis] = data.shape[d];
        }
    }
    let mut memory_order: SmallVec<[usize; 4]> = inner.iter().rev().copied().collect();
    memory_order.extend((0..own_ndim).filter(|axis| !inner.contains(axis)));
    let shape = own.unwrap_or(&shape);
    // SAFETY: the caller fills the array, and every axis is listed once.
    unsafe { NdArray::uninit_axis_order(shape, dtype, &memory_order) }
}
