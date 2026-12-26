//! The operands of a call, and the dtypes that a loop gives them
//! (`resolve_descriptors` in `ufunc_object.c`).

use super::dispatch::OperandType;
use super::literal::{Cell, check_conversion};
use super::resolvers::{self, Dtypes};
use super::{ArrayMethod, Literal, LoopFlags, LoopFn, Ufunc};
use crate::alloc::Allocated;
use crate::dtype::{DType, DTypeClass, cast_to_class, dtype_for_scalar};
use crate::error::{Error, Result};
use crate::flags::{ArrayFlags, Casting, Order};
use crate::raw::RawArray;
use smallvec::SmallVec;
use std::ops::Deref;
use std::ptr;

/// One operand of a ufunc on its way to the loop.
pub(super) enum Operand<'a> {
    /// An output for the call to allocate, or the first operand of a reduction
    /// that was given no output.
    Open,
    Array(&'a RawArray),
    /// A Python scalar that is not converted yet.
    Literal(&'a Literal),
    /// A converted scalar, or a copy of a 0-d array. The class is that of the
    /// Python scalar as long as the value is still the one given by the user.
    Cell(Cell, DTypeClass),
    /// A converted copy of a small array.
    Copy(Box<Allocated>),
    /// Something of which only the dtype is known. The class is an abstract one
    /// for a Python scalar.
    Type(DType, DTypeClass),
}

pub(super) type Operands<'a> = SmallVec<[Operand<'a>; 4]>;

/// The parts of an array that loops look at.
#[derive(Clone, Copy)]
pub(super) struct View<'a> {
    pub data: *mut u8,
    pub shape: &'a [isize],
    pub strides: &'a [isize],
    pub dtype: &'a DType,
    pub flags: ArrayFlags,
}

impl<'a> From<&'a RawArray> for View<'a> {
    #[inline]
    fn from(array: &'a RawArray) -> View<'a> {
        View {
            data: array.data,
            shape: &array.shape,
            strides: &array.strides,
            dtype: &array.dtype,
            flags: array.flags,
        }
    }
}

impl Operand<'_> {
    /// What dispatching sees, `None` for open operands.
    pub fn op_type(&self) -> Option<OperandType<'_>> {
        match self {
            Operand::Open => None,
            Operand::Array(array) => Some(OperandType::new(&array.dtype)),
            Operand::Literal(literal) => Some(OperandType::literal(literal.class())),
            Operand::Cell(cell, class) => Some(OperandType {
                dtype: cell.dtype(),
                class: *class,
            }),
            Operand::Copy(copy) => Some(OperandType::new(&copy.raw().dtype)),
            Operand::Type(dtype, class) => Some(OperandType {
                dtype,
                class: *class,
            }),
        }
    }

    /// The operand as an array. The pointer into a cell is valid until the operand
    /// is moved.
    #[inline]
    pub fn view(&self) -> Option<View<'_>> {
        match self {
            Operand::Array(array) => Some(View::from(*array)),
            Operand::Copy(copy) => Some(View::from(copy.raw())),
            Operand::Cell(cell, _) => Some(View {
                data: cell.as_ptr(),
                shape: &[],
                strides: &[],
                dtype: cell.dtype(),
                flags: ArrayFlags::C_CONTIGUOUS | ArrayFlags::F_CONTIGUOUS | ArrayFlags::ALIGNED,
            }),
            Operand::Open | Operand::Literal(_) | Operand::Type(..) => None,
        }
    }

    /// Like [`view`](Self::view), as an array of its own.
    pub fn to_raw(&self) -> Option<RawArray> {
        match self {
            Operand::Array(array) => Some((*array).clone()),
            Operand::Copy(copy) => Some(copy.raw().clone()),
            Operand::Cell(cell, _) => Some(RawArray::scalar(cell.as_ptr(), cell.dtype().clone())),
            Operand::Open | Operand::Literal(_) | Operand::Type(..) => None,
        }
    }

    /// Tells whether two operands are the same array object to the caller.
    pub fn identity(&self) -> usize {
        match self {
            Operand::Array(array) => ptr::from_ref(*array).addr(),
            _ => 0,
        }
    }

    #[inline]
    pub fn dtype(&self) -> Option<&DType> {
        match self {
            Operand::Array(array) => Some(&array.dtype),
            Operand::Cell(cell, _) => Some(cell.dtype()),
            Operand::Copy(copy) => Some(&copy.raw().dtype),
            Operand::Type(dtype, _) => Some(dtype),
            Operand::Open | Operand::Literal(_) => None,
        }
    }

    /// Replaces a Python scalar by an element of the dtype that suits a loop with
    /// class `wanted` (`npy_find_descr_for_scalar`,
    /// `npy_update_operand_for_scalar`). `fixed` is the class if the user's
    /// signature has one for this operand.
    fn convert_scalar(
        &mut self,
        fixed: Option<DTypeClass>,
        wanted: DTypeClass,
        casting: Casting,
    ) -> Result<()> {
        let class = match self {
            Operand::Literal(literal) => literal.class(),
            Operand::Type(_, class) if !matches!(class, DTypeClass::Num(_)) => *class,
            _ => return Ok(()),
        };
        let own = DType::builtin_ref(class.default_num());
        let mut dtype = dtype_for_scalar(own, fixed.unwrap_or(class), wanted);
        match self {
            Operand::Literal(literal) => dtype = literal.fit(dtype)?,
            // Nobody knows how long the text of the scalar is.
            _ if dtype.num().is_string() => {
                check_conversion(class, &dtype.with_itemsize(0), casting)?;
            }
            _ => {}
        }
        check_conversion(class, &dtype, casting)?;
        self.set_scalar(class, dtype)
    }

    /// Gives a Python scalar the dtype. It counts as an ordinary operand from then
    /// on, except for a `float` or `complex` that did not have to be converted.
    fn set_scalar(&mut self, class: DTypeClass, dtype: DType) -> Result<()> {
        let is_unchanged =
            class != DTypeClass::PyInt && DType::builtin_ref(class.default_num()).equiv(&dtype);
        let class = if is_unchanged {
            class
        } else {
            DTypeClass::Num(dtype.num())
        };
        *self = match self {
            Operand::Literal(literal) if !Cell::can_hold(&dtype) => {
                let copy = Allocated::zeros(&[], dtype, Order::C)?;
                // SAFETY: the array has a single element, made of zeros.
                unsafe { literal.store(&copy.raw().dtype, copy.raw().data)? };
                Operand::Copy(Box::new(copy))
            }
            Operand::Literal(literal) => Operand::Cell(Cell::new(literal, dtype)?, class),
            _ => Operand::Type(dtype, class),
        };
        Ok(())
    }
}

/// The dtypes of a call: a loop's own if the operands have exactly these.
pub(super) enum LoopDtypes<'a> {
    Shared(&'a [DType]),
    Owned(Dtypes),
}

impl Deref for LoopDtypes<'_> {
    type Target = [DType];

    #[inline]
    fn deref(&self) -> &[DType] {
        match self {
            LoopDtypes::Shared(dtypes) => dtypes,
            LoopDtypes::Owned(dtypes) => dtypes,
        }
    }
}

/// What a call will run.
pub(super) struct Selection<'a> {
    pub method: &'a ArrayMethod,
    pub dtypes: LoopDtypes<'a>,
    /// Replaces the method's own loop because of the values of scalars.
    pub func: Option<LoopFn>,
}

/// Finds the dtypes for a method that dispatching has chosen, and converts Python
/// scalars to them. `fixed` holds the classes given by the user, and may be empty.
pub(super) fn resolve<'a>(
    ufunc: &'a Ufunc,
    method: &'a ArrayMethod,
    operands: &mut [Operand<'_>],
    fixed: &[Option<DTypeClass>],
    casting: Casting,
) -> Result<Selection<'a>> {
    if method.inspect.is_some() {
        return resolve_with_scalars(method, operands);
    }
    let mut given: SmallVec<[Option<DType>; 4]> = SmallVec::new();
    // Most operands have the dtypes of the method, or will be cast to them.
    let mut are_default = !method.defaults.is_empty();
    for i in 0..operands.len() {
        operands[i].convert_scalar(fixed.get(i).copied().flatten(), method.classes[i], casting)?;
        let dtype = operands[i].dtype();
        if are_default && dtype.is_none_or(|dtype| dtype.ptr_eq(&method.defaults[i])) {
            continue;
        }
        let dtype = match (dtype, method.classes[i]) {
            (Some(dtype), DTypeClass::Num(num)) => Some(cast_to_class(dtype, num)?),
            _ => None,
        };
        if are_default {
            if dtype
                .as_ref()
                .is_none_or(|dtype| dtype.ptr_eq(&method.defaults[i]))
            {
                continue;
            }
            are_default = false;
            let defaults = operands[..i].iter().zip(&method.defaults);
            given.extend(
                defaults.map(|(operand, default)| operand.dtype().map(|_| default.clone())),
            );
        }
        given.push(dtype);
    }
    if are_default {
        return Ok(Selection {
            method,
            dtypes: LoopDtypes::Shared(&method.defaults),
            func: None,
        });
    }
    if method.by_type_resolver {
        let types: SmallVec<[_; 4]> = operands.iter().map(Operand::op_type).collect();
        let dtypes = resolvers::resolve(ufunc, casting, &types, None)?;
        return Ok(Selection {
            method,
            dtypes: LoopDtypes::Owned(dtypes),
            func: None,
        });
    }
    let resolution = (method.resolve)(method, &given)?;
    if !resolution.casting.permitted_by(casting) {
        return Err(Error::type_(format!(
            "The ufunc implementation for {} with the given dtype signature is not possible under \
             the casting rule '{casting}'",
            ufunc.name
        )));
    }
    Ok(Selection {
        method,
        dtypes: LoopDtypes::Owned(resolution.dtypes),
        func: None,
    })
}

/// [`resolve`] for methods that look at the values of Python scalars.
fn resolve_with_scalars<'a>(
    method: &'a ArrayMethod,
    operands: &mut [Operand<'_>],
) -> Result<Selection<'a>> {
    let scalars: SmallVec<[Option<&Literal>; 4]> = operands[..method.nin]
        .iter()
        .zip(&method.classes)
        .map(|(operand, class)| match operand {
            Operand::Literal(literal) if literal.class() == *class => Some(*literal),
            _ => None,
        })
        .collect();
    let func = method.inspect.and_then(|inspect| inspect(method, &scalars));
    let given: SmallVec<[Option<DType>; 4]> = operands
        .iter()
        .map(|operand| operand.op_type().map(|operand| operand.dtype.clone()))
        .collect();
    let dtypes = (method.resolve)(method, &given)?.dtypes;
    for (operand, dtype) in operands[..method.nin].iter_mut().zip(&dtypes) {
        match operand {
            // The loop does not look at the scalar, which may not fit.
            Operand::Literal(_) if func.is_some() => {
                let class = DTypeClass::Num(dtype.num());
                *operand = Operand::Cell(Cell::zeroed(dtype.clone()), class);
            }
            Operand::Literal(literal) => {
                let class = literal.class();
                operand.set_scalar(class, dtype.clone())?;
            }
            Operand::Type(_, class) if !matches!(class, DTypeClass::Num(_)) => {
                let class = *class;
                operand.set_scalar(class, dtype.clone())?;
            }
            _ => {}
        }
    }
    Ok(Selection {
        method,
        dtypes: LoopDtypes::Owned(dtypes),
        func,
    })
}

/// Fails if operands cannot be cast to the loop's dtypes, or outputs from them
/// (`validate_casting`).
pub(super) fn validate_casting(
    ufunc: &Ufunc,
    method: &ArrayMethod,
    operands: &[Option<OperandType<'_>>],
    dtypes: &[DType],
    casting: Casting,
) -> Result<()> {
    if method.by_type_resolver {
        // The type resolver has checked it already.
        return Ok(());
    }
    let (inputs, outputs) = operands.split_at(ufunc.nin);
    if method.flags.contains(LoopFlags::FORCE_CAST_INPUTS) {
        return resolvers::validate_output_casting(ufunc, casting, outputs, &dtypes[ufunc.nin..]);
    }
    let inputs: SmallVec<[_; 4]> = inputs.iter().copied().flatten().collect();
    resolvers::validate_casting(ufunc, casting, &inputs, outputs, dtypes)
}
