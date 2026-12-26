//! Short cut for the most frequent calls: numbers and times in native byte order that need no
//! conversion, a loop that was used before, and operands that one run of it can cover.
//!
//! It gives the results of the long way, or leaves the call to it. A call on small arrays
//! spends most of its time with preparations, so nothing is allocated or copied here
//! except for the result.

use rustynumpy_math::fpe::FpFlags;
use smallvec::SmallVec;

use super::UFuncOpts;
use super::operand::{Slot, simple_number};
use super::run::{Flat, run_flat};
use crate::args::{Casting, Order};
use crate::array::NdArray;
use crate::cast::equiv_types;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::Result;
use crate::operand::Operand;
use crate::ufunc::dispatch::KeyBuilder;
use crate::ufunc::{LoopCtx, UFunc};

/// Class of a number in native byte order without metadata.
#[inline]
pub(super) fn plain_class(dtype: &DType) -> Option<DTypeClass> {
    let num = dtype.num();
    let plain = (num.is_number() || num.is_bool()) && !dtype.is_swapped() && dtype.ext().is_none();
    plain.then_some(DTypeClass::Concrete(num))
}

/// Class of a date or time span in native byte order without metadata.
#[inline]
pub(super) fn time_class(dtype: &DType) -> Option<DTypeClass> {
    let plain = dtype.num().is_datetime() && !dtype.is_swapped() && dtype.ext().is_none();
    plain.then_some(DTypeClass::Concrete(dtype.num()))
}

/// Can a plain number of class `number` become an element of `class` without questions?
#[inline]
fn adapts(number: DTypeClass, class: DTypeClass) -> bool {
    let DTypeClass::Concrete(class) = class else { return false };
    match number {
        DTypeClass::PyInt => class.is_number(),
        DTypeClass::PyFloat => class.is_float() || class.is_complex(),
        _ => class.is_complex(),
    }
}

impl UFunc {
    /// Does a call with these options have nothing special?
    #[inline]
    fn is_simple(&self, opts: &UFuncOpts) -> bool {
        opts.mask.is_none()
            && opts.signature.is_empty()
            && opts.axes.is_none()
            && opts.axis.is_none()
            && opts.keepdims.is_none()
            && opts.out.len() <= 1
            && !matches!(opts.casting, Casting::Equiv | Casting::SameValue)
    }

    /// Returns the floating point errors, and a new output in `result`; `None` if this is not a
    /// simple case.
    ///
    /// `consume`: the memory of temporary inputs may be used for the result.
    #[inline(always)]
    pub(super) fn call_simple<const N: usize>(
        &self,
        inputs: &[Operand; N],
        out: Option<&NdArray>,
        order: Order,
        consume: bool,
        result: &mut Option<NdArray>,
    ) -> Result<Option<FpFlags>> {
        if (self.nin, self.nout) != (N, 1) || self.signature.is_some() || self.in_place != 0 {
            return Ok(None);
        }
        let mut key = KeyBuilder::default();
        let mut arrays = 0;
        for op in inputs {
            let class = match op {
                Operand::Array(a) if a.is_aligned() => {
                    arrays += 1;
                    plain_class(a.dtype())
                }
                Operand::Weak(w) => Some(w.class()),
                _ => None,
            };
            let Some(class) = class else {
                return self.call_on_times(inputs, out, order, consume, result);
            };
            key.input(class);
        }
        if arrays == 0 {
            return Ok(None);
        }
        let Some((def, dtypes)) = self.known_plain_loop(key.finish(1)) else { return Ok(None) };
        let dtypes = &dtypes[..=N];

        let mut slots = [const { Slot::ZERO }; N];
        for i in 0..N {
            match &inputs[i] {
                Operand::Array(a) if a.dtype().num() == dtypes[i].num() => {}
                Operand::Weak(w) if adapts(w.class(), dtypes[i].class()) => {
                    let Some(value) = simple_number(w, &dtypes[i]) else { return Ok(None) };
                    slots[i] = value;
                }
                _ => return Ok(None),
            }
        }
        if let Some(out) = out
            && !(out.is_writeable()
                && out.is_aligned()
                && plain_class(out.dtype()) == Some(def.types[N]))
        {
            return Ok(None);
        }
        let flat: [Flat; N] = std::array::from_fn(|i| match &inputs[i] {
            Operand::Array(a) => Flat::array(a),
            Operand::Weak(_) => Flat::element(&slots[i]),
        });
        let ctx = LoopCtx { ufunc: self, dtypes, static_data: &def.data, data: None };
        run_flat(&ctx, def.func, def.flags, flat, out, order, consume.then_some(inputs), result)
    }

    /// [`UFunc::call_simple`] for dates and time spans that all have the same unit, perhaps
    /// together with numbers. Then the type resolver has nothing to decide: the loop is the one
    /// for the types of the operands, and its results have their unit.
    #[inline(never)]
    fn call_on_times<const N: usize>(
        &self,
        inputs: &[Operand; N],
        out: Option<&NdArray>,
        order: Order,
        consume: bool,
        result: &mut Option<NdArray>,
    ) -> Result<Option<FpFlags>> {
        let mut key = KeyBuilder::default();
        let mut unit = None;
        for op in inputs {
            key.input(match op {
                Operand::Array(a) if a.is_aligned() => {
                    if let Some(class) = time_class(a.dtype()) {
                        let own = a.dtype().datetime_meta();
                        if *unit.get_or_insert(own) != own {
                            return Ok(None);
                        }
                        class
                    } else if let Some(class) = plain_class(a.dtype()) {
                        class
                    } else {
                        return Ok(None);
                    }
                }
                Operand::Weak(w) => w.class(),
                _ => return Ok(None),
            });
        }
        let (Some(unit), Some(def)) = (unit, self.known_time_loop(key.finish(1))) else {
            return Ok(None);
        };
        let dtypes: SmallVec<[DType; 4]> = (def.types.iter())
            .map(|class| match class {
                DTypeClass::Concrete(TypeNum::DateTime) => DType::datetime(unit),
                DTypeClass::Concrete(TypeNum::TimeDelta) => DType::timedelta(unit),
                number => number.default_dtype(),
            })
            .collect();

        let mut slots = [const { Slot::ZERO }; N];
        for i in 0..N {
            match &inputs[i] {
                // `int64` has two names, and the loops use the other one.
                Operand::Array(a) if equiv_types(a.dtype(), &dtypes[i]) => {}
                Operand::Weak(w) if adapts(w.class(), dtypes[i].class()) => {
                    let Some(value) = simple_number(w, &dtypes[i]) else { return Ok(None) };
                    slots[i] = value;
                }
                _ => return Ok(None),
            }
        }
        if out.is_some_and(|out| {
            !(out.is_writeable() && out.is_aligned() && equiv_types(out.dtype(), &dtypes[N]))
        }) {
            return Ok(None);
        }
        let flat: [Flat; N] = std::array::from_fn(|i| match &inputs[i] {
            Operand::Array(a) => Flat::array(a),
            Operand::Weak(_) => Flat::element(&slots[i]),
        });
        let ctx = LoopCtx { ufunc: self, dtypes: &dtypes, static_data: &def.data, data: None };
        run_flat(&ctx, def.func, def.flags, flat, out, order, consume.then_some(inputs), result)
    }

    /// [`UFunc::call_simple`] for any number of inputs.
    #[inline]
    pub(super) fn call_simple_with(
        &self,
        inputs: &[Operand],
        opts: &UFuncOpts,
        result: &mut Option<NdArray>,
    ) -> Result<Option<FpFlags>> {
        let out = opts.out.first().and_then(Option::as_ref);
        if inputs.len() != self.nin || !self.is_simple(opts) {
            return Ok(None);
        }
        if let Ok(two) = <&[Operand; 2]>::try_from(inputs) {
            self.call_simple(two, out, opts.order, false, result)
        } else if let Ok(one) = <&[Operand; 1]>::try_from(inputs) {
            self.call_simple(one, out, opts.order, false, result)
        } else {
            Ok(None)
        }
    }
}
