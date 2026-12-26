//! Elementwise calls (`ufunc_generic_fastcall`, `convert_ufunc_arguments`,
//! `PyUFunc_GenericFunctionInternal` in `umath/ufunc_object.c`).
//!
//! `fast` serves frequent simple cases. For all others, `operand` holds the inputs, `bind`
//! settles loop and dtypes, `run` broadcasts and executes, `signature` reads the forms of
//! `signature=` and `dtype=`.

mod bind;
mod fast;
mod operand;
mod run;
mod signature;

use rustynumpy_math::fpe::FpFlags;
use smallvec::SmallVec;

pub(super) use bind::ArgSpec;
pub(crate) use bind::Bound;
pub use bind::{DTypeArg, ResolveOpts, ResolvedLoop};
pub(super) use operand::{Held, converted};
pub(super) use run::Settled;
pub use signature::{DTypeSignature, check_instance};

use super::{Classes, UFunc, gufunc};
use crate::args::{Axis, Casting, Order};
use crate::array::overlap::{Overlap, solve_may_have_internal_overlap};
use crate::array::{NdArray, assign_with};
use crate::bail;
use crate::cast::{CastOpts, cast_error, cast_info, get_cast};
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::errstate;
use crate::operand::Operand;
use crate::warnings::{self, Category};

/// All outputs of a call.
pub(super) type Outputs = SmallVec<[NdArray; 2]>;

/// Keyword arguments of a ufunc call.
#[derive(Clone, Debug)]
pub struct UFuncOpts {
    /// `out=`: empty, or one entry per output.
    pub out: SmallVec<[Option<NdArray>; 2]>,
    /// `where=`: a boolean array. Other elements of the output stay as they are;
    /// those of an output that was not given are zero. `None` stands for `True`.
    pub mask: Option<NdArray>,
    pub casting: Casting,
    pub order: Order,
    /// `signature=`, or `dtype=` for the outputs: empty, or one entry per
    /// operand. See [`UFunc::signature_from_dtype`] and its neighbours.
    pub signature: DTypeSignature,
    /// `axes=` of generalized ufuncs: one entry per operand.
    pub axes: Option<Vec<Axis>>,
    /// `axis=` of generalized ufuncs with a single core dimension.
    pub axis: Option<isize>,
    /// `keepdims=` of generalized ufuncs. Not all of them have this argument.
    pub keepdims: Option<bool>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for UFuncOpts {
    #[inline]
    fn default() -> Self {
        UFuncOpts {
            out: SmallVec::new(),
            mask: None,
            casting: Casting::SameKind,
            order: Order::K,
            signature: SmallVec::new(),
            axes: None,
            axis: None,
            keepdims: None,
            __more: (),
        }
    }
}

impl UFunc {
    /// Call a ufunc with one output: `np.add(x, y)`.
    ///
    /// The operands are consumed, so that the memory of a temporary array can
    /// take the result.
    pub fn call<const N: usize>(&self, inputs: [Operand; N]) -> Result<NdArray> {
        debug_assert_eq!(self.nout, 1);
        let mut result = None;
        if let Some(flags) = self.call_simple(&inputs, None, Order::K, true, &mut result)? {
            errstate::report(&self.name, flags)?;
            return Ok(result.expect("a successful call has a result"));
        }
        let mut out = self.call_consuming(&inputs)?;
        Ok(out.pop().expect("a ufunc returns all outputs"))
    }

    /// Call a ufunc with one output that is written into `out`: `np.add(x, y, out=out)`.
    pub fn call_into<const N: usize>(&self, inputs: [Operand; N], out: &NdArray) -> Result<()> {
        debug_assert_eq!(self.nout, 1);
        if let Some(flags) = self.call_simple(&inputs, Some(out), Order::K, false, &mut None)? {
            return errstate::report(&self.name, flags);
        }
        let opts = UFuncOpts { out: SmallVec::from_iter([Some(out.clone())]), ..<_>::default() };
        self.call_with(&inputs, &opts).map(drop)
    }

    /// Call a ufunc with two outputs: `np.divmod(x, y)`.
    pub fn call2<const N: usize>(&self, inputs: [Operand; N]) -> Result<(NdArray, NdArray)> {
        debug_assert_eq!(self.nout, 2);
        let out = self.call_consuming(&inputs)?;
        let [a, b] = out.into_inner().expect("a ufunc returns all outputs");
        Ok((a, b))
    }

    /// A call whose operands nobody uses afterwards.
    #[inline(never)]
    fn call_consuming(&self, inputs: &[Operand]) -> Result<Outputs> {
        let (out, flags) = self.execute(inputs, &UFuncOpts::default(), true, true)?;
        errstate::report(&self.name, flags)?;
        Ok(out)
    }

    /// Call with keyword arguments. Returns all outputs.
    pub fn call_with(&self, inputs: &[Operand], opts: &UFuncOpts) -> Result<Outputs> {
        let (out, flags) = self.call_as(inputs, opts, true)?;
        errstate::report(&self.name, flags)?;
        Ok(out)
    }

    /// Like [`UFunc::call_with`], but returns the floating point errors of the
    /// loop instead of handling them as `errstate` says.
    pub fn call_status(&self, inputs: &[Operand], opts: &UFuncOpts) -> Result<(Outputs, FpFlags)> {
        self.call_as(inputs, opts, false)
    }

    /// `reports`: the caller reports the errors that are returned. See [`Settled::run`].
    #[inline]
    fn call_as(
        &self,
        inputs: &[Operand],
        opts: &UFuncOpts,
        reports: bool,
    ) -> Result<(Outputs, FpFlags)> {
        let mut result = None;
        if let Some(flags) = self.call_simple_with(inputs, opts, &mut result)? {
            let mut outputs = Outputs::new();
            let given = opts.out.first().cloned().flatten();
            outputs.push(given.or(result).expect("a successful call has a result"));
            return Ok((outputs, flags));
        }
        self.execute(inputs, opts, false, reports)
    }

    /// `consume`: the memory of temporary inputs may be used for the result. `reports`: see
    /// [`Settled::run`].
    fn execute(
        &self,
        inputs: &[Operand],
        opts: &UFuncOpts,
        consume: bool,
        reports: bool,
    ) -> Result<(Outputs, FpFlags)> {
        if inputs.len() != self.nin {
            return Err(self.wrong_number_of_arguments(inputs.len()));
        }
        if self.signature.is_some() {
            return gufunc::call(self, inputs, opts, reports);
        }
        if opts.axes.is_some() || opts.axis.is_some() || opts.keepdims.is_some() {
            let name = match opts {
                UFuncOpts { axes: Some(_), .. } => "axes",
                UFuncOpts { axis: Some(_), .. } => "axis",
                _ => "keepdims",
            };
            bail!(Type, "{}() got an unexpected keyword argument '{name}'", self.name);
        }
        if opts.mask.is_some() && opts.out.is_empty() {
            warnings::warn(
                Category::User,
                "'where' used without 'out', expect uninitialized memory in output. If this is \
                 intentional, use out=None.",
            )?;
        }
        if self.in_place != 0 {
            return gufunc::call(self, inputs, opts, reports);
        }
        self.settle(inputs, opts)?.run(consume.then_some(inputs), reports)
    }

    /// Everything that happens before the shapes matter: the arguments are checked and
    /// converted, and the loop and its dtypes are chosen.
    pub(super) fn settle<'a>(
        &'a self,
        inputs: &'a [Operand],
        opts: &'a UFuncOpts,
    ) -> Result<Settled<'a>> {
        let fixed = self.fixed_classes(&opts.signature)?;
        let mut held = self.hold(inputs)?;
        let out = self.checked_outputs(opts)?;
        let mask = opts.mask.as_ref().map(as_mask).transpose()?;
        opts.casting.reject_same_value()?;

        let (bound, numbers) = {
            let mut args: SmallVec<[ArgSpec; 4]> = (inputs.iter().zip(&held))
                .map(|(op, held)| match (op, held) {
                    (Operand::Weak(w), Held::Number) => ArgSpec::Number(w.class(), Some(w)),
                    (_, held) => ArgSpec::Dtype(held.dtype()),
                })
                .collect();
            args.extend((0..self.nout).map(|i| match out.get(i) {
                Some(Some(out)) => ArgSpec::Dtype(out.dtype()),
                _ => ArgSpec::Missing,
            }));
            self.bind(&args, fixed, opts.casting, false)?
        };
        for (held, number) in held.iter_mut().zip(numbers) {
            if let Some(number) = number {
                *held = number;
            }
        }
        Ok(Settled { bound, held, out, mask, opts })
    }

    #[cold]
    fn wrong_number_of_arguments(&self, n: usize) -> crate::error::Error {
        crate::err!(
            Type,
            "{}() takes from {} to {} positional arguments but {n} {} given",
            self.name,
            self.nin,
            self.nargs(),
            if n == 1 { "was" } else { "were" }
        )
    }

    /// The operands as arrays, except that several inputs keep their plain numbers,
    /// which adapt to the others.
    #[inline]
    fn hold<'a>(&self, inputs: &'a [Operand]) -> Result<SmallVec<[Held<'a>; 3]>> {
        let mut held = SmallVec::new();
        for op in inputs {
            held.push(match op {
                Operand::Array(a) => Held::Borrowed(a),
                // Alone, a number is the array that it makes.
                Operand::Weak(w) if self.nin == 1 => Held::number(w, &w.discovered_dtype())?,
                Operand::Weak(_) => Held::Number,
            });
        }
        Ok(held)
    }

    /// `out=`, which has to be complete and writeable.
    fn checked_outputs<'a>(&self, opts: &'a UFuncOpts) -> Result<&'a [Option<NdArray>]> {
        if !opts.out.is_empty() && opts.out.len() != self.nout {
            bail!(Value, "The 'out' tuple must have exactly one entry per ufunc output");
        }
        for out in opts.out.iter().flatten() {
            out.require_writeable("output array")?;
        }
        Ok(&opts.out)
    }

    /// Classes that `signature=` asks for (`_get_fixed_signature`).
    #[inline]
    fn fixed_classes(&self, signature: &DTypeSignature) -> Result<Classes> {
        if signature.is_empty() {
            return Ok(SmallVec::from_elem(None, self.nargs()));
        }
        self.classes_of(signature)
    }
}

/// `where=` as a boolean array (`_wheremask_converter`).
///
/// The calls do this themselves. Bindings use it to report its errors before they convert other
/// arguments.
pub fn as_mask(mask: &NdArray) -> Result<NdArray> {
    if mask.dtype().num() == TypeNum::Bool {
        return Ok(mask.clone());
    }
    let from = mask.dtype();
    let cast = cast_info(from, &DType::BOOL)?;
    if !cast.is_some_and(|c| Casting::Safe.allows(&c)) {
        return Err(cast_error(from, &DType::BOOL, Casting::Safe, mask.ndim() == 0));
    }
    converted(mask, &DType::BOOL)
}

/// Is every conversion between the two allowed, and what does it take?
enum Conversion {
    /// The elements can be used as they are.
    None,
    Allowed,
    Refused,
}

/// How operands of dtype `from` become `to` (`PyArray_SafeCast`).
#[inline]
fn conversion(from: &DType, to: &DType, casting: Casting) -> Result<Conversion> {
    if operand::same_number(from, to) {
        return Ok(Conversion::None);
    }
    Ok(match cast_info(from, to)? {
        Some(c) if !casting.allows(&c) => Conversion::Refused,
        Some(c) if c.view_offset == Some(0) => Conversion::None,
        Some(_) => Conversion::Allowed,
        None => Conversion::Refused,
    })
}

/// Check that there is a conversion from operand `i` to the dtype of the loop, and back if the
/// operand is `written` (`npyiter_check_casting` with `casting='unsafe'`).
pub(crate) fn check_convertible(i: usize, a: &NdArray, want: &DType, written: bool) -> Result<()> {
    let refused = |from: &DType, to: &DType| -> Result<bool> {
        Ok(matches!(conversion(from, to, Casting::Unsafe)?, Conversion::Refused))
    };
    let own = a.dtype();
    if own.is_same(want) {
        return Ok(());
    }
    if refused(own, want)? {
        bail!(
            Type,
            "Iterator operand {i} dtype could not be cast from {own:?} to {want:?} according to \
             the rule 'unsafe'"
        );
    }
    if written { check_writable(i, a, want) } else { Ok(()) }
}

/// The half of [`check_convertible`] for operands that are only written.
pub(crate) fn check_writable(i: usize, a: &NdArray, want: &DType) -> Result<()> {
    let own = a.dtype();
    if own.is_same(want) {
        return Ok(());
    }
    if let Conversion::Refused = conversion(want, own, Casting::Unsafe)? {
        bail!(
            Type,
            "Iterator requested dtype could not be cast from {want:?} to {own:?}, the operand {i} \
             dtype, according to the rule 'unsafe'"
        );
    }
    Ok(())
}

/// Copy all elements of `from` to `to`, which has the same shape and other memory.
///
/// Floating point errors are reported as errors of the cast.
pub(super) fn copy_elements(from: &NdArray, to: &NdArray) -> Result<()> {
    use crate::strided::{LoopNest, NestOrder, elements_apart};

    debug_assert_eq!(from.shape(), to.shape());
    if solve_may_have_internal_overlap(to, 1) != Overlap::No {
        // Which value stays depends on the order.
        return assign_with(to, from, Casting::Unsafe, None);
    }
    let cast = get_cast(from.dtype(), to.dtype(), CastOpts::default())?;
    let ops = [(from.data_ptr(), from.strides()), (to.data_ptr(), to.strides())];
    // As for any assignment.
    let objects = from.dtype().is_refcounted() || to.dtype().is_refcounted();
    let apart = || elements_apart(to.shape(), to.strides(), to.itemsize());
    let order = if objects || !apart() { NestOrder::Like(1) } else { NestOrder::Any };
    let nest = LoopNest::new(from.shape(), &ops, order);
    // SAFETY: both arrays have this shape, and elements of allocated arrays are initialised
    // if they hold references.
    cast.checked(|| unsafe { nest.run(|p, s, n| cast.call(p[0], s[0], p[1], s[1], n)) })
}
