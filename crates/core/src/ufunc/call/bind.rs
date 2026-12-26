//! Loop and dtypes of a call (`resolve_descriptors`, `reducelike_promote_and_resolve`,
//! `py_resolve_dtypes_generic` in `umath/ufunc_object.c`).

use std::sync::Arc;

use smallvec::SmallVec;

use super::DTypeSignature;
use super::fast::{plain_class, time_class};
use super::operand::Held;
use crate::args::Casting;
use crate::bail;
use crate::cast::{CastInfo, equiv_types};
use crate::dtype::{DType, DTypeClass, TypeArg, TypeNum, cast_dtype_to_class, common_class};
use crate::error::Result;
use crate::operand::WeakScalar;
use crate::pytext::{repr_complex, repr_f64};
use crate::ufunc::dispatch::{LoopQuery, LoopRef};
use crate::ufunc::{
    AnyData, Classes, LoopCtx, LoopFlags, LoopFn, ResolveArgs, ResolveFn, UFunc, resolve,
};

/// What is known about an operand before the loop is chosen.
#[derive(Clone, Copy)]
pub(in crate::ufunc) enum ArgSpec<'a> {
    /// An output, or the first operand of a reduction, that was not given.
    Missing,
    Dtype(&'a DType),
    /// A plain number of this class, with its value unless only dtypes are asked for.
    Number(DTypeClass, Option<&'a WeakScalar>),
}

impl ArgSpec<'_> {
    fn class(&self) -> Option<DTypeClass> {
        match self {
            ArgSpec::Missing => None,
            ArgSpec::Dtype(d) => Some(d.class()),
            ArgSpec::Number(c, _) => Some(*c),
        }
    }
    /// Dtype, with the default dtype of numbers whatever their value is.
    fn dtype(&self) -> Option<DType> {
        match self {
            ArgSpec::Missing => None,
            ArgSpec::Dtype(d) => Some((*d).clone()),
            ArgSpec::Number(c, _) => Some(c.default_dtype()),
        }
    }
    fn is_number(&self) -> bool {
        matches!(self, ArgSpec::Number(..))
    }
}

/// A loop with everything it needs except for the operands.
pub(crate) struct Bound<'u> {
    pub ufunc: &'u UFunc,
    pub def: LoopRef<'u>,
    /// Dtypes that the kernel works on.
    pub dtypes: SmallVec<[DType; 4]>,
    /// See [`Bound::kernel`].
    func: Option<LoopFn>,
    pub data: Option<Arc<AnyData>>,
    /// Has the type resolver of the ufunc settled the dtypes? It has then decided about
    /// `casting`, too.
    checked: bool,
}

impl Bound<'_> {
    pub fn ctx(&self) -> LoopCtx<'_> {
        LoopCtx {
            ufunc: self.ufunc,
            dtypes: &self.dtypes,
            static_data: &self.def.data,
            data: self.data.as_deref(),
        }
    }
    pub fn has(&self, flag: LoopFlags) -> bool {
        self.def.flags.contains(flag)
    }

    /// The kernel for the dtypes.
    ///
    /// The type resolver may have settled on dtypes that the ufunc has no loop for. As in
    /// NumPy this is only an error if the loop has to run, and not for a question about the
    /// dtypes or a call without elements.
    #[inline]
    pub fn kernel(&self) -> Result<LoopFn> {
        self.func.ok_or_else(|| {
            let dtypes = self.dtypes.iter().map(|d| Some(TypeArg::Instance(d.clone())));
            resolve::no_loop_error(self.ufunc, dtypes)
        })
    }

    /// Can the operands be converted to the dtypes of the loop and the results to those
    /// of the outputs (`validate_casting`)?
    pub fn validate(&self, operands: &[Option<DType>], casting: Casting) -> Result<()> {
        if self.checked {
            return Ok(());
        }
        if self.has(LoopFlags::FORCE_CAST_INPUTS) {
            return resolve::validate_output_casting(self.ufunc, casting, operands, &self.dtypes);
        }
        resolve::validate_casting(self.ufunc, casting, operands, &[], &self.dtypes)
    }
}

/// The numbers among the inputs, converted to the dtype they take part with.
pub(in crate::ufunc) type Numbers<'a> = SmallVec<[Option<Held<'a>>; 3]>;

/// Dtype for a number whose loop works on `class` (`npy_find_descr_for_scalar`).
///
/// A class that the caller asked for replaces that of the number, so that any value goes.
fn number_dtype(number: DTypeClass, fixed: Option<DTypeClass>, class: DTypeClass) -> DType {
    let default = number.default_dtype();
    if default.class() == class {
        return default;
    }
    match common_class(fixed.unwrap_or(number), class) {
        Ok(common) if common != default.class() => common.default_dtype(),
        // Without a common class the cast has to do what it can.
        _ => default,
    }
}

impl UFunc {
    /// Choose the loop and its dtypes. `signature` holds the classes that are fixed;
    /// `casting` only matters for loops that look at it, see [`Bound::validate`].
    pub(in crate::ufunc) fn bind<'u, 'h>(
        &'u self,
        args: &[ArgSpec],
        signature: Classes,
        casting: Casting,
        for_reduction: bool,
    ) -> Result<(Bound<'u>, Numbers<'h>)> {
        let operands = || {
            let mut dtypes: SmallVec<[Option<DType>; 4]> =
                args.iter().map(ArgSpec::dtype).collect();
            if for_reduction && dtypes[0].is_none() {
                // The old rules cannot do without a first operand.
                dtypes[0] = args[1].dtype();
            }
            (dtypes, args.iter().map(ArgSpec::is_number).collect())
        };
        let mut query = LoopQuery {
            classes: args.iter().map(ArgSpec::class).collect(),
            signature: signature.clone(),
            operands: &operands,
        };
        let mut def = self.find_loop(&mut query, for_reduction)?;
        let mut numbers = Numbers::new();

        let simple: ResolveFn = resolve::fixed;
        let is_plain = |d: &DType| {
            let n = d.num();
            (n.is_number() || n.is_bool() || n == TypeNum::Object) && d.ext().is_none()
        };
        if std::ptr::fn_addr_eq(def.resolve, simple)
            && args.iter().all(|a| !matches!(a, ArgSpec::Dtype(d) if !is_plain(d)))
            // A signature can ask for strings of numbers, whose length is not known yet.
            && !def.types.iter().any(|class| class.is_parametric())
        {
            for ((arg, class), fixed) in args[..self.nin].iter().zip(&def.types).zip(&signature) {
                numbers.push(match arg {
                    ArgSpec::Number(_, Some(value)) if class.is_weak() => {
                        Some(Held::number(value, &class.default_dtype())?)
                    }
                    _ => convert_number(arg, *fixed, *class, casting)?.0,
                });
            }
            let dtypes = def.types.iter().map(|c| c.default_dtype()).collect();
            let func = Some(def.func);
            let bound = Bound { ufunc: self, def, dtypes, func, data: None, checked: false };
            return Ok((bound, numbers));
        }

        let mut original: SmallVec<[Option<DType>; 4]> = SmallVec::new();
        let mut given: SmallVec<[Option<DType>; 4]> = SmallVec::new();
        for ((arg, class), fixed) in args.iter().zip(&def.types).zip(&signature) {
            let (number, dtype) = match arg {
                ArgSpec::Missing if for_reduction && given.is_empty() => (None, args[1].dtype()),
                ArgSpec::Missing => (None, None),
                ArgSpec::Dtype(d) => (None, Some((*d).clone())),
                ArgSpec::Number(..) => {
                    let (held, dtype) = convert_number(arg, *fixed, *class, casting)?;
                    (held, Some(dtype))
                }
            };
            numbers.push(number);
            original.push(dtype.clone());
            // The loop decides itself what it makes of a number.
            let as_is = arg.is_number() && class.is_weak();
            given.push(match dtype {
                Some(d) if !as_is => Some(cast_dtype_to_class(&d, *class)?),
                other => other,
            });
        }
        numbers.truncate(self.nin);
        let scalars: SmallVec<[Option<&WeakScalar>; 4]> = args
            .iter()
            .map(|a| if let ArgSpec::Number(_, value) = a { *value } else { None })
            .collect();
        let weak: SmallVec<[bool; 4]> = (args.iter().zip(&original))
            .map(|(arg, dtype)| match arg {
                ArgSpec::Number(DTypeClass::PyInt, _) => false,
                ArgSpec::Number(number, _) => dtype.as_ref() == Some(&number.default_dtype()),
                _ => false,
            })
            .collect();
        let resolved = (def.resolve)(&ResolveArgs {
            ufunc: self,
            def: &def,
            casting,
            given: &given,
            scalars: &scalars,
            original: &original,
            weak: &weak,
        })?;
        for (i, arg) in args[..self.nin].iter().enumerate() {
            if let ArgSpec::Number(_, Some(value)) = arg
                && def.types[i].is_weak()
            {
                numbers[i] = Some(Held::number(value, &resolved.dtypes[i])?);
            }
        }
        if !casting.allows(&CastInfo::new(resolved.dtypes[0].clone(), resolved.level)) {
            bail!(
                Type,
                "The ufunc implementation for {} with the given dtype signature is not possible \
                 under the casting rule '{casting}'",
                self.name()
            );
        }
        let (dtypes, data) = (resolved.dtypes, resolved.data);
        let mut func = resolved.func.or(Some(def.func));
        let checked = resolved.by_type_resolver;
        // The type resolver does not know which classes led to `def`, and may have settled
        // on others: `add(i1, i1, signature='mm->m')` is `bb->b`.
        if checked && !def.types.iter().copied().eq(dtypes.iter().map(DType::class)) {
            let other = self.old_style_loop(&dtypes);
            func = other.as_ref().map(|other| other.func);
            def = other.unwrap_or(def);
        }
        Ok((Bound { ufunc: self, def, dtypes, func, data, checked }, numbers))
    }

    /// Loop and dtypes of an operation that replaces elements of dtype `a` whatever
    /// conversions that takes (`ufunc_at`). `b` is the dtype of the second operand.
    pub(crate) fn bind_at(&self, a: &DType, b: Option<&DType>) -> Result<Bound<'_>> {
        let a = ArgSpec::Dtype(a);
        let args: SmallVec<[ArgSpec; 3]> =
            [Some(a), b.map(ArgSpec::Dtype), Some(a)].into_iter().flatten().collect();
        let signature = SmallVec::from_elem(None, args.len());
        let (bound, _) = self.bind(&args, signature, Casting::Unsafe, false)?;
        Ok(bound)
    }

    /// Loop and dtypes of a reduction of `arr` into `out`
    /// (`reducelike_promote_and_resolve`). `signature` is that of the first operand and
    /// the result, and of the elements.
    ///
    /// `uniform`: all three operands must have the same dtype, as `accumulate` and
    /// `reduceat` want it. `method` is the name for error messages.
    pub(in crate::ufunc) fn bind_reduction(
        &self,
        arr: ArgSpec,
        out: Option<&DType>,
        mut signature: Classes,
        uniform: bool,
        casting: Casting,
        method: &str,
    ) -> Result<Bound<'_>> {
        let Some(dtype) = arr.dtype() else {
            bail!(Type, "All input dtypes must be provided (except the first one in reductions)")
        };
        // Sums of small integers are kept in large ones.
        if signature[0].is_none()
            && out.is_none()
            && matches!(self.name(), "add" | "multiply")
            && (dtype.num().is_bool() || dtype.num().is_integer())
        {
            let small = dtype.num().is_bool() || dtype.itemsize() < size_of::<isize>();
            let unsigned = !dtype.num().is_bool() && !dtype.num().is_signed();
            signature[0] = Some(match (small, unsigned) {
                (false, _) => dtype.class(),
                (true, false) => TypeNum::Long.into(),
                (true, true) => TypeNum::ULong.into(),
            });
        }
        // Numbers and a loop that was used before need no further questions.
        if out.is_none()
            && casting == Casting::Unsafe
            && signature[1].is_none()
            && let Some(class) = plain_class(&dtype)
            && let Some((def, dtypes)) = self.known_plain_reduction(class, signature[0])
            && (!uniform || def.types[0] == def.types[1])
        {
            let (def, dtypes) = (LoopRef::Static(def), dtypes.iter().cloned().collect());
            let func = Some(def.func);
            return Ok(Bound { ufunc: self, def, dtypes, func, data: None, checked: false });
        }
        // Neither do times.
        if out.is_none()
            && casting == Casting::Unsafe
            && signature[0].is_none()
            && signature[1].is_none()
            && let Some(class) = time_class(&dtype)
            && let Some(def) = self.known_time_reduction(class)
        {
            let (def, dtypes) = (LoopRef::Static(def), SmallVec::from_elem(dtype, 3));
            let func = Some(def.func);
            return Ok(Bound { ufunc: self, def, dtypes, func, data: None, checked: true });
        }
        signature[2] = signature[0];
        let out = out.map_or(ArgSpec::Missing, ArgSpec::Dtype);
        // Even a plain number is an array here, unlike in elementwise calls.
        let args = [out, ArgSpec::Dtype(&dtype), out];
        let (mut bound, _) = self.bind(&args, signature, casting, true)?;
        let [first, second, result] = &bound.dtypes[..] else {
            bail!(Value, "ufunc is not compatible with reduction operations.")
        };
        if !equiv_types(first, result) || uniform && !equiv_types(first, second) {
            bail!(
                Type,
                "the resolved dtypes are not compatible with {}.{method}. Resolved ({first:?}, \
                 {second:?}, {result:?})",
                self.name()
            );
        }
        bound.dtypes[0] = result.clone();
        let operand = |a: ArgSpec| a.dtype();
        let first = operand(out).or(Some(dtype.clone()));
        bound.validate(&[first, Some(dtype), operand(out)], casting)?;
        Ok(bound)
    }
}

/// String dtype with room for the text of a number.
fn string_dtype(value: &WeakScalar, num: TypeNum) -> DType {
    let text = match value {
        WeakScalar::Int(v) => v.to_string(),
        WeakScalar::Float(v) => repr_f64(*v),
        WeakScalar::Complex(v) => repr_complex(v.re, v.im),
    };
    if num == TypeNum::String { DType::bytes(text.len()) } else { DType::str_(text.len()) }
}

/// Number `arg` as an operand of a loop for `class`, and its dtype. The value is left
/// alone if the loop is made for plain numbers.
fn convert_number<'h>(
    arg: &ArgSpec,
    fixed: Option<DTypeClass>,
    class: DTypeClass,
    casting: Casting,
) -> Result<(Option<Held<'h>>, DType)> {
    let ArgSpec::Number(number, value) = arg else { return Ok((None, DType::BOOL)) };
    if class.is_weak() {
        return Ok((None, number.default_dtype()));
    }
    let mut dtype = number_dtype(*number, fixed, class);
    if let (Some(value), TypeNum::String | TypeNum::Unicode) = (value, dtype.num()) {
        dtype = string_dtype(value, dtype.num());
    }
    if casting == Casting::Equiv
        && dtype.num() != TypeNum::Object
        && !equiv_types(&number.default_dtype(), &dtype)
    {
        let name = match number {
            DTypeClass::PyInt => "int",
            DTypeClass::PyFloat => "float",
            _ => "complex",
        };
        bail!(Type, "cannot cast Python {name} to {dtype} under the casting rule 'equiv'");
    }
    let held = value.map(|v| Held::number(v, &dtype)).transpose()?;
    Ok((held, dtype))
}

// --------------------------------------------------------------------- //
// Questions about dtypes
// --------------------------------------------------------------------- //

/// Entry of the tuple given to [`UFunc::resolve_dtypes`].
#[derive(Clone, Debug)]
pub enum DTypeArg {
    /// `None`: an output, or the first operand of a reduction, that was not given.
    Missing,
    Dtype(DType),
    /// `int`, `float` or `complex`: a plain number.
    Number(DTypeClass),
}

impl From<DType> for DTypeArg {
    fn from(dtype: DType) -> DTypeArg {
        DTypeArg::Dtype(dtype)
    }
}

/// Keyword arguments of [`UFunc::resolve_dtypes`].
#[derive(Clone, Debug)]
pub struct ResolveOpts {
    pub signature: DTypeSignature,
    pub casting: Casting,
    /// The dtypes are those of a reduction: the first one is that of the result, or
    /// missing.
    pub reduction: bool,
}

impl Default for ResolveOpts {
    fn default() -> Self {
        ResolveOpts {
            signature: DTypeSignature::new(),
            casting: Casting::SameKind,
            reduction: false,
        }
    }
}

/// A loop with its dtypes, ready to be called by hand
/// (`ufunc._resolve_dtypes_and_context`).
pub struct ResolvedLoop<'u> {
    bound: Bound<'u>,
    filled: bool,
}

impl UFunc {
    /// `ufunc.resolve_dtypes`: the dtypes a call with operands of these dtypes runs on.
    pub fn resolve_dtypes(
        &self,
        dtypes: &[DTypeArg],
        opts: &ResolveOpts,
    ) -> Result<SmallVec<[DType; 4]>> {
        Ok(self.resolve_loop(dtypes, opts)?.bound.dtypes)
    }

    /// Like [`UFunc::resolve_dtypes`], and returns the loop as well.
    pub fn resolve_loop(
        &self,
        dtypes: &[DTypeArg],
        opts: &ResolveOpts,
    ) -> Result<ResolvedLoop<'_>> {
        opts.casting.reject_same_value()?;
        if opts.reduction && (self.nin(), self.nout()) != (2, 1) {
            bail!(Value, "ufunc is not compatible with reduction operations.");
        }
        let signature = self.fixed_classes(&opts.signature)?;
        if dtypes.len() != self.nargs() {
            bail!(Type, "resolve_dtypes: The dtypes must be a tuple of `ufunc.nargs` length.");
        }
        let mut args: SmallVec<[ArgSpec; 4]> = SmallVec::new();
        for (i, arg) in dtypes.iter().enumerate() {
            args.push(match arg {
                DTypeArg::Dtype(d) => ArgSpec::Dtype(d),
                DTypeArg::Number(c) if c.is_weak() => ArgSpec::Number(*c, None),
                DTypeArg::Number(_) => bail!(
                    Type,
                    "Provided dtype must be a valid NumPy dtype, int, float, complex, or None."
                ),
                DTypeArg::Missing => {
                    if i < self.nin() && !(opts.reduction && i == 0) {
                        bail!(
                            Type,
                            "All input dtypes must be provided (except the first one in \
                             reductions)"
                        );
                    }
                    ArgSpec::Missing
                }
            });
        }
        let bound = if opts.reduction {
            if signature[2].is_some() {
                bail!(
                    Value,
                    "Reduction signature must end with None, instead pass the first DType in the \
                     signature."
                );
            }
            if !matches!(args[2], ArgSpec::Missing) {
                bail!(
                    Type,
                    "Output dtype must not be passed for reductions, pass the first input instead."
                );
            }
            let out = args[0].dtype();
            let method = "resolve_dtypes";
            self.bind_reduction(args[1], out.as_ref(), signature, false, opts.casting, method)?
        } else {
            let (bound, _) = self.bind(&args, signature.clone(), opts.casting, false)?;
            // Numbers have been adapted to the loop.
            let operands: SmallVec<[Option<DType>; 4]> = (args.iter().zip(&bound.def.types))
                .enumerate()
                .map(|(i, (arg, class))| match arg {
                    ArgSpec::Number(..) if class.is_weak() => Some(bound.dtypes[i].clone()),
                    ArgSpec::Number(number, _) => Some(number_dtype(*number, signature[i], *class)),
                    other => other.dtype(),
                })
                .collect();
            bound.validate(&operands, opts.casting)?;
            bound
        };
        Ok(ResolvedLoop { bound, filled: false })
    }
}

impl ResolvedLoop<'_> {
    pub fn dtypes(&self) -> &[DType] {
        &self.bound.dtypes
    }

    /// `ufunc._get_strided_loop`: prepare the kernel. This can be done once.
    ///
    /// `fixed_strides` are the steps that all calls have in common, `None` where they
    /// vary. Kernels here look at the steps of every call, so nothing depends on them.
    pub fn get_strided_loop(
        &mut self,
        ufunc: &UFunc,
        fixed_strides: Option<&[Option<isize>]>,
    ) -> Result<()> {
        if self.filled {
            bail!(Type, "ufunc call_info has already been filled/used!");
        }
        if !std::ptr::eq(ufunc, self.bound.ufunc) {
            bail!(Type, "calling get_strided_loop with incompatible context");
        }
        if fixed_strides.is_some_and(|s| s.len() != ufunc.nargs()) {
            bail!(Type, "_get_strided_loop(): fixed_strides must be a tuple or None");
        }
        self.bound.kernel()?;
        self.filled = true;
        Ok(())
    }

    /// Does the loop call into the object runtime (`requires_pyapi`)?
    pub fn requires_pyapi(&self) -> bool {
        self.bound.dtypes.iter().any(DType::is_refcounted)
    }
    /// The loop raises no floating point errors worth reporting.
    pub fn no_floatingpoint_errors(&self) -> bool {
        self.bound.has(LoopFlags::NO_FPE)
    }

    /// Run the kernel.
    ///
    /// # Safety
    /// See [`LoopFn`].
    pub unsafe fn call(&self, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let func = self.bound.kernel()?;
        unsafe { func(&self.bound.ctx(), args, dims, steps) }
    }
}
