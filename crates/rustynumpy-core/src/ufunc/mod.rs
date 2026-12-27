//! Universal functions: named families of typed loops, applied element by
//! element with broadcasting, casting and reductions.
//!
//! A [`Ufunc`] owns a list of [`ArrayMethod`]s, one per combination of dtype
//! classes. Calling it means:
//!
//! 1. **Dispatch** ([`dispatch`]): from the classes of the operands, find the
//!    method, promoting where no method matches exactly.
//! 2. **Resolve** ([`ArrayMethod::resolve`]): turn the operands' dtypes into the
//!    exact dtypes the loop will work on (string lengths, datetime units).
//! 3. **Bind** ([`ArrayMethod::bind`]): pick the inner loop for these dtypes and
//!    strides.
//! 4. **Execute** ([`exec`], [`reduce`]): iterate, cast through buffers where
//!    needed, call the inner loop on one-dimensional runs, and report floating
//!    point errors.
//!
//! The built-in ufuncs are listed in [`definitions`]; their numeric inner loops
//! come from [`crate::loops`].

pub mod accumulate;
pub mod at;
mod bind;
mod comparisons;
pub mod definitions;
pub mod dispatch;
pub mod exec;
mod extend;
mod gufunc;
pub mod literal;
pub mod once_map;
mod operands;
pub mod plain;
mod promoters;
pub mod reduce;
pub mod reduction;
pub mod registry;
pub mod resolve;
pub mod resolvers;
pub mod signature;
pub mod simple;
#[cfg(test)]
mod tests;

pub use bind::Loop;
pub use literal::Literal;
pub use signature::CoreSignature;

use crate::append_only::AppendOnly;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Casting;
use crate::nditer::{IterFlags, OpFlags};
use crate::object::HostObject;
pub use crate::transfer::LoopFlags;
use smallvec::SmallVec;
use std::any::Any;
use std::borrow::Cow;
use std::sync::Arc;

/// Most operands a ufunc can have (`NPY_MAXARGS`).
pub const MAXARGS: usize = 64;

/// An inner loop that needs nothing but the data and cannot fail.
///
/// `args` has one pointer per operand, inputs first. `dims[0]` is the number of
/// elements and `steps[i]` the byte distance between elements of operand `i`.
/// For generalised ufuncs, `dims[1..]` are the sizes of the core dimensions in
/// the order they first appear in the signature, and `steps[nargs..]` the
/// strides of the operands' core dimensions, one operand after the other. This
/// is NumPy's `PyUFuncGenericFunction`.
///
/// Unless the loop is flagged [`LoopFlags::UNALIGNED_OK`], elements are aligned.
/// Data is in native byte order. Inputs and outputs either do not overlap or
/// are identical (same pointer and stride), except that accumulations pass an output
/// that is the first input moved by one element: every element must be read after the
/// ones before it have been written. NumPy's loops rely on the same.
pub type Kernel = unsafe fn(args: &[*mut u8], dims: &[isize], steps: &[isize]);

/// An inner loop that may fail or needs to know its dtypes
/// (`PyArrayMethod_StridedLoop`). Same conventions as [`Kernel`].
pub type StridedLoop =
    unsafe fn(ctx: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()>;

/// Either kind of inner loop.
#[derive(Clone, Copy)]
pub enum LoopFn {
    Kernel(Kernel),
    Strided(StridedLoop),
}

/// Data an [`ArrayMethod`] or a bound loop carries around: a Python callable for
/// `np.frompyfunc`, a compiled search pattern, a cast's transfer function.
pub type LoopData = Arc<dyn Any + Send + Sync>;

/// What a [`StridedLoop`] can look at.
pub struct LoopCtx<'a> {
    pub method: &'a ArrayMethod,
    /// The resolved dtypes of all operands.
    pub dtypes: &'a [DType],
    /// What [`ArrayMethod::bind`] prepared for this call.
    pub data: Option<&'a LoopData>,
}

/// The dtypes a loop will run on.
#[derive(Clone, Debug)]
pub struct Resolution {
    pub dtypes: SmallVec<[DType; 4]>,
    /// How safe the operation itself is. Ordinary ufuncs are `No` or `Safe`; an
    /// operation that loses information must say so, and is then subject to the
    /// call's `casting` argument.
    pub casting: Casting,
}

/// Fills in the dtypes of a loop (`resolve_descriptors`). `given` has the
/// operands' dtypes, already of the method's classes; outputs that were not
/// provided are `None`. The dtypes returned must be in native byte order, and
/// the call's operands are cast to them.
pub type ResolveFn = fn(&ArrayMethod, given: &[Option<DType>]) -> Result<Resolution>;

/// What [`BindFn`] may base its choice on.
pub struct LoopRequest<'a> {
    pub dtypes: &'a [DType],
    pub aligned: bool,
    /// Strides if known to be the same for every call of the loop.
    pub steps: &'a [Option<isize>],
}

/// Chooses the inner loop (`get_strided_loop`).
pub type BindFn = fn(&ArrayMethod, &LoopRequest<'_>) -> Result<BoundLoop>;

/// Writes the value a reduction starts from into `out`, a zeroed element of the
/// first dtype, or returns false if the operation has none
/// (`get_reduction_initial`). `empty` tells whether the reduction is over zero
/// elements: `sum` of object arrays starts from 0 only then.
pub type InitialFn = unsafe fn(
    &ArrayMethod,
    ufunc: &Ufunc,
    dtypes: &[DType],
    empty: bool,
    out: *mut u8,
) -> Result<bool>;

/// Looks at Python scalars before anything is converted, and may choose another
/// loop because of their values (`resolve_descriptors_with_scalars`). The scalars
/// are not converted then, and the loop must not look at them. This is how
/// `int8_array < 1000` gets its answer without a conversion that must fail.
///
/// There is one entry per input, `None` for arrays and for scalars whose value is
/// not known.
pub type InspectFn = fn(&ArrayMethod, &[Option<&Literal>]) -> Option<LoopFn>;

/// A loop ready to run.
pub struct BoundLoop {
    pub func: LoopFn,
    pub data: Option<LoopData>,
    pub flags: LoopFlags,
}

impl BoundLoop {
    /// Runs the loop once.
    ///
    /// # Safety
    /// See [`Kernel`]; `dtypes` must be the ones the loop was bound for.
    #[inline]
    pub unsafe fn call(
        &self,
        method: &ArrayMethod,
        dtypes: &[DType],
        args: &[*mut u8],
        dims: &[isize],
        steps: &[isize],
    ) -> Result<()> {
        match self.func {
            LoopFn::Kernel(kernel) => {
                // SAFETY: guaranteed by the caller.
                unsafe { kernel(args, dims, steps) };
                Ok(())
            }
            LoopFn::Strided(strided) => {
                let ctx = LoopCtx {
                    method,
                    dtypes,
                    data: self.data.as_ref(),
                };
                // SAFETY: as above.
                unsafe { strided(&ctx, args, dims, steps) }
            }
        }
    }
}

/// One implementation of a ufunc for particular dtype classes
/// (`PyArrayMethodObject`).
#[derive(Clone)]
pub struct ArrayMethod {
    pub name: Cow<'static, str>,
    pub nin: usize,
    pub nout: usize,
    /// The class of every operand.
    pub classes: SmallVec<[DTypeClass; 4]>,
    /// The least safe casting `resolve` can report.
    pub casting: Casting,
    pub flags: LoopFlags,
    pub resolve: ResolveFn,
    /// What `resolve` gives if the operands have these very dtypes, or none if
    /// that depends on more. Calls with such operands skip `resolve`.
    pub defaults: SmallVec<[DType; 4]>,
    pub bind: BindFn,
    pub initial: InitialFn,
    /// The loop [`default_bind`] returns.
    pub func: Option<LoopFn>,
    pub data: Option<LoopData>,
    /// The dtypes are chosen, and casts to them checked, by the ufunc's
    /// [`TypeResolver`] instead of `resolve`. This is how loops with datetimes
    /// get their units (`wrapped_legacy_resolve_descriptors`).
    pub by_type_resolver: bool,
    pub inspect: Option<InspectFn>,
    /// A loop for `ufunc.at` that reads the index itself
    /// (`NPY_METH_contiguous_indexed_loop`). Its operands are the array, `intp`
    /// indices, and for binary ufuncs the values. `dims[1]` is the array's
    /// length; indices are checked, but may be negative.
    pub indexed: Option<LoopFn>,
}

impl ArrayMethod {
    /// A method for non-parametric dtypes with a single loop. Reductions with it
    /// start from the ufunc's identity.
    pub fn simple(
        name: &'static str,
        nin: usize,
        types: &[TypeNum],
        func: LoopFn,
        flags: LoopFlags,
    ) -> ArrayMethod {
        let classes: SmallVec<[DTypeClass; 4]> =
            types.iter().map(|&t| DTypeClass::Num(t)).collect();
        ArrayMethod {
            initial: reduce::default_initial,
            func: Some(func),
            flags,
            ..ArrayMethod::new(name, nin, &classes)
        }
    }

    /// The basis of any method, for struct update syntax: no loop, no flags,
    /// default resolution, and no start value for reductions.
    pub fn new(
        name: impl Into<Cow<'static, str>>,
        nin: usize,
        classes: &[DTypeClass],
    ) -> ArrayMethod {
        ArrayMethod {
            name: name.into(),
            nin,
            nout: classes.len() - nin,
            classes: classes.into(),
            casting: Casting::No,
            flags: LoopFlags::NONE,
            resolve: default_resolve,
            defaults: SmallVec::new(),
            bind: default_bind,
            initial: reduce::no_initial,
            func: None,
            data: None,
            by_type_resolver: false,
            inspect: None,
            indexed: None,
        }
    }

    pub fn nargs(&self) -> usize {
        self.nin + self.nout
    }
}

/// Resolution for non-parametric dtypes: the native instance of every class
/// (`default_resolve_descriptors`).
pub fn default_resolve(method: &ArrayMethod, given: &[Option<DType>]) -> Result<Resolution> {
    let dtypes = method
        .classes
        .iter()
        .zip(given)
        .map(|(class, given)| match given {
            Some(dtype) => dtype.to_native(),
            None => class.default_dtype(),
        })
        .collect();
    Ok(Resolution {
        dtypes,
        casting: method.casting,
    })
}

/// Resolution for the loops of [`Ufunc::add_loop`]
/// (`simple_legacy_resolve_descriptors`). Operands that were not provided take
/// after the first one if they are of the same class, which keeps the metadata
/// that users attach to dtypes.
pub fn legacy_resolve(method: &ArrayMethod, given: &[Option<DType>]) -> Result<Resolution> {
    let classes = &method.classes;
    let mut dtypes: SmallVec<[DType; 4]> = SmallVec::with_capacity(classes.len());
    if let (2, [_, second, Some(output)]) = (method.nin, given)
        && classes[0] == classes[2]
    {
        // This may be a reduction, which requires the first operand to have
        // exactly the output's dtype. Accumulations need it for the second, too.
        let output = output.to_native();
        dtypes.push(output.clone());
        dtypes.push(match second {
            Some(second) if classes[1] != classes[2] => second.to_native(),
            _ => output.clone(),
        });
        dtypes.push(output);
        return Ok(Resolution {
            dtypes,
            casting: Casting::No,
        });
    }
    for (i, (class, given)) in classes.iter().zip(given).enumerate() {
        dtypes.push(match given {
            Some(dtype) => dtype.to_native(),
            None if i > 0 && *class == classes[0] => dtypes[0].clone(),
            None => class.default_dtype(),
        });
    }
    Ok(Resolution {
        dtypes,
        casting: Casting::No,
    })
}

/// Returns the method's only loop.
pub fn default_bind(method: &ArrayMethod, _request: &LoopRequest<'_>) -> Result<BoundLoop> {
    let func = method
        .func
        .ok_or_else(|| Error::runtime(format!("{} has no loop", method.name)))?;
    Ok(BoundLoop {
        func,
        data: method.data.clone(),
        flags: method.flags,
    })
}

/// `ufunc.identity`, which decides what reductions of nothing give and whether
/// they may be reordered (`PyUFunc_*` identity constants).
#[derive(Clone, Debug)]
pub enum Identity {
    Zero,
    One,
    /// All bits set.
    MinusOne,
    True,
    False,
    MinusInfinity,
    /// No identity; reductions run in order, over one axis at a time.
    None,
    /// No identity, but the order does not matter.
    ReorderableNone,
    /// The `identity` argument of `np.frompyfunc`.
    Object(HostObject),
}

impl Identity {
    /// Whether reductions may visit elements in any order, and hence combine
    /// several axes (`PyUFunc_GetDefaultIdentity`).
    pub fn is_reorderable(&self) -> bool {
        !matches!(self, Identity::None)
    }
}

/// How the dtypes of a call are found when no loop matches exactly. The names
/// are those of `ufunc_type_resolution.c` without `PyUFunc_…TypeResolver`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TypeResolver {
    /// The first loop that all inputs can be cast to safely.
    Default,
    SimpleUniformOperation,
    SimpleBinaryComparison,
    Absolute,
    Addition,
    Division,
    Divmod,
    IsFinite,
    IsNaT,
    Multiplication,
    Negative,
    OnesLike,
    Remainder,
    Sign,
    Subtraction,
    TrueDivision,
    /// `object` for every operand, without looking at them (`np.frompyfunc`).
    Object,
}

/// One position of a promoter's pattern.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ClassPattern {
    /// `None` in the C code: matches anything, and the missing first operand of
    /// a reduction.
    Any,
    Class(DTypeClass),
    /// `PyArrayDescr_Type` in the C code: every operand that is present.
    AnyDType,
    /// Any integer class, including Python's `int`.
    AnyInteger,
    /// Any real floating point class, including Python's `float`.
    AnyFloat,
    /// Any complex class, including Python's `complex`.
    AnyComplex,
}

/// Chooses other classes for a call that matched no loop
/// (`PyArrayMethod_PromoterFunction`). Gets the operands' classes (`None` for
/// outputs that are not part of the signature, and for the first operand of a
/// reduction) and the user's `signature`. The result is looked up again; it has
/// a class for every operand. `Ok(None)` means that there is none.
pub type PromoterFn = fn(
    &Ufunc,
    classes: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<SmallVec<[DTypeClass; 4]>>>;

/// Like a promoter function, with storage for foreign callbacks and the
/// ability to leave an output unconstrained.
pub type ContextPromoter = dyn Fn(&Ufunc, &[Option<DTypeClass>], &[Option<DTypeClass>]) -> Result<Option<dispatch::Classes>>
    + Send
    + Sync;

/// A promoter and the operands it is for.
#[derive(Clone)]
pub struct Promoter {
    pub pattern: SmallVec<[ClassPattern; 4]>,
    pub promote: Arc<ContextPromoter>,
}

/// What a lookup can find (the values of `ufunc._loops`).
#[derive(Clone)]
pub enum Implementation {
    Method(Arc<ArrayMethod>),
    Promoter(Promoter),
}

impl Implementation {
    /// What operand `i` has to be like for this to be considered.
    #[inline]
    pub fn pattern(&self, i: usize) -> ClassPattern {
        match self {
            Implementation::Method(method) => ClassPattern::Class(method.classes[i]),
            Implementation::Promoter(promoter) => promoter.pattern[i],
        }
    }
}

/// Adjusts the sizes of the core dimensions before they are used
/// (`PyUFunc_ProcessCoreDimsFunc`). Unknown sizes are -1 and may be filled in.
pub type ProcessCoreDimsFn = fn(&Ufunc, core_dims: &mut [isize]) -> Result<()>;

/// A universal function.
///
/// The built-in ones come from [`registry::get`]. Others are put together with
/// [`Ufunc::new`], [`Ufunc::with_signature`] and [`Ufunc::add_loop`]; `identity`, `resolver`
/// and `flags` must be set before loops are added.
///
/// All of them can learn to compute with more dtypes at any time, while other threads use them:
/// see [`Ufunc::register_loop`], [`Ufunc::add_structured_loop`] and [`Ufunc::add_method`].
pub struct Ufunc {
    pub name: Cow<'static, str>,
    pub nin: usize,
    pub nout: usize,
    pub identity: Identity,
    /// Core dimensions, for generalised ufuncs.
    pub signature: Option<CoreSignature>,
    pub resolver: TypeResolver,
    /// Apply to every loop that [`Ufunc::add_loop`] adds.
    pub flags: LoopFlags,
    /// Flags of the operands in iterators where they differ from the usual ones: for
    /// inputs these come on top, for outputs they replace them unless they are `NONE`.
    /// Empty if there is nothing special.
    ///
    /// Loops write to an input that is flagged `READWRITE`. Reductions, and calls of
    /// `ufunc.at`, do not look at this.
    pub op_flags: SmallVec<[OpFlags; 4]>,
    /// More flags for the iterators of calls. `REDUCE_OK` lets operands that are written
    /// to be repeated.
    pub iter_flags: IterFlags,
    pub process_core_dims: Option<ProcessCoreDimsFn>,
    /// The loops `ufunc.types` lists, in the order the type resolvers try them.
    /// Parametric loops (strings, structured) are not part of it.
    pub types: Vec<SmallVec<[TypeNum; 4]>>,
    /// Loops for user-defined and structured dtypes, which the type resolvers try before
    /// those of `types`.
    user_loops: extend::UserLoops,
    replaced: extend::Replaced,
    /// Methods and promoters in the order they were added.
    implementations: AppendOnly<Implementation>,
    /// Results of earlier dispatches.
    cache: dispatch::Cache,
}

impl Ufunc {
    /// A ufunc without loops (`PyUFunc_FromFuncAndData`). It has no identity,
    /// and the default type resolver.
    pub fn new(name: impl Into<Cow<'static, str>>, nin: usize, nout: usize) -> Result<Ufunc> {
        if nin + nout > MAXARGS {
            return Err(Error::value(format!(
                "Cannot construct a ufunc with more than {MAXARGS} operands (requested number were: \
                 inputs = {nin} and outputs = {nout})"
            )));
        }
        Ok(Ufunc {
            name: name.into(),
            nin,
            nout,
            identity: Identity::None,
            signature: None,
            resolver: TypeResolver::Default,
            flags: LoopFlags::NONE,
            op_flags: SmallVec::new(),
            iter_flags: IterFlags::NONE,
            process_core_dims: None,
            types: Vec::new(),
            user_loops: extend::UserLoops::default(),
            replaced: extend::Replaced::default(),
            implementations: AppendOnly::new(),
            cache: dispatch::Cache::default(),
        })
    }

    /// Makes it a generalised ufunc, unless the signature has no core dimensions
    /// at all, as in `(),()->()`.
    pub fn with_signature(mut self, text: &str) -> Result<Ufunc> {
        let signature = CoreSignature::parse(text, self.nin, self.nout)?;
        self.signature = (!signature.dims.is_empty()).then_some(signature);
        Ok(self)
    }

    pub fn nargs(&self) -> usize {
        self.nin + self.nout
    }

    /// Adds a loop for fixed types and lists it in `types`
    /// (`PyUFunc_FromFuncAndData` for one entry). If there already is a loop for
    /// these types, it stays the one that is used.
    ///
    /// # Safety
    /// The loop must be sound for any aligned elements of these types.
    pub unsafe fn add_loop(&mut self, types: &[TypeNum], func: LoopFn, data: Option<LoopData>) {
        debug_assert_eq!(types.len(), self.nargs(), "{}", self.name);
        self.types.push(types.into());
        let classes: SmallVec<[DTypeClass; 4]> =
            types.iter().map(|&t| DTypeClass::Num(t)).collect();
        if self.methods().any(|method| method.classes == classes) {
            return;
        }
        // SAFETY: forwarded from the caller.
        unsafe { self.add_method(self.wrap_loop(types, func, data)) };
    }

    /// The method for a loop that has nothing but its types
    /// (`PyArray_NewLegacyWrappingArrayMethod`).
    fn wrap_loop(&self, types: &[TypeNum], func: LoopFn, data: Option<LoopData>) -> ArrayMethod {
        let classes: SmallVec<[DTypeClass; 4]> =
            types.iter().map(|&t| DTypeClass::Num(t)).collect();
        let is_reduction = self.nin == 2 && self.nout == 1;
        let mut flags = self.flags;
        if is_reduction && self.identity.is_reorderable() {
            flags |= LoopFlags::REORDERABLE;
        }
        let needs_host = |&num: &TypeNum| {
            num.is_object() || num.is_user() && DType::builtin_ref(num).needs_api()
        };
        if types.iter().any(needs_host) {
            // Objects can raise errors of all sorts.
            flags = flags.without(LoopFlags::NO_FP_ERRORS) | LoopFlags::NEEDS_HOST;
        } else {
            flags |= LoopFlags::DEFERS_ERRORS;
        }
        if types == [TypeNum::Bool; 3]
            && matches!(&*self.name, "logical_and" | "logical_or" | "logical_xor")
        {
            flags |= LoopFlags::FORCE_CAST_INPUTS;
        }
        let is_parametric = types.iter().any(|t| t.is_flexible() || t.is_datetime());
        ArrayMethod {
            flags,
            resolve: legacy_resolve,
            by_type_resolver: is_parametric,
            defaults: if is_parametric {
                SmallVec::new()
            } else {
                types.iter().map(|&num| DType::builtin(num)).collect()
            },
            initial: if is_reduction {
                reduce::default_initial
            } else {
                reduce::no_initial
            },
            func: Some(func),
            data,
            ..ArrayMethod::new(self.name.clone(), self.nin, &classes)
        }
    }

    /// Sets [`ArrayMethod::indexed`] of the method for these types.
    ///
    /// # Safety
    /// The loop must be sound for any aligned elements of these types.
    pub unsafe fn set_indexed_loop(&mut self, types: &[TypeNum], func: Kernel) {
        let is_wanted = |method: &ArrayMethod| {
            let classes = types.iter().map(|&t| DTypeClass::Num(t));
            classes.eq(method.classes.iter().copied())
        };
        for implementation in self.implementations.iter_mut() {
            if let Implementation::Method(method) = implementation
                && is_wanted(method)
            {
                Arc::make_mut(method).indexed = Some(LoopFn::Kernel(func));
            }
        }
    }

    /// Adds an implementation (`PyUFunc_AddLoop`). Calls that found another one until now may
    /// go on to use that one.
    ///
    /// # Safety
    /// The loops of the method must be sound for any elements of the dtypes that its function
    /// `resolve` returns. They are aligned, unless there is the flag `UNALIGNED_OK`.
    pub unsafe fn add_method(&self, method: ArrayMethod) {
        debug_assert_eq!(
            (method.nin, method.nout),
            (self.nin, self.nout),
            "{}",
            self.name
        );
        debug_assert_eq!(method.classes.len(), self.nargs(), "{}", self.name);
        self.implementations
            .push(Implementation::Method(Arc::new(method)));
    }

    /// Adds a promoter (`PyUFunc_AddPromoter`).
    pub fn add_promoter(&self, pattern: &[ClassPattern], promote: PromoterFn) {
        self.add_context_promoter(
            pattern,
            Arc::new(move |f, classes, signature| {
                Ok(
                    promote(f, classes, signature)?
                        .map(|next| next.into_iter().map(Some).collect()),
                )
            }),
        );
    }

    /// Adds a promoter with a per-registration context.
    pub fn add_context_promoter(&self, pattern: &[ClassPattern], promote: Arc<ContextPromoter>) {
        debug_assert_eq!(pattern.len(), self.nargs(), "{}", self.name);
        self.implementations
            .push(Implementation::Promoter(Promoter {
                pattern: pattern.into(),
                promote,
            }));
    }

    /// Methods and promoters in the order they were added.
    pub fn implementations(&self) -> impl Iterator<Item = &Implementation> {
        self.implementations.iter()
    }

    pub fn methods(&self) -> impl Iterator<Item = &Arc<ArrayMethod>> {
        self.implementations
            .iter()
            .filter_map(|implementation| match implementation {
                Implementation::Method(method) => Some(method),
                Implementation::Promoter(_) => None,
            })
    }

    /// The method at a position in [`Ufunc::implementations`] that is known to have
    /// one.
    fn method_at(&self, position: usize) -> &ArrayMethod {
        match self.implementations.get(position) {
            Some(Implementation::Method(method)) => method,
            _ => unreachable!("dispatching ends at methods"),
        }
    }

    /// The method registered for exactly these classes.
    pub fn method_for(&self, classes: &[DTypeClass]) -> Option<&Arc<ArrayMethod>> {
        self.methods().find(|method| method.classes[..] == *classes)
    }
}
