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

pub mod definitions;
pub mod dispatch;
pub mod exec;
pub mod reduce;
pub mod registry;
pub mod signature;

pub use signature::CoreSignature;

use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Casting;
use crate::object::HostObject;
pub use crate::transfer::LoopFlags;
use smallvec::SmallVec;
use std::any::Any;
use std::borrow::Cow;
use std::sync::Arc;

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
/// are identical (same pointer and stride) — NumPy's loops rely on the same.
pub type Kernel = unsafe fn(args: &[*mut u8], dims: &[isize], steps: &[isize]);

/// An inner loop that may fail or needs to know its dtypes
/// (`PyArrayMethod_StridedLoop`). Same conventions as [`Kernel`].
pub type StridedLoop =
    unsafe fn(ctx: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()>;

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
/// provided are `None`.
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

/// Writes the value a reduction starts from into `out`, or returns false if the
/// operation has none (`get_reduction_initial`). `empty` tells whether the
/// reduction is over zero elements: `sum` of object arrays starts from 0 only
/// then.
pub type InitialFn =
    unsafe fn(&ArrayMethod, ufunc: &Ufunc, dtypes: &[DType], empty: bool, out: *mut u8) -> Result<bool>;

/// A loop ready to run.
pub struct BoundLoop {
    pub func: LoopFn,
    pub data: Option<LoopData>,
    pub flags: LoopFlags,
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
    pub bind: BindFn,
    pub initial: InitialFn,
    /// The loop [`default_bind`] returns.
    pub func: Option<LoopFn>,
    pub data: Option<LoopData>,
}

impl ArrayMethod {
    /// A method for non-parametric dtypes with a single loop.
    pub fn simple(name: &'static str, nin: usize, types: &[TypeNum], func: LoopFn, flags: LoopFlags) -> ArrayMethod {
        ArrayMethod {
            name: Cow::Borrowed(name),
            nin,
            nout: types.len() - nin,
            classes: types.iter().map(|&t| DTypeClass::Num(t)).collect(),
            casting: Casting::No,
            flags,
            resolve: default_resolve,
            bind: default_bind,
            initial: reduce::default_initial,
            func: Some(func),
            data: None,
        }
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
    Ok(Resolution { dtypes, casting: method.casting })
}

/// Returns the method's only loop.
pub fn default_bind(method: &ArrayMethod, _request: &LoopRequest<'_>) -> Result<BoundLoop> {
    let func = method.func.ok_or_else(|| Error::runtime(format!("{} has no loop", method.name)))?;
    Ok(BoundLoop { func, data: method.data.clone(), flags: method.flags })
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
}

/// One position of a promoter's pattern.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ClassPattern {
    /// `None` in the C code: matches anything.
    Any,
    Class(DTypeClass),
    /// Any integer class, including Python's `int`.
    AnyInteger,
    AnyFloat,
    AnyComplex,
}

/// Chooses other classes for a call that matched no loop
/// (`PyArrayMethod_PromoterFunction`). Gets the operands' classes (`None` for
/// missing outputs) and the user's `signature`; the result is looked up again.
pub type PromoterFn = fn(
    &Ufunc,
    classes: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<SmallVec<[DTypeClass; 4]>>>;

#[derive(Clone)]
pub struct Promoter {
    pub pattern: SmallVec<[ClassPattern; 4]>,
    pub promote: PromoterFn,
}

/// A universal function.
pub struct Ufunc {
    pub name: Cow<'static, str>,
    pub nin: usize,
    pub nout: usize,
    pub identity: Identity,
    /// Core dimensions, for generalised ufuncs.
    pub signature: Option<CoreSignature>,
    pub resolver: TypeResolver,
    pub methods: Vec<Arc<ArrayMethod>>,
    pub promoters: Vec<Promoter>,
    /// The loops `ufunc.types` lists, in the order the default resolver tries
    /// them. Parametric loops (strings, structured) are not part of it.
    pub types: Vec<SmallVec<[TypeNum; 4]>>,
    /// Results of earlier dispatches.
    pub cache: dispatch::Cache,
}

impl Ufunc {
    pub fn nargs(&self) -> usize {
        self.nin + self.nout
    }

    /// Adds an implementation (`PyUFunc_AddLoop`).
    pub fn add_method(&mut self, method: ArrayMethod) {
        debug_assert_eq!((method.nin, method.nout), (self.nin, self.nout), "{}", self.name);
        debug_assert_eq!(method.classes.len(), self.nargs(), "{}", self.name);
        self.methods.push(Arc::new(method));
    }

    pub fn add_promoter(&mut self, pattern: &[ClassPattern], promote: PromoterFn) {
        debug_assert_eq!(pattern.len(), self.nargs(), "{}", self.name);
        self.promoters.push(Promoter { pattern: pattern.into(), promote });
    }
}
