//! Universal functions (`_core/src/umath`).
//!
//! A [`UFunc`] is a name, a number of inputs and outputs and a list of
//! [`LoopDef`]s: kernels for tuples of dtype classes. A call
//!
//! 1. finds the loop for the operands' classes (`dispatch`): exact match, else
//!    promoters, else the old rule "first row all inputs can be cast to safely";
//! 2. lets the loop fix the dtype instances ([`LoopDef::resolve`]);
//! 3. broadcasts, allocates outputs and runs the kernel over the operands,
//!    casting in buffers where needed (`call`);
//! 4. reports floating point errors ([`errstate`](crate::errstate)).
//!
//! The ufuncs of NumPy and their rows of types are listed in the generated
//! [`table`]; the kernels come from the modules in [`loops`](crate::loops).

mod accumulate;
pub(crate) mod buffer;
mod builder;
mod call;
mod dispatch;
mod gufunc;
mod pyfunc;
mod reduce;
pub mod resolve;
mod signature;
pub mod table;
mod user;

use std::any::Any;
use std::fmt;
use std::sync::{Arc, RwLock};

use bitflags::bitflags;
use smallvec::SmallVec;

pub use accumulate::{AccumulateOpts, reduceat_indices};
pub use builder::UFuncBuilder;
pub(crate) use call::{Bound, check_convertible, check_writable};
pub use call::{
    DTypeArg, DTypeSignature, ResolveOpts, ResolvedLoop, UFuncOpts, as_mask, check_instance,
};
pub use dispatch::{default_promoter, logical_promoter, object_only_promoter};
pub use pyfunc::{FromPyFuncOpts, ObjectFn, ObjectIdentity, Objects, frompyfunc, frompyfunc_with};
pub(crate) use reduce::remap;
pub use reduce::{Initial, ReduceOpts};
pub use signature::{CoreDim, CoreSignature};

use crate::args::Casting;
use crate::cast::CastLevel;
use crate::dtype::{ClassPattern, DType, DTypeClass};
use crate::error::Result;
use crate::object::ObjectRef;
use crate::operand::WeakScalar;

/// Data a loop carries besides its dtypes.
pub type AnyData = dyn Any + Send + Sync;

/// Per-call context handed to a kernel.
pub struct LoopCtx<'a> {
    pub ufunc: &'a UFunc,
    /// Dtypes of all operands, inputs first: native byte order.
    pub dtypes: &'a [DType],
    /// [`LoopDef::data`]
    pub static_data: &'a LoopData,
    /// [`Resolved::data`]
    pub data: Option<&'a AnyData>,
}

impl LoopCtx<'_> {
    /// [`LoopCtx::data`] as the type that the resolver stored.
    pub fn data<T: 'static>(&self) -> &T {
        self.data.and_then(|d| d.downcast_ref()).expect("loop data was set by the resolver")
    }
}

/// A kernel: one-dimensional loop over raw memory.
///
/// `args[i]` points to the first element of operand `i` (inputs, then outputs).
/// `dims[0]` is the number of iterations, `dims[1..]` are the sizes of the core
/// dimensions of a generalized ufunc in signature order. `steps[i]` is the byte
/// step of operand `i` per iteration; the steps along the core dimensions
/// follow, operand by operand. Data is in native byte order but may be
/// unaligned.
///
/// Kernels do not clear or read floating point flags, except that kernels of
/// ufuncs without [`LoopFlags::NO_FPE`] must not leave flags that the operation
/// itself does not raise (vectorised comparisons do).
///
/// # Safety
/// Operands are valid for `dims[0]` elements at their steps. Outputs hold
/// initialised elements if their dtype is refcounted. An output may overlap an
/// input in exactly three ways, and the result must be as if the iterations ran
/// one after the other:
///
/// * in place: same pointer and same step as an input;
/// * accumulate: `args = [out, in, out + step]`, so that iteration `i` reads
///   what iteration `i - 1` wrote;
/// * reduce: `args = [out, in, out]`, `steps = [0, s, 0]`.
///
/// With [`LoopFlags::READS_AHEAD`], inputs may also lie ahead of the output: what an
/// iteration writes, no later one reads.
///
/// Therefore loop over raw pointers. Never build `&[T]` or `&mut [T]` from
/// `args` before having ruled out all three.
pub type LoopFn =
    unsafe fn(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()>;

/// Constant data of a loop, so that one kernel can serve several ufuncs.
#[derive(Clone, Default)]
pub enum LoopData {
    #[default]
    None,
    Int(i64),
    Str(&'static str),
    Dyn(Arc<AnyData>),
}

/// What is known when dtype instances are chosen.
pub struct ResolveArgs<'a> {
    pub ufunc: &'a UFunc,
    pub def: &'a LoopDef,
    pub casting: Casting,
    /// Dtype of every operand, already cast to the classes of the loop; `None`
    /// for outputs that were not given. Weak scalars have their default dtype.
    pub given: &'a [Option<DType>],
    /// The value of operands that were given as plain numbers.
    pub scalars: &'a [Option<&'a WeakScalar>],
    /// The dtypes the operands really have: for error messages, and for
    /// [`resolve::by_type_resolver`]. Plain numbers have been converted for the loop, and
    /// a missing first operand of a reduction is like the second one.
    pub original: &'a [Option<DType>],
    /// Which of them are still plain numbers for the old rules: floating point and complex
    /// ones that did not have to be converted.
    pub weak: &'a [bool],
}

/// Outcome of [`LoopDef::resolve`].
pub struct Resolved {
    /// Dtypes the kernel works on, one per operand, in native byte order.
    pub dtypes: SmallVec<[DType; 4]>,
    /// Safety of the operation itself, e.g. `Unsafe` if text may be cut off.
    pub level: CastLevel,
    /// Kernel to use instead of [`LoopDef::func`].
    pub func: Option<LoopFn>,
    /// Passed on as [`LoopCtx::data`].
    pub data: Option<Arc<AnyData>>,
    /// The type resolver of the ufunc chose the dtypes. It has then decided about the casts,
    /// and the kernel is that of the old style loop with these dtypes.
    pub by_type_resolver: bool,
}

impl Resolved {
    /// The common case: these dtypes, nothing special.
    pub fn new(dtypes: impl IntoIterator<Item = DType>) -> Resolved {
        Resolved {
            dtypes: dtypes.into_iter().collect(),
            level: CastLevel::No,
            func: None,
            data: None,
            by_type_resolver: false,
        }
    }
}

pub type ResolveFn = fn(&ResolveArgs) -> Result<Resolved>;

/// Writes the value an empty reduction starts from. `reduction_is_empty` is
/// false if there are elements and the value is only needed to start with.
/// Returns false if there is none.
pub type InitialFn =
    unsafe fn(ctx: &LoopCtx, reduction_is_empty: bool, out: *mut u8) -> Result<bool>;

bitflags! {
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub struct LoopFlags: u8 {
        /// The kernel never raises floating point errors worth reporting.
        const NO_FPE = 1;
        /// Reductions may visit the elements in any order.
        const REORDERABLE = 2;
        /// Inputs may be converted to the dtypes of the loop whatever `casting=`
        /// says: `logical_and`, `logical_or` and `logical_xor` on `bool`, where the
        /// conversion is the truth value of the element.
        const FORCE_CAST_INPUTS = 4;
        /// The kernel handles `[out, in, out]` with zero steps itself; without
        /// this the loop cannot be used for reductions of refcounted dtypes.
        const REDUCES = 8;
        /// NumPy looks for errors of this loop only after the last run of it, so the
        /// other runs of a call or reduction still take place and fill the output:
        /// `power` of integers. This matters only for an output that was given.
        const LATE_ERRORS = 16;
        /// Results depend on the steps: `power` has short cuts for an exponent with step 0.
        /// Calls are divided into runs, and operands copied to buffers, exactly as NumPy's
        /// iterator does it, even if no operand has to be converted.
        const EXACT_RUNS = 32;
        /// The kernel takes inputs that lie ahead of the output in memory, where NumPy makes no
        /// copy either, and calculates in another way then (products of complex numbers). The
        /// steps decide about that, so calls on several axes make the same runs as NumPy's.
        const READS_AHEAD = 64;
    }
}

/// Kernel of `ufunc.at` for one index array: replaces the elements at `offsets` (in bytes) from
/// the first pointer one after the other. The second operand, if the ufunc has one, is at the
/// other pointer, with a step in bytes.
pub type IndexedFn = unsafe fn(*mut u8, offsets: &[isize], *const u8, isize);

/// One kernel with the classes it is made for.
#[derive(Clone)]
pub struct LoopDef {
    /// Class of every operand, inputs first.
    pub types: SmallVec<[DTypeClass; 4]>,
    pub func: LoopFn,
    pub resolve: ResolveFn,
    pub data: LoopData,
    /// Start of a reduction, if it is not the identity of the ufunc.
    pub initial: Option<InitialFn>,
    /// Takes the place of `func` in `ufunc.at`, if both operands are one-dimensional and need no
    /// conversion (`NPY_METH_contiguous_indexed_loop`).
    pub indexed: Option<IndexedFn>,
    pub flags: LoopFlags,
}

impl LoopDef {
    /// A loop whose dtypes follow from the operands and the classes alone. If a
    /// class has parameters (datetime units, fields), the type resolver of the
    /// ufunc settles them; loops for which this is wrong set
    /// [`resolve`](LoopDef::resolve).
    pub fn new(types: impl IntoIterator<Item = DTypeClass>, func: LoopFn) -> LoopDef {
        let types: SmallVec<[DTypeClass; 4]> = types.into_iter().collect();
        let parametric = types.iter().any(|c| c.is_legacy() && c.is_parametric());
        LoopDef {
            types,
            func,
            resolve: if parametric { resolve::by_type_resolver } else { resolve::fixed },
            data: LoopData::None,
            initial: None,
            indexed: None,
            flags: LoopFlags::empty(),
        }
    }
    pub fn resolve(mut self, resolve: ResolveFn) -> LoopDef {
        self.resolve = resolve;
        self
    }
    pub fn data(mut self, data: LoopData) -> LoopDef {
        self.data = data;
        self
    }
    pub fn initial(mut self, initial: InitialFn) -> LoopDef {
        self.initial = Some(initial);
        self
    }
    pub fn indexed(mut self, indexed: IndexedFn) -> LoopDef {
        self.indexed = Some(indexed);
        self
    }
    pub fn flags(mut self, flags: LoopFlags) -> LoopDef {
        self.flags |= flags;
        self
    }
}

/// Classes of all operands; `None` where nothing is known.
pub type Classes = SmallVec<[Option<DTypeClass>; 4]>;

/// Chooses other classes if no loop matches exactly. Receives the classes of the
/// operands and those fixed by `signature=`; returns the classes to look up
/// instead, or `None` if it cannot help.
pub type PromoteFn = fn(
    ufunc: &UFunc,
    operands: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>>;

/// A [`PromoteFn`] with the operands it is responsible for.
#[derive(Clone)]
pub struct Promoter {
    pub types: SmallVec<[ClassPattern; 4]>,
    pub func: PromoteFn,
}

/// Input of a [`TypeResolver`].
pub struct TypeQuery<'a> {
    pub casting: Casting,
    /// Dtypes of the operands; `None` for outputs that were not given. Plain
    /// numbers have the default dtype of their class: `int64`, `float64` or
    /// `complex128`, whatever their value is.
    pub operands: &'a [Option<DType>],
    /// Which of the operands are plain numbers, which adapt to the others.
    /// Operands beyond the end of the slice are not.
    pub weak: &'a [bool],
    /// Classes fixed by `signature=` or `dtype=`; may be empty.
    pub signature: &'a [Option<DTypeClass>],
}

impl TypeQuery<'_> {
    /// Is operand `i` a plain number?
    pub fn is_weak(&self, i: usize) -> bool {
        self.weak.get(i).is_some_and(|&w| w)
    }
}

/// Old style type resolution (`ufunc_type_resolution.c`): dtypes for all
/// operands, for example with matching datetime units.
pub type TypeResolver = fn(&UFunc, &TypeQuery) -> Result<SmallVec<[DType; 4]>>;

/// Sizes of the core dimensions, before the operands are checked against them
/// (`process_core_dims_func`). Unknown sizes are `None`.
pub type CoreDimsHook = fn(&UFunc, &mut [Option<usize>]) -> Result<()>;

/// Value an empty reduction gives, and whether reductions may be reordered.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Identity {
    /// Not reorderable: reductions over several axes are errors.
    None,
    /// No identity, but reorderable.
    Reorderable,
    Zero,
    One,
    MinusOne,
    MinusInfinity,
    True,
    False,
    /// An object: [`UFunc::object_identity`].
    Object,
}

/// An old style row: one entry of `ufunc.types`.
#[derive(Clone)]
pub struct Row {
    pub def: LoopDef,
    /// NumPy lists the row, but no kernel was registered. Dispatch finds it, and calls
    /// raise `NotImplementedError`.
    pub missing: bool,
}

impl Row {
    pub fn types(&self) -> &[DTypeClass] {
        &self.def.types
    }
}

/// A universal function.
pub struct UFunc {
    pub(crate) name: String,
    pub(crate) nin: usize,
    pub(crate) nout: usize,
    pub(crate) identity: Identity,
    /// Core dimensions of a generalized ufunc.
    pub(crate) signature: Option<CoreSignature>,
    pub(crate) core_dims: Option<CoreDimsHook>,
    /// What [`Identity::Object`] stands for.
    pub(crate) object_identity: Option<Arc<dyn Fn() -> ObjectRef + Send + Sync>>,
    /// Bits of the inputs that the loop changes.
    pub(crate) in_place: u64,
    /// Bits of the inputs that the loop uses as work space.
    pub(crate) overwritten: u64,
    /// The loop may write a result before it has read all of its operands, so that the
    /// output must not be one of the inputs.
    pub(crate) separate_outputs: bool,
    pub(crate) resolver: TypeResolver,
    /// The rows of `ufunc.types`, in NumPy's order: the search is linear.
    pub(crate) rows: Vec<Row>,
    /// Loops of new style dtypes. They are not listed in `ufunc.types` and are
    /// found by exact match or through promoters only.
    pub(crate) methods: Vec<LoopDef>,
    pub(crate) promoters: Vec<Promoter>,
    /// Loops registered at run time.
    pub(crate) user: RwLock<Vec<Arc<LoopDef>>>,
    /// Rows by their position, with another kernel: [`UFunc::replace_loop`].
    pub(crate) replaced: RwLock<Vec<(usize, Arc<LoopDef>)>>,
    /// New style loops and promoters added at run time.
    pub(crate) extra: RwLock<Vec<user::Extra>>,
    /// Results of earlier searches.
    pub(crate) cache: dispatch::Cache,
}

impl UFunc {
    /// `ufunc.__name__`
    pub fn name(&self) -> &str {
        &self.name
    }
    /// `ufunc.nin`
    pub fn nin(&self) -> usize {
        self.nin
    }
    /// `ufunc.nout`
    pub fn nout(&self) -> usize {
        self.nout
    }
    /// `ufunc.nargs`
    pub fn nargs(&self) -> usize {
        self.nin + self.nout
    }
    /// `ufunc.identity`
    pub fn identity(&self) -> Identity {
        self.identity
    }
    /// `ufunc.signature`
    pub fn signature(&self) -> Option<&CoreSignature> {
        self.signature.as_ref()
    }
    /// The old style type resolution of this ufunc.
    pub fn type_resolver(&self) -> TypeResolver {
        self.resolver
    }
    /// `ufunc.types`: old style rows such as `dd->d`.
    pub fn types(&self) -> Vec<String> {
        let text = |t: &[DTypeClass]| -> String {
            t.iter().map(|c| c.type_num().map_or('?', |n| n.char())).collect()
        };
        self.rows
            .iter()
            .map(|r| {
                let (i, o) = r.types().split_at(self.nin);
                format!("{}->{}", text(i), text(o))
            })
            .collect()
    }
}

impl fmt::Debug for UFunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ufunc '{}'>", self.name)
    }
}

/// A context for tests that call kernels directly.
#[cfg(test)]
pub(crate) fn test_ctx() -> LoopCtx<'static> {
    LoopCtx { ufunc: &table::ADD, dtypes: &[], static_data: &LoopData::None, data: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "for the time when all loops are written"]
    fn every_row_has_a_kernel() {
        let mut missing = vec![];
        for u in table::ALL {
            let rows = u.rows.iter().zip(u.types()).filter(|(r, _)| r.missing);
            missing.extend(rows.map(|(_, types)| format!("{} {types}", u.name)));
        }
        assert!(missing.is_empty(), "{} rows without kernel: {missing:?}", missing.len());
    }

    #[test]
    fn builtin_ufuncs_are_described_like_in_numpy() {
        let u = &table::MATMUL;
        assert_eq!((u.name(), u.nargs()), ("matmul", 3));
        assert_eq!(u.signature().unwrap().to_string(), "(n?,k),(k,m?)->(n?,m?)");
        assert_eq!(table::ADD.types()[..2], ["??->?", "bb->b"]);
        assert_eq!(table::ADD.identity(), Identity::Zero);
    }
}
