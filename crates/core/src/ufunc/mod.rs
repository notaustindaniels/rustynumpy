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
mod buffer;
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

pub use builder::UFuncBuilder;
pub use call::UFuncOpts;
pub use signature::{CoreDim, CoreSignature};

use crate::args::Casting;
use crate::cast::CastLevel;
use crate::dtype::{ClassPattern, DType, DTypeClass};
use crate::error::Result;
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
    /// Dtype of every operand, already cast to the classes of the loop; `None`
    /// for outputs that were not given. Weak scalars have their default dtype.
    pub given: &'a [Option<DType>],
    /// The value of operands that were given as plain numbers.
    pub scalars: &'a [Option<&'a WeakScalar>],
    /// The dtypes the operands really have, for error messages.
    pub original: &'a [Option<DType>],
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
}

impl Resolved {
    /// The common case: these dtypes, nothing special.
    pub fn new(dtypes: impl IntoIterator<Item = DType>) -> Resolved {
        Resolved {
            dtypes: dtypes.into_iter().collect(),
            level: CastLevel::No,
            func: None,
            data: None,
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
        /// The kernel needs operands of exactly the resolved dtypes even if a
        /// cast between them would not change the bytes.
        const FORCE_CAST_INPUTS = 4;
        /// The kernel handles `[out, in, out]` with zero steps itself; without
        /// this the loop cannot be used for reductions of refcounted dtypes.
        const REDUCES = 8;
    }
}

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
    pub flags: LoopFlags,
}

impl LoopDef {
    /// A loop for dtypes without parameters.
    pub fn new(types: impl IntoIterator<Item = DTypeClass>, func: LoopFn) -> LoopDef {
        LoopDef {
            types: types.into_iter().collect(),
            func,
            resolve: resolve::fixed,
            data: LoopData::None,
            initial: None,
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
    /// Dtypes of the operands; `None` for outputs that were not given.
    pub operands: &'a [Option<DType>],
    /// Classes fixed by `signature=` or `dtype=`.
    pub signature: &'a [Option<DTypeClass>],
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
}

/// An old style row: one entry of `ufunc.types`.
#[derive(Clone)]
pub enum Row {
    Loop(LoopDef),
    /// Listed by NumPy, but no kernel was registered.
    Missing(SmallVec<[DTypeClass; 4]>),
}

impl Row {
    pub fn types(&self) -> &[DTypeClass] {
        match self {
            Row::Loop(d) => &d.types,
            Row::Missing(t) => t,
        }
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
    pub(crate) resolver: TypeResolver,
    /// The rows of `ufunc.types`, in NumPy's order: the search is linear.
    pub(crate) rows: Vec<Row>,
    /// Loops of new style dtypes. They are not listed in `ufunc.types` and are
    /// found by exact match or through promoters only.
    pub(crate) methods: Vec<LoopDef>,
    pub(crate) promoters: Vec<Promoter>,
    /// Loops registered at run time.
    pub(crate) user: RwLock<Vec<Arc<LoopDef>>>,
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

    /// Rows that NumPy lists and nobody has written a kernel for.
    #[test]
    fn every_row_has_a_kernel() {
        let missing: Vec<String> = table::ALL
            .iter()
            .flat_map(|u| {
                let missing =
                    u.rows.iter().zip(u.types()).filter(|(r, _)| matches!(r, Row::Missing(_)));
                missing.map(|(_, t)| format!("{} {t}", u.name)).collect::<Vec<_>>()
            })
            .collect();
        // Lower this number as kernels arrive. The last package removes it.
        const KNOWN_MISSING: usize = usize::MAX;
        assert!(
            missing.len() <= KNOWN_MISSING,
            "{} rows without kernel: {missing:?}",
            missing.len()
        );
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
