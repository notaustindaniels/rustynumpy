//! Building [`UFunc`]s from the table and the registered loops.

use std::sync::RwLock;

use smallvec::SmallVec;

use super::dispatch::Cache;
use super::reduce::with_identity;
use super::{
    CoreDimsHook, CoreSignature, Identity, LoopCtx, LoopDef, LoopFlags, LoopFn, Promoter, Row,
    TypeResolver, UFunc, resolve,
};
use crate::args::MAXARGS;
use crate::bail;
use crate::dtype::{ClassPattern, DTypeClass, TypeNum};
use crate::error::Result;
use crate::loops;

/// Entry of the generated [`table`](super::table).
pub struct Spec {
    pub name: &'static str,
    pub nin: usize,
    pub nout: usize,
    pub identity: Identity,
    pub signature: Option<&'static str>,
    pub resolver: TypeResolver,
    /// None of the kernels raises floating point errors.
    pub no_fpe: bool,
    /// Method that the `O` row calls on its first operand.
    pub method: Option<&'static str>,
    /// `ufunc.types`
    pub types: &'static [&'static str],
}

/// Collects the loops of one ufunc.
///
/// Every module of [`loops`] exports `register(ufunc, builder)`, which adds what
/// the module has for the ufunc of that name.
pub struct UFuncBuilder {
    /// The `O` row calls this method of its first operand (`Some("sin")` for
    /// `sin`), else it does something special.
    pub method: Option<&'static str>,
    pub nin: usize,
    pub nout: usize,
    rows: Vec<LoopDef>,
    methods: Vec<LoopDef>,
    promoters: Vec<Promoter>,
    core_dims: Option<CoreDimsHook>,
}

impl UFuncBuilder {
    /// Kernel for an old style row given as in `ufunc.types`, e.g. `"dd->d"`. A
    /// row may be given that NumPy does not list; it is dropped, so that loops
    /// can be registered for all types at once.
    pub fn row(&mut self, types: &str, func: LoopFn) -> &mut Self {
        self.row_def(LoopDef::new(row_types(types), func))
    }
    /// [`UFuncBuilder::row`] with [`LoopFlags::READS_AHEAD`].
    pub fn row_reading_ahead(&mut self, types: &str, func: LoopFn) -> &mut Self {
        let flags = LoopFlags::READS_AHEAD;
        self.row_def(LoopDef { flags, ..LoopDef::new(row_types(types), func) })
    }
    /// Old style row with a resolver, data or flags of its own.
    pub fn row_def(&mut self, def: LoopDef) -> &mut Self {
        debug_assert_eq!(def.types.len(), self.nin + self.nout);
        self.rows.push(def);
        self
    }
    /// Loop of a new style dtype or for other than the listed types. It is found
    /// by exact match or through a promoter only.
    pub fn method(&mut self, def: LoopDef) -> &mut Self {
        debug_assert_eq!(def.types.len(), self.nin + self.nout);
        self.methods.push(def);
        self
    }
    pub fn promoter(
        &mut self,
        types: impl IntoIterator<Item = ClassPattern>,
        func: super::PromoteFn,
    ) -> &mut Self {
        let types: SmallVec<[ClassPattern; 4]> = types.into_iter().collect();
        debug_assert_eq!(types.len(), self.nin + self.nout);
        self.promoters.push(Promoter { types, func });
        self
    }
    /// Rule that computes sizes of core dimensions.
    pub fn core_dims(&mut self, hook: CoreDimsHook) -> &mut Self {
        self.core_dims = Some(hook);
        self
    }
}

/// Classes of a row such as `dd->d`.
fn row_types(types: &str) -> SmallVec<[DTypeClass; 4]> {
    types
        .chars()
        .filter(|c| !matches!(c, '-' | '>'))
        .map(|c| DTypeClass::Concrete(TypeNum::from_char(c).expect("type character of a row")))
        .collect()
}

/// Stands for the kernel of a row that nobody has registered.
unsafe fn no_kernel(ctx: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
    let types: String = ctx.dtypes.iter().map(|d| d.num().char()).collect();
    let (inputs, outputs) = types.split_at(ctx.ufunc.nin());
    bail!(NotImplemented, "ufunc '{}' has no kernel for {inputs}->{outputs} yet", ctx.ufunc.name())
}

/// Flags of the row with these types (`PyArray_NewLegacyWrappingArrayMethod`).
fn row_flags(spec: &Spec, types: &[DTypeClass]) -> LoopFlags {
    let mut flags = LoopFlags::empty();
    let logical = matches!(spec.name, "logical_and" | "logical_or" | "logical_xor");
    if logical && types.iter().all(|t| *t == TypeNum::Bool) {
        // Truth values are what these ufuncs are about, so any input may be cast.
        flags |= LoopFlags::FORCE_CAST_INPUTS;
    }
    // NumPy 2.5.3 sets this too late for it to have any effect. That shows where loops do leave
    // errors: those that calculate the length of a complex number, and `<` and its relatives for
    // complex NaNs.
    let reports = matches!(
        spec.name,
        "absolute" | "sign" | "less" | "less_equal" | "greater" | "greater_equal"
    );
    let complex = types[0].type_num().is_some_and(TypeNum::is_complex);
    let object = types.iter().any(|t| *t == TypeNum::Object);
    if spec.no_fpe && !object && !(reports && complex) {
        flags |= LoopFlags::NO_FPE;
    }
    flags
}

/// Build a ufunc of the table with everything the loop modules have for it.
pub(super) fn build(spec: &Spec) -> UFunc {
    let mut b = UFuncBuilder {
        method: spec.method,
        nin: spec.nin,
        nout: spec.nout,
        rows: Vec::new(),
        methods: Vec::new(),
        promoters: Vec::new(),
        core_dims: None,
    };
    loops::register(spec.name, &mut b);
    let rows = spec.types.iter().map(|text| {
        let types = row_types(text);
        // The last registration wins: a specialised kernel replaces a generic one.
        let known = b.rows.iter().rev().find(|d| d.types == types).cloned();
        let missing = known.is_none();
        let def = known.unwrap_or_else(|| LoopDef::new(types, no_kernel));
        let flags = row_flags(spec, &def.types);
        Row { def: with_identity(def.flags(flags), &spec.identity), missing }
    });
    UFunc {
        name: spec.name.to_owned(),
        nin: spec.nin,
        nout: spec.nout,
        identity: spec.identity,
        signature: spec.signature.map(|s| {
            CoreSignature::parse(s, spec.nin, spec.nout).expect("signature of a builtin ufunc")
        }),
        core_dims: b.core_dims,
        object_identity: None,
        in_place: 0,
        overwritten: 0,
        separate_outputs: matches!(spec.name, "matmul" | "matvec" | "vecmat"),
        resolver: spec.resolver,
        rows: rows.collect(),
        methods: b.methods,
        promoters: b.promoters,
        user: RwLock::new(Vec::new()),
        replaced: RwLock::new(Vec::new()),
        extra: RwLock::new(Vec::new()),
        cache: Cache::new(),
    }
}

impl UFunc {
    /// New ufunc made at run time (`PyUFunc_FromFuncAndDataAndSignature`).
    /// Without `signature` it works elementwise.
    pub fn new(
        name: impl Into<String>,
        nin: usize,
        nout: usize,
        identity: Identity,
        signature: Option<&str>,
        rows: Vec<LoopDef>,
    ) -> Result<UFunc> {
        let nargs = nin.saturating_add(nout);
        if nargs > MAXARGS {
            bail!(
                Value,
                "Cannot construct a ufunc with more than {MAXARGS} operands (requested number were: \
                 inputs = {nin} and outputs = {nout})"
            );
        }
        let name = name.into();
        if let Some(def) = rows.iter().find(|def| def.types.len() != nargs) {
            bail!(
                Value,
                "a loop of ufunc '{name}' has {} dtypes, but the ufunc has {nargs} operands",
                def.types.len()
            );
        }
        let signature = signature.map(|s| CoreSignature::parse(s, nin, nout)).transpose()?;
        let row = |def| Row { def: with_identity(def, &identity), missing: false };
        let rows = rows.into_iter().map(row).collect();
        Ok(UFunc {
            name,
            nin,
            nout,
            identity,
            signature: signature.filter(|s| !s.is_scalar()),
            core_dims: None,
            object_identity: None,
            in_place: 0,
            overwritten: 0,
            separate_outputs: false,
            resolver: resolve::default,
            rows,
            methods: Vec::new(),
            promoters: Vec::new(),
            user: RwLock::new(Vec::new()),
            replaced: RwLock::new(Vec::new()),
            extra: RwLock::new(Vec::new()),
            cache: Cache::new(),
        })
    }
}
