//! Building [`UFunc`]s from the table and the registered loops.

use std::sync::RwLock;

use smallvec::SmallVec;

use super::{
    CoreDimsHook, CoreSignature, Identity, LoopDef, LoopFlags, LoopFn, Promoter, Row, TypeResolver,
    UFunc, resolve,
};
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
        match b.rows.iter().rev().find(|d| d.types == types) {
            Some(d) if spec.no_fpe => Row::Loop(d.clone().flags(LoopFlags::NO_FPE)),
            Some(d) => Row::Loop(d.clone()),
            None => Row::Missing(types),
        }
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
        resolver: spec.resolver,
        rows: rows.collect(),
        methods: b.methods,
        promoters: b.promoters,
        user: RwLock::new(Vec::new()),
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
        if nin + nout > crate::args::MAXARGS {
            crate::bail!(
                Value,
                "Cannot construct a ufunc with more than {} operands (requested number were: \
                 inputs = {nin} and outputs = {nout})",
                crate::args::MAXARGS
            );
        }
        let signature = signature.map(|s| CoreSignature::parse(s, nin, nout)).transpose()?;
        Ok(UFunc {
            name: name.into(),
            nin,
            nout,
            identity,
            signature: signature.filter(|s| !s.is_scalar()),
            core_dims: None,
            resolver: resolve::default,
            rows: rows.into_iter().map(Row::Loop).collect(),
            methods: Vec::new(),
            promoters: Vec::new(),
            user: RwLock::new(Vec::new()),
        })
    }
}
