//! The built-in ufuncs by name.
//!
//! Each is put together when it is first asked for (`InitOperators` in
//! `__umath_generated.c` and `initumath` in `umathmodule.c` do it all at import).

use super::definitions::{ALIASES, DEFINITIONS, Definition};
use super::exec::OUTPUT;
use super::{Ufunc, comparisons, promoters};
use crate::dtype::TypeNum;
use crate::nditer::OpFlags;
use crate::{loops, strings};
use smallvec::{SmallVec, smallvec};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, OnceLock};

struct Registry {
    /// Positions in `DEFINITIONS`, by every name.
    index: HashMap<&'static str, usize>,
    ufuncs: Box<[OnceLock<Arc<Ufunc>>]>,
}

static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    let mut index: HashMap<_, _> = DEFINITIONS
        .iter()
        .enumerate()
        .map(|(i, def)| (def.name, i))
        .collect();
    for (alias, name) in ALIASES {
        index.insert(alias, index[name]);
    }
    Registry {
        index,
        ufuncs: DEFINITIONS.iter().map(|_| OnceLock::new()).collect(),
    }
});

/// Select the host's indexed floating-point instructions when embedding
/// the engine in the NumPy extension. The standalone Rust API targets the
/// reference x86-64 exception semantics on every host. Install these loops
/// before first use. Do not replace a method that a caller may have cached.
pub fn init_native_loops() {
    #[cfg(target_arch = "aarch64")]
    for name in ["maximum", "minimum"] {
        let i = REGISTRY.index[name];
        REGISTRY.ufuncs[i].get_or_init(|| {
            let mut op = build(&DEFINITIONS[i]);
            for types in ["ff->f", "dd->d", "gg->g"] {
                if let Some(kernel) = loops::native_extremum(name, types) {
                    // SAFETY: the kernel is for this exact aligned signature.
                    unsafe { op.set_indexed_loop(&parse_types(types), kernel) };
                }
            }
            Arc::new(op)
        });
    }
}

/// Finds a built-in ufunc, by any of its names.
pub fn get(name: &str) -> Option<&'static Arc<Ufunc>> {
    let registry = &*REGISTRY;
    registry
        .index
        .get(name)
        .map(|&i| registry.ufuncs[i].get_or_init(|| Arc::new(build(&DEFINITIONS[i]))))
}

/// All names and the entries of the table they refer to, in no particular order.
/// This does not build any ufunc.
pub fn names() -> impl Iterator<Item = (&'static str, &'static Definition)> {
    REGISTRY
        .index
        .iter()
        .map(|(&name, &i)| (name, &DEFINITIONS[i]))
}

/// All names and what they refer to, in no particular order.
pub fn all() -> impl Iterator<Item = (&'static str, &'static Arc<Ufunc>)> {
    names().map(|(name, _)| (name, get(name).expect("the name was listed")))
}

/// Type numbers from a type string such as `"dd->d"`.
fn parse_types(types: &str) -> SmallVec<[TypeNum; 4]> {
    let chars = types.bytes().filter(|&c| c != b'-' && c != b'>');
    chars
        .map(|c| TypeNum::from_char(c).unwrap_or_else(|| panic!("type {types} in the ufunc table")))
        .collect()
}

fn build(def: &Definition) -> Ufunc {
    let mut ufunc = Ufunc::new(def.name, def.nin, def.nout).expect("the table has few operands");
    if let Some(signature) = def.signature {
        ufunc = ufunc
            .with_signature(signature)
            .expect("the table's signatures are valid");
    }
    ufunc.identity = def.identity.clone();
    ufunc.resolver = def.resolver;
    if matches!(def.name, "matmul" | "matvec" | "vecmat") {
        // These read inputs again after they have written outputs, so that an output that
        // is exactly one of the inputs needs a copy, too (`set_matmul_flags`).
        let output = OpFlags::WRITEONLY | OpFlags::UPDATEIFCOPY | OUTPUT;
        let output = output.without(OpFlags::OVERLAP_ASSUME_ELEMENTWISE);
        ufunc.op_flags = smallvec![OpFlags::NONE, OpFlags::NONE, output];
    }
    for types in def.types.split_whitespace() {
        let func = loops::get(def.name, types)
            .unwrap_or_else(|| panic!("the loop of {} for {types}", def.name));
        let indexed = loops::indexed(def.name, types);
        let types = parse_types(types);
        // SAFETY: `loops` has them for these types.
        unsafe {
            ufunc.add_loop(&types, func, None);
            if let Some(func) = indexed {
                ufunc.set_indexed_loop(&types, func);
            }
        }
    }
    // As in __umath_generated.c, these flags are set after installing
    // the legacy loops. Their runtime flags are visible in the C capsule
    // returned by _resolve_dtypes_and_context and _get_strided_loop.
    ufunc.flags = def.ufunc_flags();
    promoters::register(&mut ufunc);
    strings::register(&mut ufunc);
    loops::register(&mut ufunc);
    comparisons::register(&mut ufunc);
    ufunc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_share_the_ufunc() {
        assert!(Arc::ptr_eq(
            get("divide").unwrap(),
            get("true_divide").unwrap()
        ));
        assert_eq!(get("mod").unwrap().name, "remainder");
        assert!(get("nonexistent").is_none());
        assert_eq!(names().count(), DEFINITIONS.len() + ALIASES.len());
    }

    #[test]
    fn definitions_are_complete() {
        // This fails for missing loops.
        for (_, ufunc) in all() {
            assert!(
                ufunc.types.iter().all(|types| types.len() == ufunc.nargs()),
                "{}",
                ufunc.name
            );
        }
        let matmul = get("matmul").unwrap();
        assert!(matmul.signature.is_some());
        assert!(!matmul.op_flags[2].contains(OpFlags::OVERLAP_ASSUME_ELEMENTWISE));
        assert_eq!(get("power").unwrap().types.len(), 21);
        assert_eq!(get("add").unwrap().types[0][..], [TypeNum::Bool; 3]);
    }
}
