//! Ufuncs from functions of objects: `np.frompyfunc` (`ufunc_frompyfunc` in
//! `umath/umathmodule.c`, `PyUFunc_On_Om` in `umath/loops.c.src`).

use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;

use super::{Identity, LoopCtx, LoopData, LoopDef, UFunc, resolve};
use crate::args::MAXARGS;
use crate::dtype::{DTypeClass, TypeNum};
use crate::error::Result;
use crate::object::ObjectRef;

/// Results of an [`ObjectFn`].
pub type Objects = SmallVec<[ObjectRef; 1]>;

/// A function of objects that a ufunc can call. It gets one object per input and returns one
/// per output.
///
/// As in NumPy the loop ends early without an error if there is another number of results;
/// the remaining elements of the outputs stay as they are.
pub type ObjectFn = Arc<dyn Fn(&[ObjectRef]) -> Result<Objects> + Send + Sync>;

/// `identity=` of [`frompyfunc_with`].
#[derive(Clone, Default)]
pub enum ObjectIdentity {
    /// Not given: the order of the elements matters in reductions, so that they run over a
    /// single axis.
    #[default]
    Missing,
    /// `identity=None`: elements may be reduced in any order, but there is no identity.
    None,
    /// The elements may be reduced in any order, and this is what an empty reduction gives.
    /// Objects belong to one thread, so this is a function that returns it.
    Value(Arc<dyn Fn() -> ObjectRef + Send + Sync>),
}

impl fmt::Debug for ObjectIdentity {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            ObjectIdentity::Missing => "Missing",
            ObjectIdentity::None => "None",
            ObjectIdentity::Value(_) => "Value(..)",
        })
    }
}

/// Keyword arguments of [`frompyfunc_with`].
#[derive(Clone, Debug, Default)]
pub struct FromPyFuncOpts {
    /// Name of the function, `?` if it has none. The ufunc is called `name (vectorized)`.
    pub name: Option<String>,
    pub identity: ObjectIdentity,
    #[doc(hidden)]
    pub __more: (),
}

/// Make a ufunc of a function of objects: `np.frompyfunc(func, nin, nout)`.
///
/// Its operands are converted to objects, and its results are arrays of objects.
pub fn frompyfunc(func: ObjectFn, nin: usize, nout: usize) -> Result<UFunc> {
    frompyfunc_with(func, nin, nout, &FromPyFuncOpts::default())
}

/// [`frompyfunc`] with keyword arguments.
pub fn frompyfunc_with(
    func: ObjectFn,
    nin: usize,
    nout: usize,
    opts: &FromPyFuncOpts,
) -> Result<UFunc> {
    let name = format!("{} (vectorized)", opts.name.as_deref().unwrap_or("?"));
    let identity = match opts.identity {
        ObjectIdentity::Missing => Identity::None,
        ObjectIdentity::None => Identity::Reorderable,
        ObjectIdentity::Value(_) => Identity::Object,
    };
    let object = DTypeClass::Concrete(TypeNum::Object);
    // `UFunc::new` rejects larger numbers.
    let nargs = nin.saturating_add(nout).min(MAXARGS);
    let row = LoopDef::new(std::iter::repeat_n(object, nargs), call_function)
        .data(LoopData::Dyn(Arc::new(func)));
    let mut ufunc = UFunc::new(name, nin, nout, identity, None, vec![row])?;
    ufunc.resolver = resolve::object;
    if let ObjectIdentity::Value(value) = &opts.identity {
        ufunc.object_identity = Some(value.clone());
    }
    Ok(ufunc)
}

impl UFunc {
    /// The object that is the identity of a ufunc made by [`frompyfunc_with`].
    pub fn object_identity(&self) -> Option<ObjectRef> {
        self.object_identity.as_ref().map(|value| value())
    }
}

unsafe fn call_function(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let LoopData::Dyn(data) = ctx.static_data else { unreachable!("the row has a function") };
    let func: &ObjectFn = data.downcast_ref().expect("the row has a function");
    let nin = ctx.ufunc.nin();
    let place = |k: usize, i: usize| args[k].wrapping_offset(steps[k] * i as isize);
    let mut inputs: SmallVec<[ObjectRef; 3]> = SmallVec::new();
    for i in 0..dims[0] {
        // SAFETY: element `i` of an input. The function may change the array that holds the
        // object, so it gets a reference of its own.
        inputs.extend((0..nin).map(|k| unsafe { ObjectRef::load(place(k, i)) }));
        let results = func(&inputs)?;
        inputs.clear();
        if results.len() != args.len() - nin {
            return Ok(());
        }
        for (k, result) in results.into_iter().enumerate() {
            // SAFETY: element `i` of an output, which is initialised.
            unsafe { result.store(place(nin + k, i)) };
        }
    }
    Ok(())
}
