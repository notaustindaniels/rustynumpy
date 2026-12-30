//! `numpy._core._simd`, the Python interface to NumPy's universal
//! intrinsics. Each enabled target has its own module and vector type.

mod arithmetic;
mod divide;
mod memory;
mod methods;
mod native;
mod operators;
mod vector;

use crate::prelude::*;
use crate::support::StaticType;
use pyo3::sync::PyOnceLock;
use rustynumpy_core::math::fpstatus;
use std::ffi::CStr;

struct Target {
    name: &'static str,
    width: usize,
    type_name: &'static CStr,
    class: StaticType,
    ready: PyOnceLock<()>,
    module: PyOnceLock<Py<PyModule>>,
}

impl Target {
    const fn new(name: &'static str, width: usize, type_name: &'static CStr) -> Self {
        Self {
            name,
            width,
            type_name,
            class: StaticType::new(),
            ready: PyOnceLock::new(),
            module: PyOnceLock::new(),
        }
    }

    fn has_fma(&self) -> bool {
        cfg!(target_arch = "aarch64") || self.width >= 32
    }

    fn import<'py>(
        &self,
        py: Python<'py>,
        features: &crate::cpu_features::Features,
    ) -> PyResult<Obj<'py>> {
        // The X86_V4 copy also needs the X86_V3 instructions. Its
        // feature bit alone can still be set after a mask disabled V3.
        if (self.name != "baseline" && !features.get(self.name))
            || (self.name == "X86_V4" && !features.get("X86_V3"))
        {
            return Ok(py.None().into_bound(py));
        }
        let module = self.module.get_or_try_init(py, || -> PyResult<_> {
            self.ready
                .get_or_try_init(py, || self.init_class(py, self.type_name))?;
            let m = PyModule::new(py, &format!("{}._core._simd.{}", package!(), self.name))?;
            m.setattr("vector_type", self.class.bind(py))?;
            m.setattr("simd", self.width * 8)?;
            m.setattr("simd_width", self.width)?;
            m.setattr("simd_bigendian", i32::from(cfg!(target_endian = "big")))?;
            m.setattr("simd_fma3", i32::from(self.has_fma()))?;
            m.setattr("simd_f32", 1)?;
            m.setattr("simd_f64", 1)?;
            for kind in vector::NUMBERS {
                let name = format!("nlanes_{}", kind.suffix());
                m.setattr(name.as_str(), self.width / kind.bytes())?;
            }
            methods::install(&m)?;
            Ok(m.unbind())
        })?;
        Ok(module.bind(py).clone().into_any())
    }
}

fn targets() -> &'static [Target] {
    const fn baseline() -> Target {
        Target::new("baseline", 16, c"VECTOR")
    }
    // The Windows wheel targets X86_V3 and baseline. The x86-64
    // Unix wheels also contain the X86_V4 module.
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    static TARGETS: [Target; 3] = [
        Target::new("X86_V3", 32, c"VECTOR_X86_V3"),
        Target::new("X86_V4", 64, c"VECTOR_X86_V4"),
        baseline(),
    ];
    #[cfg(all(target_arch = "x86_64", windows))]
    static TARGETS: [Target; 2] = [Target::new("X86_V3", 32, c"VECTOR_X86_V3"), baseline()];
    #[cfg(not(target_arch = "x86_64"))]
    static TARGETS: [Target; 1] = [baseline()];
    &TARGETS
}

pub fn simd(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let features = crate::cpu_features::from_env(py)?;
    let m = PyModule::new(py, full_name!("._core._simd"))?;
    functions!(&m => {
        "get_floatstatus" => get_floatstatus,
        "clear_floatstatus" => clear_floatstatus,
    })?;
    let table = PyDict::new(py);
    for target in targets() {
        let module = target.import(py, &features)?;
        table.set_item(target.name, &module)?;
        m.setattr(target.name, module)?;
    }
    m.setattr("targets", table)?;
    Ok(m)
}

/// `get_floatstatus()`: the flags of this thread as `np.seterrcall` functions get them.
fn get_floatstatus<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none(full_name!("._core._simd.get_floatstatus"))?;
    Ok(fpstatus::get().0.into_pyobject(py)?.into_any())
}

/// `clear_floatstatus()`
fn clear_floatstatus<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none(full_name!("._core._simd.clear_floatstatus"))?;
    fpstatus::clear();
    Ok(py.None().into_bound(py))
}

// Keep the intrinsic spellings in the registry and the dispatcher in sync.
#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Eq, PartialEq)]
enum Op {
    cleanup,
    zero,
    setall,
    set,
    setf,
    extract0,
    reinterpret,
    load,
    loada,
    loads,
    loadl,
    loadx2,
    load_till,
    load_tillz,
    load2_till,
    load2_tillz,
    loadn,
    loadn_till,
    loadn_tillz,
    loadn2,
    loadn2_till,
    loadn2_tillz,
    store,
    storea,
    stores,
    storel,
    storeh,
    storex2,
    store_till,
    store2_till,
    storen,
    storen_till,
    storen2,
    storen2_till,
    lut16,
    lut32,
    rev64,
    permi128,
    combinel,
    combineh,
    combine,
    zip,
    unzip,
    cmpeq,
    cmpneq,
    cmple,
    cmplt,
    cmpge,
    cmpgt,
    notnan,
    and,
    or,
    xor,
    not,
    andc,
    orc,
    xnor,
    any,
    all,
    tobits,
    select,
    cvt,
    expand,
    pack,
    shl,
    shr,
    shli,
    shri,
    add,
    sub,
    adds,
    subs,
    mul,
    div,
    ifadd,
    ifsub,
    ifdiv,
    ifdivz,
    divisor,
    divc,
    sum,
    sumup,
    max,
    min,
    maxp,
    minp,
    maxn,
    minn,
    reduce_max,
    reduce_min,
    reduce_maxp,
    reduce_minp,
    reduce_maxn,
    reduce_minn,
    abs,
    square,
    sqrt,
    recip,
    ceil,
    floor,
    rint,
    trunc,
    round,
    muladd,
    mulsub,
    nmuladd,
    nmulsub,
    muladdsub,
}

use pyo3::exceptions::PyTypeError;
use vector::{Kind, Register};

struct Call<'a, 'py> {
    py: Python<'py>,
    target: &'static Target,
    args: &'a [Obj<'py>],
    name: &'static str,
    op: Op,
    kind: Kind,
    source: Kind,
}

impl<'py> Call<'_, 'py> {
    fn check(&self, expected: usize) -> PyResult<()> {
        let count = self.args.len();
        if count != expected {
            // The generated C parser uses the helper's name for a
            // permutation and one common name for all strided stores.
            let name = match self.op {
                Op::permi128 => format!("{}_", self.name),
                Op::storen_till | Op::storen2 | Op::storen2_till => {
                    format!("storen_{}", self.kind.suffix())
                }
                _ => self.name.to_owned(),
            };
            let plural = if expected == 1 { "" } else { "s" };
            return Err(PyTypeError::new_err(format!(
                "{name}() takes exactly {expected} argument{plural} ({count} given)"
            )));
        }
        Ok(())
    }

    fn lanes(&self) -> usize {
        self.target.width / self.kind.bytes()
    }

    fn read(&self, at: usize) -> PyResult<Register> {
        self.target.read(&self.args[at], self.kind)
    }

    fn wrap(&self, data: Register) -> PyResult<Obj<'py>> {
        self.target.wrap(self.py, self.kind, data)
    }

    fn make(&self, lane: impl FnMut(usize) -> u64) -> Register {
        Register::from_fn(self.target.width, self.kind, lane)
    }

    fn pair(&self, a: Register, b: Register) -> PyResult<Obj<'py>> {
        Ok(PyTuple::new(self.py, [self.wrap(a)?, self.wrap(b)?])?.into_any())
    }

    fn run(&self) -> PyResult<Obj<'py>> {
        use Op as O;
        let k = self.kind;
        match self.op {
            O::cleanup => {
                self.check(0)?;
                self.target.cleanup();
                Ok(self.py.None().into_bound(self.py))
            }
            O::zero => {
                self.check(0)?;
                self.wrap(Register::ZERO)
            }
            O::setall => {
                self.check(1)?;
                let value = k.parse(&self.args[0])?;
                self.wrap(self.make(|_| value))
            }
            O::set | O::setf => self.set(),
            O::extract0 => {
                self.check(1)?;
                k.scalar(self.py, self.read(0)?.get(k, 0))
            }
            O::reinterpret => {
                self.check(1)?;
                self.wrap(self.target.read(&self.args[0], self.source)?)
            }
            O::load
            | O::loada
            | O::loads
            | O::loadl
            | O::loadx2
            | O::load_till
            | O::load_tillz
            | O::load2_till
            | O::load2_tillz
            | O::loadn
            | O::loadn_till
            | O::loadn_tillz
            | O::loadn2
            | O::loadn2_till
            | O::loadn2_tillz
            | O::store
            | O::storea
            | O::stores
            | O::storel
            | O::storeh
            | O::storex2
            | O::store_till
            | O::store2_till
            | O::storen
            | O::storen_till
            | O::storen2
            | O::storen2_till => self.memory(),
            O::lut16 | O::lut32 => self.lookup(),
            O::permi128 | O::rev64 => self.permute(),
            O::combinel | O::combineh | O::combine | O::zip | O::unzip => self.reorder(),
            O::add | O::sub | O::mul | O::div | O::adds | O::subs => {
                self.check(2)?;
                self.wrap(
                    self.target
                        .arithmetic(self.op, k, self.read(0)?, self.read(1)?),
                )
            }
            O::cmpeq | O::cmpneq | O::cmple | O::cmplt | O::cmpge | O::cmpgt | O::notnan => {
                self.compare()
            }
            O::and | O::or | O::xor | O::not | O::andc | O::orc | O::xnor => self.logical(),
            O::any | O::all | O::tobits => self.test_bits(),
            O::select => self.select(),
            O::cvt => self.convert_mask(),
            O::expand => self.expand(),
            O::pack => self.pack(),
            O::shl | O::shr | O::shli | O::shri => self.shift(),
            O::divisor => self.divisor(),
            O::divc => self.divide_constant(),
            O::ifadd | O::ifsub | O::ifdiv | O::ifdivz => self.conditional(),
            O::sum | O::sumup => self.sum(),
            O::max
            | O::min
            | O::maxp
            | O::minp
            | O::maxn
            | O::minn
            | O::reduce_max
            | O::reduce_min
            | O::reduce_maxp
            | O::reduce_minp
            | O::reduce_maxn
            | O::reduce_minn => self.extrema(),
            O::round => self.round_int(),
            O::muladd | O::mulsub | O::nmuladd | O::nmulsub | O::muladdsub => self.fused(),
            O::abs | O::square | O::sqrt | O::recip | O::ceil | O::floor | O::rint | O::trunc => {
                self.unary()
            }
        }
    }
}
