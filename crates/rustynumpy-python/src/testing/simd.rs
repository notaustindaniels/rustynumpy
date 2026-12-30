//! `numpy._core._simd`, the Python interface to NumPy's universal
//! intrinsics. Each enabled target has its own module and vector type.

mod memory;
mod methods;
mod native;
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

    fn import<'py>(&self, py: Python<'py>) -> PyResult<Obj<'py>> {
        if self.name != "baseline" && !crate::cpu_features::enabled(self.name) {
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
    #[cfg(target_arch = "x86_64")]
    static TARGETS: [Target; 3] = [
        Target::new("X86_V3", 32, c"VECTOR_X86_V3"),
        Target::new("X86_V4", 64, c"VECTOR_X86_V4"),
        baseline(),
    ];
    #[cfg(not(target_arch = "x86_64"))]
    static TARGETS: [Target; 1] = [baseline()];
    &TARGETS
}

pub fn simd(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!("._core._simd"))?;
    functions!(&m => {
        "get_floatstatus" => get_floatstatus,
        "clear_floatstatus" => clear_floatstatus,
    })?;
    let table = PyDict::new(py);
    for target in targets() {
        let module = target.import(py)?;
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
    add,
    sub,
    cmpeq,
    cmpneq,
    select,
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
            let name = self.name;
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
            O::add | O::sub => {
                self.check(2)?;
                self.wrap(
                    self.target
                        .add_sub(k, self.read(0)?, self.read(1)?, self.op == O::sub),
                )
            }
            O::cmpeq | O::cmpneq => {
                self.check(2)?;
                let (a, b) = (self.read(0)?, self.read(1)?);
                let result = self.make(|i| {
                    let (x, y) = (a.get(k, i), b.get(k, i));
                    let eq = match k {
                        Kind::F32 => f32::from_bits(x as u32) == f32::from_bits(y as u32),
                        Kind::F64 => f64::from_bits(x) == f64::from_bits(y),
                        _ => x == y,
                    };
                    if eq == (self.op == O::cmpeq) {
                        k.mask()
                    } else {
                        0
                    }
                });
                self.target.wrap(self.py, k.boolean(), result)
            }
            O::select => {
                self.check(3)?;
                let m = self.target.read(&self.args[0], k.boolean())?;
                let (a, b) = (self.read(1)?, self.read(2)?);
                self.wrap(self.make(|i| {
                    let mask = m.get(k, i);
                    (a.get(k, i) & mask) | (b.get(k, i) & !mask)
                }))
            }
        }
    }
}
