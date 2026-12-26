//! The dtypes of fractions (`_core/src/umath/_rational_tests.c`): `rational` is registered with the
//! old interface and gets its class from NumPy, `rational2` brings `Rational2DType` along and knows
//! with which dtypes it has a common one.

use std::cmp::Ordering;
use std::sync::OnceLock;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustynumpy_core::bail;
use rustynumpy_core::cast::{CastInfo, CastLevel, CastLoop, CastOpts};
use rustynumpy_core::dtype::{
    DType, DTypeClass, DotKernels, FillFn, TypeNum, UserClass, UserDType, promote_legacy_user,
};
use rustynumpy_core::dtype_ops::DTypeOps;
use rustynumpy_core::error::Result;

use super::number::{Faults, Rational};
use super::scalar::{self, RATIONAL, RATIONAL2};
use crate::dtype::user::{Conversion, register, register_class};
use crate::dtype::{self, DTYPE, Descriptor, classes};
use crate::runtime::{Object, StaticType, TypeBuilder, slot};
use crate::testmods::objects;

/// `numpy._core._rational_tests.Rational2DType`
pub static RATIONAL2_DTYPE: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._core._rational_tests.Rational2DType")
        .base(&DTYPE.get(py)?)
        .instances_of::<Descriptor>()
        .slots(classes::PLAIN)
        .slots(&[slot::tp_repr(|slf| DTYPE.get(slf.py())?.getattr("__repr__")?.call1((slf,)))])
        .build(py)
});

/// One of the two dtypes.
pub struct Fractions {
    class_name: &'static str,
    name: &'static str,
    char: char,
    /// `rational2`
    second: bool,
    class: OnceLock<UserClass>,
}

pub static FRACTIONS: Fractions = Fractions {
    class_name: "numpy.dtype[rational]",
    name: "rational",
    char: 'r',
    second: false,
    class: OnceLock::new(),
};
pub static FRACTIONS2: Fractions = Fractions {
    class_name: "numpy._core._rational_tests.Rational2DType",
    name: "rational2",
    char: 'R',
    second: true,
    class: OnceLock::new(),
};

impl Fractions {
    /// The class for loops. [`setup`] has to run before.
    pub fn class(&self) -> DTypeClass {
        DTypeClass::User(*self.class.get().expect("made when the module was loaded"))
    }
}

/// Register both dtypes and store them as `rational.dtype` and `rational2.dtype`.
pub fn setup(py: Python<'_>) -> PyResult<()> {
    let conversion =
        |cast_name| Conversion { load, store, cast_name, is_known: None, discover: None };
    if FRACTIONS.class.get().is_none() {
        let ty = RATIONAL.get(py)?;
        let class = register(py, &FRACTIONS, conversion(None), &ty)?;
        finish(py, &FRACTIONS, class, &RATIONAL)?;
    }
    if FRACTIONS2.class.get().is_none() {
        let (object, ty) = (RATIONAL2_DTYPE.get(py)?, RATIONAL2.get(py)?);
        let names: fn(_, _) -> _ = |from: DTypeClass, to: DTypeClass| {
            (from == to).then_some(("cast_rational2_within_dtype", true))
        };
        let class = register_class(py, &FRACTIONS2, conversion(Some(names)), &object, Some(&ty))?;
        finish(py, &FRACTIONS2, class, &RATIONAL2)?;
    }
    Ok(())
}

fn finish(
    py: Python<'_>,
    dtype: &Fractions,
    class: UserClass,
    ty: &'static StaticType,
) -> PyResult<()> {
    let object = dtype::object(py, &class.dtype(None))?;
    // SAFETY: the type is ready and has a dictionary. It cannot be changed from Python, so nobody
    // has seen it without the attribute.
    unsafe {
        let ty = ty.get(py)?.as_type_ptr();
        let dict = Bound::from_borrowed_ptr_or_err(py, (*ty).tp_dict)?;
        dict.cast::<PyDict>()?.set_item("dtype", object)?;
        pyo3::ffi::PyType_Modified(ty);
    }
    let kept = dtype.class.set(class);
    kept.map_err(|_| PyRuntimeError::new_err("the dtype has been registered twice"))
}

unsafe fn load<'py>(py: Python<'py>, _: &DType, src: *const u8) -> PyResult<Object<'py>> {
    // SAFETY: an element.
    scalar::new(py, unsafe { read(src) })
}

unsafe fn store(object: &Object<'_>, _: &DType, dst: *mut u8) -> PyResult<()> {
    let value = scalar::to_element(object)?;
    // SAFETY: an element.
    unsafe { write(dst, value) };
    Ok(())
}

/// # Safety
/// The address of an element.
pub unsafe fn read(src: *const u8) -> Rational {
    // SAFETY: up to the caller. All bytes are fractions.
    unsafe { src.cast::<Rational>().read_unaligned() }
}
/// # Safety
/// The address of an element.
pub unsafe fn write(dst: *mut u8, value: Rational) {
    // SAFETY: up to the caller.
    unsafe { dst.cast::<Rational>().write_unaligned(value) }
}

// ---------------------------------------------------------------------------------------------
// casts

impl UserDType for Fractions {
    fn class_name(&self) -> &str {
        self.class_name
    }
    fn name(&self, _: &DType) -> String {
        self.name.to_owned()
    }
    fn kind(&self) -> char {
        'V'
    }
    fn char(&self) -> char {
        self.char
    }
    fn itemsize(&self) -> usize {
        size_of::<Rational>()
    }
    fn alignment(&self) -> usize {
        align_of::<Rational>()
    }

    fn cast_info(
        &self,
        from: &DType,
        to: DTypeClass,
        given: Option<&DType>,
    ) -> Result<Option<CastInfo>> {
        let target = given.cloned().unwrap_or_else(|| to.default_dtype());
        if from.class() == to {
            // `np.can_cast` does not look at the order of the bytes.
            let mut cast = CastInfo::new(target, CastLevel::No);
            if from.is_swapped() != cast.to.is_swapped() {
                cast.view_offset = None;
            }
            return Ok(Some(cast));
        }
        if let Some(info) = objects::cast_info(from, &target) {
            return Ok(Some(info));
        }
        let level = if safe(from.class(), to) { CastLevel::Safe } else { CastLevel::Unsafe };
        Ok(exists(from.class(), to).then(|| CastInfo::new(target, level)))
    }

    fn cast_loop(&self, from: &DType, to: &DType, _: CastOpts) -> Result<CastLoop> {
        if let Some(kernel) = objects::cast_loop(from, to) {
            return Ok(kernel);
        }
        if !exists(from.class(), to.class()) {
            bail!(Type, "Cannot cast array data from {from:?} to {to:?}.");
        }
        // Only memory that was no fraction has a zero to divide by.
        let divides = to.num().is_float() || to.num().is_complex();
        let (from, to) = (Layout::of(from), Layout::of(to));
        // What a conversion finds, it reports itself.
        let kernel = CastLoop::from_closure(move |src, src_stride, dst, dst_stride, n| {
            let mut faults = Faults::default();
            for i in 0..n as isize {
                let (src, dst) =
                    (src.wrapping_offset(i * src_stride), dst.wrapping_offset(i * dst_stride));
                // SAFETY: the caller passes `n` elements on each side.
                unsafe { convert(from, src, to, dst, &mut faults) };
            }
            faults.check()
        });
        Ok(if divides { kernel } else { kernel.no_fpe() })
    }

    /// `rational2` has a common dtype with integers. NumPy's rules for old dtypes, which look for a
    /// safe cast, apply to `rational`.
    fn promote(&self, own: &DType, other: &DType) -> Result<Option<DType>> {
        let DTypeClass::User(class) = own.class() else { unreachable!("own class") };
        if self.second {
            let known = other.num().is_integer() || other.num().is_bool();
            return Ok(known.then(|| own.class().default_dtype()));
        }
        Ok(promote_legacy_user(class, other.class(), safe).map(|c| c.default_dtype()))
    }

    fn ops(&self) -> &DTypeOps {
        const OPS: &DTypeOps = &DTypeOps {
            compare: Some(compare),
            nonzero: Some(nonzero),
            argmax: Some(arg::<false>),
            argmin: Some(arg::<true>),
        };
        OPS
    }
    /// NumPy asks for the swapped bytes in a way that the module does not understand.
    fn swap_unit(&self) -> Option<usize> {
        Some(0)
    }
    fn dot(&self) -> Option<DotKernels> {
        Some(super::DOT)
    }
    fn fill(&self) -> Option<FillFn> {
        Some(fill)
    }
}

/// The casts that were registered as safe.
fn safe(from: DTypeClass, to: DTypeClass) -> bool {
    use TypeNum::*;
    match (from.type_num(), to.type_num()) {
        (Some(from), None) => matches!(from, Bool | Byte | Short | Int | Long),
        (None, Some(to)) => to == Double,
        _ => from == to,
    }
}

/// The casts that were registered.
fn exists(from: DTypeClass, to: DTypeClass) -> bool {
    use TypeNum::*;
    let common = |n| matches!(n, Bool | Byte | Short | Int | Long);
    match (from.type_num(), to.type_num()) {
        (Some(from), None) => common(from),
        (None, Some(to)) => common(to) || matches!(to, Float | Double),
        _ => from == to,
    }
}

/// The bytes of an element. Dtypes in foreign byte order are changed to the native one.
type Bytes = [u8; 8];

/// What a conversion has to know about a dtype, looked up once for all elements.
#[derive(Clone, Copy)]
struct Layout {
    num: TypeNum,
    size: usize,
    swapped: bool,
}

impl Layout {
    fn of(dtype: &DType) -> Layout {
        Layout { num: dtype.num(), size: dtype.itemsize(), swapped: dtype.is_swapped() }
    }
    fn swap(self, bytes: &mut Bytes) {
        if self.swapped {
            let unit = if self.num == TypeNum::User { self.size / 2 } else { self.size };
            bytes[..self.size].chunks_mut(unit).for_each(<[u8]>::reverse);
        }
    }
}

/// Convert one element, for the pairs of dtypes in [`exists`].
///
/// # Safety
/// Both addresses must hold an element of the dtype.
unsafe fn convert(from: Layout, src: *const u8, to: Layout, dst: *mut u8, faults: &mut Faults) {
    let mut bytes = Bytes::default();
    // SAFETY: no dtype here has more than 8 bytes.
    unsafe { src.copy_to_nonoverlapping(bytes.as_mut_ptr(), from.size) };
    from.swap(&mut bytes);
    let [a, b, c, d, ..] = bytes;
    let value = match from.num {
        TypeNum::Bool => Rational::from_int(a.into(), faults),
        TypeNum::Byte => Rational::from_int((a as i8).into(), faults),
        TypeNum::Short => Rational::from_int(i16::from_ne_bytes([a, b]).into(), faults),
        TypeNum::Int => Rational::from_int(i32::from_ne_bytes([a, b, c, d]).into(), faults),
        TypeNum::Long => Rational::from_int(i64::from_ne_bytes(bytes), faults),
        // SAFETY: the eight bytes of a fraction.
        _ => unsafe { read(bytes.as_ptr()) },
    };
    match to.num {
        TypeNum::Bool => bytes[0] = value.is_true().into(),
        TypeNum::Byte => {
            let whole = value.trunc(faults);
            faults.check_fits::<i8>(whole);
            bytes[0] = whole as u8;
        }
        TypeNum::Short => {
            let whole = value.trunc(faults);
            faults.check_fits::<i16>(whole);
            bytes[..2].copy_from_slice(&(whole as i16).to_ne_bytes());
        }
        TypeNum::Int => bytes[..4].copy_from_slice(&value.trunc(faults).to_ne_bytes()),
        TypeNum::Long => bytes = i64::from(value.trunc(faults)).to_ne_bytes(),
        TypeNum::Float => bytes[..4].copy_from_slice(&(value.to_f64() as f32).to_ne_bytes()),
        TypeNum::Double => bytes = value.to_f64().to_ne_bytes(),
        // SAFETY: the eight bytes of a fraction.
        _ => unsafe { write(bytes.as_mut_ptr(), value) },
    }
    to.swap(&mut bytes);
    // SAFETY: as above.
    unsafe { dst.copy_from_nonoverlapping(bytes.as_ptr(), to.size) };
}

// ---------------------------------------------------------------------------------------------
// order and truth

unsafe fn compare(_: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    // SAFETY: two elements.
    Ok(unsafe { read(a).cmp(&read(b)) })
}

unsafe fn nonzero(_: &DType, p: *const u8) -> Result<bool> {
    // SAFETY: an element.
    Ok(unsafe { read(p) }.is_true())
}

/// The first of the smallest or largest elements.
unsafe fn arg<const MIN: bool>(_: &DType, p: *const u8, stride: isize, n: usize) -> Result<usize> {
    // SAFETY: the caller has `n` elements, and at least one.
    let at = |i: usize| unsafe { read(p.wrapping_offset(i as isize * stride)) };
    let mut best = (0, at(0));
    for i in 1..n {
        let value = at(i);
        if if MIN { value < best.1 } else { value > best.1 } {
            best = (i, value);
        }
    }
    Ok(best.0)
}

/// `np.arange`: go on with the difference of the first two elements.
unsafe fn fill(_: &DType, p: *mut u8, n: usize) -> Result<()> {
    let mut faults = Faults::default();
    let at = |i: usize| p.wrapping_add(i * size_of::<Rational>());
    // SAFETY: the caller has `n` elements next to each other, and the first two have values.
    unsafe {
        let mut value = read(at(1));
        let step = value.sub(read(at(0)), &mut faults);
        for i in 2..n {
            value = value.add(step, &mut faults);
            write(at(i), value);
        }
    }
    faults.check()
}
