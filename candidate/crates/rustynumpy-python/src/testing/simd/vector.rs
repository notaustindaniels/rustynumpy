//! Packed vectors. The class identifies the target, the tag identifies the
//! scalar and the remaining storage contains native-endian lanes. CPython
//! aligns objects for pointers, so use byte copies even for the wider types.

use super::{Target, targets};
use crate::prelude::*;
use crate::support::check_exact;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::types::PyFloat;
use std::ffi::CStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Kind {
    // simd_data_type enumerates ten scalars and ten sequences first.
    U8 = 21,
    U16,
    U32,
    U64,
    S8,
    S16,
    S32,
    S64,
    F32,
    F64,
    B8,
    B16,
    B32,
    B64,
}

use Kind::*;

pub(super) const NUMBERS: [Kind; 10] = [U8, U16, U32, U64, S8, S16, S32, S64, F32, F64];

impl Kind {
    pub fn suffix(self) -> &'static str {
        match self {
            U8 => "u8",
            U16 => "u16",
            U32 => "u32",
            U64 => "u64",
            S8 => "s8",
            S16 => "s16",
            S32 => "s32",
            S64 => "s64",
            F32 => "f32",
            F64 => "f64",
            B8 => "b8",
            B16 => "b16",
            B32 => "b32",
            B64 => "b64",
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            U8 | S8 | B8 => 1,
            U16 | S16 | B16 => 2,
            U32 | S32 | F32 | B32 => 4,
            U64 | S64 | F64 | B64 => 8,
        }
    }

    pub fn bits(self) -> u32 {
        (self.bytes() * 8) as u32
    }

    pub fn mask(self) -> u64 {
        u64::MAX >> (64 - self.bits())
    }

    pub fn signed(self) -> bool {
        matches!(self, S8 | S16 | S32 | S64)
    }

    pub fn boolean(self) -> Self {
        match self.bytes() {
            1 => B8,
            2 => B16,
            4 => B32,
            _ => B64,
        }
    }

    pub fn sign_extend(self, value: u64) -> i64 {
        let shift = 64 - self.bits();
        ((value << shift) as i64) >> shift
    }

    pub fn parse(self, obj: &Obj<'_>) -> PyResult<u64> {
        // SAFETY: both conversions accept any live Python object and
        // indicate errors by setting the thread's exception.
        unsafe {
            let bits = match self {
                F32 => u64::from((ffi::PyFloat_AsDouble(obj.as_ptr()) as f32).to_bits()),
                F64 => ffi::PyFloat_AsDouble(obj.as_ptr()).to_bits(),
                _ => ffi::PyLong_AsUnsignedLongLongMask(obj.as_ptr()) & self.mask(),
            };
            if ffi::PyErr_Occurred().is_null() {
                Ok(bits)
            } else {
                Err(PyErr::fetch(obj.py()))
            }
        }
    }

    pub fn scalar(self, py: Python<'_>, value: u64) -> PyResult<Obj<'_>> {
        Ok(match self {
            F32 => PyFloat::new(py, f64::from(f32::from_bits(value as u32))).into_any(),
            F64 => PyFloat::new(py, f64::from_bits(value)).into_any(),
            _ if self.signed() => self.sign_extend(value).into_pyobject(py)?.into_any(),
            _ => (value & self.mask()).into_pyobject(py)?.into_any(),
        })
    }
}

/// A local snapshot. No vector data is borrowed from Python while the
/// operation runs, even when an input conversion can call Python.
#[derive(Clone, Copy)]
pub(super) struct Register(pub [u8; 64]);

impl Register {
    pub const ZERO: Self = Self([0; 64]);

    #[inline]
    pub fn get(&self, kind: Kind, i: usize) -> u64 {
        let size = kind.bytes();
        let mut word = [0u8; 8];
        word[..size].copy_from_slice(&self.0[i * size..(i + 1) * size]);
        u64::from_le_bytes(word)
    }

    #[inline]
    pub fn set(&mut self, kind: Kind, i: usize, value: u64) {
        let size = kind.bytes();
        self.0[i * size..(i + 1) * size].copy_from_slice(&value.to_le_bytes()[..size]);
    }

    pub fn from_fn(width: usize, kind: Kind, mut lane: impl FnMut(usize) -> u64) -> Self {
        let mut result = Self::ZERO;
        for i in 0..width / kind.bytes() {
            result.set(kind, i, lane(i));
        }
        result
    }
}

#[repr(C)]
struct Header {
    ob_base: ffi::PyObject,
    kind: Kind,
}

impl Target {
    fn offset(&self) -> usize {
        size_of::<Header>().next_multiple_of(self.width)
    }

    pub(super) fn init_class(&self, py: Python<'_>, name: &'static CStr) -> PyResult<()> {
        // SAFETY: one static class per target. Only wrap() can allocate
        // instances. They contain a tag and plain bytes, no owned objects.
        unsafe {
            self.class
                .ready(py, name.as_ptr(), self.offset() + self.width, |t| {
                    t.tp_repr = Some(slot!(unary PyAny, repr));
                    t.tp_richcompare = Some(slot!(richcompare PyAny, compare));
                    t.tp_getset = getset!(PyAny { "__name__" => name_of; });
                    t.tp_as_sequence = Box::into_raw(Box::new(ffi::PySequenceMethods {
                        sq_length: Some(slot!(len PyAny, length)),
                        sq_item: Some(slot!(item PyAny, item)),
                        // Unused sequence slots are null function pointers.
                        ..std::mem::zeroed()
                    }));
                })
        }
    }

    pub fn wrap<'py>(&self, py: Python<'py>, kind: Kind, data: Register) -> PyResult<Obj<'py>> {
        // SAFETY: the type is ready and has exactly width bytes following
        // the padded header. No reference escapes before initialization.
        unsafe {
            let ptr = ffi::PyType_GenericAlloc(self.class.as_ptr(), 0);
            let obj = Bound::from_owned_ptr_or_err(py, ptr)?;
            (*ptr.cast::<Header>()).kind = kind;
            ptr.cast::<u8>()
                .add(self.offset())
                .copy_from_nonoverlapping(data.0.as_ptr(), self.width);
            Ok(obj)
        }
    }

    pub fn read(&self, obj: &Obj<'_>, kind: Kind) -> PyResult<Register> {
        let expected = || format!("a vector type npyv_{} is required", kind.suffix());
        if !check_exact(obj, &self.class) {
            return Err(PyTypeError::new_err(expected()));
        }
        let (actual, data) = self.unpack(obj);
        if actual != kind {
            return Err(PyTypeError::new_err(format!(
                "{}, got(npyv_{})",
                expected(),
                actual.suffix()
            )));
        }
        Ok(data)
    }

    fn unpack(&self, obj: &Obj<'_>) -> (Kind, Register) {
        let mut data = Register::ZERO;
        // SAFETY: only called after an exact type check, or in a slot of
        // this final class. Load exactly the data bytes of that target.
        unsafe {
            let ptr = obj.as_ptr();
            let kind = (*ptr.cast::<Header>()).kind;
            data.0
                .as_mut_ptr()
                .copy_from_nonoverlapping(ptr.cast::<u8>().add(self.offset()), self.width);
            (kind, data)
        }
    }
}

fn target(obj: &Obj<'_>) -> &'static Target {
    targets()
        .iter()
        .find(|t| check_exact(obj, &t.class))
        .expect("vector slot")
}

fn length(obj: &Obj<'_>) -> PyResult<usize> {
    let t = target(obj);
    Ok(t.width / t.unpack(obj).0.bytes())
}

fn item<'py>(obj: &Obj<'py>, index: isize) -> PyResult<Obj<'py>> {
    let t = target(obj);
    let (kind, data) = t.unpack(obj);
    // CPython adjusts negative sequence indices once before calling us.
    let index = index as usize;
    if index >= t.width / kind.bytes() {
        return Err(PyIndexError::new_err("vector index out of range"));
    }
    kind.scalar(obj.py(), data.get(kind, index))
}

fn name_of<'py>(obj: &Obj<'py>) -> PyResult<Obj<'py>> {
    let kind = target(obj).unpack(obj).0;
    Ok(PyString::new(obj.py(), &format!("npyv_{}", kind.suffix())).into_any())
}

fn as_list<'py>(obj: &Obj<'py>) -> PyResult<Bound<'py, PyList>> {
    let t = target(obj);
    let (kind, data) = t.unpack(obj);
    let list = PyList::empty(obj.py());
    for i in 0..t.width / kind.bytes() {
        list.append(kind.scalar(obj.py(), data.get(kind, i))?)?;
    }
    Ok(list)
}

fn repr<'py>(obj: &Obj<'py>) -> PyResult<Obj<'py>> {
    let values = as_list(obj)?.repr()?;
    let text = format!(
        "<{} of {}>",
        name_of(obj)?.str()?.to_string_lossy(),
        values.to_string_lossy()
    );
    Ok(PyString::new(obj.py(), &text).into_any())
}

fn compare<'py>(obj: &Obj<'py>, other: &Obj<'py>, op: CompareOp) -> PyResult<Obj<'py>> {
    let list = as_list(obj)?;
    if other.is_instance_of::<PyTuple>() {
        list.to_tuple().rich_compare(other, op)
    } else {
        list.rich_compare(other, op)
    }
}
