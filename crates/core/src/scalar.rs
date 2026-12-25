//! Dynamically typed single values.

use std::fmt;

use crate::dtype::{DType, DateTimeMeta, TypeNum};
use crate::element::{Element, c64, c128, f16};
use crate::object::{self, RawObject};

/// One array element, detached from its array.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Scalar {
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F16(f16),
    F32(f32),
    F64(f64),
    C64(c64),
    C128(c128),
    /// `bytes_`, trailing NULs stripped.
    Bytes(Vec<u8>),
    /// `str_`, trailing NULs stripped. Code points are kept as `u32` because
    /// array memory may hold surrogates that are not valid `char`s.
    Str(Vec<u32>),
    /// Ticks since the epoch; `i64::MIN` is NaT.
    DateTime(i64, DateTimeMeta),
    TimeDelta(i64, DateTimeMeta),
    /// Raw bytes of a `void` or structured element (native order, no refs).
    Void(Vec<u8>, DType),
    Object(ObjectRef),
}

impl Scalar {
    pub fn dtype(&self) -> DType {
        match self {
            Scalar::Bool(_) => DType::BOOL,
            Scalar::I8(_) => DType::I8,
            Scalar::U8(_) => DType::U8,
            Scalar::I16(_) => DType::I16,
            Scalar::U16(_) => DType::U16,
            Scalar::I32(_) => DType::I32,
            Scalar::U32(_) => DType::U32,
            Scalar::I64(_) => DType::I64,
            Scalar::U64(_) => DType::U64,
            Scalar::F16(_) => DType::F16,
            Scalar::F32(_) => DType::F32,
            Scalar::F64(_) => DType::F64,
            Scalar::C64(_) => DType::C64,
            Scalar::C128(_) => DType::C128,
            Scalar::Bytes(b) => DType::bytes(b.len()),
            Scalar::Str(s) => DType::str_(s.len()),
            Scalar::DateTime(_, m) => DType::datetime(*m),
            Scalar::TimeDelta(_, m) => DType::timedelta(*m),
            Scalar::Void(_, d) => d.clone(),
            Scalar::Object(_) => DType::OBJECT,
        }
    }

    /// Text of a `Str` scalar with invalid code points replaced.
    pub fn as_text(&self) -> Option<String> {
        match self {
            Scalar::Str(s) => Some(
                s.iter()
                    .map(|&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER))
                    .collect(),
            ),
            _ => None,
        }
    }

    /// Read a numeric element of native-order type `num`.
    ///
    /// # Safety
    /// `ptr` must point to a readable element of that type.
    pub unsafe fn read_number(num: TypeNum, ptr: *const u8) -> Option<Scalar> {
        unsafe { crate::with_number_type!(num, T => Some(T::read(ptr).into()), _ => None) }
    }
}

macro_rules! scalar_from {
    ($($t:ty => $v:ident),* $(,)?) => {
        $(impl From<$t> for Scalar { fn from(v: $t) -> Scalar { Scalar::$v(v) } })*
    };
}
scalar_from! {
    bool => Bool, i8 => I8, u8 => U8, i16 => I16, u16 => U16, i32 => I32, u32 => U32,
    i64 => I64, u64 => U64, f16 => F16, f32 => F32, f64 => F64, c64 => C64, c128 => C128,
}
impl From<&str> for Scalar {
    fn from(s: &str) -> Scalar {
        Scalar::Str(s.chars().map(|c| c as u32).collect())
    }
}
impl From<String> for Scalar {
    fn from(s: String) -> Scalar {
        s.as_str().into()
    }
}
impl From<&[u8]> for Scalar {
    fn from(s: &[u8]) -> Scalar {
        Scalar::Bytes(s.to_vec())
    }
}

/// Owned reference to an object element.
pub struct ObjectRef(RawObject);

// Runtimes are `Send + Sync` and are responsible for their own locking.
unsafe impl Send for ObjectRef {}
unsafe impl Sync for ObjectRef {}

impl ObjectRef {
    /// Take ownership of a pointer returned by the runtime.
    ///
    /// # Safety
    /// `raw` must be an owned reference (or null).
    pub unsafe fn from_owned(raw: RawObject) -> ObjectRef {
        ObjectRef(raw)
    }
    /// Create a new reference to a borrowed pointer.
    ///
    /// # Safety
    /// `raw` must be alive (or null).
    pub unsafe fn from_borrowed(raw: RawObject) -> ObjectRef {
        if !raw.is_null()
            && let Some(rt) = object::runtime()
        {
            unsafe { rt.incref(raw) };
        }
        ObjectRef(raw)
    }
    pub fn as_raw(&self) -> RawObject {
        self.0
    }
    /// Give up ownership without releasing the reference.
    pub fn into_raw(self) -> RawObject {
        let raw = self.0;
        std::mem::forget(self);
        raw
    }
}
impl Clone for ObjectRef {
    fn clone(&self) -> Self {
        unsafe { ObjectRef::from_borrowed(self.0) }
    }
}
impl Drop for ObjectRef {
    fn drop(&mut self) {
        if !self.0.is_null()
            && let Some(rt) = object::runtime()
        {
            unsafe { rt.decref(self.0) };
        }
    }
}
impl fmt::Debug for ObjectRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match object::runtime() {
            Some(rt) if !self.0.is_null() => match unsafe { rt.repr(self.0) } {
                Ok(s) => f.write_str(&s),
                Err(_) => f.write_str("<object>"),
            },
            _ => f.write_str("None"),
        }
    }
}
