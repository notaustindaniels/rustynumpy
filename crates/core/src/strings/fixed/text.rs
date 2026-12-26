//! Elements of string arrays as values, for functions that NumPy leaves to the methods of
//! Python's `str` and `bytes` (`_vec_string` in `multiarraymodule.c`).

use num_bigint::BigInt;
use smallvec::SmallVec;

use crate::args::{Dims, Order};
use crate::array::{NdArray, broadcast};
use crate::create::zeros;
use crate::dtype::{DType, NaKind, TypeNum};
use crate::error::Result;
use crate::scalar::Scalar;
use crate::strings::buffer::{Ascii, Buffer, Utf32};
use crate::strings::vstring;
use crate::{bail, object};

/// A `str`, as code points, or a `bytes`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Text {
    Str(Vec<u32>),
    Bytes(Vec<u8>),
}

impl Text {
    pub fn len(&self) -> usize {
        match self {
            Text::Str(s) => s.len(),
            Text::Bytes(b) => b.len(),
        }
    }

    /// Store the text in the element at `ptr` and cut it off if it is too long.
    ///
    /// # Safety
    /// `ptr` must hold an element of `dtype`, a string dtype of the same kind.
    unsafe fn write(&self, dtype: &DType, ptr: *mut u8) {
        let size = dtype.itemsize();
        match self {
            _ if dtype.num() == TypeNum::VString => {
                let text: String = match self {
                    Text::Str(s) => s.iter().map(|&c| char_or_replacement(c)).collect(),
                    Text::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
                };
                // SAFETY: an initialised element, and the text is not part of it.
                unsafe { vstring::set(ptr, Some(&text)) }
            }
            Text::Bytes(b) => {
                let n = b.len().min(size);
                // SAFETY: `n` and `size` stay within the element.
                unsafe {
                    ptr.copy_from_nonoverlapping(b.as_ptr(), n);
                    ptr.add(n).write_bytes(0, size - n);
                }
            }
            Text::Str(s) => {
                let swapped = dtype.is_swapped();
                for i in 0..size / 4 {
                    let c = s.get(i).copied().unwrap_or(0);
                    let c = if swapped { c.swap_bytes() } else { c };
                    // SAFETY: `i` counts the characters that fit into the element.
                    unsafe { ptr.cast::<u32>().add(i).write_unaligned(c) }
                }
            }
        }
    }
}

fn char_or_replacement(c: u32) -> char {
    char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER)
}

/// Fail unless `a` holds strings. NumPy looks for the `method` in the type of its scalars.
pub(crate) fn check_strings(a: &NdArray, method: &str) -> Result<()> {
    let missing = match a.dtype().num() {
        TypeNum::String => (method == "encode").then_some("bytes"),
        TypeNum::Unicode | TypeNum::VString => (method == "decode").then_some("str"),
        TypeNum::User => bail!(
            Type,
            "string comparisons are only allowed for dtypes with a scalar type that is a subtype \
             of str or bytes."
        ),
        _ => bail!(Type, "string operation on non-string array"),
    };
    if let Some(name) = missing {
        bail!(Attribute, "type object '{name}' has no attribute '{method}'");
    }
    Ok(())
}

/// Name of the Python type of a missing value, as far as its text shows it.
fn missing_type(dtype: &DType) -> &'static str {
    match &dtype.vstring_params().na {
        Some(na) if na.name == "None" => "NoneType",
        Some(na) if na.name == "<NA>" => "NAType",
        Some(na) if na.kind == NaKind::Nan => "float",
        _ => "object",
    }
}

/// Element `i` of an array of strings, in C order, for the method `method`.
pub(crate) fn text_at(a: &NdArray, i: usize, method: &str) -> Result<Text> {
    let (ptr, dtype) = (a.ptr_flat(i), a.dtype());
    let size = dtype.itemsize();
    match dtype.num() {
        // SAFETY: the address of an element.
        TypeNum::String => Ok(Text::Bytes(unsafe {
            let text = Buffer::<Ascii>::from_raw(ptr, size).trimmed();
            text.chars().map(|c| c as u8).collect()
        })),
        TypeNum::VString => {
            // SAFETY: as above, and the text is copied before anything else happens.
            if let Some(text) = unsafe { vstring::get(ptr) } {
                return Ok(Text::Str(text.chars().map(u32::from).collect()));
            }
            if let Some(NaKind::Str(text)) = dtype.vstring_params().na.as_ref().map(|na| &na.kind) {
                return Ok(Text::Str(text.chars().map(u32::from).collect()));
            }
            let na = missing_type(dtype);
            if method.starts_with("__") {
                bail!(Type, "descriptor '{method}' requires a 'str' object but received a '{na}'");
            }
            bail!(Type, "descriptor '{method}' for 'str' objects doesn't apply to a '{na}' object")
        }
        _ => {
            // SAFETY: as above.
            let mut text = unsafe { Buffer::<Utf32>::from_raw(ptr, size) }.to_code_points();
            if dtype.is_swapped() {
                text = unsafe { Buffer::<Utf32>::from_raw(ptr, size) }
                    .chars()
                    .map(u32::swap_bytes)
                    .collect();
                let len = text.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
                text.truncate(len);
            }
            check_code_points(&text)?;
            Ok(Text::Str(text))
        }
    }
}

/// Memory of dtype `U` can hold numbers that are no code points; Python has no such strings.
fn check_code_points(text: &[u32]) -> Result<()> {
    if text.iter().any(|&c| c > 0x10ffff) {
        bail!(System, "invalid maximum character passed to PyUnicode_New");
    }
    Ok(())
}

/// Element `i` of any array, in C order: what a method gets as its argument.
pub(crate) fn scalar_at(a: &NdArray, i: usize) -> Result<Scalar> {
    // SAFETY: the address of an element.
    let scalar = unsafe { a.scalar_at(a.ptr_flat(i)) }?;
    if let Scalar::Str(s) = &scalar {
        check_code_points(s)?;
    }
    Ok(scalar)
}

/// The memory of a scalar, which is what the methods of `bytes` see of arguments that are no
/// `bytes`: all scalars of NumPy support the buffer protocol. `None` for other objects.
pub(crate) fn raw_bytes(value: &Scalar) -> Option<Vec<u8>> {
    match value {
        Scalar::Bytes(b) => Some(b.clone()),
        Scalar::Str(s) => Some(s.iter().flat_map(|c| c.to_ne_bytes()).collect()),
        Scalar::Object(_) | Scalar::VString(_) => None,
        Scalar::Void(a) if a.dtype().is_refcounted() => None,
        _ => {
            let array = NdArray::from_scalar(value);
            // SAFETY: the array has one initialised element without references.
            Some(unsafe { std::slice::from_raw_parts(array.data_ptr(), array.itemsize()) }.to_vec())
        }
    }
}

/// `type(value)` in messages: `numpy.int64`.
pub(crate) fn type_name(value: &Scalar) -> String {
    match value {
        Scalar::Object(o) => object::runtime().type_name(o),
        Scalar::VString(_) => "str".to_owned(),
        _ => format!("numpy.{}", value.dtype().scalar_name()),
    }
}

/// `operator.index(value)`, for integers only.
pub(crate) fn as_index(value: &Scalar) -> Option<BigInt> {
    Some(match *value {
        Scalar::I8(v) => v.into(),
        Scalar::U8(v) => v.into(),
        Scalar::I16(v) => v.into(),
        Scalar::U16(v) => v.into(),
        Scalar::I32(v) => v.into(),
        Scalar::U32(v) => v.into(),
        Scalar::I64(v) | Scalar::LongLong(v) => v.into(),
        Scalar::U64(v) | Scalar::ULongLong(v) => v.into(),
        _ => return None,
    })
}

/// `bool(value)`
pub(crate) fn truth(value: &Scalar) -> Result<bool> {
    Ok(match value {
        Scalar::Str(s) => !s.is_empty(),
        Scalar::Bytes(b) => !b.is_empty(),
        Scalar::VString(s) => s.as_ref().is_some_and(|s| !s.is_empty()),
        Scalar::Object(o) => object::runtime().is_true(o)?,
        _ => NdArray::from_scalar(value).astype(DType::BOOL)?.item()?,
    })
}

/// `a` and the arguments of a method, broadcast to a common shape.
pub(crate) struct Calls {
    pub shape: Dims,
    pub size: usize,
    pub a: NdArray,
    pub args: SmallVec<[NdArray; 2]>,
}

impl Calls {
    pub fn new(a: &NdArray, args: &[NdArray]) -> Result<Calls> {
        let shapes: SmallVec<[&[usize]; 4]> =
            std::iter::once(a).chain(args).map(|a| a.shape()).collect();
        let shape = broadcast(&shapes)?;
        let args = args.iter().map(|a| a.broadcast_to(&shape[..])).collect::<Result<_>>()?;
        Ok(Calls { size: shape.iter().product(), a: a.broadcast_to(&shape[..])?, args, shape })
    }

    /// Array of what `f` returns for the number of every element.
    pub fn collect(&self, mut f: impl FnMut(usize) -> Result<Text>) -> Result<Vec<Text>> {
        (0..self.size).map(&mut f).collect()
    }
}

/// Apply `f` to every string; the results are cut off so that they fit into the dtype of `a`.
pub(crate) fn map_same_dtype(
    a: &NdArray,
    args: &[NdArray],
    method: &str,
    mut f: impl FnMut(Text, &[NdArray], usize) -> Result<Text>,
) -> Result<NdArray> {
    check_strings(a, method)?;
    let calls = Calls::new(a, args)?;
    let out = zeros(&calls.shape[..], a.dtype())?;
    for i in 0..calls.size {
        let text = f(text_at(&calls.a, i, method)?, &calls.args, i)?;
        // SAFETY: an element of a new array with a string dtype.
        unsafe { text.write(out.dtype(), out.ptr_flat(i)) };
    }
    Ok(out)
}

/// `_to_bytes_or_str_array`: an array of the kind of `like` with room for the longest of
/// `texts`, which are all of the same kind. Without elements it gets the dtype `like`.
pub(crate) fn to_array(shape: &[usize], texts: &[Text], like: &DType) -> Result<NdArray> {
    let Some(first) = texts.first() else {
        return zeros(shape, like);
    };
    let len = texts.iter().map(Text::len).max().unwrap_or(0).max(1);
    let dtype = match first {
        Text::Str(_) => DType::str_(len),
        Text::Bytes(_) => DType::bytes(len),
    };
    let out = zeros(shape, dtype)?;
    for (i, text) in texts.iter().enumerate() {
        // SAFETY: an element of a new array for strings of this kind.
        unsafe { text.write(out.dtype(), out.ptr_flat(i)) };
    }
    convert(&out, len, like)
}

/// `ret` with the kind of strings of `like`, for strings of up to `len` characters.
pub(crate) fn convert(ret: &NdArray, len: usize, like: &DType) -> Result<NdArray> {
    let dtype = match like.num() {
        TypeNum::Unicode => DType::str_(len),
        TypeNum::String => DType::bytes(len),
        TypeNum::VString => DType::VSTRING,
        TypeNum::Void => DType::void(len),
        _ => bail!(
            Type,
            "currently only the no-argument instantiation is supported; use `np.dtype` instead."
        ),
    };
    if *ret.dtype() == dtype {
        return Ok(ret.clone());
    }
    let opts = crate::array::AstypeOpts { order: Order::C, ..<_>::default() };
    ret.astype_with(dtype, &opts)
}
