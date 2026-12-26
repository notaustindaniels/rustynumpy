//! The functions of `numpy.strings` that call methods of `str` and `bytes` (`_vec_string`).

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use super::arg::StringArg;
use super::codec::{self, Names};
use super::percent;
use super::text::{Calls, Text, check_strings, map_same_dtype, raw_bytes, scalar_at, text_at};
use super::text::{convert, to_array, type_name};
use crate::args::{Dims, Order};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::{DType, NaKind, TypeNum};
use crate::error::{Error, ErrorKind, Result};
use crate::object::{BinOp, ObjectRef, runtime};
use crate::operand::Operand;
use crate::scalar::Scalar;
use crate::strings::unicode;

macro_rules! case_functions {
    ($($(#[$doc:meta])* $name:ident($bytes:ident);)*) => {$(
        $(#[$doc])*
        ///
        /// The result has the dtype of `a`. Text that gets longer, such as the uppercase of
        /// `ß`, is cut off if need be.
        pub fn $name(a: impl Into<StringArg>) -> Result<NdArray> {
            map_same_dtype(&a.into().array()?, &[], stringify!($name), |text, _, _| {
                Ok(match text {
                    Text::Str(s) => Text::Str(unicode::$name(&s)),
                    Text::Bytes(b) => Text::Bytes(unicode::$bytes(&b)),
                })
            })
        }
    )*};
}
case_functions! {
    /// Each string in uppercase.
    upper(bytes_upper);
    /// Each string in lowercase.
    lower(bytes_lower);
    /// Each string with upper- and lowercase exchanged.
    swapcase(bytes_swapcase);
    /// Each string in lowercase, except for the first character in uppercase.
    capitalize(bytes_capitalize);
    /// Each string with words that begin in uppercase and go on in lowercase.
    title(bytes_title);
}

/// What becomes of a character in [`translate()`].
#[derive(Clone, Debug, PartialEq)]
pub enum Replacement {
    /// It stays.
    Keep,
    /// It goes.
    Delete,
    Char(char),
    Text(String),
}

/// Function from code points to what they become.
type Lookup = Arc<dyn Fn(u32) -> Result<Replacement> + Send + Sync>;

/// The table of [`translate()`].
#[derive(Clone)]
pub enum Translation {
    /// No table, for bytes only: characters may still be deleted.
    None,
    /// An array of tables that is broadcast against the strings. For `U`, the code points of
    /// the characters are positions in a string. For `S`, a table has 256 bytes.
    Table(NdArray),
    /// A function, for `U` only.
    Map(Lookup),
}

impl fmt::Debug for Translation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Translation::None => f.write_str("None"),
            Translation::Table(table) => f.debug_tuple("Table").field(table).finish(),
            Translation::Map(_) => f.write_str("Map(..)"),
        }
    }
}

impl Translation {
    /// A table given by a function from code points to replacements.
    pub fn map(f: impl Fn(u32) -> Result<Replacement> + Send + Sync + 'static) -> Translation {
        Translation::Map(Arc::new(f))
    }
}

impl From<&NdArray> for Translation {
    fn from(table: &NdArray) -> Translation {
        Translation::Table(table.clone())
    }
}
impl From<&str> for Translation {
    fn from(table: &str) -> Translation {
        Scalar::from(table).into()
    }
}
impl From<&[u8]> for Translation {
    fn from(table: &[u8]) -> Translation {
        Scalar::from(table).into()
    }
}
impl<const N: usize> From<&[u8; N]> for Translation {
    fn from(table: &[u8; N]) -> Translation {
        table.as_slice().into()
    }
}
impl From<Scalar> for Translation {
    fn from(table: Scalar) -> Translation {
        Translation::Table(NdArray::from_scalar(&table))
    }
}
/// Characters that are not in the map stay.
impl From<HashMap<char, Replacement>> for Translation {
    fn from(table: HashMap<char, Replacement>) -> Translation {
        Translation::map(move |c| {
            let entry = char::from_u32(c).and_then(|c| table.get(&c));
            Ok(entry.cloned().unwrap_or(Replacement::Keep))
        })
    }
}

/// Options of [`translate_with`].
#[derive(Clone, Debug, Default)]
pub struct TranslateOpts {
    /// Bytes to remove from strings of dtype `S`. NumPy ignores them for `U`, and fails for
    /// `StringDType`.
    pub deletechars: Option<StringArg>,
    #[doc(hidden)]
    pub __more: (),
}

/// Replace or delete single characters.
///
/// ```
/// use std::collections::HashMap;
/// use rustynumpy_core::strings::fixed::{self as strings, Replacement};
/// let table = HashMap::from([('a', Replacement::Char('b')), ('c', Replacement::Delete)]);
/// let out = strings::translate("abc", table)?;
/// assert_eq!(out.to_scalar()?.as_text().unwrap(), "bb");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn translate(a: impl Into<StringArg>, table: impl Into<Translation>) -> Result<NdArray> {
    translate_with(a, table, &TranslateOpts::default())
}

/// [`translate()`] that also deletes some bytes.
pub fn translate_with(
    a: impl Into<StringArg>,
    table: impl Into<Translation>,
    opts: &TranslateOpts,
) -> Result<NdArray> {
    let a = a.into().array()?;
    let table = table.into();
    if let (TypeNum::VString, Some(delete)) = (a.dtype().num(), &opts.deletechars) {
        // `str.translate` has no place for them. All arguments are broadcast before it is called.
        let table = match table {
            Translation::Table(table) => table,
            _ => NdArray::from_elem(false),
        };
        return map_same_dtype(&a, &[table, delete.array()?], "translate", |_, _, _| {
            bail!(Type, "str.translate() takes exactly one argument (2 given)")
        });
    }
    if a.dtype().num() != TypeNum::String {
        return match table {
            Translation::None => {
                check_strings(&a, "translate")?;
                if a.size() == 0 {
                    return map_same_dtype(&a, &[], "translate", |text, _, _| Ok(text));
                }
                // The first character fails, if there is one.
                map_same_dtype(&a, &[], "translate", |text, _, _| match text.len() {
                    0 => Ok(text),
                    _ => bail!(Type, "'NoneType' object is not subscriptable"),
                })
            }
            Translation::Map(f) => map_same_dtype(&a, &[], "translate", |text, _, _| {
                translate_str(text, |c, out| replace(&f(c)?, c, out))
            }),
            Translation::Table(table) => {
                map_same_dtype(&a, &[table], "translate", |text, args, i| {
                    let mut table = scalar_at(&args[0], i)?;
                    if let Scalar::VString(Some(s)) = table {
                        table = Scalar::Str(s.chars().map(u32::from).collect());
                    }
                    translate_str(text, |c, out| look_up(&table, c, out))
                })
            }
        };
    }
    let table = match table {
        Translation::None => None,
        Translation::Table(table) => Some(table),
        Translation::Map(_) => bail!(Type, "a bytes-like object is required, not 'dict'"),
    };
    // Python's `None` takes part in broadcasting, too.
    let mut args = vec![table.clone().unwrap_or_else(|| NdArray::from_elem(false))];
    if let Some(delete) = &opts.deletechars {
        args.push(delete.array()?);
    }
    map_same_dtype(&a, &args, "translate", |text, args, i| {
        let bytes_of = |arg: Option<&NdArray>| -> Result<Option<Vec<u8>>> {
            let Some(arg) = arg else { return Ok(None) };
            let value = scalar_at(arg, i)?;
            let bytes = raw_bytes(&value);
            if bytes.is_none() {
                bail!(Type, "a bytes-like object is required, not '{}'", type_name(&value));
            }
            Ok(bytes)
        };
        let table = bytes_of(args.first().filter(|_| table.is_some()))?;
        if table.as_ref().is_some_and(|table| table.len() != 256) {
            bail!(Value, "translation table must be 256 characters long");
        }
        let delete = bytes_of(args.get(1))?.unwrap_or_default();
        let Text::Bytes(mut text) = text else { return Ok(text) };
        text.retain(|c| !delete.contains(c));
        if let Some(table) = table {
            text.iter_mut().for_each(|c| *c = table[*c as usize]);
        }
        Ok(Text::Bytes(text))
    })
}

fn translate_str(
    text: Text,
    mut each: impl FnMut(u32, &mut Vec<u32>) -> Result<()>,
) -> Result<Text> {
    let Text::Str(text) = text else { return Ok(text) };
    let mut out = Vec::with_capacity(text.len());
    for c in text {
        each(c, &mut out)?;
    }
    Ok(Text::Str(out))
}

fn replace(replacement: &Replacement, c: u32, out: &mut Vec<u32>) -> Result<()> {
    match replacement {
        Replacement::Keep => out.push(c),
        Replacement::Delete => {}
        Replacement::Char(c) => out.push(*c as u32),
        Replacement::Text(text) => out.extend(text.chars().map(u32::from)),
    }
    Ok(())
}

/// `table[c]` for a scalar.
fn look_up(table: &Scalar, c: u32, out: &mut Vec<u32>) -> Result<()> {
    let at = c as usize;
    out.push(match table {
        Scalar::Str(s) => s.get(at).copied().unwrap_or(c),
        // The items of `bytes` are integers.
        Scalar::Bytes(b) => b.get(at).map_or(c, |&b| b as u32),
        Scalar::Void(a) if a.dtype().has_fields() => {
            bail!(Type, "tables of dtype {} are not supported", a.dtype())
        }
        Scalar::Object(o) => {
            let name = runtime().type_name(o);
            bail!(Type, "tables of objects ('{name}') need a function that looks characters up")
        }
        // Numbers have no items. That is a `LookupError`, so the character stays.
        _ => c,
    });
    Ok(())
}

/// Options of [`encode_with`] and [`decode_with`].
#[derive(Clone, Debug, Default)]
pub struct CodecOpts {
    /// `utf-8` by default. There are `ascii`, `latin-1`, `utf-8-sig`, `utf-16` and `utf-32`,
    /// too, the last two also with a fixed byte order (`utf-16-le`), and all of Python's
    /// encodings with a table of 256 characters, such as `cp1252` and `iso8859-15`.
    pub encoding: Option<StringArg>,
    /// What to do about characters that cannot be converted: `strict` (the default) fails;
    /// `ignore`, `replace`, `backslashreplace`, `xmlcharrefreplace`, `surrogateescape` and
    /// `surrogatepass` do what they do in Python. Without an `encoding`, NumPy ignores it.
    pub errors: Option<StringArg>,
    #[doc(hidden)]
    pub __more: (),
}

/// Convert text to bytes (dtype `S`) in UTF-8.
pub fn encode(a: impl Into<StringArg>) -> Result<NdArray> {
    encode_with(a, &CodecOpts::default())
}

/// Convert text to bytes (dtype `S`).
pub fn encode_with(a: impl Into<StringArg>, opts: &CodecOpts) -> Result<NdArray> {
    convert_all(a.into(), opts, "encode", &DType::bytes(1), |text, names| match text {
        Text::Str(s) => codec::encode(&s, names).map(Text::Bytes),
        text => Ok(text),
    })
}

/// Convert bytes in UTF-8 to text (dtype `U`).
pub fn decode(a: impl Into<StringArg>) -> Result<NdArray> {
    decode_with(a, &CodecOpts::default())
}

/// Convert bytes to text (dtype `U`).
///
/// ```
/// use rustynumpy_core::strings::fixed::{self as strings, CodecOpts};
/// let opts = CodecOpts { encoding: Some("latin-1".into()), ..Default::default() };
/// let text = strings::decode_with(b"\xe4", &opts)?;
/// assert_eq!(text.to_scalar()?.as_text().unwrap(), "ä");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn decode_with(a: impl Into<StringArg>, opts: &CodecOpts) -> Result<NdArray> {
    convert_all(a.into(), opts, "decode", &DType::str_(1), |text, names| match text {
        Text::Bytes(b) => codec::decode(&b, names).map(Text::Str),
        text => Ok(text),
    })
}

fn convert_all(
    a: StringArg,
    opts: &CodecOpts,
    method: &str,
    like: &DType,
    f: impl Fn(Text, &mut Names) -> Result<Text>,
) -> Result<NdArray> {
    let a = a.array()?;
    check_strings(&a, method)?;
    // `_clean_args` drops everything from the first missing argument on.
    let args = [&opts.encoding, &opts.errors].into_iter().map_while(|arg| arg.as_ref());
    let args = args.map(StringArg::array).collect::<Result<Vec<_>>>()?;
    let calls = Calls::new(&a, &args)?;
    let names_at = |i: usize| -> Result<Names> {
        let mut names = [None, None];
        for ((name, arg), what) in names.iter_mut().zip(&calls.args).zip(["encoding", "errors"]) {
            *name = Some(match scalar_at(arg, i)? {
                Scalar::Str(s) => s,
                Scalar::VString(Some(s)) => s.chars().map(u32::from).collect(),
                value => bail!(
                    Type,
                    "{method}() argument '{what}' must be str, not {}",
                    type_name(&value)
                ),
            });
        }
        let [encoding, errors] = names;
        Names::new(encoding, errors)
    };
    // Most calls have the same names for all elements.
    let same = args.iter().all(|arg| arg.size() == 1);
    let mut names = None;
    let texts = calls.collect(|i| {
        let text = text_at(&calls.a, i, method)?;
        let names = match &mut names {
            Some(names) if same => names,
            names => names.insert(names_at(i)?),
        };
        f(text, names)
    })?;
    to_array(&calls.shape, &texts, like)
}

/// `a % values` for each element: `np.strings.mod`. Every string takes a single value.
///
/// Values of dtype `object` and missing strings are formatted by the installed
/// [`ObjectRuntime`](crate::object::ObjectRuntime).
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::strings::fixed as strings;
/// let values = NdArray::from_vec(vec![1.5, 2.25]);
/// let text = strings::mod_("%.1f m", &values)?;
/// assert_eq!(text.item_at(&[1])?.as_text().unwrap(), "2.2 m");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn mod_(a: impl Into<StringArg>, values: impl Into<StringArg>) -> Result<NdArray> {
    let (a, values) = (a.into().array()?, values.into().array()?);
    let method = "__mod__";
    check_strings(&a, method)?;
    let calls = Calls::new(&a, &[values])?;
    let values = &calls.args[0];
    // Missing strings are text only if their dtype says so, and any object otherwise.
    let missing = match values.dtype().num() {
        TypeNum::VString => values.dtype().vstring_params().na.as_ref().map(|na| &na.kind),
        _ => None,
    };
    let is_missing = |i| scalar_at(values, i).is_ok_and(|v| matches!(v, Scalar::VString(None)));
    let objects = match missing {
        Some(NaKind::Str(_)) => false,
        Some(_) => (0..calls.size).any(is_missing),
        None => values.dtype().num() == TypeNum::Object && calls.size > 0,
    };
    if objects {
        return collect_objects(&calls.shape, a.dtype(), |i| {
            let format = text_object(text_at(&calls.a, i, method)?)?;
            let value = match values.dtype().num() {
                TypeNum::Object => object_at(values, i),
                // SAFETY: the address of an element of this dtype.
                _ => unsafe { runtime().load(values.dtype(), values.ptr_flat(i)) }?,
            };
            runtime().binary(BinOp::Mod, &format, &value)
        });
    }
    let texts = calls.collect(|i| {
        let format = text_at(&calls.a, i, method)?;
        let value = match (scalar_at(values, i)?, missing) {
            (Scalar::VString(None), Some(NaKind::Str(text))) => Scalar::VString(Some(text.clone())),
            (value, _) => value,
        };
        percent::format(&format, &value)
    })?;
    to_array(&calls.shape, &texts, a.dtype())
}

/// Reference `i` in C order of an array of objects.
pub(crate) fn object_at(a: &NdArray, i: usize) -> ObjectRef {
    // SAFETY: the address of an element.
    unsafe { ObjectRef::load(a.ptr_flat(i)) }
}

/// A string as an object.
pub(crate) fn text_object(text: Text) -> Result<ObjectRef> {
    runtime().from_scalar(&match text {
        Text::Str(s) => Scalar::Str(s),
        Text::Bytes(b) => Scalar::Bytes(b),
    })
}

/// `_to_bytes_or_str_array` for objects that are strings.
pub(crate) fn collect_objects(
    shape: &Dims,
    like: &DType,
    mut f: impl FnMut(usize) -> Result<ObjectRef>,
) -> Result<NdArray> {
    let out = NdArray::zeros(&shape[..], DType::OBJECT)?;
    for i in 0..out.size() {
        // SAFETY: an element of a new array of objects.
        unsafe { f(i)?.store(out.ptr_flat(i)) };
    }
    let texts = if like.num() == TypeNum::String { DType::BYTES0 } else { DType::STR0 };
    let ret = out.copy_order(Order::C)?.astype(&texts).map_err(|e| match e.kind() {
        ErrorKind::NotImplemented => e,
        _ => Error::type_(e.message().into_owned()),
    })?;
    let len = ret.itemsize() / if texts.num() == TypeNum::String { 1 } else { 4 };
    convert(&ret, len, like)
}

impl From<StringArg> for Operand {
    fn from(value: StringArg) -> Operand {
        value.operand()
    }
}
