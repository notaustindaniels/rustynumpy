//! The class `chararray` and the functions `array` and `asarray` that make one.

use std::ops::{Add, Deref, Mul, Rem};

use super::split::{self, SplitOpts, SplitlinesOpts};
use crate::args::{Dims, IntoShape, Order, Strides, c_strides, checked_nbytes, f_strides};
use crate::array::NdArray;
use crate::array::overlap::offset_bounds;
use crate::bail;
use crate::create::{self, ArrayOpts, AsarrayOpts, IntoArray, Nested};
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::index::IntoIndex;
use crate::operand::Operand;
use crate::scalar::Scalar;
use crate::strings::buffer::is_ascii_space;
use crate::strings::fixed::text::raw_bytes;
use crate::strings::fixed::time::time_text;
use crate::strings::fixed::{
    self, CodecOpts, ExpandtabsOpts, PadOpts, RangeOpts, ReplaceOpts, StringArg, StripOpts,
    TranslateOpts, Translation,
};
use crate::strings::unicode;

/// `np.char.chararray`: an array of strings that drops whitespace at the end of its elements when
/// they are read or compared, with the functions of `np.char` as methods.
///
/// It dereferences to its [`NdArray`]. NumPy keeps it for old code only; plain arrays of strings
/// and the functions of [`numpy.strings`](crate::strings::fixed) do the same work.
///
/// ```
/// use rustynumpy_core::strings::chararray as char;
/// let a = char::array(["ab ", "c"])?;
/// assert_eq!(a.item(&[0])?.as_text().unwrap(), "ab");
/// assert_eq!((&a + "d")?.item(&[1])?.as_text().unwrap(), "cd");
/// assert_eq!(a.equal("ab")?.to_vec::<bool>()?, [true, false]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct CharArray(NdArray);

/// Initial content of a new [`CharArray`].
#[derive(Clone, Debug)]
pub enum CharBuffer {
    /// This text in every element.
    Fill(String),
    /// Memory to use, which must be contiguous: the array becomes a view of it.
    Memory(NdArray),
}

/// Options of [`CharArray::with`].
#[derive(Clone, Debug)]
pub struct CharArrayOpts {
    /// Number of characters of each element.
    pub itemsize: isize,
    /// Dtype `U` instead of `S`.
    pub unicode: bool,
    pub buffer: Option<CharBuffer>,
    /// Position of the first element in the memory, in bytes.
    pub offset: isize,
    /// Distances between the elements in the memory, in bytes.
    pub strides: Option<Strides>,
    pub order: Order,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for CharArrayOpts {
    fn default() -> Self {
        CharArrayOpts {
            itemsize: 1,
            unicode: false,
            buffer: None,
            offset: 0,
            strides: None,
            order: Order::C,
            __more: (),
        }
    }
}

/// `np.dtype((np.str_, itemsize))` or the same for bytes.
fn string_dtype(unicode: bool, itemsize: isize) -> Result<DType> {
    let limit = i32::MAX as usize / if unicode { 4 } else { 1 };
    match usize::try_from(itemsize) {
        Ok(n) if n <= limit => Ok(if unicode { DType::str_(n) } else { DType::bytes(n) }),
        _ => bail!(Value, "invalid itemsize in generic type tuple"),
    }
}

impl CharArray {
    /// New array of empty strings with one character of space each.
    pub fn new(shape: impl IntoShape) -> Result<CharArray> {
        CharArray::with(shape, &CharArrayOpts::default())
    }

    /// `np.char.chararray(shape, itemsize, unicode, buffer, offset, strides, order)`. Without
    /// memory in `buffer`, `offset` and `strides` have no effect.
    pub fn with(shape: impl IntoShape, opts: &CharArrayOpts) -> Result<CharArray> {
        let dtype = string_dtype(opts.unicode, opts.itemsize)?;
        let shape = shape.into_shape();
        let fortran = opts.order == Order::F;
        let order = if fortran { Order::F } else { Order::C };
        let out = match &opts.buffer {
            None => NdArray::zeros_order(&shape[..], dtype, order)?,
            Some(CharBuffer::Fill(text)) => {
                let out = NdArray::zeros_order(&shape[..], dtype, order)?;
                out.assign(&NdArray::from_scalar(&text.as_str().into()))?;
                out
            }
            Some(CharBuffer::Memory(memory)) => {
                let strides = match &opts.strides {
                    Some(strides) if strides.len() != shape.len() => {
                        bail!(Value, "strides, if given, must be the same length as shape")
                    }
                    Some(strides) => strides.clone(),
                    None if fortran => f_strides(&shape, dtype.itemsize()),
                    None => c_strides(&shape, dtype.itemsize()),
                };
                let given = opts.strides.is_some();
                view_memory(memory, dtype, shape, strides, given, opts.offset)?
            }
        };
        CharArray::from_array(out)
    }

    /// `a.view(chararray)`: the same memory. Only strings, characters and void can be viewed.
    pub fn from_array(a: NdArray) -> Result<CharArray> {
        if !matches!(a.dtype().char(), 'V' | 'S' | 'U' | 'b' | 'c') {
            bail!(Value, "Can only create a chararray from string data.");
        }
        Ok(CharArray(a))
    }

    /// The plain array.
    pub fn into_array(self) -> NdArray {
        self.0
    }

    /// An element of the array, given like in [`NdArray::item_at`], without whitespace at the end.
    pub fn item(&self, index: &[isize]) -> Result<Scalar> {
        self.0.item_at(index).map(CharArray::strip_item)
    }

    /// What `a[index]` does with an element.
    pub fn strip_item(item: Scalar) -> Scalar {
        match item {
            Scalar::Str(mut s) => {
                s.truncate(s.iter().rposition(|&c| !unicode::is_space(c)).map_or(0, |i| i + 1));
                Scalar::Str(s)
            }
            Scalar::Bytes(mut b) => {
                let end = b.iter().rposition(|&c| !is_ascii_space(c as u32));
                b.truncate(end.map_or(0, |i| i + 1));
                Scalar::Bytes(b)
            }
            other => other,
        }
    }

    /// `a[index]` for everything that is not a single element, whose whitespace stays.
    pub fn i(&self, index: impl IntoIndex) -> Result<CharArray> {
        self.0.i(index).map(CharArray)
    }

    /// `a % values`: see [`fixed::mod_`].
    pub fn mod_(&self, values: impl Into<StringArg>) -> Result<CharArray> {
        fixed::mod_(&self.0, values).and_then(from_function)
    }

    /// `a + other`
    pub fn add(&self, other: impl Into<StringArg>) -> Result<CharArray> {
        fixed::add(&self.0, other.into().operand()).and_then(CharArray::from_array)
    }

    /// `other + a`
    pub fn radd(&self, other: impl Into<StringArg>) -> Result<CharArray> {
        fixed::add(other.into().operand(), &self.0).and_then(CharArray::from_array)
    }

    /// `a * i` and `i * a`
    pub fn multiply(&self, i: impl Into<Operand>) -> Result<CharArray> {
        super::multiply(&self.0, i).and_then(from_function)
    }
}

/// What methods do with the results of functions: `asarray(result)`.
fn from_function(result: NdArray) -> Result<CharArray> {
    asarray(result)
}

/// The array in `memory` that starts at `offset`.
fn view_memory(
    memory: &NdArray,
    dtype: DType,
    shape: Dims,
    strides: Strides,
    given: bool,
    offset: isize,
) -> Result<NdArray> {
    if !memory.is_c_contiguous() && !memory.is_f_contiguous() {
        bail!(Value, "ndarray is not contiguous");
    }
    if memory.dtype().is_refcounted() {
        bail!(Value, "cannot create an OBJECT array from memory buffer");
    }
    let len = memory.nbytes() as isize;
    checked_nbytes(&shape, dtype.itemsize())?;
    let (low, high) = offset_bounds(dtype.itemsize(), &shape, &strides);
    let inside = low == high
        || offset.checked_add(low).is_some_and(|n| n >= 0)
            && offset.checked_add(high).is_some_and(|n| n <= len);
    if !inside && given {
        bail!(Value, "strides is incompatible with shape of requested array and size of buffer");
    }
    if !inside || !given && offset > len {
        bail!(Type, "buffer is too small for requested array");
    }
    let start = memory.data_ptr().wrapping_offset(offset.clamp(0, len));
    // SAFETY: all elements are inside of the memory, any bytes are strings, and memory for objects
    // has been excluded.
    Ok(unsafe { memory.view_raw(start, dtype, shape, strides) })
}

impl Deref for CharArray {
    type Target = NdArray;
    fn deref(&self) -> &NdArray {
        &self.0
    }
}
impl From<CharArray> for NdArray {
    fn from(a: CharArray) -> NdArray {
        a.0
    }
}
impl From<&CharArray> for StringArg {
    fn from(a: &CharArray) -> StringArg {
        (&a.0).into()
    }
}
impl From<CharArray> for StringArg {
    fn from(a: CharArray) -> StringArg {
        a.0.into()
    }
}

macro_rules! operators {
    ($($trait:ident $method:ident $function:ident $arg:ident;)*) => {$(
        /// Fails like the method of the same purpose.
        impl<T: Into<$arg>> $trait<T> for &CharArray {
            type Output = Result<CharArray>;
            fn $method(self, other: T) -> Result<CharArray> {
                CharArray::$function(self, other)
            }
        }
        /// Fails like the method of the same purpose.
        impl<T: Into<$arg>> $trait<T> for CharArray {
            type Output = Result<CharArray>;
            fn $method(self, other: T) -> Result<CharArray> {
                CharArray::$function(&self, other)
            }
        }
    )*};
}
operators! {
    Add add add StringArg;
    Mul mul multiply Operand;
    Rem rem mod_ StringArg;
}

/// Methods that pass on to a function of `np.char` and return a plain array.
macro_rules! methods {
    ($($module:ident :: $name:ident ( $($arg:ident : $t:ty),* );)*) => {
        impl CharArray {$(
            #[doc = concat!("The function [`", stringify!($name), "`](super::", stringify!($name),
                "()) for this array.")]
            pub fn $name(&self $(, $arg: $t)*) -> Result<NdArray> {
                $module::$name(&self.0 $(, $arg)*)
            }
        )*}
    };
}
/// The same with a [`CharArray`] as result.
macro_rules! char_methods {
    ($($module:ident :: $name:ident ( $($arg:ident : $t:ty),* ) -> $finish:path;)*) => {
        impl CharArray {$(
            #[doc = concat!("The function [`", stringify!($name), "`](super::", stringify!($name),
                "()) for this array.")]
            pub fn $name(&self $(, $arg: $t)*) -> Result<CharArray> {
                $module::$name(&self.0 $(, $arg)*).and_then($finish)
            }
        )*}
    };
}
use super as char;
methods! {
    char::equal(other: impl Into<StringArg>);
    char::not_equal(other: impl Into<StringArg>);
    char::less(other: impl Into<StringArg>);
    char::less_equal(other: impl Into<StringArg>);
    char::greater(other: impl Into<StringArg>);
    char::greater_equal(other: impl Into<StringArg>);
    fixed::count(sub: impl Into<StringArg>);
    fixed::count_with(sub: impl Into<StringArg>, opts: &RangeOpts);
    fixed::decode();
    fixed::decode_with(opts: &CodecOpts);
    fixed::encode();
    fixed::encode_with(opts: &CodecOpts);
    fixed::endswith(suffix: impl Into<StringArg>);
    fixed::endswith_with(suffix: impl Into<StringArg>, opts: &RangeOpts);
    fixed::find(sub: impl Into<StringArg>);
    fixed::find_with(sub: impl Into<StringArg>, opts: &RangeOpts);
    fixed::index(sub: impl Into<StringArg>);
    fixed::index_with(sub: impl Into<StringArg>, opts: &RangeOpts);
    fixed::isalnum();
    fixed::isalpha();
    fixed::isdecimal();
    fixed::isdigit();
    fixed::islower();
    fixed::isnumeric();
    fixed::isspace();
    fixed::istitle();
    fixed::isupper();
    split::join(seq: impl Into<StringArg>);
    fixed::rfind(sub: impl Into<StringArg>);
    fixed::rfind_with(sub: impl Into<StringArg>, opts: &RangeOpts);
    fixed::rindex(sub: impl Into<StringArg>);
    fixed::rindex_with(sub: impl Into<StringArg>, opts: &RangeOpts);
    split::rsplit();
    split::rsplit_with(opts: &SplitOpts);
    split::split();
    split::split_with(opts: &SplitOpts);
    split::splitlines();
    split::splitlines_with(opts: &SplitlinesOpts);
    fixed::startswith(prefix: impl Into<StringArg>);
    fixed::startswith_with(prefix: impl Into<StringArg>, opts: &RangeOpts);
}
char_methods! {
    fixed::capitalize() -> from_function;
    fixed::center(width: impl Into<Operand>) -> from_function;
    fixed::center_with(width: impl Into<Operand>, opts: &PadOpts) -> from_function;
    fixed::expandtabs() -> from_function;
    fixed::expandtabs_with(opts: &ExpandtabsOpts) -> from_function;
    fixed::ljust(width: impl Into<Operand>) -> from_function;
    fixed::ljust_with(width: impl Into<Operand>, opts: &PadOpts) -> from_function;
    fixed::lower() -> from_function;
    fixed::lstrip() -> CharArray::from_array;
    fixed::lstrip_with(opts: &StripOpts) -> CharArray::from_array;
    char::partition(sep: impl Into<StringArg>) -> from_function;
    fixed::replace(old: impl Into<StringArg>, new: impl Into<StringArg>) -> CharArray::from_array;
    fixed::replace_with(
        old: impl Into<StringArg>, new: impl Into<StringArg>, opts: &ReplaceOpts
    ) -> CharArray::from_array;
    fixed::rjust(width: impl Into<Operand>) -> from_function;
    fixed::rjust_with(width: impl Into<Operand>, opts: &PadOpts) -> from_function;
    char::rpartition(sep: impl Into<StringArg>) -> from_function;
    fixed::rstrip() -> CharArray::from_array;
    fixed::rstrip_with(opts: &StripOpts) -> CharArray::from_array;
    fixed::strip() -> CharArray::from_array;
    fixed::strip_with(opts: &StripOpts) -> CharArray::from_array;
    fixed::swapcase() -> from_function;
    fixed::title() -> from_function;
    fixed::translate(table: impl Into<Translation>) -> from_function;
    fixed::translate_with(
        table: impl Into<Translation>, opts: &TranslateOpts
    ) -> from_function;
    fixed::upper() -> from_function;
    fixed::zfill(width: impl Into<Operand>) -> from_function;
}

/// What [`array`] can make a [`CharArray`] of.
///
/// Text and bytes are cut into pieces. Lists and arrays keep their shape, and elements that are no
/// strings are converted with `str`.
#[derive(Clone, Debug)]
pub enum CharSource {
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    Values(Nested),
}

impl From<Nested> for CharSource {
    fn from(value: Nested) -> CharSource {
        if let Nested::Values(a) | Nested::Scalars(a) = &value
            && a.ndim() == 0
        {
            match a.to_scalar() {
                Ok(Scalar::Str(s)) => return CharSource::Str(s),
                Ok(Scalar::Bytes(b)) => return CharSource::Bytes(b),
                _ => {}
            }
        }
        CharSource::Values(value)
    }
}
macro_rules! sources {
    ($($t:ty),*) => {$(
        impl From<$t> for CharSource {
            fn from(value: $t) -> CharSource {
                value.into_nested().into()
            }
        }
    )*};
}
sources!(NdArray, &NdArray, Scalar, &Scalar, bool, i32, i64, f64);
impl<T: IntoArray> From<Vec<T>> for CharSource {
    fn from(value: Vec<T>) -> CharSource {
        value.into_nested().into()
    }
}
impl<T: IntoArray, const N: usize> From<[T; N]> for CharSource {
    fn from(value: [T; N]) -> CharSource {
        value.into_nested().into()
    }
}
impl From<&CharArray> for CharSource {
    fn from(value: &CharArray) -> CharSource {
        (&value.0).into()
    }
}
impl From<CharArray> for CharSource {
    fn from(value: CharArray) -> CharSource {
        value.0.into()
    }
}
impl From<&str> for CharSource {
    fn from(value: &str) -> CharSource {
        CharSource::Str(value.chars().map(u32::from).collect())
    }
}
impl From<&[u8]> for CharSource {
    fn from(value: &[u8]) -> CharSource {
        CharSource::Bytes(value.to_vec())
    }
}
impl<const N: usize> From<&[u8; N]> for CharSource {
    fn from(value: &[u8; N]) -> CharSource {
        value.as_slice().into()
    }
}

/// Options of [`array_with`] and [`asarray_with`].
#[derive(Clone, Debug, Default)]
pub struct CharOpts {
    /// Number of characters of each element; by default, as many as needed. Text and bytes on
    /// their own are cut into pieces of this length.
    pub itemsize: Option<isize>,
    /// Dtype `U` or `S`? By default strings stay what they are, and everything else becomes `S`.
    pub unicode: Option<bool>,
    pub order: Option<Order>,
    #[doc(hidden)]
    pub __more: (),
}

/// New [`CharArray`]: `np.char.array(value)`.
pub fn array(value: impl Into<CharSource>) -> Result<CharArray> {
    array_with(value, &CharOpts::default())
}

/// `np.char.array(value, itemsize, unicode=unicode, order=order)`
///
/// As in NumPy, a `str` that is cut into several elements repeats its beginning in all of them.
pub fn array_with(value: impl Into<CharSource>, opts: &CharOpts) -> Result<CharArray> {
    make(value.into(), true, opts)
}

/// [`array`] that returns a view of arrays of dtype `S`, if nothing has to change.
pub fn asarray(value: impl Into<CharSource>) -> Result<CharArray> {
    asarray_with(value, &CharOpts::default())
}

/// `np.char.asarray(value, itemsize, unicode, order)`
pub fn asarray_with(value: impl Into<CharSource>, opts: &CharOpts) -> Result<CharArray> {
    make(value.into(), false, opts)
}

fn make(value: CharSource, copy: bool, opts: &CharOpts) -> Result<CharArray> {
    let value = match value {
        CharSource::Str(text) => {
            let text = Scalar::Str(text);
            return cut(&text, opts.unicode.unwrap_or(true), opts);
        }
        CharSource::Bytes(bytes) => {
            let bytes = Scalar::Bytes(bytes);
            return cut(&bytes, opts.unicode.unwrap_or(false), opts);
        }
        CharSource::Values(value @ (Nested::List(_) | Nested::Tuple(_))) => {
            Nested::Array(create::asarray(value)?)
        }
        CharSource::Values(Nested::Values(a) | Nested::Scalars(a)) if a.ndim() > 0 => {
            Nested::Array(a)
        }
        CharSource::Values(value) => value,
    };
    if let Nested::Array(a) = &value
        && matches!(a.dtype().num(), TypeNum::String | TypeNum::Unicode)
    {
        return from_strings(a, copy, opts);
    }
    let value = match value {
        Nested::Array(a) if opts.itemsize.is_none() => return from_objects(&a, opts),
        value => value,
    };
    let unicode = opts.unicode.unwrap_or(false);
    let dtype = match opts.itemsize {
        Some(n) => string_dtype(unicode, n)?,
        None if unicode => DType::STR0,
        None => DType::BYTES0,
    };
    let order = opts.order.unwrap_or(Order::K);
    let opts = ArrayOpts { dtype: Some(dtype), order, ..Default::default() };
    create::array_with(value, &opts).map(CharArray)
}

/// Cut text into pieces, as far as NumPy does: the constructor takes bytes for the memory of the
/// array, but a `str` for the content of every element.
fn cut(text: &Scalar, unicode: bool, opts: &CharOpts) -> Result<CharArray> {
    let (len, buffer) = match text {
        Scalar::Bytes(b) => {
            let mut memory = NdArray::from_slice(b);
            // Nobody can write to a `bytes` object.
            memory.set_writeable(false)?;
            (b.len(), CharBuffer::Memory(memory))
        }
        _ => (text_len(text), CharBuffer::Fill(String::new())),
    };
    let itemsize = opts.itemsize.unwrap_or(len as isize);
    if itemsize == 0 {
        bail!(ZeroDivision, "integer division or modulo by zero");
    }
    let shape = (len as isize).div_euclid(itemsize);
    let dtype = string_dtype(unicode, itemsize)?;
    if let CharBuffer::Fill(_) = buffer {
        // The text may contain surrogates, which are no Rust strings.
        let out = NdArray::zeros([shape as usize], dtype)?;
        out.assign(&NdArray::from_scalar(text))?;
        return Ok(CharArray(out));
    }
    let opts = CharArrayOpts {
        itemsize,
        unicode,
        buffer: Some(buffer),
        order: opts.order.unwrap_or(Order::C),
        ..Default::default()
    };
    CharArray::with([shape as usize], &opts)
}

fn text_len(text: &Scalar) -> usize {
    if let Scalar::Str(s) = text { s.len() } else { 0 }
}

/// An array of dtype `S` or `U`.
fn from_strings(a: &NdArray, copy: bool, opts: &CharOpts) -> Result<CharArray> {
    let is_unicode = a.dtype().num() == TypeNum::Unicode;
    let itemsize =
        opts.itemsize.unwrap_or_else(|| (a.itemsize() / if is_unicode { 4 } else { 1 }) as isize);
    let unicode = opts.unicode.unwrap_or(is_unicode);
    let a = match opts.order {
        Some(order) => create::asarray_with(a, &AsarrayOpts { order, ..Default::default() })?,
        None => a.view(),
    };
    // The sizes are compared in different units, so arrays of dtype `U` are always copied.
    if copy || itemsize != a.itemsize() as isize {
        return a.astype(string_dtype(unicode, itemsize)?).map(CharArray);
    }
    Ok(CharArray(a))
}

/// Any other array: NumPy converts what `tolist()` returns.
fn from_objects(a: &NdArray, opts: &CharOpts) -> Result<CharArray> {
    let unicode = opts.unicode.unwrap_or(false);
    let dtype = if unicode { DType::STR0 } else { DType::BYTES0 };
    let array_opts = ArrayOpts { dtype: Some(dtype), ..Default::default() };
    if a.size() == 0 {
        let opts = ArrayOpts { order: opts.order.unwrap_or(Order::K), ..array_opts };
        return create::array_with(a.tolist()?, &opts).map(CharArray);
    }
    let flat = a.ravel()?;
    let num = a.dtype().num();
    let texts = |f: &dyn Fn(&Scalar) -> Result<Scalar>| -> Result<Nested> {
        let item = |i| f(&flat.item_at(&[i as isize])?).map(Scalar::into_nested);
        (0..flat.size()).map(item).collect::<Result<_>>().map(Nested::List)
    };
    let nested = match num {
        TypeNum::Object | TypeNum::LongDouble | TypeNum::CLongDouble => Nested::Scalars(flat),
        TypeNum::DateTime | TypeNum::TimeDelta => {
            texts(&|value| Ok(Scalar::from(&time_text(value)?[..])))?
        }
        TypeNum::VString => texts(&|value| Ok(value.clone()))?,
        TypeNum::Void if !a.dtype().has_fields() => {
            texts(&|value| Ok(Scalar::Bytes(raw_bytes(value).unwrap_or_default())))?
        }
        TypeNum::Void | TypeNum::User => bail!(
            Type,
            "cannot create a chararray from an array of dtype {} without an itemsize",
            a.dtype()
        ),
        _ if num.is_complex() => Nested::Values(flat.astype(DType::C128)?),
        _ if num.is_float() => Nested::Values(flat.astype(DType::F64)?),
        TypeNum::Bool => Nested::Values(flat),
        _ if num.is_signed() => Nested::Values(flat.astype(DType::I64)?),
        _ => Nested::Values(flat.astype(DType::U64)?),
    };
    let out = create::array_with(nested, &array_opts)?.reshape(a.shape())?;
    match opts.order {
        Some(order) => out.copy_order(order).map(CharArray),
        None => Ok(CharArray(out)),
    }
}
