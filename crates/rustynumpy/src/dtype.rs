//! The data type of an array.

use crate::args::IntoShape;
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{Element, Error};
use rustynumpy_core as engine;
use rustynumpy_core::dtype::{ByteOrder, ByteOrderChange, ItemFlags, Title};
use rustynumpy_core::math::{c64, c128, f16};
use rustynumpy_core::{TypeNum, dtype as engine_dtype};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::str::FromStr;

/// `np.dtype`: what the elements of an array are.
///
/// The usual ones are constants with their names in NumPy. The Rust types of their elements have
/// these names, too:
///
/// ```
/// # use rustynumpy as np;
/// let a = np::zeros(3, np::float32)?;
/// assert_eq!(a.dtype(), np::float32);
/// assert_eq!(a.to_vec::<np::float32>()?, [0.0; 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Others are made from the strings that NumPy understands. Functions accept these directly.
///
/// ```
/// # use rustynumpy as np;
/// let days: np::DType = "datetime64[D]".parse()?;
/// let point = np::dtype([("x", "f8"), ("y", "f8"), ("name", "U10")])?;
/// assert_eq!(point.itemsize(), 56);
/// assert_eq!(point.field("name").unwrap().dtype, np::DType::unicode(10));
/// # Ok::<(), np::Error>(())
/// ```
///
/// Two dtypes are equal if elements can be copied from one to the other byte for byte. There
/// are no arrays of Python objects.
#[derive(Clone)]
pub struct DType(Repr);

#[derive(Clone)]
enum Repr {
    /// Known at compile time, so that there can be constants.
    Builtin(TypeNum),
    /// Accepted by [`check`].
    Other(engine::DType),
}

// What a host attaches to a dtype is kept and dropped, but never looked at.
impl std::panic::UnwindSafe for DType {}
impl std::panic::RefUnwindSafe for DType {}

/// The kind of a dtype: `dtype.kind` in Python, where it is a letter.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Kind {
    /// `b`
    Bool,
    /// `i`
    SignedInteger,
    /// `u`
    UnsignedInteger,
    /// `f`
    Float,
    /// `c`
    Complex,
    /// `m`
    Timedelta,
    /// `M`
    Datetime,
    /// `S`: bytes, up to the size of an element.
    Bytes,
    /// `U`: strings, up to the size of an element.
    Str,
    /// `V`: raw data, and elements with fields.
    Void,
    /// `T`: strings of any length.
    String,
}

impl Kind {
    /// The letter that NumPy uses.
    pub const fn letter(self) -> char {
        match self {
            Kind::Bool => 'b',
            Kind::SignedInteger => 'i',
            Kind::UnsignedInteger => 'u',
            Kind::Float => 'f',
            Kind::Complex => 'c',
            Kind::Timedelta => 'm',
            Kind::Datetime => 'M',
            Kind::Bytes => 'S',
            Kind::Str => 'U',
            Kind::Void => 'V',
            Kind::String => 'T',
        }
    }

    /// Whether these are integers, of which `bool` is none.
    pub const fn is_integer(self) -> bool {
        matches!(self, Kind::SignedInteger | Kind::UnsignedInteger)
    }

    /// Whether these are floats or complex numbers.
    pub const fn is_inexact(self) -> bool {
        matches!(self, Kind::Float | Kind::Complex)
    }

    /// Whether one can calculate with these: integers, floats and complex numbers.
    pub const fn is_number(self) -> bool {
        self.is_integer() || self.is_inexact()
    }
}

/// A field of a structured dtype.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Field {
    /// Its name.
    pub name: String,
    /// What it contains.
    pub dtype: DType,
    /// Where it begins in an element, in bytes.
    pub offset: usize,
    /// Another name.
    pub title: Option<String>,
}

/// Refuses dtypes whose elements cannot be used without Python.
pub(crate) fn check(dtype: &engine::DType) -> engine::Result<()> {
    if dtype.num() == TypeNum::Object {
        return Err(engine::Error::type_(
            "arrays of Python objects do not exist without Python",
        ));
    }
    if dtype.num().is_user() && dtype.flags().contains(ItemFlags::NEEDS_PYAPI) {
        return Err(engine::Error::type_(format!(
            "elements of the dtype {dtype} do not exist without Python"
        )));
    }
    if dtype
        .vstring_info()
        .is_some_and(|info| info.missing().object().is_some())
    {
        return Err(engine::Error::type_(
            "the missing value of a StringDType cannot be a Python object",
        ));
    }
    if let Some((base, _)) = dtype.subarray_info() {
        check(base)?;
    }
    // Not only dtypes of the kind `void` can have fields.
    for field in dtype.fields().unwrap_or_default() {
        if matches!(field.title, Some(Title::Foreign(_))) {
            return Err(engine::Error::type_(
                "the title of a field must be a string",
            ));
        }
        let end = field.offset.checked_add(field.dtype.itemsize());
        if end.is_none_or(|end| end > dtype.itemsize()) {
            return Err(engine::Error::value("a field is outside of the element"));
        }
        check(&field.dtype)?;
    }
    Ok(())
}

/// Checks the size of elements, which NumPy keeps in a C `int`.
#[track_caller]
fn checked_itemsize(n: usize, size: usize) -> usize {
    let bytes = n.checked_mul(size);
    let is_valid = bytes.is_some_and(|bytes| bytes <= i32::MAX as usize);
    assert!(is_valid, "elements cannot have more than 2147483647 bytes");
    n
}

impl DType {
    pub(crate) const fn builtin(num: TypeNum) -> DType {
        DType(Repr::Builtin(num))
    }

    /// Every dtype of the engine that does not belong to an array of this crate comes through
    /// here, so that arrays never have elements that need Python.
    pub(crate) fn new(dtype: engine::DType) -> engine::Result<DType> {
        check(&dtype)?;
        Ok(DType(Repr::Other(dtype)))
    }

    /// The dtype of an array, which was checked before.
    pub(crate) fn of_raw(raw: &engine::RawArray) -> DType {
        DType(Repr::Other(raw.dtype.clone()))
    }

    #[inline]
    pub(crate) fn engine(&self) -> &engine::DType {
        match &self.0 {
            Repr::Builtin(num) => engine::DType::builtin_ref(*num),
            Repr::Other(dtype) => dtype,
        }
    }

    pub(crate) fn into_engine(self) -> engine::DType {
        match self.0 {
            Repr::Builtin(num) => engine::DType::builtin(num),
            Repr::Other(dtype) => dtype,
        }
    }

    /// The dtype of a Rust type, for generic code. `DType::of::<f64>()` is `np::float64`.
    pub const fn of<T: Element>() -> DType {
        DType::builtin(T::NUM)
    }

    /// `S…`: byte strings with up to `n` bytes.
    ///
    /// # Panics
    /// If `n` is larger than 2³¹ - 1, which is the limit of NumPy.
    #[track_caller]
    pub fn bytes(n: usize) -> DType {
        DType(Repr::Other(engine::DType::bytes(checked_itemsize(n, 1))))
    }

    /// `U…`: strings with up to `n` characters.
    ///
    /// # Panics
    /// If the strings would have more than 2³¹ - 1 bytes, which is the limit of NumPy.
    #[track_caller]
    pub fn unicode(n: usize) -> DType {
        DType(Repr::Other(engine::DType::unicode(checked_itemsize(n, 4))))
    }

    /// `np.dtypes.StringDType()`: strings of any length.
    pub fn string() -> DType {
        DType::builtin(TypeNum::VString)
    }

    /// `V…`: elements of `n` bytes without a meaning.
    ///
    /// # Panics
    /// If `n` is larger than 2³¹ - 1, which is the limit of NumPy.
    #[track_caller]
    pub fn void(n: usize) -> DType {
        DType(Repr::Other(engine::DType::void(checked_itemsize(n, 1))))
    }

    /// `np.dtype((base, shape))`: elements that are arrays.
    ///
    /// # Errors
    /// If the elements are too large.
    #[track_caller]
    pub fn subarray(base: impl IntoDType, shape: impl IntoShape) -> Result<DType> {
        Ok(subarray(base.into_dtype()?, &shape.into_shape().0)?)
    }

    /// The size of an element in bytes. 0 for dtypes that adapt to the data, like `np::str_`.
    pub fn itemsize(&self) -> usize {
        self.engine().itemsize()
    }

    /// `dtype.alignment`
    pub fn alignment(&self) -> usize {
        self.engine().alignment()
    }

    /// `dtype.kind`, though not as a letter.
    pub fn kind(&self) -> Kind {
        match self.engine().kind() {
            b'b' => Kind::Bool,
            b'i' => Kind::SignedInteger,
            b'u' => Kind::UnsignedInteger,
            b'f' => Kind::Float,
            b'c' => Kind::Complex,
            b'm' => Kind::Timedelta,
            b'M' => Kind::Datetime,
            b'S' => Kind::Bytes,
            b'U' => Kind::Str,
            b'V' => Kind::Void,
            _ => Kind::String,
        }
    }

    /// `dtype.name`: `float64`, `str320`, `datetime64[ns]`.
    pub fn name(&self) -> String {
        self.engine().name()
    }

    /// `dtype.str`: byte order, kind and size, such as `<f8`.
    pub fn typestr(&self) -> String {
        self.engine().typestr()
    }

    /// `dtype.char`: a letter for each type.
    pub fn char(&self) -> char {
        self.engine().char() as char
    }

    /// `dtype.isnative`: whether numbers have the byte order of the machine.
    pub fn is_native(&self) -> bool {
        self.engine().is_native()
    }

    /// `dtype.byteorder`: `=`, `<`, `>`, or `|` if there is none.
    pub fn byteorder(&self) -> char {
        match self.engine().byteorder() {
            ByteOrder::Native => '=',
            ByteOrder::NotApplicable => '|',
            ByteOrder::Explicit => ByteOrder::NATIVE_CHAR as char,
            ByteOrder::Swapped => ByteOrder::SWAPPED_CHAR as char,
        }
    }

    /// `dtype.newbyteorder`: the same with another byte order, also in all fields.
    pub fn new_byteorder(&self, order: Endian) -> DType {
        let change = match order {
            Endian::Native => ByteOrderChange::Native,
            Endian::Little => ByteOrderChange::Little,
            Endian::Big => ByteOrderChange::Big,
            Endian::Swapped => ByteOrderChange::Swap,
        };
        DType(Repr::Other(self.engine().new_byteorder(change)))
    }

    /// `dtype.names`: the names of the fields, or `None` if this is not a structured dtype.
    pub fn names(&self) -> Option<Vec<&str>> {
        let fields = self.engine().fields()?;
        Some(fields.iter().map(|field| &*field.name).collect())
    }

    /// The fields of a structured dtype in their order. Others have none.
    pub fn fields(&self) -> Vec<Field> {
        let fields = self.engine().fields().unwrap_or_default();
        fields.iter().map(Field::from_engine).collect()
    }

    /// A field by its name or title.
    pub fn field(&self, name: &str) -> Option<Field> {
        self.engine().field(name).map(Field::from_engine)
    }

    /// `dtype.subdtype`: the dtype and shape of elements that are arrays.
    pub fn subdtype(&self) -> Option<(DType, Vec<usize>)> {
        let (base, shape) = self.engine().subarray_info()?;
        let shape = shape.iter().map(|&n| n as usize).collect();
        Some((DType(Repr::Other(base.clone())), shape))
    }

    /// `np.datetime_data`: the unit of dates and time differences, `("ns", 25)` for
    /// `datetime64[25ns]`.
    pub fn datetime_data(&self) -> Option<(&'static str, u32)> {
        let meta = self.engine().datetime_meta()?;
        Some((meta.unit.name(), meta.num as u32))
    }

    /// `dtype.isalignedstruct`: whether the fields lie where a C compiler puts them.
    pub fn is_aligned_struct(&self) -> bool {
        self.engine().flags().contains(ItemFlags::ALIGNED_STRUCT)
    }
}

/// A byte order for [`DType::new_byteorder`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Endian {
    /// That of this machine: `=`.
    Native,
    /// The least significant byte comes first: `<`.
    Little,
    /// The most significant byte comes first: `>`.
    Big,
    /// The other one than it is now.
    Swapped,
}

impl Field {
    fn from_engine(field: &engine_dtype::Field) -> Field {
        Field {
            name: field.name.to_string(),
            dtype: DType(Repr::Other(field.dtype.clone())),
            offset: field.offset,
            title: match &field.title {
                Some(Title::Str(title)) => Some(title.to_string()),
                _ => None,
            },
        }
    }
}

/// Unlike in NumPy, where `==` only asks whether the elements of the right side can be copied
/// to the left one, so that `M8[1000ms] == M8[s]`, but not the other way round.
impl PartialEq for DType {
    #[allow(clippy::eq_op)] // the engine's `==` is that of NumPy
    fn eq(&self, other: &DType) -> bool {
        let (a, b) = (self.engine(), other.engine());
        a.ptr_eq(b) || a == b && b == a
    }
}

impl Eq for DType {}

impl Hash for DType {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.engine().hash(state);
    }
}

/// `str(dtype)`
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.engine(), f)
    }
}

/// `repr(dtype)`
impl fmt::Debug for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.engine(), f)
    }
}

/// `np.dtype(text)`
impl FromStr for DType {
    type Err = Error;

    #[track_caller]
    fn from_str(text: &str) -> Result<DType> {
        Ok(parse(text)?)
    }
}

/// Something that NumPy would turn into a dtype: a [`DType`], a string, or a list of fields.
/// `()` leaves the choice to the function, like `None` in Python.
///
/// Fields are pairs of a name and a dtype, or have a shape in addition if their elements are
/// arrays: `[("position", "f8", 3), ("mass", "f8", ())]`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a dtype",
    label = "expected a dtype like `np::float64`, a string like \"f8\", a list of fields, or `()`"
)]
pub trait IntoDType {
    #[doc(hidden)]
    fn into_dtype(self) -> engine::Result<Option<DType>>;
}

impl IntoDType for () {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        Ok(None)
    }
}

impl IntoDType for DType {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        Ok(Some(self))
    }
}

impl IntoDType for &DType {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        Ok(Some(self.clone()))
    }
}

impl IntoDType for Option<DType> {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        Ok(self)
    }
}

impl IntoDType for &str {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        parse(self).map(Some)
    }
}

impl IntoDType for &String {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        parse(self).map(Some)
    }
}

/// `np.dtype([(name, dtype), ...])`
impl<N: AsRef<str>, D: IntoDType> IntoDType for Vec<(N, D)> {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        let fields = self.into_iter().map(|(name, dtype)| {
            let dtype = dtype.into_dtype()?.unwrap_or(float64);
            Ok((name.as_ref().to_owned(), dtype))
        });
        structured(fields).map(Some)
    }
}

impl<N: AsRef<str>, D: IntoDType, const LEN: usize> IntoDType for [(N, D); LEN] {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        Vec::from(self).into_dtype()
    }
}

/// `np.dtype([(name, dtype, shape), ...])`
impl<N: AsRef<str>, D: IntoDType, S: IntoShape> IntoDType for Vec<(N, D, S)> {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        let fields = self.into_iter().map(|(name, dtype, shape)| {
            let dtype = subarray(dtype.into_dtype()?, &shape.into_shape().0)?;
            Ok((name.as_ref().to_owned(), dtype))
        });
        structured(fields).map(Some)
    }
}

impl<N: AsRef<str>, D: IntoDType, S: IntoShape, const LEN: usize> IntoDType for [(N, D, S); LEN] {
    fn into_dtype(self) -> engine::Result<Option<DType>> {
        Vec::from(self).into_dtype()
    }
}

/// `np.dtype(…)`: turns a string or a list of fields into a dtype. `()` is `np::float64`.
///
/// # Errors
/// If the string is not one that NumPy understands, or two fields have the same name.
#[track_caller]
pub fn dtype(dtype: impl IntoDType) -> Result<DType> {
    Ok(dtype.into_dtype()?.unwrap_or(float64))
}

fn structured(
    fields: impl Iterator<Item = engine::Result<(String, DType)>>,
) -> engine::Result<DType> {
    let mut builder = engine_dtype::StructBuilder::new(false);
    for field in fields {
        let (name, dtype) = field?;
        // An empty name stands for "f0", "f1", ...
        let name = builder.next_name(&name, None)?;
        builder.push(name, None, dtype.into_engine())?;
    }
    DType::new(builder.finish()?)
}

/// A structured dtype with these fields one after the other, wherever they were before.
pub(crate) fn dtype_of_fields(
    fields: impl IntoIterator<Item = Field>,
    align: bool,
) -> engine::Result<DType> {
    let mut builder = engine_dtype::StructBuilder::new(align);
    for field in fields {
        let title = field.title.map(|title| Title::Str(title.into()));
        let name = builder.next_name(&field.name, title.as_ref())?;
        builder.push(name, title, field.dtype.into_engine())?;
    }
    DType::new(builder.finish()?)
}

/// `(base, shape)`. Without dimensions this is the base itself.
fn subarray(base: Option<DType>, shape: &[isize]) -> engine::Result<DType> {
    let base = base.unwrap_or(float64);
    match shape {
        [] => Ok(base),
        _ => DType::new(engine::DType::subarray(base.into_engine(), shape)?),
    }
}

/// `np.dtype(text)`
fn parse(text: &str) -> engine::Result<DType> {
    let dtype = match engine::DType::is_comma_string(text) {
        true => comma_string::parse(text)?,
        false => engine::DType::parse(text)?,
    };
    DType::new(dtype)
}

/// Strings like `"i4, (2,3)f8"` (`_commastring` in `numpy/_core/_internal.py`).
mod comma_string {
    use super::*;
    use engine::Error;

    /// One of the types in the list.
    struct Format<'a> {
        order: &'a str,
        repeats: &'a str,
        dtype: &'a str,
    }

    pub fn parse(text: &str) -> engine::Result<engine::DType> {
        let mut rest = text;
        let mut formats = Vec::new();
        let mut is_list = false;
        while !rest.is_empty() {
            let number = formats.len() + 1;
            let not_recognized = || {
                Error::value(format!(
                    "format number {number} of \"{text}\" is not recognized"
                ))
            };
            let (format, after) = one_format(rest)?;
            formats.push(format);
            rest = after;
            if rest.trim_start().is_empty() {
                break;
            }
            // A separator may stand at the end.
            let separator = rest.trim_start().strip_prefix(',');
            rest = separator.ok_or_else(not_recognized)?.trim_start();
            is_list = true;
        }
        let dtypes: Vec<_> = formats
            .iter()
            .map(Format::dtype)
            .collect::<engine::Result<_>>()?;
        match <[engine::DType; 1]>::try_from(dtypes) {
            Ok([dtype]) if !is_list => Ok(dtype),
            Ok(dtypes) => of_types(dtypes.into()),
            Err(dtypes) => of_types(dtypes),
        }
    }

    /// A struct with the fields `f0`, `f1`, ...
    fn of_types(dtypes: Vec<engine::DType>) -> engine::Result<engine::DType> {
        let mut builder = engine_dtype::StructBuilder::new(false);
        for dtype in dtypes {
            builder.push_unnamed(dtype)?;
        }
        builder.finish()
    }

    /// Splits text after the bytes that fulfil a condition.
    fn split_while(text: &str, condition: impl Fn(u8) -> bool) -> (&str, &str) {
        let end = text.bytes().position(|byte| !condition(byte));
        text.split_at(end.unwrap_or(text.len()))
    }

    /// `format_re`: a byte order, a number or shape, a byte order, and a type. Everything may
    /// be missing.
    fn one_format(text: &str) -> engine::Result<(Format<'_>, &str)> {
        let is_order = |byte: u8| b"<>|=".contains(&byte);
        let order = |text: &'_ str| usize::from(text.bytes().next().is_some_and(is_order));
        let (order1, rest) = text.split_at(order(text));

        // ` *[(]?[ ,0-9]*[)]? *`
        let (_, inner) = split_while(rest, |byte| byte == b' ');
        let inner = inner.strip_prefix('(').unwrap_or(inner);
        let (_, inner) = split_while(inner, |byte| b" ,0123456789".contains(&byte));
        let inner = inner.strip_prefix(')').unwrap_or(inner);
        let (_, after) = split_while(inner, |byte| byte == b' ');
        let (repeats, rest) = rest.split_at(rest.len() - after.len());

        let (order2, rest) = rest.split_at(order(rest));
        let (_, after) = split_while(rest, |byte| {
            byte.is_ascii_alphanumeric() || byte == b'.' || byte == b'?'
        });
        // `(?:\[[a-zA-Z0-9,.]+\])?`
        let after = after
            .strip_prefix('[')
            .map(|unit| {
                split_while(unit, |byte| {
                    byte.is_ascii_alphanumeric() || b",.".contains(&byte)
                })
            })
            .filter(|(unit, _)| !unit.is_empty())
            .and_then(|(_, after)| after.strip_prefix(']'))
            .unwrap_or(after);
        let (dtype, after) = rest.split_at(rest.len() - after.len());

        let native = std::str::from_utf8(&[ByteOrder::NATIVE_CHAR]).map(str::to_owned);
        let native = native.expect("a byte order is a letter");
        let unify = |order: &str| {
            if order == "=" {
                native.clone()
            } else {
                order.to_owned()
            }
        };
        let order = match (order1, order2) {
            (order, "") | ("", order) => order,
            (a, b) if unify(a) != unify(b) => {
                return Err(Error::value(format!(
                    "inconsistent byte-order specification {} and {}",
                    unify(a),
                    unify(b)
                )));
            }
            (order, _) => order,
        };
        Ok((
            Format {
                order,
                repeats,
                dtype,
            },
            after,
        ))
    }

    impl Format<'_> {
        fn dtype(&self) -> engine::Result<engine::DType> {
            let order = if self.order == "|" { "" } else { self.order };
            let dtype = engine::DType::parse(&format!("{order}{}", self.dtype))?;
            let repeats = self.repeats.trim();
            if repeats.is_empty() {
                return Ok(dtype);
            }
            let invalid = || Error::value(format!("invalid shape {repeats:?} in a dtype"));
            let is_tuple = repeats.contains(',') || repeats == "()";
            let numbers = repeats.strip_prefix('(').unwrap_or(repeats);
            let numbers = numbers.strip_suffix(')').unwrap_or(numbers).trim();
            if repeats.starts_with('(') && !is_tuple {
                warn(
                    WarningKind::Deprecation,
                    "Passing in a parenthesized single number for repeats is deprecated; pass \
                     either a single number or indicate a tuple with a comma, like \"(2,)\".",
                );
            }
            // A comma may stand behind the last number.
            let numbers = numbers.strip_suffix(',').unwrap_or(numbers);
            let shape: Vec<isize> = match numbers.trim() {
                "" => Vec::new(),
                numbers => numbers
                    .split(',')
                    .map(|number| number.trim().parse().map_err(|_| invalid()))
                    .collect::<engine::Result<_>>()?,
            };
            // `np.dtype(("f8", 1))` is `np.dtype("f8")`, that with `(1,)` is not.
            match shape[..] {
                [] => Ok(dtype),
                [1] if !is_tuple => Ok(dtype),
                _ => engine::DType::subarray(dtype, &shape),
            }
        }
    }
}

macro_rules! constants {
    ($($(#[$doc:meta])* $name:ident = $num:ident;)*) => {$(
        $(#[$doc])*
        #[allow(non_upper_case_globals)]
        pub const $name: DType = DType::builtin(TypeNum::$num);
    )*};
}

macro_rules! constants_and_types {
    ($($name:ident = $num:ident, $type:ty, $doc:literal;)*) => {
        constants! {$(
            #[doc = concat!("The dtype `np.", stringify!($name), "`: ", $doc, ".")]
            $name = $num;
        )*}
        $(
            #[doc = concat!("The Rust type of elements of the dtype `np.", stringify!($name), "`.")]
            #[allow(non_camel_case_types)]
            pub type $name = $type;
        )*
    };
}

constants_and_types! {
    int8 = INT8, i8, "integers from -128 to 127";
    int16 = INT16, i16, "integers from -32768 to 32767";
    int32 = INT32, i32, "integers with 32 bits";
    int64 = INT64, i64, "integers with 64 bits, the default for integers";
    uint8 = UINT8, u8, "integers from 0 to 255";
    uint16 = UINT16, u16, "integers from 0 to 65535";
    uint32 = UINT32, u32, "integers with 32 bits and without a sign";
    uint64 = UINT64, u64, "integers with 64 bits and without a sign";
    intp = INTP, isize, "integers of the size of a pointer, the dtype of indices";
    uintp = UINTP, usize, "integers of the size of a pointer and without a sign";
    float16 = FLOAT16, f16, "floats with 16 bits";
    float32 = FLOAT32, f32, "floats with 32 bits";
    float64 = FLOAT64, f64, "floats with 64 bits, the default for floats";
    complex64 = COMPLEX64, c64, "complex numbers of two 32 bit floats";
    complex128 = COMPLEX128, c128, "complex numbers of two 64 bit floats";
}

constants! {
    /// The dtype `np.bool`.
    bool = Bool;
    /// The dtype `np.bool_`, another name of `np.bool`.
    bool_ = Bool;
    /// The dtype `np.str_`: strings that are as long as necessary for the data.
    str_ = Unicode;
    /// The dtype `np.bytes_`: byte strings that are as long as necessary for the data.
    bytes_ = String;
    /// The dtype `np.void`: raw data that is as long as necessary.
    void = Void;
    /// The dtype `np.longdouble`. Its numbers have 64 bits here, as with NumPy on Windows and on
    /// Macs, not 80 bits as with NumPy on Linux. It is equal to `np.float64`.
    longdouble = LongDouble;
    /// The dtype `np.clongdouble`: complex numbers of two `np.longdouble`.
    clongdouble = CLongDouble;
}

// In a module of their own, since a constant like `byte` cannot be the name of a variable.
pub mod names;
