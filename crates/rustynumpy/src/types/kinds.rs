//! Which numbers belong together, and dtypes that fit to arrays.

use crate::args::{ArrayList, Value, options::options};
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{ArrayLike, DType, IntoDType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::{Error, TypeNum};

/// A group of dtypes for [`np::issubdtype`](issubdtype). The groups are constants with their names
/// in NumPy, such as [`np::floating`](floating).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum AbstractType {
    /// `np.generic`
    Generic,
    /// `np.number`
    Number,
    /// `np.integer`
    Integer,
    /// `np.signedinteger`
    SignedInteger,
    /// `np.unsignedinteger`
    UnsignedInteger,
    /// `np.inexact`
    Inexact,
    /// `np.floating`
    Floating,
    /// `np.complexfloating`
    ComplexFloating,
    /// `np.flexible`
    Flexible,
    /// `np.character`
    Character,
}

macro_rules! abstract_types {
    ($($(#[$doc:meta])* $name:ident = $Variant:ident;)*) => {$(
        $(#[$doc])*
        #[allow(non_upper_case_globals)]
        pub const $name: AbstractType = AbstractType::$Variant;
    )*};
}

abstract_types! {
    /// `np.generic`: all dtypes except strings of any length, for [`np::issubdtype`](issubdtype).
    generic = Generic;
    /// `np.number`: integers, floats, complex numbers and time differences, for
    /// [`np::issubdtype`](issubdtype).
    number = Number;
    /// `np.integer`: integers with and without a sign, and time differences, for
    /// [`np::issubdtype`](issubdtype).
    integer = Integer;
    /// `np.signedinteger`: integers with a sign, and time differences, for
    /// [`np::issubdtype`](issubdtype).
    signedinteger = SignedInteger;
    /// `np.unsignedinteger`: integers without a sign, for [`np::issubdtype`](issubdtype).
    unsignedinteger = UnsignedInteger;
    /// `np.inexact`: floats and complex numbers, for [`np::issubdtype`](issubdtype).
    inexact = Inexact;
    /// `np.floating`: floats, for [`np::issubdtype`](issubdtype).
    floating = Floating;
    /// `np.complexfloating`: complex numbers, for [`np::issubdtype`](issubdtype).
    complexfloating = ComplexFloating;
    /// `np.flexible`: strings and raw data whose elements have any size, for
    /// [`np::issubdtype`](issubdtype).
    flexible = Flexible;
    /// `np.character`: strings and byte strings, for [`np::issubdtype`](issubdtype).
    character = Character;
}

impl AbstractType {
    /// The larger group that contains this one.
    #[allow(non_upper_case_globals)]
    fn parent(self) -> Option<AbstractType> {
        match self {
            generic => None,
            number | flexible => Some(generic),
            integer | inexact => Some(number),
            signedinteger | unsignedinteger => Some(integer),
            floating | complexfloating => Some(inexact),
            character => Some(flexible),
        }
    }

    fn is_part_of(self, group: AbstractType) -> bool {
        std::iter::successors(Some(self), |group| group.parent()).any(|parent| parent == group)
    }
}

/// `np.dtype.type`, or a group of these.
#[doc(hidden)]
#[derive(Debug)]
pub enum ScalarType {
    Concrete(DType),
    Abstract(AbstractType),
}

/// What [`np::issubdtype`](issubdtype) compares: a dtype like `np::float64` or `"f8"`, or a group of
/// dtypes like [`np::floating`](floating).
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is neither a dtype nor a group of dtypes",
    label = "expected something like `np::float64`, \"f8\" or `np::floating`"
)]
pub trait IntoScalarType {
    #[doc(hidden)]
    fn into_scalar_type(self) -> engine::Result<ScalarType>;
}

impl IntoScalarType for AbstractType {
    fn into_scalar_type(self) -> engine::Result<ScalarType> {
        Ok(ScalarType::Abstract(self))
    }
}

#[diagnostic::do_not_recommend]
impl<T: IntoDType> IntoScalarType for T {
    fn into_scalar_type(self) -> engine::Result<ScalarType> {
        Ok(ScalarType::Concrete(
            self.into_dtype()?.unwrap_or(crate::float64),
        ))
    }
}

/// The smallest group that contains a dtype.
fn group_of(dtype: &DType) -> Option<AbstractType> {
    match dtype.kind() {
        Kind::Bool | Kind::Datetime => Some(generic),
        Kind::SignedInteger | Kind::Timedelta => Some(signedinteger),
        Kind::UnsignedInteger => Some(unsignedinteger),
        Kind::Float => Some(floating),
        Kind::Complex => Some(complexfloating),
        Kind::Bytes | Kind::Str => Some(character),
        Kind::Void => Some(flexible),
        Kind::String => None,
    }
}

/// Whether the elements have the same type: `np.str_` for all strings, however long they are.
fn same_scalar_type(a: &DType, b: &DType) -> bool {
    a.engine().num() == b.engine().num()
}

/// `np.issubdtype(arg1, arg2)`: whether a dtype belongs to a group of dtypes, or is another one.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::issubdtype(np::float32, np::floating)?);
/// assert!(!np::issubdtype(np::float32, np::integer)?);
/// assert!(!np::issubdtype(np::float32, np::float64)?);
/// // The size of strings and the unit of dates do not matter.
/// assert!(np::issubdtype("U5", np::str_)?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The groups are [`np::generic`](generic), [`np::number`](number), [`np::integer`](integer),
/// [`np::signedinteger`](signedinteger), [`np::unsignedinteger`](unsignedinteger),
/// [`np::inexact`](inexact), [`np::floating`](floating), [`np::complexfloating`](complexfloating),
/// [`np::flexible`](flexible) and [`np::character`](character). For `match`, there is
/// [`DType::kind`].
///
/// # Errors
/// If there is no such dtype.
#[track_caller]
pub fn issubdtype(arg1: impl IntoScalarType, arg2: impl IntoScalarType) -> Result<bool> {
    use ScalarType::{Abstract, Concrete};
    Ok(match (arg1.into_scalar_type()?, arg2.into_scalar_type()?) {
        (Concrete(a), Concrete(b)) => {
            // `np.str_` is a class derived from `str`, which is the type of the other strings.
            same_scalar_type(&a, &b) || (a.kind(), b.kind()) == (Kind::Str, Kind::String)
        }
        (Concrete(a), Abstract(group)) => group_of(&a).is_some_and(|a| a.is_part_of(group)),
        (Abstract(a), Abstract(group)) => a.is_part_of(group),
        (Abstract(_), Concrete(_)) => false,
    })
}

/// What [`np::isdtype`](isdtype) asks for: the name of a kind of dtypes, a dtype, or several of these
/// as a tuple, a slice, a `Vec` or a `[T; N]`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a kind of dtypes",
    label = "expected a name like \"integral\", a dtype like `np::float64`, or a tuple of these"
)]
pub trait DTypeKind {
    #[doc(hidden)]
    fn includes(&self, dtype: &DType) -> engine::Result<bool>;
}

impl DTypeKind for str {
    fn includes(&self, dtype: &DType) -> engine::Result<bool> {
        let kind = dtype.kind();
        Ok(match self {
            "bool" => kind == Kind::Bool,
            "signed integer" => kind == Kind::SignedInteger,
            "unsigned integer" => kind == Kind::UnsignedInteger,
            "integral" => kind.is_integer(),
            "real floating" => kind == Kind::Float,
            "complex floating" => kind == Kind::Complex,
            "numeric" => kind.is_number(),
            _ => {
                return Err(Error::value(format!(
                    "kind argument is a string, but '{self}' is not a known kind name."
                )));
            }
        })
    }
}

impl DTypeKind for DType {
    fn includes(&self, dtype: &DType) -> engine::Result<bool> {
        Ok(same_scalar_type(self, dtype))
    }
}

impl<T: DTypeKind + ?Sized> DTypeKind for &T {
    fn includes(&self, dtype: &DType) -> engine::Result<bool> {
        (**self).includes(dtype)
    }
}

impl<T: DTypeKind> DTypeKind for [T] {
    fn includes(&self, dtype: &DType) -> engine::Result<bool> {
        // All of them, so that wrong names are always an error.
        self.iter()
            .try_fold(false, |found, kind| Ok(kind.includes(dtype)? || found))
    }
}

impl<T: DTypeKind> DTypeKind for Vec<T> {
    fn includes(&self, dtype: &DType) -> engine::Result<bool> {
        self[..].includes(dtype)
    }
}

impl<T: DTypeKind, const N: usize> DTypeKind for [T; N] {
    fn includes(&self, dtype: &DType) -> engine::Result<bool> {
        self[..].includes(dtype)
    }
}

macro_rules! tuples {
    ($(($($T:ident $i:tt)*))*) => {$(
        impl<$($T: DTypeKind),*> DTypeKind for ($($T,)*) {
            fn includes(&self, dtype: &DType) -> engine::Result<bool> {
                let kinds: [&dyn DTypeKind; _] = [$(&self.$i),*];
                kinds[..].includes(dtype)
            }
        }
    )*};
}

tuples! {
    (A 0)
    (A 0 B 1)
    (A 0 B 1 C 2)
    (A 0 B 1 C 2 D 3)
}

/// `np.isdtype(dtype, kind)`: whether a dtype is of a certain kind. This is the way to ask of the
/// Python array API standard; [`np::issubdtype`](issubdtype) is older.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::isdtype(np::float32, "real floating")?);
/// assert!(np::isdtype(np::int8, ("integral", np::bool_))?);
/// assert!(!np::isdtype(np::int8, np::int64)?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The kinds are `"bool"`, `"signed integer"`, `"unsigned integer"`, `"integral"`,
/// `"real floating"`, `"complex floating"` and `"numeric"`. A string is always the name of a kind,
/// not of a dtype.
///
/// # Errors
/// If there is no such dtype or no such kind.
#[track_caller]
pub fn isdtype(dtype: impl IntoDType, kind: impl DTypeKind) -> Result<bool> {
    Ok(kind.includes(&dtype.into_dtype()?.unwrap_or(crate::float64))?)
}

/// `np.common_type(*arrays)`: the float or complex dtype for calculations with all of these arrays. It
/// is at least `np::float64` if one of them has integers.
///
/// ```
/// # use rustynumpy as np;
/// let (a, b) = (np::ones(2, np::float32)?, np::ones(2, np::complex64)?);
/// assert_eq!(np::common_type([&a, &a])?, np::float32);
/// assert_eq!(np::common_type((&a, &b, [1, 2]))?, np::complex128);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of them has neither integers nor floats nor complex numbers.
#[track_caller]
pub fn common_type(arrays: impl ArrayList) -> Result<DType> {
    let (mut precision, mut is_complex) = (0, false);
    for array in arrays.views() {
        let dtype = array.dtype();
        is_complex |= dtype.kind() == Kind::Complex;
        precision = precision.max(match dtype.engine().num() {
            TypeNum::FLOAT16 => 0,
            TypeNum::FLOAT32 | TypeNum::COMPLEX64 => 1,
            TypeNum::FLOAT64 | TypeNum::COMPLEX128 => 2,
            TypeNum::LongDouble | TypeNum::CLongDouble => 3,
            // Time differences are numbers here, too.
            _ if group_of(&dtype).is_some_and(|group| group.is_part_of(integer)) => 2,
            _ => {
                return Err(Error::type_("can't get common type for non-numeric array"))?;
            }
        });
    }
    Ok(match (is_complex, precision) {
        (false, 0) => crate::float16,
        (false, 1) => crate::float32,
        (false, 2) => crate::float64,
        (false, _) => crate::longdouble,
        (true, 0 | 1) => crate::complex64,
        (true, 2) => crate::complex128,
        (true, _) => crate::clongdouble,
    })
}

options! {
    /// Options of [`np::mintypecode`](crate::mintypecode).
    MinTypeCode {
        /// `typeset=`: the letters that are possible.
        typeset: into(String) = "GDFgdf".to_owned();
        /// `default=`: the result if none of the letters is possible.
        default: value(char) = 'd';
    }
}

/// `np.mintypecode(typechars, typeset, default)`: the letter of the smallest dtype to which the dtypes
/// of all letters can be converted, among `f`, `d`, `g`, `F`, `D` and `G`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::mintypecode("fdi", ())?, 'd');
/// assert_eq!(np::mintypecode("dF", ())?, 'D');
/// # Ok::<(), np::Error>(())
/// ```
///
/// The letter of an array is `a.dtype().char()`. For whole arrays, there is
/// [`np::common_type`](common_type).
///
/// # Errors
/// If there is no such letter.
#[track_caller]
pub fn mintypecode(typechars: &str, options: impl Into<MinTypeCode>) -> Result<char> {
    /// From the largest elements to the smallest ones.
    const LETTERS: &str = "GDFgdfQqLlIiHhBb?";
    let MinTypeCode { typeset, default } = options.into();
    let possible = |letter: &char| typeset.contains(*letter);
    let found: Vec<char> = typechars.chars().filter(possible).collect();
    if found.contains(&'F') && found.contains(&'d') {
        return Ok('D');
    }
    if found.iter().any(|&letter| !LETTERS.contains(letter)) {
        return Err(Error::value("substring not found"))?;
    }
    let position = |letter: &char| LETTERS.find(*letter);
    Ok(found.into_iter().min_by_key(position).unwrap_or(default))
}

/// `np.typename(char)`: a description of the dtype that a letter stands for.
///
/// NumPy has deprecated this function, and [warns](crate::warnings) about it. There is
/// [`DType::name`].
///
/// # Errors
/// If there is no such letter.
#[track_caller]
pub fn typename(char: &str) -> Result<&'static str> {
    warn(
        WarningKind::Deprecation,
        "numpy.typename is deprecated. Use numpy.dtype.name instead.",
    );
    Ok(match char {
        "S1" => "character",
        "?" => "bool",
        "b" => "signed char",
        "B" => "unsigned char",
        "h" => "short",
        "H" => "unsigned short",
        "i" => "integer",
        "I" => "unsigned integer",
        "l" => "long integer",
        "L" => "unsigned long integer",
        "q" => "long long integer",
        "Q" => "unsigned long long integer",
        "f" => "single precision",
        "d" => "double precision",
        "g" => "long precision",
        "F" => "complex single precision",
        "D" => "complex double precision",
        "G" => "complex long double precision",
        "S" => "string",
        "U" => "unicode",
        "V" => "void",
        "O" => "object",
        _ => return Err(Error::new(engine::ErrorKind::Key, format!("'{char}'")))?,
    })
}

/// `np.min_scalar_type(a)`: the smallest dtype that can hold a number. For arrays with dimensions, this
/// is their dtype.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::min_scalar_type(200)?, np::uint8);
/// assert_eq!(np::min_scalar_type(-200)?, np::int16);
/// assert_eq!(np::min_scalar_type(3.1)?, np::float16);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Floats only have to be small enough: they may lose digits.
///
/// # Errors
/// Never for numbers.
#[track_caller]
pub fn min_scalar_type(a: impl Value) -> Result<DType> {
    Ok(calls::min_scalar_type(&a.value().into_view())?)
}

/// `np.iscomplexobj(x)`: whether an array has a complex dtype, even if all imaginary parts are 0.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::iscomplexobj([np::complex128::new(1.0, 0.0)]));
/// assert!(!np::iscomplexobj([1.0]));
/// ```
pub fn iscomplexobj(x: impl ArrayLike) -> bool {
    x.asarray().dtype().kind() == Kind::Complex
}

/// `np.isrealobj(x)`: whether an array does not have a complex dtype. This is also true for strings.
pub fn isrealobj(x: impl ArrayLike) -> bool {
    !iscomplexobj(x)
}

/// `np.isscalar(element)`: whether this is a single value: an array without dimensions.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::isscalar(3.1));
/// assert!(np::isscalar("text"));
/// assert!(!np::isscalar([3.1]));
/// ```
///
/// Python has numbers besides arrays without dimensions, for which this is false in NumPy. Here
/// both are the same.
pub fn isscalar(element: impl Value) -> bool {
    element.value().into_view().ndim() == 0
}

/// `np.isfortran(a)`: whether the elements lie one after the other in memory in Fortran order, but not
/// in C order.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ones((2, 3), ())?;
/// assert!(!np::isfortran(&a) && np::isfortran(a.t()));
/// # Ok::<(), np::Error>(())
/// ```
pub fn isfortran(a: impl ArrayLike) -> bool {
    a.asarray().flags().fnc()
}
