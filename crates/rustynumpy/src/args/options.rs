//! Optional arguments.

use super::{IntoAxes, Number, Operand, Strings};
use crate::{Array, ArrayLike, ArrayView, DType, IntoDType, Kind};
use rustynumpy_core as engine;

/// Defines the options of a function, with a method for each of them.
///
/// ```ignore
/// options! {
///     /// Options of [`np::linspace`](crate::linspace).
///     Linspace from axes {
///         /// `endpoint=`: whether `stop` is the last value.
///         endpoint: value(bool) = true;
///         /// `axis=`: where the values are.
///         axis: axes;
///     }
/// }
/// ```
///
/// After the colon comes what the method accepts:
///
/// | | the method accepts | the field is |
/// |---|---|---|
/// | `flag` | a `bool` | `bool`, false by default |
/// | `value(T) = default` | a `T` | `T` |
/// | `into(T) = default` | `impl Into<T>` | `T` |
/// | `integer = default` | any integer | `isize` |
/// | `some(T)` | a `T` | `Option<T>` |
/// | `some_into(T)` | `impl Into<T>` | `Option<T>` |
/// | `some_integer` | any integer | `Option<isize>` |
/// | `shape` | `impl IntoShape` | `Dims`, without any by default |
/// | `axes` | `impl IntoAxes` | `Axes` |
/// | `some_shape` | `impl IntoShape` | `Option<Dims>` |
/// | `dtype` | `impl IntoDType` | [`GivenDType`]: use its method `get` |
/// | `array` | `impl ArrayLike` | `Option<Array>` |
/// | `masked` | `impl MaskedLike` | `Option<MaskedArray>` |
/// | `number` | a number, or an array with one element | `Option<Single>` |
/// | `per_axis` | `impl PerAxis`: something for all axes, or for each | `Option<AxisValues>` |
/// | `hidden`, `hidden(T)` | (there is no method) | `bool`, `T` |
///
/// `Reduce from axes { .. }` makes it possible to give the axes directly instead of the
/// options. There must be a field `axis: axes` for that. `from dtype` does the same for a field
/// `dtype: dtype`, and `from integer(k)`, `from array(weights)`, `from masked(y)`,
/// `from number(nan)`, `from shape(s)`, `from per_axis(bins)` and `from value(order: Order)` for a
/// field of any name.
/// `from into(ord: NormOrder)` accepts whatever this type can be made from, which has to include
/// `()`.
///
/// The rules for all options, besides those of the macro:
///
/// * Functions take them as the last argument, as `impl Into<Options>`, and `()` stands for
///   the defaults.
/// * What can be given instead of them is the first optional argument of the function in
///   Python: `np::sort(&a, 0)`, `np::diff(&x, 2)`.
/// * They have no lifetime. Arrays are cloned, which takes no time.
macro_rules! options {
    (
        $(#[$doc:meta])*
        $Name:ident $(from $from:ident $(($($first:tt)*))?)? {
            $($(#[$field_doc:meta])* $field:ident: $kind:ident $(($t:ty))? $(= $default:expr)?;)*
        }
    ) => {
        $(#[$doc])*
        #[derive(Clone, Debug)]
        #[must_use = "options have no effect until they are given to a function"]
        pub struct $Name {
            $(pub(crate) $field: $crate::args::options::options!(@type $kind $(($t))?),)*
        }

        impl Default for $Name {
            fn default() -> Self {
                $Name {
                    $($field: $crate::args::options::options!(@default $($default)?),)*
                }
            }
        }

        #[allow(clippy::needless_update)] // there may be a single option
        impl $Name {
            /// The defaults, which `()` stands for, too.
            pub fn new() -> Self {
                <Self as Default>::default()
            }

            $($crate::args::options::options! {
                @method $kind $(#[$field_doc])* $field $(($t))?
            })*
        }

        $crate::args::options::options! { @from [$($from $(($($first)*))?)?] $Name }
    };

    (@type flag) => { bool };
    (@type value($t:ty)) => { $t };
    (@type into($t:ty)) => { $t };
    (@type integer) => { isize };
    (@type some($t:ty)) => { Option<$t> };
    (@type some_into($t:ty)) => { Option<$t> };
    (@type some_integer) => { Option<isize> };
    (@type shape) => { rustynumpy_core::dims::Dims };
    (@type axes) => { $crate::args::Axes };
    (@type some_shape) => { Option<rustynumpy_core::dims::Dims> };
    (@type dtype) => { $crate::args::GivenDType };
    (@type array) => { Option<$crate::Array> };
    (@type masked) => { Option<$crate::ma::MaskedArray> };
    (@type number) => { Option<$crate::args::Single> };
    (@type per_axis) => { Option<$crate::args::AxisValues> };
    (@type hidden) => { bool };
    (@type hidden($t:ty)) => { $t };

    (@default) => { Default::default() };
    (@default $default:expr) => { $default };

    (@from [axes] $Name:ident) => {
        impl<A: $crate::args::IntoAxes> From<A> for $Name {
            fn from(axes: A) -> Self {
                Self::new().axis(axes)
            }
        }
    };
    (@from [dtype] $Name:ident) => {
        impl<D: $crate::IntoDType> From<D> for $Name {
            fn from(dtype: D) -> Self {
                Self::new().dtype(dtype)
            }
        }
    };
    (@from [shape($field:ident)] $Name:ident) => {
        /// `()` stands for the defaults.
        impl<S: $crate::args::IntoShape> From<S> for $Name {
            fn from($field: S) -> Self {
                Self::new().$field($field)
            }
        }
    };
    (@from [into($field:ident: $t:ty)] $Name:ident) => {
        /// `()` stands for the defaults.
        impl<T> From<T> for $Name
        where
            $t: From<T>,
        {
            fn from($field: T) -> Self {
                Self::new().$field(<$t>::from($field))
            }
        }
    };
    (@from [array($field:ident)] $Name:ident) => {
        $crate::args::options::options! { @from [] $Name }

        impl<A: $crate::ArrayLike> From<A> for $Name {
            fn from($field: A) -> Self {
                Self::new().$field($field)
            }
        }
    };
    (@from [masked($field:ident)] $Name:ident) => {
        $crate::args::options::options! { @from [] $Name }

        impl<A: $crate::ma::MaskedLike> From<A> for $Name {
            fn from($field: A) -> Self {
                Self::new().$field($field)
            }
        }
    };
    (@from [per_axis($field:ident)] $Name:ident) => {
        $crate::args::options::options! { @from [] $Name }

        impl<V: $crate::args::PerAxis> From<V> for $Name {
            fn from($field: V) -> Self {
                Self::new().$field($field)
            }
        }
    };
    (@from [number($field:ident)] $Name:ident) => {
        $crate::args::options::options! { @from [] $Name }

        impl<V: $crate::args::Value> From<V> for $Name {
            fn from($field: V) -> Self {
                Self::new().$field($field)
            }
        }
    };
    (@from [integer($field:ident)] $Name:ident) => {
        $crate::args::options::options! { @from [] $Name }

        impl<I: $crate::args::Integer> From<I> for $Name {
            fn from($field: I) -> Self {
                Self::new().$field($field)
            }
        }
    };
    (@from [value($field:ident: $t:ty)] $Name:ident) => {
        $crate::args::options::options! { @from [] $Name }

        impl From<$t> for $Name {
            fn from($field: $t) -> Self {
                Self::new().$field($field)
            }
        }
    };
    (@from [] $Name:ident) => {
        impl From<()> for $Name {
            fn from((): ()) -> Self {
                <Self as Default>::default()
            }
        }
    };

    (@method flag $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: bool) -> Self {
            Self { $field, ..self }
        }
    };
    (@method value $(#[$doc:meta])* $field:ident($t:ty)) => {
        $(#[$doc])*
        pub fn $field(self, $field: $t) -> Self {
            Self { $field, ..self }
        }
    };
    (@method into $(#[$doc:meta])* $field:ident($t:ty)) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl Into<$t>) -> Self {
            Self { $field: $field.into(), ..self }
        }
    };
    (@method integer $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::args::Integer) -> Self {
            Self { $field: $field.to_isize(), ..self }
        }
    };
    (@method some $(#[$doc:meta])* $field:ident($t:ty)) => {
        $(#[$doc])*
        pub fn $field(self, $field: $t) -> Self {
            Self { $field: Some($field), ..self }
        }
    };
    (@method some_into $(#[$doc:meta])* $field:ident($t:ty)) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl Into<$t>) -> Self {
            Self { $field: Some($field.into()), ..self }
        }
    };
    (@method some_integer $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::args::Integer) -> Self {
            Self { $field: Some($field.to_isize()), ..self }
        }
    };
    (@method shape $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::args::IntoShape) -> Self {
            Self { $field: $field.into_shape().0, ..self }
        }
    };
    (@method axes $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::args::IntoAxes) -> Self {
            Self { $field: $field.into_axes(), ..self }
        }
    };
    (@method some_shape $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::args::IntoShape) -> Self {
            Self { $field: Some($field.into_shape().0), ..self }
        }
    };
    (@method dtype $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::IntoDType) -> Self {
            Self { $field: $crate::args::GivenDType::new($field), ..self }
        }
    };
    (@method array $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::ArrayLike) -> Self {
            Self { $field: Some($field.operand().into_array()), ..self }
        }
    };
    (@method masked $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::ma::MaskedLike) -> Self {
            Self { $field: Some($field.argument().into_masked_array()), ..self }
        }
    };
    (@method number $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::args::Value) -> Self {
            Self { $field: Some($crate::args::Single::new($field.value())), ..self }
        }
    };
    (@method per_axis $(#[$doc:meta])* $field:ident) => {
        $(#[$doc])*
        pub fn $field(self, $field: impl $crate::args::PerAxis) -> Self {
            Self { $field: Some($field.into_axis_values()), ..self }
        }
    };
    (@method hidden $(#[$doc:meta])* $field:ident $(($t:ty))?) => {};
}
pub(crate) use options;

/// A dtype that was given as an option, as a string perhaps. If there is no such dtype, the
/// function reports that, since the method that sets the option cannot.
#[derive(Clone, Debug, Default)]
pub(crate) struct GivenDType(Option<Result<DType, (engine::ErrorKind, String)>>);

impl GivenDType {
    pub fn new(dtype: impl IntoDType) -> GivenDType {
        let dtype = dtype.into_dtype().transpose();
        GivenDType(dtype.map(|dtype| dtype.map_err(|error| (error.kind(), error.to_string()))))
    }

    pub fn is_given(&self) -> bool {
        self.0.is_some()
    }

    pub fn get(&self) -> engine::Result<Option<&DType>> {
        match &self.0 {
            None => Ok(None),
            Some(Ok(dtype)) => Ok(Some(dtype)),
            Some(Err((kind, message))) => Err(engine::Error::new(*kind, message.clone())),
        }
    }
}

/// A number, or an array, which has to have one element for most functions.
#[derive(Clone, Debug)]
pub(crate) enum Single {
    Number(Number),
    Array(Array),
}

impl Single {
    pub fn new(operand: Operand<'_>) -> Single {
        match operand {
            Operand::Number(number) => Single::Number(number),
            operand => Single::Array(operand.into_array()),
        }
    }

    /// `a.tolist()` of an array with one element, which makes a number of Python out of it.
    pub fn of_python(element: &ArrayView<'_>) -> Single {
        let single = Single::Array(element.to_owned());
        match single.number() {
            Ok(number) if element.dtype().kind() != Kind::Bool => Single::Number(number),
            // Strings and dates, and `np.longdouble`, which stays what it is.
            _ => single,
        }
    }

    /// The number, or the only element of the array.
    pub fn number(&self) -> engine::Result<Number> {
        let array = match self {
            Single::Number(number) => return Ok(*number),
            Single::Array(array) => array,
        };
        match array.dtype().kind() {
            Kind::Bool | Kind::UnsignedInteger => Ok(Number::Int(array.only_item::<u64>()?.into())),
            Kind::SignedInteger => Ok(Number::Int(array.only_item::<i64>()?.into())),
            Kind::Float => Ok(Number::Float(array.only_item()?)),
            Kind::Complex => Ok(Number::Complex(array.only_item()?)),
            _ => Err(engine::Error::type_(format!(
                "a value of {:?} is not supported here, only numbers",
                array.dtype()
            ))),
        }
    }

    /// The number, if this is a real one and not an array.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Single::Number(Number::Complex(_)) | Single::Array(_) => None,
            Single::Number(number) => Some(number.to_f64()),
        }
    }
}

impl ArrayLike for Single {
    fn operand(&self) -> Operand<'_> {
        match self {
            Single::Number(number) => Operand::Number(*number),
            Single::Array(array) => array.operand(),
        }
    }
}

options! {
    /// Options of reductions like `sum`, `max` or `mean`.
    ///
    /// [`np::axis`](crate::axis) is the usual way to make them. An axis can also be given
    /// directly, and `()` stands for all of them.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([[1.0, 2.0], [3.0, 4.0]]);
    /// assert_eq!(a.sum(())?, 10.0);
    /// assert_eq!(a.sum(0)?, [4.0, 6.0]);
    /// assert_eq!(a.sum((0, 1))?, 10.0);
    /// assert_eq!(a.sum(np::axis(1).keepdims(true))?, [[3.0], [7.0]]);
    /// assert_eq!(a.sum(np::axis(0).where_(a.greater(1.5)).initial(10))?, [13.0, 16.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// A function that does not have one of the options fails if it is given.
    ///
    /// Functions of your own can accept options in the same way:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// fn zscore(x: &np::ArrayView<'_>, options: impl Into<np::Reduce>) -> np::Result<np::Array> {
    ///     let options = options.into().keepdims(true);
    ///     Ok((x - x.mean(options.clone())?) / x.std(options)?)
    /// }
    /// let x = np::array([[1.0, 3.0], [5.0, 5.0]]);
    /// assert_eq!(zscore(&x, 0)?, [[-1.0, -1.0], [1.0, 1.0]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    Reduce from axes {
        /// `axis=`: the axes that disappear.
        axis: axes;
        /// `keepdims=`: whether these axes stay, with length 1.
        keepdims: flag;
        /// `dtype=`: what to calculate with.
        dtype: dtype;
        /// `initial=`: a number that takes part in the reduction.
        initial: number;
        /// `where=`: only takes the elements for which this is true.
        where_: array;
    }
}

options! {
    /// Options of `std` and `var`: those of other reductions, and the degrees of freedom.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([1.0, 2.0, 3.0, 4.0]);
    /// assert_eq!(a.var(())?, 1.25);
    /// assert_eq!(a.var(np::Var::new().ddof(1))?, 5.0 / 3.0);
    /// assert_eq!(a.var(np::axis(0).ddof(1))?, 5.0 / 3.0);
    /// # Ok::<(), np::Error>(())
    /// ```
    Var from axes {
        /// `axis=`: the axes that disappear.
        axis: axes;
        /// `keepdims=`: whether these axes stay, with length 1.
        keepdims: flag;
        /// `dtype=`: what to calculate with.
        dtype: dtype;
        /// `where=`: only takes the elements for which this is true.
        where_: array;
        /// `ddof=`: the sum of the squares is divided by the number of elements minus this.
        ddof: into(f64) = 0.0;
        /// `mean=`: the mean, if it is known, with the axes that disappear as axes of length 1.
        mean: array;
        /// An option of other reductions that was given, but does not exist here.
        refused: hidden(Option<&'static str>);
    }
}

options! {
    /// Options of ufuncs, for [`UFunc::call`](crate::UFunc::call).
    Call {
        /// `where=`: only computes the elements for which this is true. The others keep their
        /// value if the result is written to an existing array, and are zero otherwise. (NumPy
        /// leaves them uninitialised.)
        where_: array;
        /// `dtype=`: the dtype of the result, which is also that of the calculation.
        dtype: dtype;
        /// `casting=`: how the operands may be converted.
        casting: value(Casting) = Casting::SameKind;
        /// `order=`: the order of the elements of a new array in memory.
        order: value(Order) = Order::K;
        /// `axes=`, for functions of whole vectors or matrices like `matmul`: where these are
        /// in each of the operands.
        axes: some_into(Vec<Vec<isize>>);
        /// `axis=`, for functions of vectors like `vecdot`: where these are in all operands.
        axis: some_integer;
        /// `keepdims=`, for functions of vectors like `vecdot`.
        keepdims: flag;
    }
}

options! {
    /// Options of functions that go along an axis, like `cumsum`. The axis can also be given
    /// directly.
    Accumulate from axes {
        /// `axis=`
        axis: axes;
        /// `dtype=`: what to calculate with.
        dtype: dtype;
    }
}

options! {
    /// Options of `sort`, `argsort` and similar functions. The axis can also be given directly.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([[3, 1, 2], [9, 7, 8]]);
    /// assert_eq!(np::sort(&a, ())?, [[1, 2, 3], [7, 8, 9]]);
    /// assert_eq!(np::argsort(&a, np::Sort::new().descending(true))?, [[0, 2, 1], [0, 2, 1]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    Sort from axes {
        /// `axis=`: the axis to sort along, which is the last one by default. With `None` the
        /// array is flattened first.
        axis: axes;
        /// `stable=`: whether elements that are equal stay in their order.
        stable: flag;
        /// `descending=`: whether to start with the largest element.
        descending: flag;
        /// `order=`: the fields of a structured array to compare first.
        order: into(Strings) = Strings::default();
    }
}

/// Options of a reduction that start with the axis:
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ones((2, 3, 4), ())?;
/// assert_eq!(a.sum(np::axis((0, 2)).keepdims(true))?.shape(), [1, 3, 1]);
/// # Ok::<(), np::Error>(())
/// ```
pub fn axis(axes: impl IntoAxes) -> Reduce {
    Reduce::new().axis(axes)
}

impl Reduce {
    /// `ddof=`, which only `std` and `var` have.
    pub fn ddof(self, ddof: impl Into<f64>) -> Var {
        Var::from(self).ddof(ddof)
    }

    /// Refuses the options that a function does not have, with the text of Python's error.
    pub(crate) fn only(&self, function: &str, accepted: &[&str]) -> engine::Result<()> {
        accept(function, self.first_except(accepted))
    }

    /// An option that is given, but not accepted.
    pub(crate) fn first_except(&self, accepted: &[&str]) -> Option<&'static str> {
        let options = [
            ("keepdims", self.keepdims),
            ("dtype", self.dtype.is_given()),
            ("initial", self.initial.is_some()),
            ("where", self.where_.is_some()),
        ];
        let mut refused = options
            .into_iter()
            .filter(|(name, is_given)| *is_given && !accepted.contains(name));
        refused.next().map(|(name, _)| name)
    }
}

impl Var {
    /// Refuses `initial`, which only the options of other reductions have.
    pub(crate) fn only(&self, function: &str) -> engine::Result<()> {
        accept(function, self.refused)
    }
}

/// Fails if there is an option that a function does not have.
pub(crate) fn accept(function: &str, refused: Option<&str>) -> engine::Result<()> {
    match refused {
        Some(option) => Err(unexpected(function, option)),
        None => Ok(()),
    }
}

/// The error for an option that a function does not have.
pub(crate) fn unexpected(function: &str, option: &str) -> engine::Error {
    engine::Error::type_(format!(
        "{function}() got an unexpected keyword argument '{option}'"
    ))
}

/// The functions fail if `initial` was given, which they do not have.
impl From<Reduce> for Var {
    fn from(options: Reduce) -> Var {
        Var {
            refused: options.first_except(&["keepdims", "dtype", "where"]),
            axis: options.axis,
            keepdims: options.keepdims,
            dtype: options.dtype,
            where_: options.where_,
            ..Var::default()
        }
    }
}

/// How elements may be converted to another dtype.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Casting {
    /// `"no"`: not at all.
    No,
    /// `"equiv"`: only the order of the bytes may change.
    Equiv,
    /// `"safe"`: every value stays the same.
    Safe,
    /// `"same_kind"`: also to a smaller type of the same kind, like from `float64` to `float32`.
    SameKind,
    /// `"unsafe"`: anything goes.
    Unsafe,
    /// `"same_value"`: anything, as long as the values that there are stay the same.
    SameValue,
}

impl Casting {
    pub(crate) fn engine(self) -> engine::Casting {
        match self {
            Casting::No => engine::Casting::No,
            Casting::Equiv => engine::Casting::Equiv,
            Casting::Safe => engine::Casting::Safe,
            Casting::SameKind => engine::Casting::SameKind,
            Casting::Unsafe => engine::Casting::Unsafe,
            Casting::SameValue => engine::Casting::SameValue,
        }
    }
}

/// The order of the elements of an array, in memory or when they are read.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Order {
    /// `"C"`: the last index changes fastest.
    #[default]
    C,
    /// `"F"`: the first index changes fastest, as in Fortran.
    F,
    /// `"A"`: `F` if the elements are in Fortran order already, otherwise `C`.
    A,
    /// `"K"`: as close to the order in memory as possible.
    K,
}

/// The default of all functions: C order.
impl From<()> for Order {
    fn from((): ()) -> Order {
        Order::C
    }
}

impl Order {
    pub(crate) fn engine(self) -> engine::Order {
        match self {
            Order::C => engine::Order::C,
            Order::F => engine::Order::F,
            Order::A => engine::Order::Any,
            Order::K => engine::Order::Keep,
        }
    }
}

/// What to do with an index that is out of bounds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum ClipMode {
    /// `"raise"`: the function fails.
    #[default]
    Raise,
    /// `"wrap"`: it starts again from the other end.
    Wrap,
    /// `"clip"`: it is replaced by the first or last one.
    Clip,
}

/// The default of all functions: an error.
impl From<()> for ClipMode {
    fn from((): ()) -> ClipMode {
        ClipMode::Raise
    }
}

impl ClipMode {
    pub(crate) fn engine(self) -> engine::flags::ClipMode {
        match self {
            ClipMode::Raise => engine::flags::ClipMode::Raise,
            ClipMode::Wrap => engine::flags::ClipMode::Wrap,
            ClipMode::Clip => engine::flags::ClipMode::Clip,
        }
    }
}
