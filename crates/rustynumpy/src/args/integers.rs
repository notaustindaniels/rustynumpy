//! Shapes, axes, and other arguments that are plain numbers.

use rustynumpy_core as engine;
use rustynumpy_core::dims::Dims;

/// An integer type, for shapes, axes and indices.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an integer",
    label = "expected an integer type"
)]
pub trait Integer: Copy + IntoShape + IntoAxes {
    /// What does not fit is as far out of bounds as possible.
    #[doc(hidden)]
    fn to_isize(self) -> isize;
}

/// A shape: an integer, or a tuple, array, slice or `Vec` of integers. `()` is the shape of an
/// array without dimensions.
///
/// In a tuple, the integers may be of different types: `(n, -1)` works with `n: usize`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a shape",
    label = "expected an integer, or a tuple, an array, a slice or a `Vec` of integers"
)]
pub trait IntoShape {
    #[doc(hidden)]
    fn into_shape(self) -> Shape;
}

/// One axis or several: an integer, or a tuple, array, slice or `Vec` of integers. Negative
/// numbers count from the last axis. `()` stands for the default of the function, and `None`
/// for `None` in Python, which is usually the same.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as an axis",
    label = "expected an integer, `()`, or a tuple, an array, a slice or a `Vec` of integers"
)]
pub trait IntoAxes {
    #[doc(hidden)]
    fn into_axes(self) -> Axes;
}

/// An integer that can be left out: `()` stands for the default of the function.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an integer",
    label = "expected an integer, or `()` for the default"
)]
pub trait IntoInteger {
    #[doc(hidden)]
    fn into_integer(self) -> Option<isize>;
}

/// A number that can be left out: `()` stands for the default of the function.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a number",
    label = "expected a number, or `()` for the default"
)]
pub trait IntoFloat {
    #[doc(hidden)]
    fn into_float(self) -> Option<f64>;
}

/// The dimensions of a shape as the caller gave them, which may be negative.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct Shape(pub(crate) Dims);

/// Axes as the caller gave them.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Axes(AxesKind);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum AxesKind {
    /// `()`: whatever the function does without this argument.
    #[default]
    Default,
    /// `None`: all axes, or no particular one.
    None,
    These(Dims),
}

impl Axes {
    fn these(axes: Dims) -> Axes {
        Axes(AxesKind::These(axes))
    }

    /// Whether the caller left them out.
    pub(crate) fn is_default(&self) -> bool {
        self.0 == AxesKind::Default
    }

    /// The axis for functions that take only one, or else the default.
    pub(crate) fn one(&self, default: Option<isize>) -> engine::Result<Option<isize>> {
        match &self.0 {
            AxesKind::Default => Ok(default),
            AxesKind::None => Ok(None),
            AxesKind::These(axes) => match axes[..] {
                [axis] => Ok(Some(axis)),
                _ => Err(engine::Error::type_(format!(
                    "expected one axis, got {}",
                    engine::dims::shape_string(axes)
                ))),
            },
        }
    }

    /// The axes, or `None` if there are none given.
    pub(crate) fn list(&self) -> Option<&[isize]> {
        match &self.0 {
            AxesKind::These(axes) => Some(axes),
            AxesKind::Default | AxesKind::None => None,
        }
    }
}

macro_rules! integers {
    ($($t:ty)*) => {$(
        impl Integer for $t {
            #[inline]
            #[allow(unused_comparisons)]
            fn to_isize(self) -> isize {
                isize::try_from(self).unwrap_or(if self < 0 { isize::MIN } else { isize::MAX })
            }
        }

        impl IntoInteger for $t {
            #[inline]
            fn into_integer(self) -> Option<isize> {
                Some(self.to_isize())
            }
        }

        impl IntoFloat for $t {
            fn into_float(self) -> Option<f64> {
                Some(self as f64)
            }
        }

        impl IntoShape for $t {
            #[inline]
            fn into_shape(self) -> Shape {
                Shape(Dims::from_slice(&[self.to_isize()]))
            }
        }

        impl IntoAxes for $t {
            #[inline]
            fn into_axes(self) -> Axes {
                Axes::these(Dims::from_slice(&[self.to_isize()]))
            }
        }
    )*};
}

integers!(i8 i16 i32 i64 isize u8 u16 u32 u64 usize);

impl IntoInteger for () {
    fn into_integer(self) -> Option<isize> {
        None
    }
}

impl IntoFloat for () {
    fn into_float(self) -> Option<f64> {
        None
    }
}

impl IntoFloat for f32 {
    fn into_float(self) -> Option<f64> {
        Some(self.into())
    }
}

impl IntoFloat for f64 {
    fn into_float(self) -> Option<f64> {
        Some(self)
    }
}

impl IntoShape for () {
    fn into_shape(self) -> Shape {
        Shape::default()
    }
}

impl IntoAxes for () {
    fn into_axes(self) -> Axes {
        Axes::default()
    }
}

// Only for this type: with any other `Option`, a plain `None` would be ambiguous.
impl IntoAxes for Option<isize> {
    fn into_axes(self) -> Axes {
        match self {
            Some(axis) => axis.into_axes(),
            None => Axes(AxesKind::None),
        }
    }
}

impl IntoAxes for Axes {
    fn into_axes(self) -> Axes {
        self
    }
}

macro_rules! lists {
    ($([$($generics:tt)*] $t:ty;)*) => {$(
        impl<$($generics)*> IntoShape for $t {
            fn into_shape(self) -> Shape {
                Shape(self.iter().map(|n| n.to_isize()).collect())
            }
        }

        impl<$($generics)*> IntoAxes for $t {
            fn into_axes(self) -> Axes {
                Axes::these(self.iter().map(|n| n.to_isize()).collect())
            }
        }
    )*};
}

lists! {
    [I: Integer] &[I];
    [I: Integer] Vec<I>;
    [I: Integer] &Vec<I>;
    [I: Integer, const N: usize] [I; N];
    [I: Integer, const N: usize] &[I; N];
}

macro_rules! tuples {
    ($(($($I:ident)*))*) => {$(
        impl<$($I: Integer),*> IntoShape for ($($I,)*) {
            #[allow(non_snake_case)]
            fn into_shape(self) -> Shape {
                let ($($I,)*) = self;
                Shape(Dims::from_slice(&[$($I.to_isize()),*]))
            }
        }

        impl<$($I: Integer),*> IntoAxes for ($($I,)*) {
            #[allow(non_snake_case)]
            fn into_axes(self) -> Axes {
                let ($($I,)*) = self;
                Axes::these(Dims::from_slice(&[$($I.to_isize()),*]))
            }
        }
    )*};
}

tuples!((A) (A B) (A B C) (A B C D) (A B C D E) (A B C D E F) (A B C D E F G) (A B C D E F G H));

/// The numbers of different axes, counted from the first one (`normalize_axis_tuple`). The
/// errors name the argument, if the function has several for axes.
pub(crate) fn distinct_axes(
    axes: &[isize],
    ndim: usize,
    argument: Option<&'static str>,
) -> engine::Result<Vec<usize>> {
    let mut found = Vec::with_capacity(axes.len());
    for &axis in axes {
        let axis = engine::dims::normalize_axis(axis, ndim).map_err(|error| match argument {
            Some(name) => engine::Error::axis_with_prefix(axis, ndim, Some(name.into())),
            None => error,
        })?;
        if found.contains(&axis) {
            return Err(engine::Error::value(match argument {
                Some(name) => format!("repeated axis in `{name}` argument"),
                None => "repeated axis".to_owned(),
            }));
        }
        found.push(axis);
    }
    Ok(found)
}
