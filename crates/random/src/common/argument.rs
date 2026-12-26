//! What methods accept for parameters and for `size`.

use rustynumpy_core::args::{Casting, Dims, IntoShape, Strides, fmt_tuple};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::element::Element;
use rustynumpy_core::error::{Error, ErrorKind, Result};
use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_core::{bail, err};

use super::arith::any;
use super::integers::truncate;
use super::walk::{cast, elements};

/// A parameter: a number, an array, or what can be made one.
pub trait Argument {
    /// Is this a single number, for which no array has to be made?
    fn is_number(&self) -> bool;
    /// An aligned array of a dtype. If the argument is an array, `casting` has to allow the
    /// conversion; other values are converted element by element.
    fn to_array(&self, dtype: &DType, casting: Casting) -> Result<NdArray>;
    /// `PyFloat_AsDouble`
    fn to_f64(&self) -> Result<f64>;
    /// `<int64_t>x`: the fraction is cut off.
    fn to_i64(&self) -> Result<i64>;
    /// `np.asarray(x)`
    fn as_array(&self) -> Result<NdArray>;
    /// The value if this is an integer, the way most limits are given. One that is too large for
    /// `i128` becomes the smallest or largest. `None` means that it has to be found out by way of
    /// [`as_array`](Argument::as_array).
    fn integer(&self) -> Option<i128>;
    /// `int(x)` for the elements, in C order, of an array that contains neither integers nor
    /// floating point numbers. What does not fit becomes the smallest or the largest `i128`.
    fn whole_numbers(&self, array: &NdArray) -> Result<Vec<i128>>;
}

impl Argument for f64 {
    fn is_number(&self) -> bool {
        true
    }
    fn to_array(&self, dtype: &DType, _: Casting) -> Result<NdArray> {
        WeakScalar::Float(*self).to_array(dtype)
    }
    fn to_f64(&self) -> Result<f64> {
        Ok(*self)
    }
    fn to_i64(&self) -> Result<i64> {
        fit(truncate(*self)?)
    }
    fn as_array(&self) -> Result<NdArray> {
        Ok(NdArray::from_elem(*self))
    }
    fn integer(&self) -> Option<i128> {
        None
    }
    fn whole_numbers(&self, array: &NdArray) -> Result<Vec<i128>> {
        whole_numbers(array)
    }
}

/// Weak numbers behave like Python's, and arrays without dimensions like NumPy's scalars.
impl Argument for Operand {
    fn is_number(&self) -> bool {
        match self {
            Operand::Weak(_) => true,
            Operand::Array(array) => is_real_number(array),
        }
    }
    fn to_array(&self, dtype: &DType, casting: Casting) -> Result<NdArray> {
        match self {
            Operand::Array(array) if !is_real_number(array) => cast(array, dtype, casting),
            Operand::Array(array) => array.astype(dtype),
            Operand::Weak(value) => value.to_array(dtype),
        }
    }
    fn to_f64(&self) -> Result<f64> {
        match self {
            Operand::Weak(WeakScalar::Float(value)) => Ok(*value),
            Operand::Weak(WeakScalar::Int(value)) => value.to_f64(),
            Operand::Weak(WeakScalar::Complex(_)) => {
                bail!(Type, "float() argument must be a string or a real number, not 'complex'")
            }
            Operand::Array(array) => {
                let casting = if is_real_number(array) { Casting::Unsafe } else { Casting::Safe };
                Ok(first::<f64>(&cast(array, &DType::F64, casting)?))
            }
        }
    }
    fn to_i64(&self) -> Result<i64> {
        match self {
            Operand::Weak(WeakScalar::Float(value)) => value.to_i64(),
            Operand::Weak(WeakScalar::Int(value)) => value.as_i64().ok_or_else(too_large),
            Operand::Weak(WeakScalar::Complex(_)) => bail!(
                Type,
                "int() argument must be a string, a bytes-like object or a real number, not \
                 'complex'"
            ),
            Operand::Array(array) if !is_real_number(array) => {
                Ok(first::<i64>(&cast(array, &DType::I64, Casting::Safe)?))
            }
            Operand::Array(array) if array.dtype().num().is_float() => self.to_f64()?.to_i64(),
            Operand::Array(array) => fit(integer(array)?),
        }
    }
    fn as_array(&self) -> Result<NdArray> {
        Operand::to_array(self)
    }
    fn integer(&self) -> Option<i128> {
        match self {
            Operand::Weak(WeakScalar::Int(value)) => {
                let limit = if value.is_negative() { i128::MIN } else { i128::MAX };
                let small = value.as_i64().map(i128::from);
                Some(small.unwrap_or_else(|| value.to_bigint().try_into().unwrap_or(limit)))
            }
            Operand::Array(array) if is_real_number(array) && !array.dtype().num().is_float() => {
                integer(array).ok()
            }
            _ => None,
        }
    }
    fn whole_numbers(&self, array: &NdArray) -> Result<Vec<i128>> {
        if let Operand::Weak(WeakScalar::Complex(_)) = self {
            self.to_i64()?;
        }
        whole_numbers(array)
    }
}

/// Is this a `bool`, an integer or a floating point number without dimensions?
fn is_real_number(array: &NdArray) -> bool {
    let num = array.dtype().num();
    array.ndim() == 0 && (num.is_bool() || num.is_integer() || num.is_float())
}

/// The value of an array without dimensions.
fn first<T: Element + Default>(array: &NdArray) -> T {
    elements::<T>(array).next().unwrap_or_default()
}

/// The value of an array without dimensions that contains an integer or a `bool`.
fn integer(array: &NdArray) -> Result<i128> {
    Ok(if array.dtype().num().is_signed() {
        first::<i64>(&cast(array, &DType::I64, Casting::Unsafe)?).into()
    } else {
        first::<u64>(&cast(array, &DType::U64, Casting::Unsafe)?).into()
    })
}

fn too_large() -> Error {
    err!(Overflow, "Python int too large to convert to C long")
}

fn fit(value: i128) -> Result<i64> {
    i64::try_from(value).map_err(|_| too_large())
}

/// See [`Argument::whole_numbers`]. Conversions between arrays do it for everything but `uint64` and
/// objects, whose integers can be of any size.
fn whole_numbers(array: &NdArray) -> Result<Vec<i128>> {
    let num = array.dtype().num();
    if num.is_datetime() {
        let class = if num == TypeNum::DateTime { "datetime" } else { "timedelta" };
        bail!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not \
             'datetime.{class}'"
        );
    }
    if num.is_unsigned() {
        let array = cast(array, &DType::U64, Casting::Unsafe)?;
        return Ok(elements::<u64>(&array).map(i128::from).collect());
    }
    match array.astype(DType::I64) {
        Ok(array) => return Ok(elements::<i64>(&array).map(i128::from).collect()),
        Err(error) if num == TypeNum::Object && error.kind() == ErrorKind::Overflow => {}
        Err(error) => return Err(error),
    }
    let flat = array.reshape(-1)?;
    let mut made = Vec::with_capacity(flat.size());
    for i in 0..flat.size() {
        let offset = i as isize * flat.strides()[0];
        let element = flat.view_layout(offset, Dims::new(), Strides::new())?;
        made.push(if let Ok(small) = element.astype(DType::I64) {
            first::<i64>(&small).into()
        } else if let Ok(small) = element.astype(DType::U64) {
            first::<u64>(&small).into()
        } else if any("less", &element, &NdArray::from_elem(0i64))? {
            i128::MIN
        } else {
            i128::MAX
        });
    }
    Ok(made)
}

/// The argument `size` of a method that got one.
pub trait SizeArg {
    /// The dimensions, as `np.empty(size)` reads them.
    fn dims(&self) -> Result<Dims>;
    /// The dimensions of an array with a row of length `d` for each element that `size` asks for.
    fn with_last(&self, d: usize) -> Result<Dims>;
    /// `np.prod(size) == 0`
    fn is_empty(&self) -> Result<bool>;
    /// Is `size` as a tuple equal to a shape?
    fn matches(&self, shape: &[usize]) -> Result<bool>;
    /// `str` of `size` as a tuple.
    fn text(&self) -> Result<String>;
}

impl SizeArg for Dims {
    fn dims(&self) -> Result<Dims> {
        Ok(self.clone())
    }
    fn with_last(&self, d: usize) -> Result<Dims> {
        let mut dims = self.clone();
        dims.push(d);
        Ok(dims)
    }
    fn is_empty(&self) -> Result<bool> {
        Ok(self.contains(&0))
    }
    fn matches(&self, shape: &[usize]) -> Result<bool> {
        Ok(self[..] == *shape)
    }
    fn text(&self) -> Result<String> {
        Ok(fmt_tuple(self))
    }
}

/// How many variates to draw: the argument `size`.
///
/// * `None` draws one for each element of the broadcast parameters, so a single one if they are
///   numbers,
/// * an integer or a tuple, array, vector or slice of integers gives the shape of the result, to
///   which array parameters must fit exactly. `()` is an array without dimensions.
///
/// ```
/// use rustynumpy_random::default_rng;
/// let rng = default_rng(1)?;
/// assert_eq!(rng.normal(0.0, 1.0, (2, 3))?.shape(), [2, 3]);
/// assert_eq!(rng.random(4)?.shape(), [4]);
/// assert_eq!(rng.random(None)?.shape(), []);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Size(Option<Dims>);

impl Size {
    /// The shape, unless it follows from the parameters.
    pub fn shape(&self) -> Option<&[usize]> {
        self.0.as_deref()
    }
    /// The size as it is passed to the functions of [`common`](crate::common).
    pub fn arg(&self) -> Option<&dyn SizeArg> {
        self.0.as_ref().map(|dims| dims as &dyn SizeArg)
    }
}

// The only `Option`: a second one would make a literal `None` ambiguous.
impl From<Option<Dims>> for Size {
    fn from(shape: Option<Dims>) -> Size {
        Size(shape)
    }
}
macro_rules! size_from {
    ($([$($generic:tt)*] $t:ty),* $(,)?) => {$(
        impl<$($generic)*> From<$t> for Size {
            fn from(shape: $t) -> Size {
                Size(Some(shape.into_shape()))
            }
        }
    )*};
}
size_from! {
    [] usize, [] (), [] Dims, [] &Dims, [] Vec<usize>, [] &Vec<usize>, [] &[usize],
    [const N: usize] [usize; N], [const N: usize] &[usize; N],
    [] (usize,), [] (usize, usize), [] (usize, usize, usize), [] (usize, usize, usize, usize),
    [] (usize, usize, usize, usize, usize), [] (usize, usize, usize, usize, usize, usize),
}
