//! `container`, a class that wraps an array (`lib/_user_array_impl.py`).

use std::fmt;
use std::ops::*;

use rustynumpy_core::args::Order;
use rustynumpy_core::create::{ArrayOpts, IntoArray, Nested, array_with, asarray};
use rustynumpy_core::dtype::IntoDType;
use rustynumpy_core::index::IntoIndex;
use rustynumpy_core::printing::array_repr;
use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{DType, NdArray, Operand, Result, bail, c64, c128, ufuncs, umath};

use crate::poly::text::write_or_error;

/// An array inside of an object with operators: `np.lib.user_array.container`.
///
/// Results are containers too. Indexing copies, unlike that of arrays, and there is no operator
/// `/`. Everything else is found at the [`array`](Self::array) inside. NumPy will remove this
/// class.
///
/// The operators panic with NumPy's message where Python raises an error; methods like
/// [`try_add`](Self::try_add) return it.
///
/// ```
/// use rustynumpy_core::s;
/// use rustynumpy_lib::user_array::container;
/// let c = container([1i64, 2, 3])?;
/// assert_eq!(format!("{:?}", &c + 1), "container([2, 3, 4])");
/// let part = c.i(s![..2])?;
/// part.set_i(0, 10)?;
/// assert_eq!(c.to_vec::<i64>()?, [1, 2, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone)]
pub struct Container {
    pub array: NdArray,
}

/// Options of [`container_with`].
#[derive(Clone, Debug)]
pub struct ContainerOpts {
    /// Dtype of the array, by default that of the data.
    pub dtype: Option<DType>,
    /// Copy the data? `None` copies only if needed, and `Some(false)` fails then.
    pub copy: Option<bool>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ContainerOpts {
    fn default() -> Self {
        ContainerOpts { dtype: None, copy: Some(true), __more: () }
    }
}

/// A container with a copy of the data: `np.lib.user_array.container(data)`.
pub fn container(data: impl IntoArray) -> Result<Container> {
    container_with(data, &ContainerOpts::default())
}

/// `np.lib.user_array.container(data, dtype, copy)`
pub fn container_with(data: impl IntoArray, opts: &ContainerOpts) -> Result<Container> {
    let ContainerOpts { dtype, copy, __more: () } = opts.clone();
    Ok(Container { array: array_with(data, &ArrayOpts { dtype, copy, ..Default::default() })? })
}

impl Deref for Container {
    type Target = NdArray;
    fn deref(&self) -> &NdArray {
        &self.array
    }
}
impl IntoArray for Container {
    fn into_nested(self) -> Nested {
        self.array.into_nested()
    }
}
impl IntoArray for &Container {
    fn into_nested(self) -> Nested {
        (&self.array).into_nested()
    }
}

/// Operand of a ufunc: numbers adapt to the dtype of the array.
fn adapting(other: impl IntoArray) -> Result<Operand> {
    match other.as_weak() {
        Some(v) => Ok(v.into()),
        None => fixed(other),
    }
}

/// Operand that is an array, so that numbers have a dtype too.
fn fixed(other: impl IntoArray) -> Result<Operand> {
    asarray(other).map(Operand::from)
}

fn wrap(array: NdArray) -> Container {
    Container { array }
}

/// `_rc` for parts of an array.
fn part(a: NdArray) -> Result<Container> {
    if a.ndim() == 0 { Ok(wrap(a)) } else { a.copy_order(Order::K).map(wrap) }
}

impl Container {
    /// `repr(c)`
    pub fn repr(&self) -> Result<String> {
        let text = array_repr(&self.array)?;
        if self.array.ndim() == 0 {
            return Ok(format!("container({text})"));
        }
        // Without the first five characters, whatever they are.
        Ok(format!("container{}", text.chars().skip(5).collect::<String>()))
    }

    /// `len(c)`
    pub fn len(&self) -> Result<usize> {
        match self.array.shape().first() {
            Some(&n) => Ok(n),
            None => bail!(Type, "len() of unsized object"),
        }
    }

    /// Is `len(c)` zero?
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// `c[index]`: a copy of that part, but a view if it has no axes.
    pub fn i(&self, index: impl IntoIndex) -> Result<Container> {
        part(self.array.i(index)?)
    }

    /// `c[index] = value`. The value is converted to the dtype of the array first.
    pub fn set_i(&self, index: impl IntoIndex, value: impl IntoArray) -> Result<()> {
        let dtype = Some(self.array.dtype().clone());
        let value = array_with(value, &ArrayOpts { dtype, copy: None, ..Default::default() })?;
        self.array.set_i(index, value)
    }

    /// `c.copy()`
    pub fn copy(&self) -> Result<Container> {
        self.array.copy().map(wrap)
    }

    /// `c.tobytes()`: the elements in C order.
    pub fn tobytes(&self) -> Result<Vec<u8>> {
        self.array.tobytes(Order::C)
    }

    /// `c.byteswap()`
    pub fn byteswap(&self) -> Result<Container> {
        self.array.byteswap(false).map(wrap)
    }

    /// `c.astype(typecode)`
    pub fn astype(&self, typecode: impl IntoDType) -> Result<Container> {
        self.array.astype(typecode).map(wrap)
    }

    /// `float(c)`, and in the same way `int`, `complex`, `hex` and `oct`.
    ///
    /// NumPy's code looks for the first element of an array without axes, so that this always
    /// fails. `c.array.item()` works.
    pub fn to_f64(&self) -> Result<f64> {
        if self.array.ndim() > 0 {
            bail!(Type, "only rank-0 arrays can be converted to Python scalars.");
        }
        self.array.i(0)?.item()
    }

    /// `abs(c)`
    pub fn abs(&self) -> Result<Container> {
        umath::absolute(&self.array).map(wrap)
    }
    /// `-c`
    pub fn try_neg(&self) -> Result<Container> {
        umath::negative(&self.array).map(wrap)
    }
    /// `~c`
    pub fn try_not(&self) -> Result<Container> {
        umath::invert(&self.array).map(wrap)
    }
    /// `+c`, which is a copy unless there are no axes.
    pub fn pos(&self) -> Result<Container> {
        part(self.array.clone())
    }

    /// `divmod(c, other)`, whose first part is `c / other` without rounding.
    pub fn divmod(&self, other: impl IntoArray) -> Result<(Container, Container)> {
        let other = adapting(other)?;
        let quotient = umath::divide(&self.array, &other)?;
        Ok((wrap(quotient), wrap(umath::remainder(&self.array, other)?)))
    }
    /// `divmod(other, c)`, see [`divmod`](Self::divmod).
    pub fn rdivmod(&self, other: impl IntoArray) -> Result<(Container, Container)> {
        let other = adapting(other)?;
        let quotient = umath::divide(&other, &self.array)?;
        Ok((wrap(quotient), wrap(umath::remainder(other, &self.array)?)))
    }

    fn apply(&self, ufunc: &UFunc, other: Operand) -> Result<Container> {
        ufunc.call([(&self.array).into(), other]).map(wrap)
    }
    fn apply_reflected(&self, ufunc: &UFunc, other: Operand) -> Result<Container> {
        ufunc.call([other, (&self.array).into()]).map(wrap)
    }
    fn apply_in_place(&self, ufunc: &UFunc, other: Operand) -> Result<()> {
        ufunc.call_into([(&self.array).into(), other], &self.array)
    }
}

macro_rules! methods {
    ($($method:ident $reflected:ident $in_place:ident:
        $UFUNC:ident $operand:ident $apply_reflected:ident $symbol:literal;)*)
    => {
        impl Container {$(
            #[doc = concat!("`c ", $symbol, " other`")]
            pub fn $method(&self, other: impl IntoArray) -> Result<Container> {
                self.apply(&ufuncs::$UFUNC, $operand(other)?)
            }
            #[doc = concat!("`other ", $symbol, " c`")]
            pub fn $reflected(&self, other: impl IntoArray) -> Result<Container> {
                self.$apply_reflected(&ufuncs::$UFUNC, $operand(other)?)
            }
            #[doc = concat!("`c ", $symbol, "= other`")]
            pub fn $in_place(&self, other: impl IntoArray) -> Result<()> {
                self.apply_in_place(&ufuncs::$UFUNC, adapting(other)?)
            }
        )*}
    };
}
// `c + other` and `other + c` are the same method in NumPy, and so for `*`.
methods! {
    try_add try_radd try_add_assign: ADD fixed apply "+";
    try_sub try_rsub try_sub_assign: SUBTRACT fixed apply_reflected "-";
    try_mul try_rmul try_mul_assign: MULTIPLY fixed apply "*";
    try_rem try_rrem try_rem_assign: REMAINDER adapting apply_reflected "%";
    pow rpow pow_assign: POWER fixed apply_reflected "**";
    try_shl try_rshl try_shl_assign: LEFT_SHIFT adapting apply_reflected "<<";
    try_shr try_rshr try_shr_assign: RIGHT_SHIFT adapting apply_reflected ">>";
    try_bitand try_rbitand try_bitand_assign: BITWISE_AND adapting apply_reflected "&";
    try_bitor try_rbitor try_bitor_assign: BITWISE_OR adapting apply_reflected "|";
    try_bitxor try_rbitxor try_bitxor_assign: BITWISE_XOR adapting apply_reflected "^";
}

macro_rules! comparisons {
    ($($method:ident $UFUNC:ident $symbol:literal;)*) => {
        impl Container {$(
            #[doc = concat!("Elementwise `c ", $symbol, " other`.")]
            pub fn $method(&self, other: impl IntoArray) -> Result<Container> {
                self.apply(&ufuncs::$UFUNC, adapting(other)?)
            }
        )*}
    };
}
comparisons! {
    lt LESS "<";
    le LESS_EQUAL "<=";
    eq EQUAL "==";
    ne NOT_EQUAL "!=";
    gt GREATER ">";
    ge GREATER_EQUAL ">=";
}

/// `repr(c)`, see [`Container::repr`]. Errors become part of the text.
impl fmt::Debug for Container {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.repr())
    }
}
/// `str(c)`, which is the same as `repr(c)`.
impl fmt::Display for Container {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.repr())
    }
}

#[track_caller]
fn must<T>(result: Result<T>) -> T {
    match result {
        Ok(v) => v,
        Err(e) => panic!("{e}"),
    }
}

macro_rules! operators {
    ($($Op:ident $op:ident $method:ident $reflected:ident,
       $OpAssign:ident $op_assign:ident $in_place:ident;)*) => {$(
        impl<R: IntoArray> $Op<R> for &Container {
            type Output = Container;
            #[track_caller]
            fn $op(self, rhs: R) -> Container {
                must(self.$method(rhs))
            }
        }
        impl<R: IntoArray> $Op<R> for Container {
            type Output = Container;
            #[track_caller]
            fn $op(self, rhs: R) -> Container {
                must(self.$method(rhs))
            }
        }
        impl<R: IntoArray> $OpAssign<R> for Container {
            #[track_caller]
            fn $op_assign(&mut self, rhs: R) {
                must(self.$in_place(rhs))
            }
        }
        operators!(@left $Op $op $reflected bool i64 f64 c64 c128);
    )*};
    (@left $Op:ident $op:ident $reflected:ident $($t:ty)*) => {$(
        impl $Op<&Container> for $t {
            type Output = Container;
            #[track_caller]
            fn $op(self, rhs: &Container) -> Container {
                must(rhs.$reflected(self))
            }
        }
        impl $Op<Container> for $t {
            type Output = Container;
            #[track_caller]
            fn $op(self, rhs: Container) -> Container {
                must(rhs.$reflected(self))
            }
        }
    )*};
}
operators! {
    Add add try_add try_radd, AddAssign add_assign try_add_assign;
    Sub sub try_sub try_rsub, SubAssign sub_assign try_sub_assign;
    Mul mul try_mul try_rmul, MulAssign mul_assign try_mul_assign;
    Rem rem try_rem try_rrem, RemAssign rem_assign try_rem_assign;
    Shl shl try_shl try_rshl, ShlAssign shl_assign try_shl_assign;
    Shr shr try_shr try_rshr, ShrAssign shr_assign try_shr_assign;
    BitAnd bitand try_bitand try_rbitand, BitAndAssign bitand_assign try_bitand_assign;
    BitOr bitor try_bitor try_rbitor, BitOrAssign bitor_assign try_bitor_assign;
    BitXor bitxor try_bitxor try_rbitxor, BitXorAssign bitxor_assign try_bitxor_assign;
}

macro_rules! unary {
    ($($Op:ident $op:ident $method:ident $($t:ty),*;)*) => {$($(
        impl $Op for $t {
            type Output = Container;
            #[track_caller]
            fn $op(self) -> Container {
                must(self.$method())
            }
        }
    )*)*};
}
unary! {
    Neg neg try_neg Container, &Container;
    Not not try_not Container, &Container;
}
