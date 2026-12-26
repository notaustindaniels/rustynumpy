//! Arguments of the string functions.

use crate::array::NdArray;
use crate::error::Result;
use crate::operand::{Operand, WeakScalar};
use crate::scalar::Scalar;

/// Argument of the functions of `np.strings` and `np.char`: a string or an array of them.
///
/// Text (`&str`) becomes an array of dtype `U`, bytes (`&[u8]`, `b"..."`) one of dtype `S`.
/// Arrays keep their dtype. Numbers are accepted too, because the functions look at the dtype
/// themselves and say what is wrong.
#[derive(Clone, Debug)]
pub struct StringArg {
    value: Operand,
    /// Without a dtype of its own: see [`StringArg::plain`].
    plain: bool,
}

impl StringArg {
    /// What Python code passes as `str`, `bytes` or a list, converted to an array.
    ///
    /// [`replace`](super::replace()) converts such arguments to the dtype of the strings it
    /// works on, whereas arrays are used as they are.
    pub fn plain(value: NdArray) -> StringArg {
        StringArg { value: Operand::Array(value), plain: true }
    }

    pub(crate) fn is_plain(&self) -> bool {
        self.plain
    }

    /// `np.asanyarray(argument)`
    pub(crate) fn array(&self) -> Result<NdArray> {
        self.value.to_array()
    }

    pub(crate) fn operand(self) -> Operand {
        self.value
    }
}

macro_rules! from_operand {
    ($($t:ty),*) => {$(
        impl From<$t> for StringArg {
            fn from(value: $t) -> StringArg {
                StringArg { value: value.into(), plain: false }
            }
        }
    )*};
}
from_operand!(NdArray, &NdArray, Scalar, &Scalar);

impl From<Operand> for StringArg {
    fn from(value: Operand) -> StringArg {
        let plain = matches!(value, Operand::Weak(_));
        StringArg { value, plain }
    }
}
impl From<&Operand> for StringArg {
    fn from(value: &Operand) -> StringArg {
        value.clone().into()
    }
}
impl From<WeakScalar> for StringArg {
    fn from(value: WeakScalar) -> StringArg {
        Operand::Weak(value).into()
    }
}
macro_rules! from_number {
    ($($t:ty),*) => {$(
        impl From<$t> for StringArg {
            fn from(value: $t) -> StringArg {
                StringArg { value: value.into(), plain: true }
            }
        }
    )*};
}
from_number!(bool, i32, i64, f64);

impl From<&StringArg> for StringArg {
    fn from(value: &StringArg) -> StringArg {
        value.clone()
    }
}
impl From<&str> for StringArg {
    fn from(value: &str) -> StringArg {
        StringArg { value: value.into(), plain: true }
    }
}
impl From<&String> for StringArg {
    fn from(value: &String) -> StringArg {
        value.as_str().into()
    }
}
impl From<String> for StringArg {
    fn from(value: String) -> StringArg {
        value.as_str().into()
    }
}
impl From<&[u8]> for StringArg {
    fn from(value: &[u8]) -> StringArg {
        StringArg { value: Scalar::Bytes(value.to_vec()).into(), plain: true }
    }
}
impl<const N: usize> From<&[u8; N]> for StringArg {
    fn from(value: &[u8; N]) -> StringArg {
        value.as_slice().into()
    }
}
