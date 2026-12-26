//! Integers in other number systems (`numpy/_core/numeric.py`).

use crate::args::{IntoInteger, Number, Operand, options::options};
use crate::error::Result;
use crate::{ArrayLike, Kind};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

/// `operator.index(number)`
fn integer_of(number: &impl ArrayLike) -> engine::Result<i128> {
    let array = match number.operand() {
        Operand::Number(Number::Int(number)) => return Ok(number),
        operand => operand.into_view(),
    };
    match array.dtype().kind() {
        Kind::Bool | Kind::SignedInteger if array.ndim() == 0 => {
            array.only_item::<i64>().map(i128::from)
        }
        Kind::UnsignedInteger if array.ndim() == 0 => array.only_item::<u64>().map(i128::from),
        Kind::Float if array.ndim() == 0 => Err(Error::type_(
            "'float' object cannot be interpreted as an integer",
        )),
        _ => Err(Error::type_(
            "only integer scalar arrays can be converted to a scalar index",
        )),
    }
}

options! {
    /// Options of [`np::base_repr`](crate::base_repr). The base can also be given directly.
    BaseRepr from integer(base) {
        /// `base=`: how many different digits there are, from 2 to 36.
        base: integer = 2;
        /// `padding=`: how many zeros are put in front.
        padding: integer;
    }
}

/// `np.base_repr(number, base, padding)`: the digits of an integer in a number system, the binary one
/// if there is no other base.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::base_repr(5, ())?, "101");
/// assert_eq!(np::base_repr(-255, 16)?, "-FF");
/// assert_eq!(np::base_repr(6, np::BaseRepr::new().base(5).padding(3))?, "00011");
/// # Ok::<(), np::Error>(())
/// ```
///
/// Unlike in NumPy, floats are refused instead of being truncated.
///
/// # Errors
/// If this is no integer, or there are not enough letters for the base.
#[track_caller]
pub fn base_repr(number: impl ArrayLike, options: impl Into<BaseRepr>) -> Result<String> {
    const DIGITS: &[u8; 36] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let BaseRepr { base, padding } = options.into();
    if base > 36 {
        return Err(Error::value(
            "Bases greater than 36 not handled in base_repr.",
        ))?;
    }
    if base < 2 {
        return Err(Error::value("Bases less than 2 not handled in base_repr."))?;
    }
    let number = integer_of(&number)?;
    let (mut rest, base) = (number.unsigned_abs(), base as u128);
    let mut reversed = Vec::new();
    while rest > 0 {
        reversed.push(DIGITS[(rest % base) as usize]);
        rest /= base;
    }
    reversed.resize(reversed.len() + padding.max(0) as usize, b'0');
    if number < 0 {
        reversed.push(b'-');
    }
    if reversed.is_empty() {
        reversed.push(b'0');
    }
    Ok(reversed.into_iter().rev().map(char::from).collect())
}

/// `np.binary_repr(num, width)`: the binary digits of an integer. With a width, zeros are put in front,
/// and negative numbers are the two's complement with this number of bits. Without one (`()`), these
/// have a minus sign.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::binary_repr(3, 4)?, "0011");
/// assert_eq!(np::binary_repr(-3, 4)?, "1101");
/// assert_eq!(np::binary_repr(-3, ())?, "-11");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is no integer, or the width is not enough.
#[track_caller]
pub fn binary_repr(num: impl ArrayLike, width: impl IntoInteger) -> Result<String> {
    let num = integer_of(&num)?;
    let Some(width) = width.into_integer() else {
        return Ok(match num < 0 {
            true => format!("-{:b}", num.unsigned_abs()),
            false => format!("{num:b}"),
        });
    };
    let columns = width.max(0) as usize;
    let (digits, fill) = match num {
        0 if width == 0 => return Ok("0".to_owned()),
        0 => (String::new(), '0'),
        1.. => (format!("{num:b}"), '0'),
        // As many bits as necessary, the first of which is the sign.
        _ => {
            let bits = i128::BITS - (!num).leading_zeros() + 1;
            (format!("{:b}", num & ((1 << bits) - 1)), '1')
        }
    };
    if digits.len() as isize > width && num != 0 {
        return Err(Error::value(format!(
            "Insufficient bit width={width} provided for binwidth={}",
            digits.len()
        )))?;
    }
    let missing = columns.saturating_sub(digits.len());
    Ok(fill.to_string().repeat(missing) + &digits)
}
