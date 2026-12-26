//! `np.base_repr` and `np.binary_repr` (`_core/numeric.py`).

use num_traits::Signed;

use crate::error::Result;
use crate::pyint::PyInt;
use crate::{bail, err};

/// Options of [`base_repr_with`].
#[derive(Clone, Debug)]
pub struct BaseReprOpts {
    /// From 2 to 36.
    pub base: i64,
    /// So many zeros are put in front of the digits. None if it is negative.
    pub padding: i64,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for BaseReprOpts {
    fn default() -> Self {
        BaseReprOpts { base: 2, padding: 0, __more: () }
    }
}

/// Digits of an integer in the given base, with a minus sign in front of negative ones:
/// `np.base_repr(number, base)`.
///
/// ```
/// use rustynumpy_core::raw::base_repr;
/// assert_eq!(base_repr(-255, 16)?, "-FF");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn base_repr(number: impl Into<PyInt>, base: i64) -> Result<String> {
    base_repr_with(number, &BaseReprOpts { base, ..Default::default() })
}

/// `np.base_repr(number, base, padding)`
pub fn base_repr_with(number: impl Into<PyInt>, opts: &BaseReprOpts) -> Result<String> {
    if opts.base > 36 {
        bail!(Value, "Bases greater than 36 not handled in base_repr.");
    }
    if opts.base < 2 {
        bail!(Value, "Bases less than 2 not handled in base_repr.");
    }
    let number = number.into();
    let mut digits = if number.is_zero() {
        String::new()
    } else {
        number.to_bigint().magnitude().to_str_radix(opts.base as u32)
    };
    digits.make_ascii_uppercase();
    if digits.is_empty() && opts.padding == 0 {
        digits.push('0');
    }
    let sign = if number.is_negative() { "-" } else { "" };
    padded(sign, '0', usize::try_from(opts.padding).unwrap_or(0), &digits)
}

/// Bits of an integer: `np.binary_repr(num, width)`.
///
/// Negative numbers have a minus sign, but are written in two's complement if there is a
/// `width`. It is an error if the bits need more room than `width`.
///
/// ```
/// use rustynumpy_core::raw::binary_repr;
/// assert_eq!(binary_repr(3, 5)?, "00011");
/// assert_eq!(binary_repr(-3, None)?, "-11");
/// assert_eq!(binary_repr(-3, 5)?, "11101");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn binary_repr(num: impl Into<PyInt>, width: impl Into<Option<i64>>) -> Result<String> {
    let (num, width) = (num.into(), width.into());
    if num.is_zero() {
        let count = width.filter(|&w| w != 0).unwrap_or(1);
        return padded("", '0', usize::try_from(count).unwrap_or(0), "");
    }
    let value = num.to_bigint();
    let Some(width) = width else {
        let sign = if num.is_negative() { "-" } else { "" };
        return Ok(format!("{sign}{}", value.magnitude().to_str_radix(2)));
    };
    let (bits, fill) = if num.is_negative() {
        // One bit more than the number, except for powers of two: -4 is 100.
        let bits = value.magnitude().bits();
        let power = value.magnitude().trailing_zeros() == Some(bits - 1);
        let len = if power { bits } else { bits + 1 };
        let complement = (num_bigint::BigInt::from(1) << len) + &value;
        debug_assert!(complement.is_positive());
        (complement.to_str_radix(2), '1')
    } else {
        (value.to_str_radix(2), '0')
    };
    let missing = i128::from(width) - bits.len() as i128;
    if missing < 0 {
        bail!(Value, "Insufficient bit width={width} provided for binwidth={}", bits.len());
    }
    padded("", fill, missing as usize, &bits)
}

/// `sign`, `count` times `fill` and `digits`, or a `MemoryError`.
fn padded(sign: &str, fill: char, count: usize, digits: &str) -> Result<String> {
    let mut out = String::new();
    count
        .checked_add(sign.len() + digits.len())
        .and_then(|len| out.try_reserve_exact(len).ok())
        .ok_or_else(|| err!(Memory, ""))?;
    out.push_str(sign);
    out.extend(std::iter::repeat_n(fill, count));
    out.push_str(digits);
    Ok(out)
}
