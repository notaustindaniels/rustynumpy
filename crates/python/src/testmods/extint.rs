//! `extint_*`: integers with 128 bits and a sign (`_core/src/common/npy_extint128.h`).
//!
//! The core crates use `i128` and `u128` where NumPy has its own type, which keeps the sign apart
//! from the magnitude. The functions do that too, as a zero can be negative in their arguments.

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt};

use crate::parse_tuple;
use crate::runtime::args::{long_long, number, required};
use crate::runtime::{Method, Object};

/// `npy_extint128_t`
#[derive(Clone, Copy, PartialEq, Debug)]
struct Wide {
    negative: bool,
    magnitude: u128,
}

impl Wide {
    /// `mul_64_64`
    fn product(a: i64, b: i64) -> Wide {
        let magnitude = u128::from(a.unsigned_abs()) * u128::from(b.unsigned_abs());
        Wide { negative: (a < 0) != (b < 0), magnitude }
    }

    /// `to_64`; `None` if it does not fit.
    fn narrow(self) -> Option<i64> {
        let magnitude = i128::try_from(self.magnitude).ok()?;
        i64::try_from(if self.negative { -magnitude } else { magnitude }).ok()
    }

    /// `add_128`; `None` if the magnitude has more than 128 bits.
    fn add(self, other: Wide) -> Option<Wide> {
        let Wide { negative, magnitude } = self;
        if negative == other.negative {
            return Some(Wide { negative, magnitude: magnitude.checked_add(other.magnitude)? });
        }
        Some(match magnitude.checked_sub(other.magnitude) {
            Some(magnitude) => Wide { negative, magnitude },
            None => Wide { magnitude: other.magnitude - magnitude, ..other },
        })
    }

    fn negate(self) -> Wide {
        Wide { negative: !self.negative, ..self }
    }

    /// `gt_128`
    fn is_greater(self, other: Wide) -> bool {
        match (self.negative, other.negative) {
            (false, false) => self.magnitude > other.magnitude,
            (true, true) => self.magnitude < other.magnitude,
            (false, true) => self.magnitude != 0 || other.magnitude != 0,
            (true, false) => false,
        }
    }

    /// `divmod_128_64`: rounds toward zero, and the remainder has the sign of the dividend.
    fn div_rem(self, divisor: i64) -> (Wide, i64) {
        let divisor = u128::from(divisor.unsigned_abs());
        let rest = (self.magnitude % divisor) as i64;
        let quotient = Wide { magnitude: self.magnitude / divisor, ..self };
        (quotient, if self.negative { -rest } else { rest })
    }

    /// The quotient rounded away from zero if there is a remainder and `away` says so.
    fn div_rounded(self, divisor: i64, away: bool) -> Wide {
        let (quotient, rest) = self.div_rem(divisor);
        // Cannot overflow: a quotient with a remainder is not the largest number.
        let up = u128::from(away && rest != 0);
        Wide { magnitude: quotient.magnitude + up, ..quotient }
    }

    /// `int128_from_pylong`. `False` stands for a negative zero.
    fn from_python(object: &Object<'_>) -> PyResult<Wide> {
        let py = object.py();
        let is_bool = object.is_instance_of::<PyBool>();
        let number = py.get_type::<PyInt>().call1((object,))?;
        let negative = number.lt(0)?;
        let number = if negative { number.neg()? } else { number };
        let magnitude = number.extract::<u128>().map_err(|_| overflow())?;
        Ok(Wide { negative: negative || (is_bool && magnitude == 0), magnitude })
    }

    /// `pylong_from_int128`
    fn to_python(self, py: Python<'_>) -> PyResult<Object<'_>> {
        let number = self.magnitude.into_pyobject(py)?.into_any();
        if self.negative { number.neg() } else { Ok(number) }
    }
}

fn overflow() -> PyErr {
    PyOverflowError::new_err("")
}

fn wide_or_overflow<'py>(py: Python<'py>, value: Option<Wide>) -> PyResult<Object<'py>> {
    value.ok_or_else(overflow)?.to_python(py)
}

/// `extint_safe_binop(a, b, op)`
pub const SAFE_BINOP: Method = Method::varargs(c"extint_safe_binop", |slf, args| {
    parse_tuple!(args, c"LLi", a: long_long(0), b: long_long(0), op: number(0i32));
    let result = match op {
        1 => a.checked_add(b),
        2 => a.checked_sub(b),
        3 => a.checked_mul(b),
        _ => return Err(PyValueError::new_err("invalid op")),
    };
    Ok(result.ok_or_else(overflow)?.into_pyobject(slf.py())?.into_any())
});

pub const TO_128: Method = Method::varargs(c"extint_to_128", |slf, args| {
    parse_tuple!(args, c"L", a: long_long(0));
    Wide { negative: a < 0, magnitude: a.unsigned_abs().into() }.to_python(slf.py())
});

pub const TO_64: Method = Method::varargs(c"extint_to_64", |slf, args| {
    parse_tuple!(args, c"O", a: required());
    let narrow = Wide::from_python(&a)?.narrow().ok_or_else(overflow)?;
    Ok(narrow.into_pyobject(slf.py())?.into_any())
});

pub const MUL_64_64: Method = Method::varargs(c"extint_mul_64_64", |slf, args| {
    parse_tuple!(args, c"LL", a: long_long(0), b: long_long(0));
    Wide::product(a, b).to_python(slf.py())
});

fn pair(args: &Object<'_>) -> PyResult<(Wide, Wide)> {
    parse_tuple!(args, c"OO", a: required(), b: required());
    Ok((Wide::from_python(&a)?, Wide::from_python(&b)?))
}

pub const ADD_128: Method = Method::varargs(c"extint_add_128", |slf, args| {
    let (a, b) = pair(args)?;
    wide_or_overflow(slf.py(), a.add(b))
});

pub const SUB_128: Method = Method::varargs(c"extint_sub_128", |slf, args| {
    let (a, b) = pair(args)?;
    wide_or_overflow(slf.py(), a.add(b.negate()))
});

pub const GT_128: Method = Method::varargs(c"extint_gt_128", |slf, args| {
    let (a, b) = pair(args)?;
    Ok(PyBool::new(slf.py(), a.is_greater(b)).to_owned().into_any())
});

fn single<'py>(args: &Object<'py>, change: impl Fn(Wide) -> Wide) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O", a: required());
    change(Wide::from_python(&a)?).to_python(args.py())
}

pub const NEG_128: Method =
    Method::varargs(c"extint_neg_128", |_, args| single(args, Wide::negate));
pub const SHL_128: Method = Method::varargs(c"extint_shl_128", |_, args| {
    single(args, |a| Wide { magnitude: a.magnitude << 1, ..a })
});
pub const SHR_128: Method = Method::varargs(c"extint_shr_128", |_, args| {
    single(args, |a| Wide { magnitude: a.magnitude >> 1, ..a })
});

fn dividend(args: &Object<'_>) -> PyResult<(Wide, i64)> {
    parse_tuple!(args, c"OL", a: required(), b: long_long(0));
    if b <= 0 {
        return Err(PyValueError::new_err(""));
    }
    Ok((Wide::from_python(&a)?, b))
}

pub const DIVMOD_128_64: Method = Method::varargs(c"extint_divmod_128_64", |slf, args| {
    let (a, b) = dividend(args)?;
    let (quotient, rest) = a.div_rem(b);
    Ok((quotient.to_python(slf.py())?, rest).into_pyobject(slf.py())?.into_any())
});

pub const FLOORDIV_128_64: Method = Method::varargs(c"extint_floordiv_128_64", |slf, args| {
    let (a, b) = dividend(args)?;
    a.div_rounded(b, a.negative).to_python(slf.py())
});

pub const CEILDIV_128_64: Method = Method::varargs(c"extint_ceildiv_128_64", |slf, args| {
    let (a, b) = dividend(args)?;
    a.div_rounded(b, !a.negative).to_python(slf.py())
});
