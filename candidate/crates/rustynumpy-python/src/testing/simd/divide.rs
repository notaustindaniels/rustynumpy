//! Division by a scalar uses an ordinary triple of vectors. Its contents
//! are observable in Python and divc accepts triples created independently.
//! Use wide products for the high half in the Granlund–Montgomery formulas
//! used by NumPy's common/simd/intdiv.h.

use super::{Call, Kind, Register};
use crate::prelude::*;
use Kind::*;
use pyo3::exceptions::{PyTypeError, PyZeroDivisionError};

const X86: bool = cfg!(target_arch = "x86_64");
const ARM: bool = cfg!(target_arch = "aarch64");

impl Kind {
    // SSE/AVX widen byte operands in pairs. Signed byte division
    // uses the full 16-bit algorithm, unsigned uses an 8-bit multiplier.
    fn parameter_kind(self) -> Self {
        match self {
            S8 if X86 => S16,
            U8 if X86 => U16,
            _ => self,
        }
    }
}

impl<'py> Call<'_, 'py> {
    fn parameters(&self, d: u64) -> PyResult<[Register; 3]> {
        if d == 0 {
            return Err(PyZeroDivisionError::new_err("integer division by zero"));
        }
        let k = self.kind;
        let param = k.parameter_kind();
        let broadcast = |x| Register::from_fn(self.target.width, param, |_| x);
        let shift = |x: u32| {
            if X86 {
                let mut r = Register::ZERO;
                r.set(param, 0, u64::from(x));
                r
            } else if ARM {
                broadcast(u64::from(x).wrapping_neg())
            } else {
                broadcast(u64::from(x))
            }
        };
        if ARM && k.bytes() == 8 {
            // NEON uses native scalar division for 64-bit lanes. Leave
            // unused parameters initialized even on machines where the
            // reference implementation leaves them unspecified.
            let neg = if k == S64 && d == u64::MAX {
                u64::MAX
            } else {
                0
            };
            return Ok([broadcast(d), broadcast(neg), Register::ZERO]);
        }
        if k.signed() {
            let divisor = k.sign_extend(d);
            let magnitude = divisor.unsigned_abs();
            let count = magnitude.saturating_sub(1).checked_ilog2().unwrap_or(0);
            let multiplier = if magnitude == 1 {
                1
            } else {
                (1u128 << (param.bits() + count)) / u128::from(magnitude) + 1
            };
            Ok([
                broadcast(multiplier as u64),
                shift(count),
                broadcast((divisor >> 63) as u64),
            ])
        } else {
            let log = 64 - (d - 1).leading_zeros();
            let delta = (1u128 << log) - u128::from(d);
            let multiplier = (delta << k.bits()) / u128::from(d) + 1;
            Ok([
                broadcast(multiplier as u64),
                shift(log.min(1)),
                shift(log.saturating_sub(1)),
            ])
        }
    }

    pub(super) fn divisor(&self) -> PyResult<Obj<'py>> {
        self.check(1)?;
        let [a, b, c] = self.parameters(self.kind.parse(&self.args[0])?)?;
        Ok(PyTuple::new(self.py, [self.wrap(a)?, self.wrap(b)?, self.wrap(c)?])?.into_any())
    }

    pub(super) fn divide_constant(&self) -> PyResult<Obj<'py>> {
        self.check(2)?;
        let k = self.kind;
        let values = self.read(0)?;
        let params = self.args[1]
            .cast::<PyTuple>()
            .ok()
            .filter(|args| args.len() == 3)
            .ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "a tuple of 3 vector type npyv_{} is required",
                    k.suffix()
                ))
            })?;
        let read = |i: usize| self.target.read(&params.as_slice()[i], k);
        let (m, shift, sign) = (read(0)?, read(1)?, read(2)?);
        if ARM && k.bytes() == 8 {
            if (0..self.lanes()).any(|i| m.get(k, i) == 0) {
                return Err(PyZeroDivisionError::new_err("integer division by zero"));
            }
            return self.wrap(self.make(|i| {
                let (a, d) = (values.get(k, i), m.get(k, i));
                if k.signed() {
                    (a as i64).wrapping_div(d as i64) as u64
                } else {
                    a / d
                }
            }));
        }
        let param = k.parameter_kind();
        let count = |r: Register, i: usize| {
            let n = if X86 {
                r.get(U64, 0)
            } else if ARM {
                k.sign_extend(r.get(k, i)).unsigned_abs()
            } else {
                r.get(k, i)
            };
            n.min(64) as u32
        };
        self.wrap(self.make(|i| {
            let j = if param == k { i } else { i / 2 };
            let a = values.get(k, i);
            let multiplier = m.get(param, j);
            if k.signed() {
                let x = i128::from(k.sign_extend(a));
                let factor = i128::from(param.sign_extend(multiplier));
                let high = (x * factor) >> param.bits();
                let q = ((x + high) >> count(shift, i)) + i128::from(x < 0);
                let mask = i128::from(param.sign_extend(sign.get(param, j)));
                ((q ^ mask) - mask) as u64
            } else {
                let x = u128::from(a);
                let high = (x * u128::from(multiplier & k.mask())) >> k.bits();
                ((high + ((x - high) >> count(shift, i))) >> count(sign, i)) as u64
            }
        }))
    }
}
