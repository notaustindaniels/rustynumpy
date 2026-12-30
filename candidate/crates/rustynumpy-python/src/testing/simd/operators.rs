//! Numeric comparisons, logical masks, shifts and width conversions.

use super::{Call, Kind, Op as O, Register};
use crate::prelude::*;
use Kind::*;
use rustynumpy_core::math::fpstatus;
use std::cmp::Ordering::{self, Equal, Greater, Less};

impl Kind {
    pub(super) fn is_mask(self) -> bool {
        matches!(self, B8 | B16 | B32 | B64)
    }

    pub(super) fn is_float(self) -> bool {
        matches!(self, F32 | F64)
    }

    pub(super) fn nan(self, bits: u64) -> bool {
        match self {
            F32 => (bits & 0x7fff_ffff) > 0x7f80_0000,
            F64 => (bits & 0x7fff_ffff_ffff_ffff) > 0x7ff0_0000_0000_0000,
            _ => false,
        }
    }

    pub(super) fn signaling(self, value: u64) -> bool {
        self.nan(value) && value & self.quiet_bit() == 0
    }

    pub(super) fn quiet_bit(self) -> u64 {
        if self == F32 { 1 << 22 } else { 1 << 51 }
    }

    // Preserve signed zero equality and handle unordered lanes without
    // raising an invalid flag for a *quiet* comparison.
    pub(super) fn compare(self, x: u64, y: u64) -> Option<Ordering> {
        if self.is_float() {
            if self.nan(x) || self.nan(y) {
                return None;
            }
            let sign = 1u64 << (self.bits() - 1);
            let key = |bits: u64| {
                let magnitude = (bits & (sign - 1)) as i64;
                if bits & sign != 0 {
                    -magnitude
                } else {
                    magnitude
                }
            };
            Some(key(x).cmp(&key(y)))
        } else if self.signed() {
            Some(self.sign_extend(x).cmp(&self.sign_extend(y)))
        } else {
            Some(x.cmp(&y))
        }
    }
}

impl<'py> Call<'_, 'py> {
    pub(super) fn compare(&self) -> PyResult<Obj<'py>> {
        self.check(if self.op == O::notnan { 1 } else { 2 })?;
        let k = self.kind;
        let a = self.read(0)?;
        let b = if self.op == O::notnan {
            a
        } else {
            self.read(1)?
        };
        let mut invalid = false;
        let out = self.make(|i| {
            let (x, y) = (a.get(k, i), b.get(k, i));
            let order = k.compare(x, y);
            if order.is_none() {
                invalid |= k.signaling(x)
                    || k.signaling(y)
                    || (self.target.width == 16
                        && matches!(self.op, O::cmplt | O::cmple | O::cmpgt | O::cmpge));
            }
            let value = match self.op {
                O::notnan | O::cmpeq => order == Some(Equal),
                O::cmpneq => order != Some(Equal),
                O::cmplt => order == Some(Less),
                O::cmple => matches!(order, Some(Less | Equal)),
                O::cmpgt => order == Some(Greater),
                O::cmpge => matches!(order, Some(Greater | Equal)),
                _ => unreachable!(),
            };
            if value { k.mask() } else { 0 }
        });
        if invalid {
            fpstatus::raise_invalid();
        }
        self.target.wrap(self.py, k.boolean(), out)
    }

    pub(super) fn logical(&self) -> PyResult<Obj<'py>> {
        self.check(if self.op == O::not { 1 } else { 2 })?;
        let mut a = self.read(0)?;
        let b = if self.op == O::not {
            Register::ZERO
        } else {
            self.read(1)?
        };
        for (x, y) in a.0.iter_mut().zip(b.0) {
            *x = match self.op {
                O::and => *x & y,
                O::or => *x | y,
                O::xor => *x ^ y,
                O::not => !*x,
                O::andc => *x & !y,
                O::orc => *x | !y,
                O::xnor => !(*x ^ y),
                _ => unreachable!(),
            };
        }
        self.wrap(a)
    }

    pub(super) fn test_bits(&self) -> PyResult<Obj<'py>> {
        self.check(1)?;
        let k = self.kind;
        let a = self.read(0)?;
        if self.op == O::tobits {
            // NEON adds a different power of two from each lane.
            // The x86 movemask family collects the high bits instead.
            let mut result = 0;
            for i in 0..self.lanes() {
                let bit = if cfg!(target_arch = "aarch64") {
                    (i % 8) as u32
                } else {
                    k.bits() - 1
                };
                result |= ((a.get(k, i) >> bit) & 1) << i;
            }
            return U64.scalar(self.py, result);
        }
        // NumPy compares all floating lanes with zero before reducing.
        // A signaling NaN raises invalid even if an earlier lane already
        // determines the result. The bit test below cannot raise it.
        if k.is_float() && (0..self.lanes()).any(|i| k.signaling(a.get(k, i))) {
            fpstatus::raise_invalid();
        }
        let all = self.op == O::all;
        let value = if cfg!(target_arch = "x86_64") && k.is_mask() {
            let bytes = &a.0[..self.target.width];
            if all {
                bytes.iter().all(|b| b & 0x80 != 0)
            } else {
                bytes.iter().any(|b| b & 0x80 != 0)
            }
        } else {
            let kind = if cfg!(target_arch = "aarch64") && k == B64 {
                B32
            } else {
                k
            };
            let magnitude = if k.is_float() {
                k.mask() >> 1
            } else {
                kind.mask()
            };
            let nonzero = |i| (a.get(kind, i) & magnitude) != 0;
            let mut indices = 0..self.target.width / kind.bytes();
            if all {
                indices.all(nonzero)
            } else {
                indices.any(nonzero)
            }
        };
        U8.scalar(self.py, u64::from(value))
    }

    pub(super) fn convert_mask(&self) -> PyResult<Obj<'py>> {
        self.check(1)?;
        let a = self.target.read(&self.args[0], self.source)?;
        let k = self.kind;
        if self.target.width == 64 && k.is_mask() {
            // AVX-512 stores one bit per lane. Convert back to the public
            // representation (zeroes or ones in every bit of a lane).
            return self.wrap(self.make(|i| (a.get(k, i) >> (k.bits() - 1)).wrapping_neg()));
        }
        self.wrap(a)
    }

    pub(super) fn select(&self) -> PyResult<Obj<'py>> {
        self.check(3)?;
        let k = self.kind;
        let mask = self.target.read(&self.args[0], k.boolean())?;
        self.wrap(self.blend(mask, self.read(1)?, self.read(2)?))
    }

    // A conversion to a mask can preserve arbitrary bits. SSE and AVX
    // blend on each byte's sign for integers, and on each lane's sign
    // for floats. NEON selects by bit. AVX-512 already expanded its
    // single mask bit to the whole lane in convert_mask().
    pub(super) fn blend(&self, mask: Register, mut a: Register, b: Register) -> Register {
        let k = self.kind;
        for i in 0..self.target.width {
            let bits = if cfg!(target_arch = "x86_64") {
                let j = if k.is_float() { i | (k.bytes() - 1) } else { i };
                (mask.0[j] >> 7).wrapping_neg()
            } else {
                mask.0[i]
            };
            a.0[i] = (a.0[i] & bits) | (b.0[i] & !bits);
        }
        a
    }

    pub(super) fn pack(&self) -> PyResult<Obj<'py>> {
        let k = self.source;
        self.check(k.bytes())?;
        let n = self.target.width / k.bytes();
        let mut packed = Register::ZERO;
        for (block, obj) in self.args.iter().enumerate() {
            let source = self.target.read(obj, k)?;
            for i in 0..n {
                let x = source.get(k, i);
                packed.0[block * n + i] = if cfg!(target_arch = "x86_64") {
                    k.sign_extend(x).clamp(-128, 127) as u8
                } else {
                    x as u8
                };
            }
        }
        self.wrap(packed)
    }

    pub(super) fn expand(&self) -> PyResult<Obj<'py>> {
        self.check(1)?;
        let a = self.target.read(&self.args[0], self.source)?;
        let half = |offset| self.make(|i| a.get(self.source, offset + i));
        self.pair(half(0), half(self.lanes()))
    }

    pub(super) fn shift(&self) -> PyResult<Obj<'py>> {
        self.check(2)?;
        let k = self.kind;
        let a = self.read(0)?;
        let count = U8.parse(&self.args[1])? as u8;
        let immediate = matches!(self.op, O::shli | O::shri);
        if immediate && !(1..k.bits()).contains(&u32::from(count)) {
            return self.wrap(Register::ZERO);
        }
        let right = matches!(self.op, O::shr | O::shri);
        let (right, n) = if !immediate && cfg!(target_arch = "aarch64") {
            let step = if right { count.wrapping_neg() } else { count } as i8;
            (step < 0, u32::from(step.unsigned_abs()))
        } else {
            (right, u32::from(count))
        };
        // Before AVX-512, NumPy emulates signed 64-bit shifts with
        // logical shifts. Counts beyond the lane width yield zero.
        if cfg!(target_arch = "x86_64") && self.target.width < 64 && k == S64 && n >= 64 {
            return self.wrap(Register::ZERO);
        }
        self.wrap(self.make(|i| {
            let x = a.get(k, i);
            if right && k.signed() {
                (k.sign_extend(x) >> n.min(k.bits() - 1)) as u64
            } else if n >= k.bits() {
                0
            } else if right {
                x >> n
            } else {
                x << n
            }
        }))
    }
}
