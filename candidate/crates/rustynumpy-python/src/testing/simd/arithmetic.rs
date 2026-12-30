//! Conditional arithmetic, horizontal operations and floating-point
//! intrinsics. Keep f32 operations at their actual lane precision.

use super::{Call, Kind, Op as O, Register};
use crate::prelude::*;
use Kind::*;
use rustynumpy_core::math::fpstatus;
use std::cmp::Ordering::{Equal, Greater, Less};

impl Kind {
    fn one(self) -> u64 {
        match self {
            F32 => u64::from(1.0f32.to_bits()),
            F64 => 1.0f64.to_bits(),
            _ => 1,
        }
    }

    fn round_integer(self, x: u64) -> u64 {
        let value = match self {
            F32 => f64::from(f32::from_bits(x as u32)),
            F64 => f64::from_bits(x),
            _ => unreachable!(),
        }
        .round_ties_even();
        if cfg!(target_arch = "aarch64") && self == F64 {
            // NEON first rounds to signed 64 bits and then narrows,
            // dropping the high half without saturating a second time.
            let min = i64::MIN as f64;
            if !(min..-min).contains(&value) {
                fpstatus::raise_invalid();
            }
            return value as i64 as u64;
        }
        if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&value) {
            fpstatus::raise_invalid();
            if cfg!(target_arch = "x86_64") {
                return i32::MIN as u64;
            }
        }
        // FCVTNS on Arm saturates, mapping NaNs to zero.
        value as i32 as u64
    }
}

impl<'py> Call<'_, 'py> {
    pub(super) fn conditional(&self) -> PyResult<Obj<'py>> {
        self.check(if self.op == O::ifdivz { 3 } else { 4 })?;
        let k = self.kind;
        let test = self.target.read(&self.args[0], k.boolean())?;
        let (mut a, mut b) = (self.read(1)?, self.read(2)?);
        let other = if self.op == O::ifdivz {
            Register::ZERO
        } else {
            self.read(3)?
        };
        let op = match self.op {
            O::ifadd => O::add,
            O::ifsub => O::sub,
            _ => O::div,
        };
        // AVX-512 masks the actual instruction. NumPy's other targets
        // compute add/sub before selecting, and replace only the divisor
        // for inactive division lanes. This affects the exception flags.
        if self.target.width == 64 || op == O::div {
            for i in 0..self.lanes() {
                if test.get(k, i) == 0 {
                    if self.target.width == 64 {
                        a.set(k, i, 0);
                    }
                    b.set(k, i, k.one());
                }
            }
        }
        let value = self.target.arithmetic(op, k, a, b);
        self.wrap(self.make(|i| {
            let mask = test.get(k, i);
            (value.get(k, i) & mask) | (other.get(k, i) & !mask)
        }))
    }

    pub(super) fn fused(&self) -> PyResult<Obj<'py>> {
        self.check(3)?;
        let k = self.kind;
        self.wrap(
            self.target
                .multiply_add(self.op, k, self.read(0)?, self.read(1)?, self.read(2)?),
        )
    }

    pub(super) fn unary(&self) -> PyResult<Obj<'py>> {
        self.check(1)?;
        let k = self.kind;
        let a = self.read(0)?;
        if self.op == O::square {
            return self.wrap(self.target.arithmetic(O::mul, k, a, a));
        }
        if self.op == O::recip {
            let one = self.make(|_| k.one());
            return self.wrap(self.target.arithmetic(O::div, k, one, a));
        }
        macro_rules! map {
            ($value:expr) => {{
                let x = $value;
                match self.op {
                    O::abs => x.abs(),
                    O::sqrt => x.sqrt(),
                    O::ceil => x.ceil(),
                    O::floor => x.floor(),
                    O::rint => x.round_ties_even(),
                    O::trunc => x.trunc(),
                    _ => unreachable!(),
                }
                .to_bits()
            }};
        }
        self.wrap(self.make(|i| {
            let x = a.get(k, i);
            // Some scalar rounding functions copy a signaling NaN without
            // raising invalid. Vector rounding and sqrt quiet the input.
            // The absolute value only clears its sign bit.
            if self.op != O::abs && k.signaling(x) {
                fpstatus::raise_invalid();
                return x | k.quiet_bit();
            }
            if k == F32 {
                u64::from(map!(f32::from_bits(x as u32)))
            } else {
                map!(f64::from_bits(x))
            }
        }))
    }

    pub(super) fn round_int(&self) -> PyResult<Obj<'py>> {
        let src = self.source;
        self.check(if src == F32 { 1 } else { 2 })?;
        let mut result = Register::ZERO;
        let n = self.target.width / src.bytes();
        for (block, input) in self.args.iter().enumerate() {
            let values = self.target.read(input, src)?;
            for i in 0..n {
                result.set(S32, block * n + i, src.round_integer(values.get(src, i)));
            }
        }
        self.wrap(result)
    }

    fn reduce(&self, mut a: Register, adjacent: bool, pair: impl Fn(u64, u64) -> u64) -> u64 {
        let k = self.kind;
        let mut n = self.lanes();
        while n > 1 {
            n /= 2;
            let high_first = self.target.width == 64
                && match self.op {
                    O::sum => n > 1,
                    _ => n * k.bytes() >= 16,
                };
            for i in 0..n {
                // Preserve the reduction tree and the operand order at
                // each node. Both are observable with distinct NaNs.
                let (x, y) = if adjacent {
                    if cfg!(windows) && self.target.width == 32 && n == 1 {
                        // MSVC combines the upper AVX half with the lower one.
                        (1, 0)
                    } else {
                        (2 * i, 2 * i + 1)
                    }
                } else if high_first {
                    (i + n, i)
                } else {
                    (i, i + n)
                };
                a.set(k, i, pair(a.get(k, x), a.get(k, y)));
            }
        }
        a.get(k, 0)
    }

    pub(super) fn sum(&self) -> PyResult<Obj<'py>> {
        self.check(1)?;
        let k = self.kind;
        let a = self.read(0)?;
        if self.op == O::sumup {
            let wide = if k == U8 { U16 } else { U32 };
            let sum = (0..self.lanes()).map(|i| a.get(k, i)).sum::<u64>();
            return wide.scalar(self.py, sum);
        }
        // SSE3/AVX2 and NEON sum adjacent lanes first. The AVX-512
        // reduction starts by adding the two halves of the register.
        let value = self.reduce(a, self.target.width != 64, |x, y| {
            if k.nan(x) && k.nan(y) {
                if k.signaling(x) || k.signaling(y) {
                    fpstatus::raise_invalid();
                }
                let first = if cfg!(target_arch = "aarch64") && !k.signaling(x) && k.signaling(y) {
                    y
                } else {
                    x
                };
                return first | k.quiet_bit();
            }
            match k {
                F32 => u64::from((f32::from_bits(x as u32) + f32::from_bits(y as u32)).to_bits()),
                F64 => (f64::from_bits(x) + f64::from_bits(y)).to_bits(),
                _ => x.wrapping_add(y),
            }
        });
        k.scalar(self.py, value)
    }

    pub(super) fn extrema(&self) -> PyResult<Obj<'py>> {
        let reduction = matches!(
            self.op,
            O::reduce_min
                | O::reduce_max
                | O::reduce_minp
                | O::reduce_maxp
                | O::reduce_minn
                | O::reduce_maxn
        );
        self.check(if reduction { 1 } else { 2 })?;
        let k = self.kind;
        let min = matches!(
            self.op,
            O::min | O::minn | O::minp | O::reduce_min | O::reduce_minn | O::reduce_minp
        );
        let prefer_number = matches!(self.op, O::minp | O::maxp | O::reduce_minp | O::reduce_maxp);
        let propagate = matches!(self.op, O::minn | O::maxn | O::reduce_minn | O::reduce_maxn);
        let choose = |x: u64, y: u64| {
            match k.compare(x, y) {
                Some(Less) if min => x,
                Some(Greater) if !min => x,
                Some(Equal) if cfg!(target_arch = "aarch64") && k.is_float() => {
                    // fmin/fmax prefer -0/+0 respectively.
                    if min { x | y } else { x & y }
                }
                Some(_) => y,
                None => {
                    // In AVX-512 the p/n variants mask off the MIN/MAX
                    // instruction when the second/first operand is NaN.
                    let masked = self.target.width == 64
                        && !reduction
                        && ((prefer_number && k.nan(y)) || (propagate && k.nan(x)));
                    let invalid = if masked {
                        // Only the operand used for the mask is examined.
                        k.signaling(if prefer_number { y } else { x })
                    } else {
                        k.signaling(x)
                            || k.signaling(y)
                            || (cfg!(target_arch = "x86_64")
                                && !(reduction && (prefer_number || propagate)))
                    };
                    if invalid {
                        fpstatus::raise_invalid();
                    }
                    if cfg!(target_arch = "aarch64") && (k.signaling(x) || k.signaling(y)) {
                        // Arm gives a signaling input precedence over a
                        // quiet NaN and even over a number in FMINNM.
                        (if k.signaling(x) { x } else { y }) | k.quiet_bit()
                    } else if prefer_number && k.nan(x) != k.nan(y) {
                        if k.nan(x) { y } else { x }
                    } else if propagate || prefer_number || cfg!(target_arch = "aarch64") {
                        // The x86 mask selects the original lane bits.
                        if k.nan(x) { x } else { y }
                    } else {
                        // x86 MAX/MIN return the second operand for unordered lanes.
                        y
                    }
                }
            }
        };
        let a = self.read(0)?;
        if reduction {
            let mut value = self.reduce(a, cfg!(target_arch = "aarch64"), choose);
            if cfg!(target_arch = "x86_64") && k.nan(value) {
                // The x86 NaN-propagating reductions return the canonical
                // NaN. The all-NaN number-preferring case returns lane zero.
                if propagate {
                    value = if k == F32 {
                        u64::from(f32::NAN.to_bits())
                    } else {
                        f64::NAN.to_bits()
                    };
                } else if prefer_number {
                    value = a.get(k, 0);
                }
            }
            k.scalar(self.py, value)
        } else {
            let b = self.read(1)?;
            self.wrap(self.make(|i| choose(a.get(k, i), b.get(k, i))))
        }
    }
}
