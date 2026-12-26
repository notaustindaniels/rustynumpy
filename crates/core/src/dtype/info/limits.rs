//! `np.finfo` and `np.iinfo` (`_core/getlimits.py`, `*_get_constant` of `arraytypes.c.src`).

use std::fmt;

use crate::bail;
use crate::dtype::{DType, IntoDType, TypeNum};
use crate::element::f16;
use crate::error::Result;

/// Limits of a floating point type (`np.finfo`).
///
/// The numbers are given as `f64`, which holds the values of all types exactly. In NumPy the
/// floating point ones are scalars of the described type. `Display` is Python's `str`, `Debug`
/// is `repr`.
#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub struct FInfo {
    /// The described type in native byte order. For complex types this is the type of the
    /// real part.
    pub dtype: DType,
    /// Size of the type in bits.
    pub bits: u32,
    /// Distance from 1 to the next larger number.
    pub eps: f64,
    /// Distance from 1 to the next smaller number.
    pub epsneg: f64,
    /// Exponent of `eps`.
    pub machep: i32,
    /// Exponent of `epsneg`.
    pub negep: i32,
    /// Largest finite number.
    pub max: f64,
    /// Smallest finite number, `-max`.
    pub min: f64,
    /// Smallest power of two that overflows.
    pub maxexp: i32,
    /// Exponent of `smallest_normal`.
    pub minexp: i32,
    /// Number of exponent bits.
    pub nexp: i32,
    /// Number of exponent bits, computed from the exponents of normal numbers.
    pub iexp: i32,
    /// Number of stored mantissa bits.
    pub nmant: i32,
    /// Number of decimal digits that survive a round trip.
    pub precision: i32,
    /// `10 ** -precision`, rounded to the type.
    pub resolution: f64,
    /// Smallest positive number with full precision.
    pub smallest_normal: f64,
    /// Another name of `smallest_normal`.
    pub tiny: f64,
    /// Smallest positive number.
    pub smallest_subnormal: f64,
    text: &'static Text,
}

/// The numbers as `str` shows scalars of the type.
#[derive(PartialEq)]
struct Text {
    resolution: &'static str,
    eps: &'static str,
    epsneg: &'static str,
    normal: &'static str,
    subnormal: &'static str,
    max: &'static str,
    /// `max` in the `repr` of `finfo`.
    repr_max: &'static str,
}

const HALF: Text = Text {
    resolution: "0.001",
    eps: "0.000977",
    epsneg: "0.0004883",
    normal: "6.104e-05",
    subnormal: "6e-08",
    max: "6.55e+04",
    repr_max: "6.55040e+04",
};
const SINGLE: Text = Text {
    resolution: "1e-06",
    eps: "1.1920929e-07",
    epsneg: "5.9604645e-08",
    normal: "1.1754944e-38",
    subnormal: "1e-45",
    max: "3.4028235e+38",
    repr_max: "3.4028235e+38",
};
const DOUBLE: Text = Text {
    resolution: "1e-15",
    eps: "2.220446049250313e-16",
    epsneg: "1.1102230246251565e-16",
    normal: "2.2250738585072014e-308",
    subnormal: "5e-324",
    max: "1.7976931348623157e+308",
    repr_max: "1.7976931348623157e+308",
};

impl FInfo {
    fn new(dtype: DType) -> FInfo {
        // Stored mantissa bits, smallest and largest exponent, decimal digits.
        let (nmant, minexp, maxexp, precision, text) = match dtype.num() {
            TypeNum::Half => (10, -14, 16, 3, &HALF),
            TypeNum::Float => (23, -126, 128, 6, &SINGLE),
            _ => (52, -1022, 1024, 15, &DOUBLE),
        };
        let eps = exp2(-nmant);
        let max = (2.0 - eps) * exp2(maxexp - 1);
        FInfo {
            bits: 8 * dtype.itemsize() as u32,
            eps,
            epsneg: eps / 2.0,
            machep: -nmant,
            negep: -nmant - 1,
            max,
            min: -max,
            maxexp,
            minexp,
            nexp: bits_for(maxexp - minexp + 2),
            iexp: bits_for(maxexp - minexp),
            nmant,
            precision,
            resolution: match dtype.num() {
                TypeNum::Half => f16::from_f64(1e-3).to_f64(),
                TypeNum::Float => f64::from(1e-6f32),
                _ => 1e-15,
            },
            smallest_normal: exp2(minexp),
            tiny: exp2(minexp),
            smallest_subnormal: exp2(minexp - nmant),
            text,
            dtype,
        }
    }
}

/// `2 ** n` for normal and subnormal results.
fn exp2(n: i32) -> f64 {
    if n >= -1022 {
        f64::from_bits(((n + 1023) as u64) << 52)
    } else {
        f64::from_bits(1 << (n + 1074))
    }
}

/// `ceil(log2(n))`
fn bits_for(n: i32) -> i32 {
    (32 - (n - 1).leading_zeros()) as i32
}

/// Limits of a floating point or complex dtype (`np.finfo`).
///
/// `longdouble` has the limits of `double`. Other dtypes are a `ValueError`.
pub fn finfo(dtype: impl IntoDType) -> Result<FInfo> {
    let dtype = dtype.into_dtype()?.canonical()?;
    let num = dtype.num().real_part();
    if !num.is_float() {
        bail!(Value, "data type {dtype:?} not compatible with finfo");
    }
    Ok(FInfo::new(DType::builtin(num)))
}

impl fmt::Display for FInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const LINE: &str = "---------------------------------------------------------------";
        let Text { resolution, eps, epsneg, normal, subnormal, max, .. } = self.text;
        writeln!(f, "Machine parameters for {}", self.dtype)?;
        writeln!(f, "{LINE}")?;
        writeln!(f, "precision = {}   resolution = {resolution}", self.precision)?;
        writeln!(f, "machep = {}   eps =        {eps}", self.machep)?;
        writeln!(f, "negep =  {}   epsneg =     {epsneg}", self.negep)?;
        writeln!(f, "minexp = {}   tiny =       {normal}", self.minexp)?;
        writeln!(f, "maxexp = {}   max =        {max}", self.maxexp)?;
        writeln!(f, "nexp =   {}   min =        -max", self.nexp)?;
        writeln!(f, "smallest_normal = {normal}   smallest_subnormal = {subnormal}")?;
        writeln!(f, "{LINE}")
    }
}

impl fmt::Debug for FInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Text { resolution, repr_max, .. } = self.text;
        write!(
            f,
            "finfo(resolution={resolution}, min=-{repr_max}, max={repr_max}, dtype={})",
            self.dtype
        )
    }
}

/// Limits of an integer type (`np.iinfo`). `Display` is Python's `str`, `Debug` is `repr`.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct IInfo {
    /// The dtype as it was given, in any byte order.
    pub dtype: DType,
    /// `i` or `u`
    pub kind: char,
    /// Size of the type in bits.
    pub bits: u32,
    pub min: i128,
    pub max: i128,
}

impl IInfo {
    /// Kind and size in bits, for example `i32`.
    pub fn key(&self) -> String {
        format!("{}{}", self.kind, self.bits)
    }
}

/// Limits of an integer dtype (`np.iinfo`). Other dtypes, `bool` and `timedelta64` included,
/// are a `ValueError`.
pub fn iinfo(dtype: impl IntoDType) -> Result<IInfo> {
    let dtype = dtype.into_dtype()?;
    let kind = dtype.kind();
    if !matches!(kind, 'i' | 'u') {
        bail!(Value, "Invalid integer data type '{kind}'.");
    }
    if !(1..=15).contains(&dtype.itemsize()) {
        bail!(NotImplemented, "limits of integers of {} bytes are not supported", dtype.itemsize());
    }
    let bits = 8 * dtype.itemsize() as u32;
    let (min, max) = if kind == 'u' {
        (0, (1 << bits) - 1)
    } else {
        (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    };
    Ok(IInfo { dtype, kind, bits, min, max })
}

impl fmt::Display for IInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const LINE: &str = "---------------------------------------------------------------";
        writeln!(f, "Machine parameters for {}", self.dtype)?;
        writeln!(f, "{LINE}\nmin = {}\nmax = {}\n{LINE}", self.min, self.max)
    }
}

impl fmt::Debug for IInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "iinfo(min={}, max={}, dtype={})", self.min, self.max, self.dtype)
    }
}
