//! Casts that must keep every value (`casting="same_value"`, `*_check_same_value_*` in
//! `lowlevel_strided_loops.c.src`).

use rustynumpy_math::half;

use super::super::CastLoop;
use super::super::steps::is_aligned;
use super::CastTo;
use crate::dtype::TypeNum;
use crate::element::{Element, c64, c128, f16};
use crate::error::Result;
use crate::{bail, with_number_type};

/// A real number that one conversion step starts from or ends with.
trait Real: Element + PartialOrd + Default {
    fn is_finite(self) -> bool {
        true
    }
    fn is_negative_zero(self) -> bool {
        false
    }
    /// Is this the number that was converted? `other` made a round trip.
    fn is_same(self, other: Self) -> bool {
        self == other
    }
}
macro_rules! real {
    ($($t:ty),*) => {$(impl Real for $t {})*};
}
real!(i8, u8, i16, u16, i32, u32, i64, u64);
macro_rules! real_float {
    ($($t:ty),*) => {$(
        impl Real for $t {
            fn is_finite(self) -> bool { self.is_finite() }
            fn is_negative_zero(self) -> bool { self == 0.0 && self.is_sign_negative() }
        }
    )*};
}
real_float!(f32, f64);
impl Real for f16 {
    fn is_finite(self) -> bool {
        half::isfinite(self)
    }
    // NumPy compares the bits, which tells -0.0 from the 0.0 that an integer gives back.
    fn is_same(self, other: f16) -> bool {
        self.to_bits() == other.to_bits()
    }
}

/// An element as one or two real numbers.
trait Parts: Element {
    type Part: Real;
    fn parts(self) -> (Self::Part, Option<Self::Part>);
}
macro_rules! parts {
    ($($t:ty),*) => {$(
        impl Parts for $t {
            type Part = $t;
            fn parts(self) -> ($t, Option<$t>) { (self, None) }
        }
    )*};
    (complex $($c:ty: $t:ty),*) => {$(
        impl Parts for $c {
            type Part = $t;
            fn parts(self) -> ($t, Option<$t>) { (self.re, Some(self.im)) }
        }
    )*};
}
parts!(i8, u8, i16, u16, i32, u32, i64, u64, f16, f32, f64);
parts!(complex c64: f32, c128: f64);

/// Does `x` survive the conversion to `D`? `extended`: `longdouble` is involved, for which
/// NumPy does not let infinities and NaN pass.
#[inline(always)]
fn survives<S, D>(x: S, extended: bool) -> bool
where
    S: Real + CastTo<D> + CastTo<f64>,
    D: Real + CastTo<S>,
{
    if !Real::is_finite(x) {
        return D::NUM.is_float() && !extended;
    }
    if D::NUM == TypeNum::Half {
        // Not 65504, the largest half: this is the limit NumPy uses.
        let wide: f64 = x.cast_to();
        if wide.abs() > 65500.0 {
            return false;
        }
    }
    let new: D = x.cast_to();
    // Between -1i64 and u64::MAX the round trip works although the value is another one.
    (x < S::default()) == (new < D::default()) && x.is_same(new.cast_to())
}

struct Names {
    from: TypeNum,
    to: TypeNum,
    extended: bool,
}

unsafe fn exact<S, D>(
    names: &Names,
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()>
where
    S: Parts + CastTo<D>,
    D: Parts,
    S::Part: CastTo<D::Part> + CastTo<f64>,
    D::Part: CastTo<S::Part>,
{
    // Aligned real elements are written before they are checked, so that an error leaves the
    // wrong value behind.
    let early = !D::NUM.is_complex()
        && is_aligned(src, ss, n, size_of::<S>())
        && is_aligned(dst, ds, n, size_of::<D>());
    for i in 0..n as isize {
        // SAFETY: the caller guarantees `n` valid elements at these strides.
        let old = unsafe { S::read(src.wrapping_offset(i * ss)) };
        let to = dst.wrapping_offset(i * ds);
        if early {
            // SAFETY: as above.
            unsafe { D::write(to, old.cast_to()) };
        }
        let (re, im) = old.parts();
        let mut ok = survives::<S::Part, D::Part>(re, names.extended);
        // NumPy looks at the bits of the imaginary part if the target is a half.
        if let Some(im) = im
            && ok
        {
            if D::NUM.is_complex() {
                ok = survives::<S::Part, D::Part>(im, names.extended);
            } else if im != Default::default()
                || D::NUM == TypeNum::Half && !names.extended && im.is_negative_zero()
            {
                let (from, to) = (names.from.c_name(), names.to.c_name());
                bail!(Value, "could not cast 'same_value' {from} to {to}: imag is not 0");
            }
        }
        if !ok {
            bail!(
                Value,
                "could not cast 'same_value' {} to {}",
                names.from.c_name(),
                names.to.c_name()
            );
        }
        if !early {
            // SAFETY: as above.
            unsafe { D::write(to, old.cast_to()) };
        }
    }
    Ok(())
}

/// From bool: only the bytes 0 and 1 are the same after a round trip. Halves are not checked.
unsafe fn from_bool<D: Element>(
    names: &Names,
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()>
where
    bool: CastTo<D>,
{
    let early = !D::NUM.is_complex() && is_aligned(dst, ds, n, size_of::<D>());
    for i in 0..n as isize {
        // SAFETY: the caller guarantees `n` valid elements at these strides.
        let byte = unsafe { u8::read(src.wrapping_offset(i * ss)) };
        let to = dst.wrapping_offset(i * ds);
        let ok = byte <= 1 || D::NUM == TypeNum::Half;
        if ok || early {
            // SAFETY: as above.
            unsafe { D::write(to, (byte != 0).cast_to()) };
        }
        if !ok {
            bail!(Value, "could not cast 'same_value' bool to {}", names.to.c_name());
        }
    }
    Ok(())
}

type Kernel = unsafe fn(&Names, *const u8, isize, *mut u8, isize, usize) -> Result<()>;

/// Checked conversion between native numeric dtypes of different kinds; `to` is not bool.
pub(super) fn cast_loop(from: TypeNum, to: TypeNum) -> CastLoop {
    let is_extended = |num| matches!(num, TypeNum::LongDouble | TypeNum::CLongDouble);
    let names = Names { from, to, extended: is_extended(from) || is_extended(to) };
    macro_rules! kernel {
        ($S:ty) => {
            kernel!(@ $S; Byte i8, UByte u8, Short i16, UShort u16, Int i32, UInt u32, Half f16,
                    Float f32, CFloat c64)
        };
        (@ $S:ty; $($num:ident $D:ty),*) => {
            match to {
                $(TypeNum::$num => exact::<$S, $D> as Kernel,)*
                TypeNum::Long | TypeNum::LongLong => exact::<$S, i64>,
                TypeNum::ULong | TypeNum::ULongLong => exact::<$S, u64>,
                TypeNum::Double | TypeNum::LongDouble => exact::<$S, f64>,
                TypeNum::CDouble | TypeNum::CLongDouble => exact::<$S, c128>,
                _ => unreachable!("numeric dtype other than bool"),
            }
        };
    }
    use TypeNum::*;
    let kernel: Kernel = match from {
        Bool => with_number_type!(to, D => from_bool::<D> as Kernel, _ => unreachable!()),
        Byte => kernel!(i8),
        UByte => kernel!(u8),
        Short => kernel!(i16),
        UShort => kernel!(u16),
        Int => kernel!(i32),
        UInt => kernel!(u32),
        Long | LongLong => kernel!(i64),
        ULong | ULongLong => kernel!(u64),
        Half => kernel!(f16),
        Float => kernel!(f32),
        Double | LongDouble => kernel!(f64),
        CFloat => kernel!(c64),
        CDouble | CLongDouble => kernel!(c128),
        _ => unreachable!("numeric dtype"),
    };
    CastLoop::from_closure(move |src, ss, dst, ds, n| {
        // SAFETY: guaranteed by the caller.
        unsafe { kernel(&names, src, ss, dst, ds, n) }
    })
}
