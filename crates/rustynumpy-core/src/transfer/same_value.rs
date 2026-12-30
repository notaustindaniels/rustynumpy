//! Loops for `casting="same_value"`, which fail if a number changes.
//!
//! Ported from the `check_same_value` functions of
//! `multiarray/lowlevel_strided_loops.c.src`. What they accept is not always what one
//! would expect: numbers beyond 65500 do not fit in half precision, and a negative zero
//! in half precision is not the same as the integer zero, while that is fine for the
//! larger types.

use super::numcast::{Bool, CastTo};
use super::numeric::with_types;
use super::{LoopFlags, Transfer};
use crate::dtype::{TypeNum, same_value_name};
use crate::element::Element;
use crate::error::{Error, Result};
use rnp_math::{c64, c128, f16, fpstatus};
use std::marker::PhantomData;

/// The checking loop between two numeric types in native byte order. As for
/// [`super::numeric::numeric`], it works on data of any alignment.
pub(super) fn numeric(src: TypeNum, dst: TypeNum, aligned: bool) -> Box<dyn Transfer> {
    if dst.is_bool() {
        // Everything has a truth value.
        return super::numeric::numeric(src, dst, aligned);
    }
    with_types!(src, dst, S, D => {
        Box::new(Checked::<S, D> { from: src, to: dst, of: PhantomData })
    })
}

/// How a type takes part in the checks.
trait Number: Element {
    /// The type of the real and the imaginary part, or the type itself.
    type Part: Part;

    fn re(self) -> Self::Part;
    /// The imaginary part of complex numbers.
    fn im(self) -> Option<Self::Part>;
}

/// A real number that can be checked.
trait Part: Element {
    /// The value of an integer or bool.
    fn integer(self) -> Option<i128>;
    /// The value for comparisons with limits, rounded to single precision if that is
    /// what NumPy does.
    fn float(self) -> f64;
    /// Whether `other` is the same after a conversion there and back.
    fn is_same(self, other: Self) -> bool;
    /// Whether this is a NaN that raises the invalid flag when it is used.
    fn is_signalling(self) -> bool {
        false
    }
    /// The range of an integer type.
    const LIMITS: Option<(i128, i128)> = None;
}

macro_rules! integers {
    ($($int:ty)*) => {$(
        impl Number for $int {
            type Part = $int;
            fn re(self) -> $int {
                self
            }
            fn im(self) -> Option<$int> {
                None
            }
        }

        impl Part for $int {
            fn integer(self) -> Option<i128> {
                Some(self as i128)
            }
            fn float(self) -> f64 {
                (self as f32).into()
            }
            fn is_same(self, other: $int) -> bool {
                self == other
            }
            const LIMITS: Option<(i128, i128)> = Some((<$int>::MIN as i128, <$int>::MAX as i128));
        }
    )*};
}
integers!(i8 u8 i16 u16 i32 u32 i64 u64);

macro_rules! floats {
    ($($float:ty: |$x:ident| $widen:expr, $same:expr, quiet $quiet:expr;)*) => {$(
        impl Number for $float {
            type Part = $float;
            fn re(self) -> $float {
                self
            }
            fn im(self) -> Option<$float> {
                None
            }
        }

        impl Part for $float {
            fn integer(self) -> Option<i128> {
                None
            }
            fn float(self) -> f64 {
                let $x = self;
                $widen
            }
            fn is_same(self, other: $float) -> bool {
                $same(self, other)
            }
            fn is_signalling(self) -> bool {
                self.is_nan() && self.to_bits() & $quiet == 0
            }
        }
    )*};
}
floats! {
    f16: |x| x.to_f64(), |a: f16, b: f16| a.to_bits() == b.to_bits(), quiet 1 << 9;
    f32: |x| x.into(), |a, b| a == b, quiet 1 << 22;
    f64: |x| x, |a, b| a == b, quiet 1 << 51;
}

impl Number for Bool {
    type Part = Bool;
    fn re(self) -> Bool {
        self
    }
    fn im(self) -> Option<Bool> {
        None
    }
}

impl Part for Bool {
    fn integer(self) -> Option<i128> {
        None
    }
    fn float(self) -> f64 {
        0.0
    }
    fn is_same(self, other: Bool) -> bool {
        self == other
    }
}

macro_rules! complexes {
    ($($complex:ty: $part:ty;)*) => {$(
        impl Number for $complex {
            type Part = $part;
            fn re(self) -> $part {
                self.re
            }
            fn im(self) -> Option<$part> {
                Some(self.im)
            }
        }
    )*};
}
complexes! {
    c64: f32;
    c128: f64;
}

rnp_math::extended_only! {
    use rnp_math::{LongDouble as L, Float};

    floats! {
        L: |x| {
            // Only range, finiteness and zero tests use the narrowed
            // value. The actual round-trip uses both original operands.
            if x.is_finite() && x != L::ZERO {
                fpstatus::suppress(|| x.abs().to_f64().clamp(f64::MIN_POSITIVE,f64::MAX))
            } else {x.to_f64()}
        }, |a,b| a == b, quiet 1 << (L::FRACTION_BITS-1);
    }
    complexes! { rnp_math::CLongDouble: L; }
}

/// Whether a type keeps infinities and NaNs, according to NumPy.
fn has_nonfinite(num: TypeNum) -> bool {
    matches!(
        num,
        TypeNum::Half | TypeNum::Float | TypeNum::Double | TypeNum::CFloat | TypeNum::CDouble
    )
}

/// Converts numbers one after the other and checks each.
struct Checked<S, D> {
    from: TypeNum,
    to: TypeNum,
    of: PhantomData<fn(S) -> D>,
}

impl<S: Number, D: Number> Checked<S, D>
where
    S::Part: CastTo<D::Part>,
    D::Part: CastTo<S::Part>,
{
    /// Whether a real number is the same after the conversion to a part of `D`.
    #[inline(always)]
    fn is_kept(&self, x: S::Part) -> bool {
        // The longdouble types do not get this exemption, neither as source nor as target.
        if !x.float().is_finite() {
            return has_nonfinite(self.from) && has_nonfinite(self.to);
        }
        if D::TYPE == TypeNum::Half {
            // The largest number is 65504, but NumPy looks for 65500.
            if x.float().abs() > 65500.0 {
                return false;
            }
            if S::TYPE == TypeNum::Bool {
                return true;
            }
        }
        if let (Some(value), Some((min, max))) = (x.integer(), <D::Part as Part>::LIMITS)
            && !(min..=max).contains(&value)
        {
            return false;
        }
        let there: D::Part = x.cast_to();
        x.is_same(there.cast_to())
    }

    /// Whether an accepted number raises the invalid flag. It is not touched if the parts have
    /// the same type.
    #[inline(always)]
    fn is_signalling(value: S) -> bool {
        <S::Part as Element>::TYPE != <D::Part as Element>::TYPE
            && (value.re().is_signalling() || value.im().is_some_and(Part::is_signalling))
    }

    #[inline(always)]
    fn check(&self, value: S) -> Result<()> {
        if !self.is_kept(value.re()) {
            return Err(self.failure(""));
        }
        match value.im() {
            Some(im) if self.to.is_complex() => {
                if self.is_kept(im) {
                    Ok(())
                } else {
                    Err(self.failure(""))
                }
            }
            Some(im) if !self.is_zero(im) => Err(self.failure(": imag is not 0")),
            _ => Ok(()),
        }
    }

    /// Whether an imaginary part may get lost. NumPy looks at the bits of a number that is going
    /// to be a half, so that a negative zero does not count.
    #[inline(always)]
    fn is_zero(&self, im: S::Part) -> bool {
        let im = im.float();
        if self.to == TypeNum::Half && self.from != TypeNum::CLongDouble {
            im.to_bits() == 0
        } else {
            im == 0.0
        }
    }

    #[cold]
    fn failure(&self, detail: &str) -> Error {
        let (from, to) = (same_value_name(self.from), same_value_name(self.to));
        Error::value(format!(
            "could not cast 'same_value' {from} to {to}{detail}"
        ))
    }
}

impl<S: Number + CastTo<D>, D: Number> Transfer for Checked<S, D>
where
    S::Part: CastTo<D::Part>,
    D::Part: CastTo<S::Part>,
{
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        // Compilers do not care whether an operation raises a flag that should not be there.
        let before = fpstatus::get();
        let mut signalling = false;
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs.
            unsafe {
                let value = src.offset(i * ss).cast::<S>().read_unaligned();
                self.check(value)?;
                signalling |= Self::is_signalling(value);
                dst.offset(i * ds)
                    .cast::<D>()
                    .write_unaligned(value.cast_to());
            }
        }
        fpstatus::restore(before);
        if signalling {
            fpstatus::raise_invalid();
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::UNALIGNED_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{DType, LONG_IS_64};
    use crate::transfer::{Request, find};
    use fpstatus::FpFlags;

    /// What `np.array([value]).astype(to, casting="same_value")` gives.
    fn cast<S: Element, D: Element + Default>(value: S, to: TypeNum) -> Result<D> {
        cast_from(S::TYPE, value, to)
    }

    fn cast_from<S: Element, D: Element + Default>(
        from: TypeNum,
        value: S,
        to: TypeNum,
    ) -> Result<D> {
        let (src, dst) = (DType::builtin(from), DType::builtin(to));
        let transfer = find(&Request {
            same_value: true,
            ..Request::new(&src, &dst)
        })?;
        let mut out = D::default();
        // SAFETY: one element each.
        unsafe { transfer.run((&raw const value).cast(), 0, (&raw mut out).cast(), 0, 1)? };
        Ok(out)
    }

    #[test]
    fn values_that_are_kept() {
        fn check<S: Element, D: Element + Default + PartialEq + std::fmt::Debug>(
            value: S,
            to: TypeNum,
            expected: D,
        ) {
            assert_eq!(cast::<S, D>(value, to).unwrap(), expected);
        }
        check(127i32, TypeNum::Byte, 127i8);
        check(2.0f64, TypeNum::Int, 2i32);
        check(0.5f64, TypeNum::Float, 0.5f32);
        check(f32::INFINITY, TypeNum::Half, f16::from_f32(f32::INFINITY));
        assert!(cast::<_, f32>(f64::NAN, TypeNum::Float).unwrap().is_nan());
        check(-0.0f64, TypeNum::Int, 0i32);
        check(c128 { re: 1.0, im: 0.0 }, TypeNum::Double, 1.0f64);
        check(
            2.5f64,
            TypeNum::LongDouble,
            <rnp_math::LongDouble as rnp_math::Float>::from_f64(2.5),
        );
        check(7i32, TypeNum::Bool, 1u8);
        check(Bool(1), TypeNum::Byte, 1i8);
        // Whatever its bytes are.
        check(Bool(7), TypeNum::Half, f16::from_f32(1.0));
    }

    #[test]
    fn long_doubles_have_to_be_finite() {
        use TypeNum::*;
        for (from, to) in [
            (LongDouble, Float),
            (LongDouble, Double),
            (CLongDouble, LongDouble),
        ] {
            let value = |re| rnp_math::CLongDouble {
                re: <rnp_math::LongDouble as rnp_math::Float>::from_f64(re),
                im: Default::default(),
            };
            for number in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                assert!(
                    cast_from::<_, rnp_math::LongDouble>(from, value(number), to).is_err(),
                    "{from:?}"
                );
            }
            assert!(cast_from::<_, rnp_math::LongDouble>(from, value(1.5), to).is_ok());
        }
    }

    #[test]
    fn signalling_nans() {
        fn check<S: Element>(value: S, to: TypeNum, raises: bool) {
            fpstatus::clear();
            cast::<S, c128>(value, to).unwrap();
            assert_eq!(
                fpstatus::take().contains(FpFlags::INVALID),
                raises,
                "{to:?}"
            );
        }
        use TypeNum::*;
        let half = f16::from_bits(0x7c01);
        for (to, raises) in [
            (Float, true),
            (Double, true),
            (CDouble, true),
            (Bool, false),
        ] {
            check(half, to, raises);
            check(f16::from_f32(f32::NAN), to, false);
        }
        let single = f32::from_bits(0x7f80_0001);
        for (to, raises) in [
            (Half, true),
            (Double, true),
            (CFloat, false),
            (CDouble, true),
        ] {
            check(single, to, raises);
            check(f32::NAN, to, false);
        }
        let double = f64::from_bits(0x7ff0_0000_0000_0001);
        for (to, raises) in [
            (Half, true),
            (Float, true),
            (CFloat, true),
            (CDouble, false),
        ] {
            check(double, to, raises);
            check(f64::NAN, to, false);
        }
        check(
            c64 {
                re: 1.0,
                im: single,
            },
            CDouble,
            true,
        );
    }

    #[test]
    fn values_that_change() {
        fn check<S: Element>(value: S, to: TypeNum, names: &str) {
            // Large enough for all numbers.
            let error = cast::<S, rnp_math::CLongDouble>(value, to).unwrap_err();
            assert_eq!(
                error.message(),
                format!("could not cast 'same_value' {names}")
            );
        }
        let int = if LONG_IS_64 { "int" } else { "long" };
        check(300i32, TypeNum::Byte, &format!("{int} to byte"));
        check(-1i32, TypeNum::UInt, &format!("{int} to uint"));
        check((1i32 << 24) + 1, TypeNum::Float, &format!("{int} to float"));
        check(1.5f64, TypeNum::Int, "double to int");
        check(1e10f64, TypeNum::Int, "double to int");
        check(0.1f64, TypeNum::Float, "double to float");
        check(f64::NAN, TypeNum::Int, "double to int");
        check(65504.0f64, TypeNum::Half, "double to half");
        check(65500.0f64, TypeNum::Half, "double to half");
        check(f16::from_f32(-0.0), TypeNum::Int, "half to int");
        check(f64::NAN, TypeNum::LongDouble, "double to longdouble");
        check(
            (1i32 << 24) + 1,
            TypeNum::CFloat,
            &format!("{int} to cfloat"),
        );
        check(Bool(7), TypeNum::Byte, "bool to byte");
        let z = c128 { re: 1.0, im: -0.0 };
        check(z, TypeNum::Half, "cdouble to half: imag is not 0");
        assert_eq!(cast::<_, f64>(z, TypeNum::Double).unwrap(), 1.0);
        let z = c128 { re: 1.0, im: 0.1 };
        check(z, TypeNum::CFloat, "cdouble to cfloat");
        check(z, TypeNum::Double, "cdouble to double: imag is not 0");
        check(c128 { re: 1.5, im: 0.0 }, TypeNum::Int, "cdouble to int");
    }
}
