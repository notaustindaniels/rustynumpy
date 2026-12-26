//! The elementwise functions of `numpy.ma` as objects (`_MaskedUnaryOperation`,
//! `_MaskedBinaryOperation`, `_DomainedBinaryOperation` in `ma/core.py`).
//!
//! `ufuncs::ADD` is `np.ma.add`: it has keyword arguments, and binary operations have `reduce`,
//! `accumulate` and `outer`.
//!
//! ```
//! use rustynumpy_ma::MaskedArray;
//! use rustynumpy_ma::functions::ufuncs;
//! let x = MaskedArray::with_mask([[1, 2], [3, 4]], [[false, true], [false, true]])?;
//! let sums = ufuncs::ADD.reduce(&x, 0)?.into_array()?;
//! assert_eq!(sums.filled(-1)?.to_vec::<i64>()?, [4, -1]);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

use std::sync::LazyLock;

use rustynumpy_core::create::{self, CopytoOpts};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::ufunc::{ReduceOpts, UFunc};
use rustynumpy_core::{Axis, Casting, DType, NdArray, Result, bail, ufuncs, umath};

use super::args::{
    MaOut, any, any_true, copy_where, data_of, filled_of, first_masked, not, quietly, with_raw_mask,
};
use super::domain::Domain;
pub use super::extrema::{MAXIMUM, MINIMUM, MaskedExtremum};
use super::wrap::{MaUFuncOpts, call_plain};
use crate::masks::{MakeMaskOpts, Mask, getmaskarray, make_mask_with, or_into};
use crate::{MaArg, MaskedArray, MaskedValue};

type Static = &'static LazyLock<UFunc>;

/// A function of one masked array.
#[derive(Debug)]
pub struct MaskedUnary {
    ufunc: Static,
}

/// A function of two masked arrays.
#[derive(Debug)]
pub struct MaskedBinary {
    ufunc: Static,
    /// What takes the place of masked elements in `reduce` and `accumulate`.
    filler: i64,
    /// Comparisons have no `reduce`.
    reduces: bool,
}

/// A function of two masked arrays that is not defined for all numbers. It has no `reduce`,
/// `accumulate` and `outer`.
#[derive(Debug)]
pub struct MaskedDomainBinary {
    ufunc: Static,
}

impl MaskedUnary {
    /// The ufunc that computes the data.
    pub fn ufunc(&self) -> &'static UFunc {
        self.ufunc
    }
    /// The numbers for which the function gives a result, if these are not all.
    pub fn domain(&self) -> Option<Domain> {
        Domain::of(self.ufunc).map(|(domain, _)| domain)
    }
    /// Apply the function: `np.ma.sqrt(a)`.
    pub fn call(&self, a: impl Into<MaArg>) -> Result<MaskedValue> {
        self.call_with(a, &MaUFuncOpts::default())
    }
    /// `np.ma.sqrt(a, out=out, ...)`
    pub fn call_with(&self, a: impl Into<MaArg>, opts: &MaUFuncOpts) -> Result<MaskedValue> {
        unary(&a.into(), self.domain(), |d| call_plain(self.ufunc, &[d], opts))
    }
}

/// `_MaskedUnaryOperation.__call__` for any function.
pub(super) fn unary(
    a: &MaArg,
    domain: Option<Domain>,
    f: impl FnOnce(&NdArray) -> Result<MaOut>,
) -> Result<MaskedValue> {
    let d = data_of(a)?;
    let result = quietly(|| f(&d))?;
    let mask = match domain {
        None => a.mask(),
        Some(domain) => {
            let mut m = not(&umath::isfinite(result.data())?)?;
            m = or_onto(m, &domain.excludes(&[&d])?)?;
            if let Mask::Array(hidden) = a.mask() {
                m = or_onto(m, &hidden)?;
            }
            m.into()
        }
    };
    if result.data().ndim() == 0 {
        return Ok(if any_true(&mask)? { MaskedValue::Masked } else { result.into() });
    }
    if let Mask::Array(m) = &mask {
        match copy_where(result.data(), &d, m) {
            Err(e) if e.is_type_error() => {}
            done => done?,
        }
    }
    let data = result.data().clone();
    Ok(match a.as_masked_array() {
        Some(a) => MaskedArray::wrap(data, mask, &a)?,
        None => with_raw_mask(data, mask)?,
    }
    .into())
}

/// `m |= other`, where a mask without dimensions can grow.
fn or_onto(m: NdArray, other: &NdArray) -> Result<NdArray> {
    if m.ndim() == 0 && other.ndim() > 0 {
        return umath::logical_or(m, other);
    }
    or_into(&m, other)?;
    Ok(m)
}

/// A result of a binary function as a masked array with the attributes of the first masked
/// operand, or those of the output array.
fn finish(result: MaOut, mask: Mask, a: &MaArg, b: &MaArg) -> Result<MaskedValue> {
    let data = result.data().clone();
    if let Some(like) = first_masked([a, b]) {
        return Ok(MaskedArray::wrap(data, mask, &like)?.into());
    }
    let mut out = match &result {
        MaOut::Masked(out) => MaskedArray::finalize(data, out)?,
        MaOut::Array(_) => MaskedArray::from_ndarray(data)?,
    };
    out.set_raw_mask(mask);
    Ok(out.into())
}

/// What is masked in one operand or the other.
fn combined(a: &MaArg, b: &MaArg) -> Result<Mask> {
    // A new array, also if only one operand has a mask, in the shape of both.
    let with_unmasked = |a: &MaArg, m: NdArray| -> Result<Mask> {
        let other = getmaskarray(a)?;
        Ok(if other.shape() == m.shape() { m.copy()? } else { umath::logical_or(other, m)? }.into())
    };
    match (a.mask(), b.mask()) {
        (Mask::NoMask, Mask::NoMask) => Ok(Mask::NoMask),
        (Mask::NoMask, Mask::Array(m)) => with_unmasked(a, m),
        (Mask::Array(m), Mask::NoMask) => with_unmasked(b, m),
        (Mask::Array(ma), Mask::Array(mb)) => Ok(umath::logical_or(ma, mb)?.into()),
    }
}

/// Keyword arguments of [`MaskedBinary::reduce_with`].
#[derive(Clone, Debug, Default)]
pub struct MaUFuncReduceOpts {
    /// Dtype to compute with. As in NumPy, it has no effect on an array without a mask.
    pub dtype: Option<TypeArg>,
    #[doc(hidden)]
    pub __more: (),
}

impl MaskedBinary {
    /// The ufunc that computes the data.
    pub fn ufunc(&self) -> &'static UFunc {
        self.ufunc
    }

    /// Apply the function: `np.ma.add(a, b)`.
    pub fn call(&self, a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
        self.call_with(a, b, &MaUFuncOpts::default())
    }

    /// `np.ma.add(a, b, out=out, ...)`
    pub fn call_with(
        &self,
        a: impl Into<MaArg>,
        b: impl Into<MaArg>,
        opts: &MaUFuncOpts,
    ) -> Result<MaskedValue> {
        let (a, b) = (&a.into(), &b.into());
        let (da, db) = (data_of(a)?, data_of(b)?);
        let result = quietly(|| call_plain(self.ufunc, &[&da, &db], opts))?;
        let mask = combined(a, b)?;
        if result.data().ndim() == 0 {
            return Ok(if any_true(&mask)? { MaskedValue::Masked } else { result.into() });
        }
        if let Mask::Array(m) = &mask
            && any(m)?
        {
            // Results that cannot hold the values of the operand keep their own.
            let where_ = Some(m.clone());
            let opts = CopytoOpts { casting: Casting::Unsafe, where_, ..Default::default() };
            let _ = create::copyto_with(result.data(), &da, &opts);
        }
        finish(result, mask, a, b)
    }

    /// Combine the elements along an axis, 0 in NumPy unless another one is given:
    /// `np.ma.add.reduce(target, axis)`. `None` stands for all axes.
    pub fn reduce(&self, target: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.reduce_with(target, axis, &MaUFuncReduceOpts::default())
    }

    /// `np.ma.add.reduce(target, axis, dtype)`
    pub fn reduce_with(
        &self,
        target: impl Into<MaArg>,
        axis: impl Into<Axis>,
        opts: &MaUFuncReduceOpts,
    ) -> Result<MaskedValue> {
        let (target, axis) = (target.into(), axis.into());
        let mut mask = target.mask();
        if !self.reduces {
            bail!(Type, "'NoneType' object is not callable");
        }
        let mut t = filled_of(&target, self.filler)?;
        if t.ndim() == 0 {
            t = t.reshape(1)?;
            let copy = MakeMaskOpts { copy: true, ..Default::default() };
            if let Mask::Array(m) = make_mask_with(&mask, &copy)? {
                mask = m.reshape(1)?.into();
            } else if !mask.is_nomask() {
                mask = create::zeros(1, DType::BOOL)?.into();
            }
        }
        let dtype = if mask.is_nomask() { None } else { opts.dtype.clone() };
        let opts = ReduceOpts { axis: axis.clone(), dtype, ..Default::default() };
        let result = self.ufunc.reduce_with(&t, &opts)?;
        let mask = mask.map(|m| ufuncs::LOGICAL_AND.reduce(m, axis))?;
        if result.ndim() == 0 {
            return Ok(match any_true(&mask)? {
                true => MaskedValue::Masked,
                false => MaskedValue::Value(result),
            });
        }
        Ok(with_raw_mask(result, mask)?.into())
    }

    /// The results of combining more and more elements along an axis:
    /// `np.ma.add.accumulate(target, axis)`. As in NumPy, nothing is masked.
    pub fn accumulate(
        &self,
        target: impl Into<MaArg>,
        axis: impl Into<Axis>,
    ) -> Result<MaskedValue> {
        let t = filled_of(&target.into(), self.filler)?;
        Ok(MaskedArray::from_ndarray(self.ufunc.accumulate(&t, axis)?)?.into())
    }

    /// Apply the function to all pairs of elements: `np.ma.add.outer(a, b)`. As in NumPy, this
    /// fails if something is masked and the shape of `a` does not fit that of the result.
    pub fn outer(&self, a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
        let (a, b) = (&a.into(), &b.into());
        let da = data_of(a)?;
        let result = self.ufunc.outer(&da, data_of(b)?)?;
        let mask = outer_mask(a, b)?;
        if let Mask::Array(m) = &mask {
            if m.ndim() > 0 {
                copy_where(&result, &da, m)?;
            } else if any(m)? {
                return Ok(MaskedValue::Masked);
            }
        }
        if result.ndim() == 0 {
            return Ok(MaskedValue::Value(result));
        }
        Ok(with_raw_mask(result, mask)?.into())
    }
}

/// The mask for all pairs of elements.
pub(super) fn outer_mask(a: &MaArg, b: &MaArg) -> Result<Mask> {
    if a.mask().is_nomask() && b.mask().is_nomask() {
        return Ok(Mask::NoMask);
    }
    Ok(ufuncs::LOGICAL_OR.outer(getmaskarray(a)?, getmaskarray(b)?)?.into())
}

impl MaskedDomainBinary {
    /// The ufunc that computes the data.
    pub fn ufunc(&self) -> &'static UFunc {
        self.ufunc
    }
    /// The pairs of numbers for which the function gives a result.
    pub fn domain(&self) -> Domain {
        Domain::SafeDivide
    }

    /// Apply the function: `np.ma.divide(a, b)`.
    pub fn call(&self, a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
        self.call_with(a, b, &MaUFuncOpts::default())
    }

    /// `np.ma.divide(a, b, out=out, ...)`
    pub fn call_with(
        &self,
        a: impl Into<MaArg>,
        b: impl Into<MaArg>,
        opts: &MaUFuncOpts,
    ) -> Result<MaskedValue> {
        let (a, b) = (&a.into(), &b.into());
        let (da, db) = (data_of(a)?, data_of(b)?);
        let result = quietly(|| call_plain(self.ufunc, &[&da, &db], opts))?;
        let mut m = not(&umath::isfinite(result.data())?)?;
        for hidden in [a.mask(), b.mask()] {
            if let Mask::Array(hidden) = hidden {
                m = or_onto(m, &hidden)?;
            }
        }
        m = or_onto(m, &self.domain().excludes(&[&da, &db])?)?;
        if m.ndim() == 0 {
            return Ok(if any(&m)? { MaskedValue::Masked } else { result.into() });
        }
        // Whatever goes wrong here leaves zeros or the results of the ufunc below the mask.
        let _ = restore(&result, &da, &m);
        finish(result, m.into(), a, b)
    }
}

/// Put the original values below the mask. Adding them to zeros is what NumPy does, which
/// decides about negative zeros and about dtypes that do not fit.
fn restore(result: &MaOut, da: &NdArray, m: &NdArray) -> Result<()> {
    let data = result.data();
    let where_ = Some(m.clone());
    let opts = CopytoOpts { casting: Casting::Unsafe, where_, ..Default::default() };
    create::copyto_with(data, 0, &opts)?;
    let mut hidden = umath::multiply(m, da)?;
    if rustynumpy_core::dtype::can_cast(hidden.dtype(), data.dtype(), Casting::Safe)? {
        // `out += hidden` leaves alone what is masked in `out`.
        if let MaOut::Masked(out) = result
            && let Mask::Array(m) = out.mask()
        {
            let zero = create::zeros((), hidden.dtype())?;
            hidden = rustynumpy_core::index::funcs::where_(m, zero, hidden)?;
        }
        ufuncs::ADD.call_into([data.into(), hidden.into()], data)?;
    }
    Ok(())
}

macro_rules! unary_statics {
    ($($NAME:ident $name:ident $doc:literal;)*) => {
        $(
            #[doc = concat!("`np.ma.", stringify!($name), "`")]
            pub static $NAME: MaskedUnary = MaskedUnary { ufunc: &ufuncs::$NAME };
        )*
        pub(super) mod free_unary {
            use super::*;
            $(
                #[doc = $doc]
                pub fn $name(x: impl Into<MaArg>) -> Result<MaskedValue> {
                    $NAME.call(x)
                }
            )*
        }
    };
}
unary_statics! {
    EXP exp "The exponential function of all elements.";
    CONJUGATE conjugate "The complex conjugate of all elements.";
    SIN sin "The sine of all elements.";
    COS cos "The cosine of all elements.";
    ARCTAN arctan "The arc tangent of all elements.";
    ARCSINH arcsinh "The inverse hyperbolic sine of all elements.";
    SINH sinh "The hyperbolic sine of all elements.";
    COSH cosh "The hyperbolic cosine of all elements.";
    TANH tanh "The hyperbolic tangent of all elements.";
    ABSOLUTE absolute "The absolute value of all elements.";
    FABS fabs "The absolute value of all elements as floating point numbers.";
    NEGATIVE negative "All elements with the opposite sign.";
    FLOOR floor "All elements rounded down.";
    CEIL ceil "All elements rounded up.";
    LOGICAL_NOT logical_not "Which elements are zero?";
    SQRT sqrt "The square root of all elements. Negative ones are masked.";
    LOG log "The natural logarithm of all elements. Zero and negative ones are masked.";
    LOG2 log2 "The logarithm to base 2 of all elements. Zero and negative ones are masked.";
    LOG10 log10 "The logarithm to base 10 of all elements. Zero and negative ones are masked.";
    TAN tan "The tangent of all elements.";
    ARCSIN arcsin "The arc sine of all elements. Those outside of [-1, 1] are masked.";
    ARCCOS arccos "The arc cosine of all elements. Those outside of [-1, 1] are masked.";
    ARCCOSH arccosh "The inverse hyperbolic cosine of all elements. Those below 1 are masked.";
    ARCTANH arctanh "The inverse hyperbolic tangent of all elements. Those outside of (-1, 1) \
                     are masked.";
}

macro_rules! binary_statics {
    ($($NAME:ident $name:ident $UFUNC:ident $filler:literal $reduces:literal $doc:literal;)*) => {
        $(
            #[doc = concat!("`np.ma.", stringify!($name), "`")]
            pub static $NAME: MaskedBinary =
                MaskedBinary { ufunc: &ufuncs::$UFUNC, filler: $filler, reduces: $reduces };
        )*
        pub(super) mod free_binary {
            use super::*;
            $(
                #[doc = $doc]
                pub fn $name(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
                    $NAME.call(a, b)
                }
            )*
        }
    };
}
binary_statics! {
    ADD add ADD 0 true "`a + b` for all elements.";
    SUBTRACT subtract SUBTRACT 0 true "`a - b` for all elements.";
    MULTIPLY multiply MULTIPLY 1 true "`a * b` for all elements.";
    ARCTAN2 arctan2 ARCTAN2 1 true "The angle of the point `(b, a)` for all elements.";
    EQUAL equal EQUAL 0 false "Which elements of `a` are equal to those of `b`? See also \
                               [`MaskedArray::eq`], which works for all dtypes.";
    NOT_EQUAL not_equal NOT_EQUAL 0 false "Which elements of `a` differ from those of `b`?";
    LESS_EQUAL less_equal LESS_EQUAL 0 false "`a <= b` for all elements.";
    GREATER_EQUAL greater_equal GREATER_EQUAL 0 false "`a >= b` for all elements.";
    LESS less LESS 0 false "`a < b` for all elements.";
    GREATER greater GREATER 0 false "`a > b` for all elements.";
    LOGICAL_AND logical_and LOGICAL_AND 0 true "Which elements are true in both arrays?";
    LOGICAL_OR logical_or LOGICAL_OR 0 true "Which elements are true in one of the arrays?";
    LOGICAL_XOR logical_xor LOGICAL_XOR 0 true "Which elements are true in just one array?";
    BITWISE_AND bitwise_and BITWISE_AND 0 true "`a & b` for all elements.";
    BITWISE_OR bitwise_or BITWISE_OR 0 true "`a | b` for all elements.";
    BITWISE_XOR bitwise_xor BITWISE_XOR 0 true "`a ^ b` for all elements.";
    HYPOT hypot HYPOT 0 true "The length of the vector `(a, b)` for all elements.";
}

/// `np.ma.logical_and` with 1 for masked elements, whose `reduce` is `np.ma.alltrue`.
static ALLTRUE: MaskedBinary =
    MaskedBinary { ufunc: &ufuncs::LOGICAL_AND, filler: 1, reduces: true };

macro_rules! domain_statics {
    ($($NAME:ident $name:ident $doc:literal;)*) => {
        $(
            #[doc = concat!("`np.ma.", stringify!($name), "`")]
            pub static $NAME: MaskedDomainBinary = MaskedDomainBinary { ufunc: &ufuncs::$NAME };
        )*
        pub(super) mod free_domain {
            use super::*;
            $(
                #[doc = $doc]
                pub fn $name(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
                    $NAME.call(a, b)
                }
            )*
        }
    };
}
domain_statics! {
    DIVIDE divide "`a / b` for all elements. Quotients by zero, or by numbers so small that the \
                   quotient could overflow, are masked.";
    FLOOR_DIVIDE floor_divide "The quotient `a / b`, rounded down. Quotients by zero are masked.";
    REMAINDER remainder "The remainder of [`floor_divide`], which has the sign of `b`. It is \
                         masked where `b` is zero.";
    FMOD fmod "The remainder of the division `a / b`, which has the sign of `a`. It is masked \
               where `b` is zero.";
}

/// The functions, for the module above.
pub(super) mod free {
    use super::*;

    pub use super::free_binary::*;
    pub use super::free_domain::*;
    pub use super::free_unary::*;

    /// The absolute value of all elements: [`absolute`].
    pub fn abs(x: impl Into<MaArg>) -> Result<MaskedValue> {
        ABSOLUTE.call(x)
    }
    /// `a / b` for all elements: [`divide`].
    pub fn true_divide(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
        DIVIDE.call(a, b)
    }
    /// The remainder of the division of all elements: [`remainder`].
    pub fn r#mod(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<MaskedValue> {
        REMAINDER.call(a, b)
    }

    /// Are all elements along an axis true? Masked elements count as true:
    /// `np.ma.alltrue(target, axis)`, where the axis is 0 by default.
    pub fn alltrue(target: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
        ALLTRUE.reduce(target, axis)
    }
    /// Is an element along an axis true? Masked elements count as false:
    /// `np.ma.sometrue(target, axis)`, where the axis is 0 by default.
    pub fn sometrue(target: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
        LOGICAL_OR.reduce(target, axis)
    }
}
