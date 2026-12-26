//! The functions that every module of `numpy.polynomial` has under names of its own: `polyadd`,
//! `chebadd` and so on.

/// Options of the functions `*val`.
#[derive(Clone, Debug)]
pub struct ValOpts {
    /// Evaluate every series in the coefficient array at all points: its other axes come first in
    /// the result, then those of the points. Otherwise the points broadcast against these axes.
    pub tensor: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ValOpts {
    fn default() -> Self {
        ValOpts { tensor: true, __more: () }
    }
}

/// The largest exponent that a function `*pow` accepts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaxPower {
    /// The default of the function: 16, except that `polypow` has no limit.
    #[default]
    Default,
    /// `maxpower=None`
    Unlimited,
    /// A larger power is an error.
    AtMost(i64),
}

/// Options of the functions `*pow`.
#[derive(Clone, Debug, Default)]
pub struct PowOpts {
    /// The largest power that is allowed.
    pub maxpower: MaxPower,
    #[doc(hidden)]
    pub __more: (),
}

impl PowOpts {
    #[doc(hidden)]
    pub fn limit(&self, default: Option<i64>) -> Option<i64> {
        match self.maxpower {
            MaxPower::Default => default,
            MaxPower::Unlimited => None,
            MaxPower::AtMost(limit) => Some(limit),
        }
    }
}

/// Write the constants and functions that all modules of `numpy.polynomial` have in common.
///
/// ```text
/// basis_functions! {
///     basis: ChebyshevBasis;
///     series: "a Chebyshev series";     // for the documentation
///     constants: CHEBDOMAIN, CHEBZERO, CHEBONE, CHEBX = [0, 1];
///     arithmetic: chebline, chebfromroots, chebadd, chebsub, chebmulx, chebmul, chebdiv,
///         chebpow, chebpow_with, chebtrim, chebtrim_with;
///     values: chebval, chebval_with, chebval2d, chebval3d, chebvalnd, chebgrid2d, chebgrid3d;
///     calculus: chebder, chebder_with, chebint, chebint_with;
///     fits: chebvander, chebvander2d, chebvander3d, chebfit, chebfit_with, chebcompanion,
///         chebroots;
/// }
/// ```
///
/// The value of the last constant is the series of x, which is not the same for all bases. If its
/// elements are no integers, their type stands in front: `HERMX: f64 = [0.0, 0.5]`.
#[macro_export]
#[doc(hidden)]
macro_rules! basis_functions {
    (@number) => { i64 };
    (@number $type:ty) => { $type };
    (
        basis: $basis:ty;
        series: $series:literal;
        constants: $domain:ident, $zero:ident, $one:ident, $x:ident
            $(: $x_type:ty)? = $x_value:expr;
        arithmetic: $line:ident, $fromroots:ident, $add:ident, $sub:ident, $mulx:ident,
            $mul:ident, $div:ident, $pow:ident, $pow_with:ident, $trim:ident, $trim_with:ident;
        values: $val:ident, $val_with:ident, $val2d:ident, $val3d:ident, $valnd:ident,
            $grid2d:ident, $grid3d:ident;
        calculus: $der:ident, $der_with:ident, $int:ident, $int_with:ident;
        fits: $vander:ident, $vander2d:ident, $vander3d:ident, $fit:ident, $fit_with:ident,
            $companion:ident, $roots:ident;
    ) => {
        use ::rustynumpy_core::create::IntoArray as __IntoArray;
        use ::rustynumpy_core::index::funcs::Sequence as __Sequence;
        use ::rustynumpy_core::{NdArray as __Array, Operand as __Operand, Result as __Result};
        use $crate::basis::Basis as __Basis;

        pub use $crate::functions::{MaxPower, PowOpts, ValOpts};
        pub use $crate::generic::{DerOpts, FitOpts, FitResult, FitStatus, IntOpts};
        pub use $crate::polyutils::{TrimcoefOpts, trimcoef as $trim, trimcoef_with as $trim_with};

        /// The domain that series have by default.
        pub const $domain: [f64; 2] = <$basis as __Basis>::DOMAIN;
        #[doc = concat!("The coefficients of 0 as ", $series, ".")]
        pub const $zero: [i64; 1] = [0];
        #[doc = concat!("The coefficients of 1 as ", $series, ".")]
        pub const $one: [i64; 1] = [1];
        #[doc = concat!("The coefficients of x as ", $series, ".")]
        pub const $x: [$crate::basis_functions!(@number $($x_type)?); 2] = $x_value;

        #[doc = concat!("The coefficients of `off + scl * x` as ", $series, ".")]
        ///
        /// There is only one if `scl` is zero.
        pub fn $line(off: impl Into<__Operand>, scl: impl Into<__Operand>) -> __Result<__Array> {
            <$basis as __Basis>::line(&off.into(), &scl.into())
        }

        #[doc = concat!("The coefficients of ", $series, " of highest degree one that has these ")]
        /// roots, each as often as it is listed.
        ///
        /// The highest coefficient need not be one, except for power series.
        pub fn $fromroots(roots: impl __IntoArray) -> __Result<__Array> {
            <$basis as __Basis>::fromroots(roots)
        }

        #[doc = concat!("The coefficients of a sum, where both terms are ", $series, ".")]
        pub fn $add(c1: impl __IntoArray, c2: impl __IntoArray) -> __Result<__Array> {
            <$basis as __Basis>::add(c1, c2)
        }

        #[doc = concat!("The coefficients of a difference, where both terms are ", $series, ".")]
        pub fn $sub(c1: impl __IntoArray, c2: impl __IntoArray) -> __Result<__Array> {
            <$basis as __Basis>::sub(c1, c2)
        }

        #[doc = concat!("The coefficients of ", $series, " multiplied with x.")]
        pub fn $mulx(c: impl __IntoArray) -> __Result<__Array> {
            <$basis as __Basis>::mulx(c)
        }

        #[doc = concat!("The coefficients of a product, where both factors are ", $series, ".")]
        pub fn $mul(c1: impl __IntoArray, c2: impl __IntoArray) -> __Result<__Array> {
            <$basis as __Basis>::mul(c1, c2)
        }

        /// Quotient and remainder of the division of `c1` by `c2`: `c1` is the quotient times `c2`
        #[doc = concat!("plus the remainder. All of them are ", $series, ".")]
        pub fn $div(c1: impl __IntoArray, c2: impl __IntoArray) -> __Result<(__Array, __Array)> {
            <$basis as __Basis>::div(c1, c2)
        }

        #[doc = concat!("The coefficients of ", $series, " raised to a power, which must be a ")]
        /// whole number and not negative.
        pub fn $pow(c: impl __IntoArray, pow: impl Into<__Operand>) -> __Result<__Array> {
            $pow_with(c, pow, &PowOpts::default())
        }

        #[doc = concat!("Like [`", stringify!($pow), "`], with a limit for the power.")]
        pub fn $pow_with(
            c: impl __IntoArray,
            pow: impl Into<__Operand>,
            opts: &PowOpts,
        ) -> __Result<__Array> {
            let limit = opts.limit(<$basis as __Basis>::POW_LIMIT);
            <$basis as __Basis>::pow(c, pow, limit)
        }

        #[doc = concat!("The values of ", $series, " with coefficients `c` at the points `x`.")]
        ///
        /// If `c` has several axes, there is one series for each index of the axes after the first,
        /// and the result has these axes, followed by those of `x`.
        pub fn $val(x: impl Into<__Operand>, c: impl __IntoArray) -> __Result<__Array> {
            $val_with(x, c, &ValOpts::default())
        }

        #[doc = concat!("Like [`", stringify!($val), "`], with options.")]
        pub fn $val_with(
            x: impl Into<__Operand>,
            c: impl __IntoArray,
            opts: &ValOpts,
        ) -> __Result<__Array> {
            <$basis as __Basis>::val_array(&x.into(), c, opts.tensor)
        }

        #[doc = concat!("The values of ", $series, " in two variables at the points `(x, y)`.")]
        ///
        /// `c[i, j]` is the coefficient of the product of degree `i` in `x` and degree `j` in `y`.
        /// `x` and `y` must have the same shape, which is that of the result, unless `c` has more
        /// than two axes.
        pub fn $val2d(
            x: impl Into<__Operand>,
            y: impl Into<__Operand>,
            c: impl __IntoArray,
        ) -> __Result<__Array> {
            $valnd(vec![x.into(), y.into()], c)
        }

        #[doc = concat!("The values of ", $series, " in three variables at points `(x, y, z)`.")]
        #[doc = concat!("See [`", stringify!($val2d), "`].")]
        pub fn $val3d(
            x: impl Into<__Operand>,
            y: impl Into<__Operand>,
            z: impl Into<__Operand>,
            c: impl __IntoArray,
        ) -> __Result<__Array> {
            $valnd(vec![x.into(), y.into(), z.into()], c)
        }

        #[doc = concat!("The values of ", $series, " in any number of variables. `pts` has one ")]
        #[doc = concat!("array per variable. See [`", stringify!($val2d), "`].")]
        pub fn $valnd(pts: impl Into<__Sequence>, c: impl __IntoArray) -> __Result<__Array> {
            let Some(pts) = pts.into().items() else {
                ::rustynumpy_core::bail!(Type, "Value after * must be an iterable");
            };
            let val = |x: &__Array, c: &__Array, tensor: bool| {
                <$basis as __Basis>::val_at_array(x, c, tensor)
            };
            $crate::generic::valnd(val, c, pts)
        }

        #[doc = concat!("The values of ", $series, " in two variables at all points `(a, b)`, ")]
        /// where `a` is an element of `x` and `b` one of `y`.
        ///
        /// The result has the axes of `x`, then those of `y`.
        pub fn $grid2d(
            x: impl Into<__Operand>,
            y: impl Into<__Operand>,
            c: impl __IntoArray,
        ) -> __Result<__Array> {
            let val = |x: &__Operand, c: &__Array| <$basis as __Basis>::val_array(x, c, true);
            $crate::generic::gridnd(val, c, [x.into(), y.into()])
        }

        #[doc = concat!("The values of ", $series, " in three variables on a grid of points.")]
        #[doc = concat!("See [`", stringify!($grid2d), "`].")]
        pub fn $grid3d(
            x: impl Into<__Operand>,
            y: impl Into<__Operand>,
            z: impl Into<__Operand>,
            c: impl __IntoArray,
        ) -> __Result<__Array> {
            let val = |x: &__Operand, c: &__Array| <$basis as __Basis>::val_array(x, c, true);
            $crate::generic::gridnd(val, c, [x.into(), y.into(), z.into()])
        }

        #[doc = concat!("The coefficients of the derivative of ", $series, ".")]
        pub fn $der(c: impl __IntoArray) -> __Result<__Array> {
            $der_with(c, &DerOpts::default())
        }

        #[doc = concat!("Like [`", stringify!($der), "`], for derivatives of higher order, a ")]
        /// change of variable and arrays with several series.
        pub fn $der_with(c: impl __IntoArray, opts: &DerOpts) -> __Result<__Array> {
            <$basis as __Basis>::der(c, opts)
        }

        #[doc = concat!("The coefficients of the integral of ", $series, " that is zero at 0.")]
        pub fn $int(c: impl __IntoArray) -> __Result<__Array> {
            $int_with(c, &IntOpts::default())
        }

        #[doc = concat!("Like [`", stringify!($int), "`], for repeated integration, constants of ")]
        /// integration, other lower limits, a change of variable and arrays with several series.
        pub fn $int_with(c: impl __IntoArray, opts: &IntOpts) -> __Result<__Array> {
            <$basis as __Basis>::int(c, opts)
        }

        /// The polynomials of the basis up to degree `deg` at the points `x`: a matrix with one row
        /// per point, also known as pseudo-Vandermonde matrix. The degrees are the last axis.
        ///
        #[doc = concat!("Its product with the coefficients of ", $series, " are the values of the")]
        /// series, up to rounding.
        pub fn $vander(x: impl __IntoArray, deg: impl Into<__Operand>) -> __Result<__Array> {
            <$basis as __Basis>::vander(x, deg)
        }

        /// The products of the polynomials up to degree `deg[0]` in `x` and `deg[1]` in `y`.
        ///
        /// Column `(deg[1] + 1) * i + j` belongs to the degrees `i` and `j`.
        pub fn $vander2d(
            x: impl Into<__Operand>,
            y: impl Into<__Operand>,
            deg: impl Into<__Sequence>,
        ) -> __Result<__Array> {
            let vander = |x: &__Array, deg: &__Operand| $vander(x, deg);
            $crate::generic::vander_nd_flat(&[&vander, &vander], &[x.into(), y.into()], deg)
        }

        /// The products of the polynomials up to the degrees `deg` in three variables.
        #[doc = concat!("See [`", stringify!($vander2d), "`].")]
        pub fn $vander3d(
            x: impl Into<__Operand>,
            y: impl Into<__Operand>,
            z: impl Into<__Operand>,
            deg: impl Into<__Sequence>,
        ) -> __Result<__Array> {
            let vander = |x: &__Array, deg: &__Operand| $vander(x, deg);
            let points = [x.into(), y.into(), z.into()];
            $crate::generic::vander_nd_flat(&[&vander, &vander, &vander], &points, deg)
        }

        #[doc = concat!("The coefficients of ", $series, " that fits the points `x, y` best, in ")]
        /// the sense of least squares.
        ///
        /// `deg` is the highest degree, or a list of the degrees of all terms. If `y` has two axes,
        /// every column is a fit of its own, and a column of the result. There is a
        /// `RankWarning` if the points do not determine all coefficients well.
        pub fn $fit(
            x: impl __IntoArray,
            y: impl __IntoArray,
            deg: impl __IntoArray,
        ) -> __Result<__Array> {
            Ok($fit_with(x, y, deg, &FitOpts::default())?.coef)
        }

        #[doc = concat!("Like [`", stringify!($fit), "`], with options.")]
        pub fn $fit_with(
            x: impl __IntoArray,
            y: impl __IntoArray,
            deg: impl __IntoArray,
            opts: &FitOpts,
        ) -> __Result<FitResult> {
            <$basis as __Basis>::fit(x, y, deg, opts)
        }

        #[doc = concat!("A matrix whose eigenvalues are the roots of ", $series, ", which has at ")]
        /// least two coefficients.
        pub fn $companion(c: impl __IntoArray) -> __Result<__Array> {
            <$basis as __Basis>::companion(c)
        }

        #[doc = concat!("The sorted roots of ", $series, ".")]
        ///
        /// They are eigenvalues of the companion matrix. Roots far from the domain, and multiple
        /// roots, can have large errors.
        pub fn $roots(c: impl __IntoArray) -> __Result<__Array> {
            <$basis as __Basis>::roots(c)
        }
    };
}
