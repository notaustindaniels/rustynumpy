//! The functions that all modules have, with their names in NumPy.

/// The constants and functions of the module of a basis.
///
/// After some functions comes the result for an example, rounded to three digits. The functions
/// are these, with the same arguments for each basis:
///
/// | | |
/// |---|---|
/// | `mulx`, `der`, `int` | of `[1, 2, 3]` |
/// | `mul` | of `[1, 2, 3]` and `[3, 2, 1]` |
/// | `val` | of `[1, 2, 3]` at 2 |
/// | `line` | `1 + 2 x` |
/// | `fromroots` | -1 and 1 |
/// | `vander` | of 2 and 3, up to the degree 2 |
/// | `companion` | of `[1, 2, 3]` |
macro_rules! functions {
    (
        $Basis:ident in $module:literal, $class:ident, $a_series:literal, $polynomials:literal;
        $domain:ident $zero:ident $one:ident;
        $x:ident: $X:ty = $x_value:expr;
        $line:ident = $line_result:tt;
        $add:ident $sub:ident;
        $mulx:ident = $mulx_result:tt;
        $mul:ident = $mul_result:tt;
        $div:ident $pow:ident, $maxpower:literal;
        $val:ident = $val_result:literal;
        $val2d:ident $val3d:ident $valnd:ident $grid2d:ident $grid3d:ident;
        $vander:ident = $vander_result:tt;
        $vander2d:ident $vander3d:ident;
        $der:ident = $der_result:tt;
        $int:ident = $int_result:tt;
        $fromroots:ident = $fromroots_result:tt;
        $companion:ident = $companion_result:tt;
        $roots:ident $fit:ident $fit_full:ident;
        $trim:ident;
    ) => {
        #[doc = concat!("The interval that a [`", stringify!($class), "`](super::",
            stringify!($class), ") has as domain and window, if there is none given.")]
        #[allow(rustdoc::redundant_explicit_links)] // for some of the classes
        #[allow(non_upper_case_globals)]
        pub const $domain: [f64; 2] = <$Basis as Rules>::DOMAIN;

        #[doc = concat!("0 as ", $a_series, ".")]
        #[allow(non_upper_case_globals)]
        pub const $zero: [i64; 1] = [0];

        #[doc = concat!("1 as ", $a_series, ".")]
        #[allow(non_upper_case_globals)]
        pub const $one: [i64; 1] = [1];

        #[doc = concat!("`x` as ", $a_series, ".")]
        #[allow(non_upper_case_globals)]
        pub const $x: $X = $x_value;

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($line),
            "(off, scl)`: `off + scl * x` as ", $a_series, ".")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($line), ";")]
        #[doc = concat!("assert_eq!(", stringify!($line), "(1.0, 2.0)?, ",
            stringify!($line_result), ");")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If these are not single numbers.
        #[track_caller]
        pub fn $line(off: impl ArrayLike, scl: impl ArrayLike) -> Result<Array> {
            Ok(algorithms::line::<$Basis>(off.asarray(), scl.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($add),
            "(c1, c2)`: the sum of two series.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($add), ";")]
        #[doc = concat!("assert_eq!(", stringify!($add), "([1, 2, 3], [3, 2])?, [4, 4, 3]);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// Zeros at the end of the result are removed.
        ///
        /// # Errors
        /// If one of them is empty, has more than one dimension, or does not consist of numbers.
        #[track_caller]
        pub fn $add(c1: impl ArrayLike, c2: impl ArrayLike) -> Result<Array> {
            Ok(algorithms::add(&c1.asarray(), &c2.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($sub),
            "(c1, c2)`: the difference of two series.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($sub), ";")]
        #[doc = concat!("assert_eq!(", stringify!($sub), "([1, 2, 3], [0, 1, 3])?, [1, 1]);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// Zeros at the end of the result are removed.
        ///
        /// # Errors
        /// If one of them is empty, has more than one dimension, or does not consist of numbers.
        #[track_caller]
        pub fn $sub(c1: impl ArrayLike, c2: impl ArrayLike) -> Result<Array> {
            Ok(algorithms::sub(&c1.asarray(), &c2.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($mulx),
            "(c)`: `x` times a series.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($mulx), ";")]
        #[doc = concat!("assert_eq!(", stringify!($mulx), "([1, 2, 3])?.round(3)?, ",
            stringify!($mulx_result), ");")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If it is empty, has more than one dimension, or does not consist of numbers.
        #[track_caller]
        pub fn $mulx(c: impl ArrayLike) -> Result<Array> {
            Ok(algorithms::mulx::<$Basis>(&c.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($mul),
            "(c1, c2)`: the product of two series.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($mul), ";")]
        #[doc = concat!("assert_eq!(", stringify!($mul), "([1, 2, 3], [3, 2, 1])?.round(3)?, ",
            stringify!($mul_result), ");")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If one of them is empty, has more than one dimension, or does not consist of numbers.
        #[track_caller]
        pub fn $mul(c1: impl ArrayLike, c2: impl ArrayLike) -> Result<Array> {
            Ok(algorithms::mul::<$Basis>(&c1.asarray(), &c2.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($div),
            "(c1, c2)`: the quotient of two series, and what remains.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::{", stringify!($add), ", ",
            stringify!($div), ", ", stringify!($mul), "};")]
        /// let (a, b) = (np::array([1, 2, 3]), np::array([3, 2]));
        #[doc = concat!("let (quotient, rest) = ", stringify!($div), "(&a, &b)?;")]
        #[doc = concat!("let sum = ", stringify!($add), "(", stringify!($mul),
            "(quotient, &b)?, rest)?;")]
        /// assert!(np::allclose(sum, &a, ())?);
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// A `ZeroDivisionError` if the last coefficient of `c2` is 0. Or if one of the arguments
        /// is empty, has more than one dimension, or does not consist of numbers.
        #[track_caller]
        pub fn $div(c1: impl ArrayLike, c2: impl ArrayLike) -> Result<(Array, Array)> {
            Ok(algorithms::div::<$Basis>(&c1.asarray(), &c2.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($pow),
            "(c, pow, maxpower)`: a power of a series.")]
        ///
        #[doc = concat!("The exponent must not be larger than `maxpower`. If this is `()`, ",
            $maxpower, ".")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::{", stringify!($mul), ", ",
            stringify!($pow), "};")]
        /// let c = np::array([1, 2]);
        #[doc = concat!("assert_eq!(", stringify!($pow), "(&c, 2, ())?, ", stringify!($mul),
            "(&c, &c)?);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If the exponent is negative or too large. Or if the series is empty, has more than one
        /// dimension, or does not consist of numbers.
        #[track_caller]
        pub fn $pow(
            c: impl ArrayLike,
            pow: impl Integer,
            maxpower: impl IntoInteger,
        ) -> Result<Array> {
            let maxpower = maxpower.into_integer().or(<$Basis as Rules>::MAXPOWER);
            Ok(algorithms::pow::<$Basis>(&c.asarray(), pow.to_isize(), maxpower)?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($val),
            "(x, c, tensor)`: the values of a series at some points.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($val), ";")]
        #[doc = concat!("assert_eq!(", stringify!($val), "(2, [1, 2, 3], ())?, ",
            stringify!($val_result), ");")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// Several series can be the columns of `c`. Then all of them are evaluated at all points,
        /// and the result has the shape `c.shape[1:] + x.shape`. If `tensor` is false, the columns
        /// are broadcast against the points instead: the first one is evaluated at `x[..., 0]`, and
        /// so on.
        ///
        /// # Errors
        /// If these are no numbers, or their shapes do not fit together.
        #[track_caller]
        pub fn $val(
            x: impl ArrayLike,
            c: impl ArrayLike,
            tensor: impl Into<Val>,
        ) -> Result<Array> {
            let tensor = tensor.into().tensor;
            Ok(algorithms::val::<$Basis>(x.operand(), &c.asarray(), tensor)?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($val2d),
            "(x, y, c)`: the values of a series in two variables at the points `(x, y)`.")]
        ///
        #[doc = concat!("The result is the sum of `c[i, j]` times the product of the polynomials ",
            "of the degree `i` at `x` and `j` at `y`.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($val2d), ";")]
        /// // 1 + 2 * P1(y)
        #[doc = concat!("let values = ", stringify!($val2d), "([5, 6], [0, 1], [[1, 2]])?;")]
        #[doc = concat!("assert_eq!(values, np::polynomial::", $module, "::", stringify!($val),
            "([0, 1], [1, 2], ())?);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If the points have different shapes, or something does not consist of numbers.
        #[track_caller]
        pub fn $val2d(
            x: impl ArrayLike,
            y: impl ArrayLike,
            c: impl ArrayLike,
        ) -> Result<Array> {
            let points = vec![x.operand(), y.operand()];
            Ok(algorithms::valnd::<$Basis>(points, &c.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($val3d),
            "(x, y, z, c)`: the values of a series in three variables at the points ",
            "`(x, y, z)`. See [`", stringify!($val2d), "`].")]
        ///
        /// # Errors
        /// If the points have different shapes, or something does not consist of numbers.
        #[track_caller]
        pub fn $val3d(
            x: impl ArrayLike,
            y: impl ArrayLike,
            z: impl ArrayLike,
            c: impl ArrayLike,
        ) -> Result<Array> {
            let points = vec![x.operand(), y.operand(), z.operand()];
            Ok(algorithms::valnd::<$Basis>(points, &c.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($valnd),
            "(pts, c)`: the values of a series in any number of variables. `pts` is a list of ",
            "their values. See [`", stringify!($val2d), "`].")]
        ///
        /// # Errors
        /// If the points have different shapes, or something does not consist of numbers.
        #[track_caller]
        pub fn $valnd(pts: impl ArrayList, c: impl ArrayLike) -> Result<Array> {
            Ok(algorithms::valnd::<$Basis>(pts.operands(), &c.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($grid2d),
            "(x, y, c)`: the values of a series in two variables, for each `x` with each `y`. ",
            "The coefficients are as in [`", stringify!($val2d), "`].")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($grid2d), ";")]
        #[doc = concat!("let values = ", stringify!($grid2d),
            "([0, 1], [0, 1, 2], np::ones((3, 3), ())?)?;")]
        /// assert_eq!(values.shape(), [2, 3]);
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If something does not consist of numbers.
        #[track_caller]
        pub fn $grid2d(
            x: impl ArrayLike,
            y: impl ArrayLike,
            c: impl ArrayLike,
        ) -> Result<Array> {
            let points = [x.operand(), y.operand()];
            Ok(algorithms::gridnd::<$Basis, 2>(points, &c.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($grid3d),
            "(x, y, z, c)`: the values of a series in three variables, for each `x` with each ",
            "`y` and each `z`. See [`", stringify!($grid2d), "`].")]
        ///
        /// # Errors
        /// If something does not consist of numbers.
        #[track_caller]
        pub fn $grid3d(
            x: impl ArrayLike,
            y: impl ArrayLike,
            z: impl ArrayLike,
            c: impl ArrayLike,
        ) -> Result<Array> {
            let points = [x.operand(), y.operand(), z.operand()];
            Ok(algorithms::gridnd::<$Basis, 3>(points, &c.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($vander),
            "(x, deg)`: the values of the ", $polynomials, " of the degrees 0 to `deg` at some ",
            "points, along a new last axis.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($vander), ";")]
        #[doc = concat!("assert_eq!(", stringify!($vander), "([2, 3], 2)?, ",
            stringify!($vander_result), ");")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// The product of this matrix with a series is the value of the series.
        ///
        /// # Errors
        /// If the degree is negative, or the points are no numbers.
        #[track_caller]
        pub fn $vander(x: impl ArrayLike, deg: impl Integer) -> Result<Array> {
            Ok(algorithms::vander::<$Basis>(&x.asarray(), deg.to_isize())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($vander2d),
            "(x, y, deg)`: the products of the ", $polynomials, " at `x` and at `y`, for all ",
            "combinations of their degrees. `deg` are the largest ones: `(3, 2)`.")]
        ///
        #[doc = concat!("The product of this matrix with the flattened coefficients of [`",
            stringify!($val2d), "`] is the value of that function.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($vander2d), ";")]
        #[doc = concat!("assert_eq!(", stringify!($vander2d),
            "([1, 2, 3], [4, 5, 6], (3, 2))?.shape(), [3, 12]);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If the points have different shapes or are no numbers, or a degree is negative.
        #[track_caller]
        pub fn $vander2d(
            x: impl ArrayLike,
            y: impl ArrayLike,
            deg: impl IntoShape,
        ) -> Result<Array> {
            let (points, degrees) = ([x.asarray(), y.asarray()], deg.into_shape().0);
            Ok(algorithms::vandernd::<$Basis, 2>(points, &degrees)?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($vander3d),
            "(x, y, z, deg)`: the same as [`", stringify!($vander2d), "`] with three variables.")]
        ///
        /// # Errors
        /// If the points have different shapes or are no numbers, or a degree is negative.
        #[track_caller]
        pub fn $vander3d(
            x: impl ArrayLike,
            y: impl ArrayLike,
            z: impl ArrayLike,
            deg: impl IntoShape,
        ) -> Result<Array> {
            let points = [x.asarray(), y.asarray(), z.asarray()];
            Ok(algorithms::vandernd::<$Basis, 3>(points, &deg.into_shape().0)?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($der),
            "(c, m, scl, axis)`: the derivative of a series.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($der), ";")]
        #[doc = concat!("assert_eq!(", stringify!($der), "([1, 2, 3], ())?, ",
            stringify!($der_result), ");")]
        #[doc = concat!("assert_eq!(", stringify!($der), "([1, 2, 3], 3)?, [0]);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If `m` is negative, there is no such axis, or these are no numbers.
        #[track_caller]
        pub fn $der(c: impl ArrayLike, options: impl Into<Der>) -> Result<Array> {
            Ok(algorithms::der::<$Basis>(&c.asarray(), &options.into())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($int),
            "(c, m, k, lbnd, scl, axis)`: an integral of a series: the one that is 0 at ",
            "`lbnd`.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($int), ";")]
        #[doc = concat!("assert_eq!(", stringify!($int), "([1, 2, 3], ())?.round(3)?, ",
            stringify!($int_result), ");")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If `m` is negative or smaller than the number of constants, `lbnd` or `scl` is no single
        /// number, there is no such axis, or something does not consist of numbers.
        #[track_caller]
        pub fn $int(c: impl ArrayLike, options: impl Into<Int>) -> Result<Array> {
            Ok(algorithms::int::<$Basis>(&c.asarray(), &options.into())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($fromroots),
            "(roots)`: the product of `x - root` for all roots, as ", $a_series, ".")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($fromroots), ";")]
        #[doc = concat!("assert_eq!(", stringify!($fromroots), "([-1, 1])?.round(3)?, ",
            stringify!($fromroots_result), ");")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If the roots have more than one dimension, or are no numbers.
        #[track_caller]
        pub fn $fromroots(roots: impl ArrayLike) -> Result<Array> {
            Ok(algorithms::fromroots::<$Basis>(&roots.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($companion),
            "(c)`: a matrix whose eigenvalues are the roots of a series.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::", stringify!($companion), ";")]
        #[doc = concat!("let expected = ", stringify!($companion_result), ";")]
        #[doc = concat!("assert_eq!(", stringify!($companion), "([1, 2, 3])?.round(3)?, expected);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// # Errors
        /// If the series has fewer than two coefficients or more than one dimension, or does not
        /// consist of numbers.
        #[track_caller]
        pub fn $companion(c: impl ArrayLike) -> Result<Array> {
            Ok(algorithms::companion::<$Basis>(&c.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($roots),
            "(c)`: the roots of a series, in ascending order.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::{", stringify!($fromroots), ", ",
            stringify!($roots), "};")]
        #[doc = concat!("let c = ", stringify!($fromroots), "([-1, 0, 1])?;")]
        #[doc = concat!("assert!(np::allclose(", stringify!($roots), "(c)?, [-1, 0, 1], ())?);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// Roots that are far away from 0, or that are several times the same, are not precise.
        ///
        /// # Errors
        /// If it is empty, has more than one dimension, or does not consist of numbers.
        #[track_caller]
        pub fn $roots(c: impl ArrayLike) -> Result<Array> {
            Ok(solving::roots::<$Basis>(&c.asarray())?)
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($fit),
            "(x, y, deg, rcond, w)`: ", $a_series, " of the degree `deg` that is as close as ",
            "possible to the values `y` at the points `x`.")]
        ///
        /// ```
        /// # use rustynumpy as np;
        #[doc = concat!("use np::polynomial::", $module, "::{", stringify!($fit), ", ",
            stringify!($val), "};")]
        /// let x = np::linspace(-1, 1, 20)?;
        #[doc = concat!("let y = ", stringify!($val), "(&x, [1, 2, 3], ())?;")]
        #[doc = concat!("assert!(np::allclose(", stringify!($fit),
            "(&x, &y, 2, ())?, [1, 2, 3], ())?);")]
        /// # Ok::<(), np::Error>(())
        /// ```
        ///
        /// The sum of the squares of the distances is as small as possible. If `y` has two
        /// dimensions, each column is for another series, which are the columns of the result.
        /// `deg` can also be a list of degrees: all other coefficients are 0, then.
        ///
        #[doc = concat!("This is a `RankWarning` if the points do not determine the series. For ",
            "`full=True` in Python, there is [`", stringify!($fit_full), "`].")]
        ///
        /// # Errors
        /// If the points do not have one dimension or there are none, the shapes do not fit
        /// together, or a degree is negative.
        #[track_caller]
        pub fn $fit(
            x: impl ArrayLike,
            y: impl ArrayLike,
            deg: impl ArrayLike,
            options: impl Into<Polyfit>,
        ) -> Result<Array> {
            let (x, y, deg) = (x.asarray(), y.asarray(), deg.asarray());
            Ok(solving::fit::<$Basis>(&x, &y, &deg, &options.into())?.coef())
        }

        #[doc = concat!("`np.polynomial.", $module, ".", stringify!($fit),
            "(x, y, deg, rcond, full=True, w=w)`: the result of [`", stringify!($fit),
            "`] and details about the calculation.")]
        ///
        /// # Errors
        #[doc = concat!("The same as those of [`", stringify!($fit), "`].")]
        #[track_caller]
        pub fn $fit_full(
            x: impl ArrayLike,
            y: impl ArrayLike,
            deg: impl ArrayLike,
            options: impl Into<Polyfit>,
        ) -> Result<(Array, FitStatus)> {
            let (x, y, deg) = (x.asarray(), y.asarray(), deg.asarray());
            Ok(solving::fit::<$Basis>(&x, &y, &deg, &options.into())?.full())
        }

        #[doc = concat!("Another name of [`trimcoef`](super::polyutils::trimcoef), which ",
            "removes small coefficients at the end.")]
        pub use super::polyutils::trimcoef as $trim;
    };
}
pub(super) use functions;

/// What the macro needs.
pub mod imports {
    pub use super::super::rules::{Point, Rules};
    pub use super::super::{Der, FitStatus, Int, Polyfit, Val};
    pub use crate::error::Result;
    pub use crate::{Array, ArrayLike, ArrayList, ArrayView, Integer, IntoInteger, IntoShape};
}
