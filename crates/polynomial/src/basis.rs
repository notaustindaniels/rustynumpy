//! What a basis has to know (the abstract methods of `ABCPolyBase` in
//! `numpy/polynomial/_polybase.py`), and the functions that follow from it.
//!
//! # Adding a basis
//!
//! [`polynomial`](crate::polynomial) is the model. A module needs three things:
//!
//! 1. A type without values, say `ChebyshevBasis`, that implements [`Basis`]. The required items
//!    are the constants, and only those parts of the algorithms that differ between bases. Write
//!    [`Basis::eval`] with [`Num`], so that it takes points as well as other series; the frames
//!    around the steps (checks, dtypes, axes, the loop over `m`) are done.
//! 2. `pub type Chebyshev = Series<ChebyshevBasis>;`, which has all methods and operators.
//! 3. A call of [`basis_functions!`](crate::basis_functions) with the names of the constants and
//!    functions of the module. It writes them all, with their documentation.
//!
//! The provided methods have the behaviour of `polyutils.py`. Override those that the basis does
//! in its own way, like Chebyshev series do for `mul`, `div` and `pow`.
//!
//! The tests are shared as well: `tools/golden/polynomial_cases.py` records the cases of any module,
//! and `tests/polynomial/common.rs` replays them. `main.rs` next to it shows how for power series.

use std::fmt::Debug;

use rustynumpy_core::create::IntoArray;
use rustynumpy_core::{DType, NdArray, Operand, Result, bail};

use crate::generic::{self, DerOpts, FitOpts, FitResult, IntOpts, RootsPlan};
use crate::num::Num;
use crate::number;
use crate::polyutils::one_series;

/// A basis of polynomials: the algorithms behind a [`Series`](crate::series::Series).
///
/// Coefficients start with that of the lowest degree. See the [module](self) for how to add one.
pub trait Basis: Copy + Debug + 'static {
    /// Name of the series class: `"Polynomial"`.
    const CLASS_NAME: &'static str;
    /// Name of its module in `numpy.polynomial`: `"polynomial"`.
    const MODULE: &'static str;
    /// The letter for members of the basis in texts, like the T of Chebyshev series. Without one
    /// the terms are powers.
    const BASIS_NAME: Option<&'static str>;
    /// The domain that series have by default.
    const DOMAIN: [f64; 2];
    /// The window that series have by default.
    const WINDOW: [f64; 2] = Self::DOMAIN;
    /// Largest exponent of the operator `**` of series.
    const MAXPOWER: i64 = 100;
    /// Largest exponent of the function `*pow` unless told otherwise; `None` for no limit.
    const POW_LIMIT: Option<i64> = Some(16);
    /// How to get roots from the companion matrix.
    const ROOTS: RootsPlan;

    /// `*line(off, scl)`: the series of `off + scl * x`.
    fn line(off: &Operand, scl: &Operand) -> Result<NdArray>;

    /// `*mulx` for coefficients that [`as_series`](crate::polyutils::as_series) returned and that
    /// are not just a zero.
    fn mulx_series(c: &NdArray) -> Result<NdArray>;

    /// `*mul(c1, c2)`: the product of two series.
    fn mul(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray>;

    /// The recursion of `*val`: the value of the series with coefficients `c`, at least one, at
    /// `x`. All are numbers or arrays that broadcast, or series of a basis `K`.
    ///
    /// The order of the operations and of their operands decides about the last bits of results,
    /// so take both from NumPy.
    fn eval<K: Basis>(x: &Num<K>, c: &[Num<K>]) -> Result<Num<K>>;

    /// One derivative along the first axis of `c`, which has at least two rows and may be
    /// overwritten. The result has one row less.
    fn der_step(c: &NdArray) -> Result<NdArray>;

    /// One integral along the first axis of `c`, whatever its constant. The result has one row
    /// more.
    fn int_step(c: &NdArray) -> Result<NdArray>;

    /// Fill the rows `v[1]` to `v[deg]` with the polynomials of these degrees at the points `x`,
    /// where `deg` is at least 1. All rows have the shape and dtype of `x`, and `v[0]` is 1.
    fn vander_fill(v: &NdArray, x: &NdArray, deg: usize) -> Result<()>;

    /// The root of the series `c0, c1`.
    fn linear_root(c0: &Operand, c1: &Operand) -> Result<Operand> {
        number::divide(&number::negative(c0)?, c1)
    }

    /// The `n` times `n` companion matrix of a series with `n + 1 > 2` coefficients.
    fn companion_matrix(c: &NdArray, n: usize) -> Result<NdArray>;

    // ---- what follows from the above ----

    /// `*mulx(c)`: the series times x.
    fn mulx(c: impl IntoArray) -> Result<NdArray> {
        let c = one_series(c)?;
        if c.size() == 1 && number::equals(&generic::row(&c, 0)?, 0)? {
            return Ok(c);
        }
        Self::mulx_series(&c)
    }
    /// `*add(c1, c2)`
    fn add(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        generic::add(c1, c2)
    }
    /// `*sub(c1, c2)`
    fn sub(c1: impl IntoArray, c2: impl IntoArray) -> Result<NdArray> {
        generic::sub(c1, c2)
    }
    /// `*div(c1, c2)`: quotient and remainder.
    fn div(c1: impl IntoArray, c2: impl IntoArray) -> Result<(NdArray, NdArray)> {
        generic::div(|a, b| Self::mul(a, b), c1, c2)
    }
    /// `*pow(c, pow, maxpower)`
    fn pow(c: impl IntoArray, pow: impl Into<Operand>, maxpower: Option<i64>) -> Result<NdArray> {
        generic::pow(|a, b| Self::mul(a, b), c, pow, maxpower)
    }
    /// `*val(x, c, tensor)`. Without dtype if neither the point nor any coefficient has one,
    /// which takes coefficients that are objects.
    fn val(x: &Operand, c: impl IntoArray, tensor: bool) -> Result<Operand> {
        Self::val_at(&Num::Value(x.clone()), x.shape().len(), c, tensor)
    }
    /// [`Basis::val`] for points with `ndim` axes, as numbers or as an array for certain.
    fn val_at(
        x: &Num<Self>,
        ndim: usize,
        c: impl IntoArray,
        tensor: bool,
    ) -> Result<Operand> {
        let mut c = generic::inexact(c, false)?;
        if tensor && ndim > 0 {
            let mut shape = c.shape().to_vec();
            shape.resize(c.ndim() + ndim, 1);
            c = c.reshape(shape)?;
        }
        let rows = (0..c.shape()[0] as isize).map(|i| Ok(Num::Value(generic::row(&c, i)?)));
        let rows = rows.collect::<Result<Vec<Num<Self>>>>()?;
        if rows.is_empty() {
            // The recursions other than that of powers start with the last two coefficients.
            let first = if Self::BASIS_NAME.is_none() { -1 } else { -2 };
            bail!(Index, "index {first} is out of bounds for axis 0 with size 0");
        }
        match Self::eval(x, &rows)? {
            Num::Value(v) => Ok(v),
            Num::Array(_) | Num::Series(_) => unreachable!("arithmetic of numbers has values"),
        }
    }
    /// [`Basis::val`] as an array.
    fn val_array(x: &Operand, c: impl IntoArray, tensor: bool) -> Result<NdArray> {
        as_array(Self::val(x, c, tensor)?)
    }
    /// [`Basis::val_array`] for points that are an array for certain, even without axes.
    fn val_at_array(x: &NdArray, c: impl IntoArray, tensor: bool) -> Result<NdArray> {
        as_array(Self::val_at(&Num::Array(x.clone()), x.ndim(), c, tensor)?)
    }
    /// `*der(c, m, scl, axis)`
    fn der(c: impl IntoArray, opts: &DerOpts) -> Result<NdArray> {
        generic::der(Self::der_step, c, opts)
    }
    /// `*int(c, m, k, lbnd, scl, axis)`
    fn int(c: impl IntoArray, opts: &IntOpts) -> Result<NdArray> {
        generic::int(Self::int_step, |x, c| Self::val(x, c, true), c, opts)
    }
    /// `*vander(x, deg)`
    fn vander(x: impl IntoArray, deg: impl Into<Operand>) -> Result<NdArray> {
        generic::vander(Self::vander_fill, x, deg)
    }
    /// `*fit(x, y, deg, rcond, full, w)`
    fn fit(
        x: impl IntoArray,
        y: impl IntoArray,
        deg: impl IntoArray,
        opts: &FitOpts,
    ) -> Result<FitResult> {
        generic::fit(|x, deg| Self::vander(x, deg), x, y, deg, opts)
    }
    /// `*companion(c)`
    fn companion(c: impl IntoArray) -> Result<NdArray> {
        generic::companion(Self::linear_root, Self::companion_matrix, c)
    }
    /// `*roots(c)`
    fn roots(c: impl IntoArray) -> Result<NdArray> {
        generic::roots(Self::linear_root, |c| Self::companion(c), Self::ROOTS, c)
    }
    /// `*fromroots(roots)`
    fn fromroots(roots: impl IntoArray) -> Result<NdArray> {
        generic::fromroots(Self::line, |a, b| Self::mul(a, b), roots)
    }
}

/// A value as an array. If it has no dtype, it is the object that the arithmetic of objects made.
fn as_array(v: Operand) -> Result<NdArray> {
    match v {
        Operand::Array(a) => Ok(a),
        Operand::Weak(v) => v.to_array(&DType::OBJECT),
    }
}
