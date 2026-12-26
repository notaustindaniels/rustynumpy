//! What needs the eigenvalues of matrices or solves equations: roots, quadratures and fits.

use super::algorithms::{companion, der, positive, single_root, val, vander};
use super::polyutils::one_series;
use super::rules::Rules;
use super::{Der, FitStatus, Polyfit};
use crate::linalg::{eigvals, eigvalsh, lstsq};
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, Kind, s};
use rustynumpy_core::{Error, Result};

/// The points where a series is 0.
pub fn roots<B: Rules>(c: &ArrayView<'_>) -> Result<Array> {
    let c = one_series(c)?;
    let matrix = match c.size() {
        1 => return Ok(crate::zeros(0, c.dtype())?),
        2 => return single_root::<B>(&c),
        _ => B::companion(&c)?,
    };
    let matrix = match B::HAS_REVERSED_COMPANION {
        true => matrix.get(s![..;-1, ..;-1])?,
        false => matrix.view(),
    };
    let roots = crate::sort(eigvals(&matrix)?, ())?;
    match B::HAS_REAL_ROOTS {
        true => real_if_possible(roots, &matrix),
        false => Ok(roots),
    }
}

/// The eigenvalues of a real matrix as real numbers, if all of them are.
pub fn real_if_possible(eigenvalues: Array, matrix: &ArrayView<'_>) -> Result<Array> {
    if matrix.dtype().kind() == Kind::Complex || eigenvalues.imag()?.any(())?.truth()? {
        return Ok(eigenvalues);
    }
    Ok(eigenvalues.real()?.copy()?)
}

/// Divides by the largest absolute value, so that the products of such numbers do not overflow.
pub fn scaled(a: Array) -> Result<Array> {
    let largest = a.abs().max(())?;
    Ok(a / largest)
}

/// The points and weights of a quadrature. The sum of the weights is not the right one yet.
pub fn gauss<B: Rules>(degree: isize) -> Result<(Array, Array)> {
    let degree = positive(degree)?;
    let mut c = crate::zeros(degree + 1, ())?;
    c.set(degree, 1)?;
    // The companion matrix of a single polynomial is symmetric, so that this is precise.
    let mut x = eigvalsh(companion::<B>(&c)?, ())?;
    // One step of Newton's method makes the roots better.
    let derivative = der::<B>(&c, &Der::new())?;
    let slope = val::<B>(x.operand(), &derivative, true)?;
    x -= val::<B>(x.operand(), &c, true)? / &slope;
    let before = val::<B>(x.operand(), &c.get(1..)?, true)?;
    let weights = 1.0 / (scaled(before)? * scaled(slope)?);
    Ok((x, weights))
}

/// Makes points and weights symmetric, and gives the weights this sum.
pub fn symmetric_rule(x: &Array, weights: &Array, sum: f64) -> Result<(Array, Array)> {
    let mut weights = (weights + crate::flip(weights, ())?) / 2.0;
    let x = (x - crate::flip(x, ())?) / 2.0;
    weights *= sum / weights.sum(())?;
    Ok((x, weights))
}

/// The coefficients of the best approximation, with details about the calculation, and whether
/// they are uncertain.
pub struct Fit {
    coef: Array,
    status: FitStatus,
    is_poor: bool,
}

impl Fit {
    /// The result with `full=False`, where a warning tells about the problem.
    pub fn coef(self) -> Array {
        if self.is_poor {
            warn(WarningKind::Rank, "The fit may be poorly conditioned");
        }
        self.coef
    }

    /// The result with `full=True`.
    pub fn full(self) -> (Array, FitStatus) {
        (self.coef, self.status)
    }
}

/// The series that is closest to some points.
pub fn fit<B: Rules>(
    x: &ArrayView<'_>,
    y: &ArrayView<'_>,
    deg: &ArrayView<'_>,
    options: &Polyfit,
) -> Result<Fit> {
    let x = crate::add(x, 0.0)?;
    let y = crate::add(y, 0.0)?;
    if deg.ndim() > 1 || !deg.dtype().kind().is_integer() || deg.size() == 0 {
        return Err(Error::type_(
            "deg must be an int or non-empty 1-D array of int",
        ));
    }
    let degrees = crate::sort(crate::atleast_1d(deg), ())?;
    if degrees.get(0)?.less(0).truth()? {
        return Err(Error::value("expected deg >= 0"));
    }
    check_points(&x, &y)?;
    let largest: isize = degrees.get(-1)?.item()?;
    let mut matrix = vander::<B>(&x, largest)?;
    let has_gaps = deg.ndim() > 0;
    if has_gaps {
        matrix = matrix.get((.., &degrees))?.into_owned();
    }
    // The points are along the last axis from here on, like the weights.
    let (mut matrix, mut values) = (matrix.t(), y.t());
    if let Some(w) = options.weights(
        x.size(),
        "expected 1D vector for w",
        "expected x and w to have same length",
    )? {
        matrix = (matrix * &w).into();
        values = (values * w).into();
    }
    let squares = match matrix.dtype().kind() {
        Kind::Complex => crate::square(matrix.real()?)? + crate::square(matrix.imag()?)?,
        _ => crate::square(&matrix)?,
    };
    let mut scale = crate::sqrt(squares.sum(1)?)?;
    scale.set(scale.equal(0), 1)?;
    let rcond = options.precision(&x)?;
    let solution = lstsq(matrix.t() / &scale, values.t(), rcond)?;
    let mut coef = (solution.x.t() / scale).t().into_owned();
    let is_poor = solution.rank != degrees.size();
    if has_gaps {
        let mut shape = coef.shape().to_vec();
        shape[0] = largest as usize + 1;
        let mut all = crate::zeros(shape, coef.dtype())?;
        all.set(&degrees, coef)?;
        coef = all;
    }
    Ok(Fit {
        coef,
        status: FitStatus {
            residuals: solution.residuals,
            rank: solution.rank,
            singular_values: solution.s,
            rcond,
        },
        is_poor,
    })
}

/// Looks at the shapes of the points.
pub fn check_points(x: &Array, y: &Array) -> Result<()> {
    let message = if x.ndim() != 1 {
        "expected 1D vector for x"
    } else if x.size() == 0 {
        "expected non-empty vector for x"
    } else if y.ndim() < 1 || y.ndim() > 2 {
        "expected 1D or 2D array for y"
    } else if x.shape()[0] != y.shape()[0] {
        "expected x and y to have same length"
    } else {
        return Ok(());
    };
    Err(Error::type_(message))
}

impl Polyfit {
    /// `w` as floats. The errors are not the same for all functions.
    pub(crate) fn weights(
        &self,
        len: usize,
        wrong_ndim: &'static str,
        wrong_len: &'static str,
    ) -> Result<Option<Array>> {
        let Some(w) = &self.w else {
            return Ok(None);
        };
        let w = crate::add(w, 0.0)?;
        if w.ndim() != 1 {
            return Err(Error::type_(wrong_ndim));
        }
        if w.size() != len {
            return Err(Error::type_(wrong_len));
        }
        Ok(Some(w))
    }

    /// `rcond`, which depends on the number of points and their dtype by default.
    pub(crate) fn precision(&self, x: &Array) -> Result<f64> {
        match self.rcond {
            Some(rcond) => Ok(rcond),
            None => Ok(x.size() as f64 * crate::finfo(x.dtype())?.eps),
        }
    }
}
