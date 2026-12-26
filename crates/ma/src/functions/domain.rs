//! Where functions are not defined (`_DomainCheckInterval` and its neighbours in `ma/core.py`).

use rustynumpy_core::ufunc::UFunc;
use rustynumpy_core::{NdArray, Operand, Result, bail, errstate, umath};

use super::args::quietly;

/// The numbers for which a function of `numpy.ma` gives a result. It masks all others.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Domain {
    /// `a <= x <= b`
    Interval(f64, f64),
    /// Where the cosine of `x` is at least that far from zero.
    Tan(f64),
    /// `x > a`
    Greater(f64),
    /// `x >= a`
    GreaterEqual(f64),
    /// Two operands: those whose quotient is not too large. For `x / y`, this is
    /// `abs(y) > abs(x) * np.finfo(float).tiny`.
    SafeDivide,
}

impl Domain {
    /// The domain and the filler for elements outside of it that `numpy.ma` has for a ufunc.
    pub(super) fn of(ufunc: &UFunc) -> Option<(Domain, Operand)> {
        Some(match ufunc.name() {
            "sqrt" => (Domain::GreaterEqual(0.0), 0.0.into()),
            "log" | "log2" | "log10" => (Domain::Greater(0.0), 1.0.into()),
            "tan" => (Domain::Tan(1e-35), 0.0.into()),
            "arcsin" | "arccos" => (Domain::Interval(-1.0, 1.0), 0.0.into()),
            "arccosh" => (Domain::GreaterEqual(1.0), 1.0.into()),
            "arctanh" => (Domain::Interval(-1.0 + 1e-15, 1.0 - 1e-15), 0.0.into()),
            "divide" | "floor_divide" | "remainder" | "fmod" => (Domain::SafeDivide, 1.into()),
            _ => return None,
        })
    }

    /// Which elements of `args` are outside of the domain? NaN is not, but no function has a
    /// finite result for it. There is one operand, or two for [`Domain::SafeDivide`].
    pub fn excludes(&self, args: &[&NdArray]) -> Result<NdArray> {
        let expected = if *self == Domain::SafeDivide { 2 } else { 1 };
        if args.len() != expected {
            bail!(Type, "this domain has {expected} operands, but there are {}", args.len());
        }
        let x = args[0];
        if *self == Domain::SafeDivide {
            return errstate::ignoring(errstate::ALL, || {
                // Not a plain number, which would be zero in `float32`.
                let tolerance = NdArray::from_elem(f64::MIN_POSITIVE);
                let smallest = umath::multiply(umath::absolute(x)?, tolerance)?;
                umath::greater_equal(smallest, umath::absolute(args[1])?)
            });
        }
        quietly(|| match *self {
            Domain::Interval(a, b) => umath::logical_or(umath::greater(x, b)?, umath::less(x, a)?),
            Domain::Tan(eps) => umath::less(umath::absolute(umath::cos(x)?)?, eps),
            Domain::Greater(a) => umath::less_equal(x, a),
            Domain::GreaterEqual(a) => umath::less(x, a),
            Domain::SafeDivide => unreachable!("has two operands"),
        })
    }
}
