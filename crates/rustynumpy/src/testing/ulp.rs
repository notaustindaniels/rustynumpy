//! Distances in floats: "units in the last place".

use super::*;
use crate::args::IntoInteger;
use crate::args::options::options;
use crate::error::unwrap;
use crate::{Array, ArrayLike, ArrayView, Kind};
use rustynumpy_core::format::scalar::format_g;
use rustynumpy_core::{self as engine};

/// `np.testing.assert_array_almost_equal_nulp(x, y, nulp)`: panics unless the elements differ by at
/// most `nulp` times the distance between two neighbouring floats, which is 1 by default.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::array([1.0, 1e-10, 1e10]);
/// np::testing::assert_array_almost_equal_nulp(&x, &x + &x * (f64::EPSILON / 2.0), ());
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Panics
/// If the elements differ more, or the shapes do not fit together.
#[track_caller]
pub fn assert_array_almost_equal_nulp(
    x: impl ArrayLike,
    y: impl ArrayLike,
    nulp: impl IntoInteger,
) {
    let (x, y) = (x.asarray(), y.asarray());
    let nulp = nulp.into_integer().unwrap_or(1);
    let outcome = || -> Outcome {
        let (ax, ay) = (crate::absolute(&x)?, crate::absolute(&y)?);
        let larger = crate::where_(crate::greater(&ax, &ay)?, &ax, &ay)?;
        let limit = crate::multiply(nulp, crate::spacing(larger)?)?;
        let difference = crate::absolute(crate::subtract(&x, &y)?)?;
        if are_all_true(crate::less_equal(difference, limit)?)? {
            return Ok(());
        }
        let mut message = format!("Arrays are not equal to {nulp} ULP");
        if x.dtype().kind() != Kind::Complex && y.dtype().kind() != Kind::Complex {
            let largest: f64 = nulp_diff(&x, &y)?.max(())?.item()?;
            message.push_str(&format!(" (max is {})", format_g(largest, 6)));
        }
        Err(Stop::Differs(message))
    };
    finish(outcome());
}

options! {
    /// Options of [`assert_array_max_ulp`]. The limit can also be given directly.
    AssertArrayMaxUlp from integer(maxulp) {
        /// `maxulp=`: how many floats there may be between two elements.
        maxulp: integer = 1;
        /// `dtype=`: converts the arrays to this dtype first.
        dtype: dtype;
    }
}

/// `np.testing.assert_array_max_ulp(a, b, maxulp, dtype)`: panics if there are more than `maxulp`
/// floats between two elements, which is 1 by default. Returns these numbers.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::linspace(0.0, 1.0, 100)?;
/// let ulps = np::testing::assert_array_max_ulp(&a, np::arcsin(np::sin(&a)?)?, 4);
/// assert!(ulps.max(())?.item::<f64>()? <= 4.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// As in NumPy, the result has an additional axis of length 1 at the start.
///
/// # Panics
/// If the elements differ more, the shapes are not the same, or these are no floats.
#[track_caller]
pub fn assert_array_max_ulp(
    a: impl ArrayLike,
    b: impl ArrayLike,
    options: impl Into<AssertArrayMaxUlp>,
) -> Array {
    let options = options.into();
    let (a, b) = (a.asarray(), b.asarray());
    let differences = || -> engine::Result<Array> {
        match options.dtype.get()? {
            Some(dtype) => {
                let (a, b) = (a.astype(dtype)?, b.astype(dtype)?);
                nulp_diff(&a, &b)
            }
            None => nulp_diff(&a, &b),
        }
    };
    let differences = unwrap(differences());
    let largest = differences.to_vec::<f64>().unwrap_or_default();
    let largest = largest.into_iter().fold(0.0, f64::max);
    if largest > options.maxulp as f64 {
        panic!(
            "Arrays are not almost equal up to {} ULP (max difference is {} ULP)",
            format_g(options.maxulp as f64, 6),
            format_g(largest, 6)
        );
    }
    differences
}

/// How many floats there are between the elements.
fn nulp_diff(x: &ArrayView<'_>, y: &ArrayView<'_>) -> engine::Result<Array> {
    /// The bits as an integer that is larger for the next larger float.
    macro_rules! differences {
        ($float:ty, $int:ty, $dtype:expr) => {{
            let read = |array: &ArrayView<'_>| -> engine::Result<Vec<$int>> {
                let floats = array.astype($dtype)?.to_vec::<$float>()?;
                let ordered = floats.into_iter().map(|x| {
                    let x = if x.is_nan() { <$float>::NAN } else { x };
                    match x.to_bits() as $int {
                        bits if bits < 0 => <$int>::MIN.wrapping_sub(bits),
                        bits => bits,
                    }
                });
                Ok(ordered.collect())
            };
            let differences = read(x)?.into_iter().zip(read(y)?).map(|(x, y)| {
                let difference = x.wrapping_sub(y) as f64;
                difference.abs()
            });
            (Array::of_vec(differences.collect()), $dtype)
        }};
    }

    /// The type that both can be compared in: `common_type`.
    fn precision(array: &ArrayView<'_>) -> engine::Result<usize> {
        match array.dtype().kind() {
            Kind::SignedInteger | Kind::UnsignedInteger => Ok(8),
            Kind::Float => Ok(array.itemsize()),
            Kind::Complex => Ok(array.itemsize() / 2),
            _ => Err(engine::Error::type_(
                "can't get common type for non-numeric array",
            )),
        }
    }
    let size = precision(x)?.max(precision(y)?);
    if x.dtype().kind() == Kind::Complex || y.dtype().kind() == Kind::Complex {
        return Err(engine::Error::new(
            engine::ErrorKind::NotImplemented,
            "_nulp not implemented for complex array",
        ));
    }
    let mut shapes = [x, y].map(|array| crate::dims_of(array.shape()));
    shapes.iter_mut().for_each(|shape| shape.insert(0, 1));
    let [shape, other] = shapes;
    if shape != other {
        return Err(engine::Error::value(format!(
            "Arrays do not have the same shape: {} - {}",
            engine::dims::shape_string(&shape),
            engine::dims::shape_string(&other)
        )));
    }
    let (differences, dtype) = match size {
        2 => differences!(crate::float16, i16, crate::float16),
        4 => differences!(f32, i32, crate::float32),
        _ => differences!(f64, i64, crate::float64),
    };
    Ok(differences.astype(dtype)?.reshaped(&shape)?.into_owned())
}
