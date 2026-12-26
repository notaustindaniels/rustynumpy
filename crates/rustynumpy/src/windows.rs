//! Window functions (`numpy/lib/_function_base_impl.py`).

use crate::args::Integer;
use crate::error::Result;
use crate::{Array, cos, pi};

/// A window with `m` values, which are 1 if there is only one. The function calculates them from
/// `n = 1 - m, 3 - m, ..., m - 1` and `m - 1`.
fn window(m: isize, values: impl FnOnce(Array, f64) -> Result<Array>) -> Result<Array> {
    match m {
        ..1 => crate::zeros(0, ()),
        1 => crate::ones(1, ()),
        _ => {
            let m = m as f64;
            values(crate::arange((1.0 - m, m, 2.0))?, m - 1.0)
        }
    }
}

/// `np.bartlett(M)`: the Bartlett window with `m` values, a triangle that starts and ends with 0.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::bartlett(5)?, [0.0, 0.5, 1.0, 0.5, 0.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn bartlett(m: impl Integer) -> Result<Array> {
    window(m.to_isize(), |n, last| {
        let slope = &n / last;
        crate::where_(n.less_equal(0), 1 + &slope, 1 - &slope)
    })
}

/// `np.blackman(M)`: the Blackman window with `m` values, a sum of three cosines.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::allclose(np::blackman(5)?, [0.0, 0.34, 1.0, 0.34, 0.0], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn blackman(m: impl Integer) -> Result<Array> {
    window(m.to_isize(), |n, last| {
        let (first, second) = (cos(pi * &n / last)?, cos(2.0 * pi * &n / last)?);
        Ok(0.42 + 0.5 * first + 0.08 * second)
    })
}

/// `np.hamming(M)`: the Hamming window with `m` values, a cosine that does not quite reach 0.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::allclose(np::hamming(5)?, [0.08, 0.54, 1.0, 0.54, 0.08], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn hamming(m: impl Integer) -> Result<Array> {
    window(
        m.to_isize(),
        |n, last| Ok(0.54 + 0.46 * cos(pi * n / last)?),
    )
}

/// `np.hanning(M)`: the Hann window with `m` values, a cosine that starts and ends with 0.
///
/// ```
/// # use rustynumpy as np;
/// assert!(np::allclose(np::hanning(5)?, [0.0, 0.5, 1.0, 0.5, 0.0], ())?);
///
/// // The spectrum of a signal, without the effects of its ends.
/// let signal = np::sin(np::arange(256)? * 0.5)?;
/// let windowed = &signal * np::hanning(signal.size())?;
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn hanning(m: impl Integer) -> Result<Array> {
    window(m.to_isize(), |n, last| Ok(0.5 + 0.5 * cos(pi * n / last)?))
}

/// `np.kaiser(M, beta)`: the Kaiser window with `m` values. The larger `beta` is, the narrower is
/// the window: 0 is a rectangle, and 14 a good value to start with.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::kaiser(3, 0)?, [1.0, 1.0, 1.0]);
/// assert!(np::allclose(np::kaiser(3, 14)?, [7.72686684e-06, 1.0, 7.72686684e-06], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn kaiser(m: impl Integer, beta: impl Into<f64>) -> Result<Array> {
    let (m, beta) = (m.to_isize(), beta.into());
    if m == 1 {
        return crate::ones(1, ());
    }
    let middle = (m as f64 - 1.0) / 2.0;
    let place = (crate::arange((0.0, m as f64))? - middle) / middle;
    crate::divide(
        crate::i0(beta * crate::sqrt(1 - place.pow(2.0))?)?,
        crate::i0(beta)?,
    )
}
