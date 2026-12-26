//! Generalised ufuncs of `numpy.linalg` and `numpy.fft` (`umath_linalg.cpp`,
//! `_pocketfft_umath.cpp`).

pub mod fft;
pub mod linalg;

use crate::dtype::TypeNum;
use crate::ufunc::Ufunc;
use smallvec::SmallVec;
use std::sync::Arc;

/// A ufunc and what NumPy's documentation says about it.
pub struct Documented {
    pub ufunc: Arc<Ufunc>,
    pub doc: &'static str,
}

/// The types that stand for NumPy's type characters.
fn types_of(chars: &str) -> SmallVec<[TypeNum; 8]> {
    chars
        .bytes()
        .map(|c| TypeNum::from_char(c).expect("a type character"))
        .collect()
}
