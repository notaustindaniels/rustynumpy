//! The module `numpy.fft._pocketfft_umath` (`_pocketfft_umath.cpp`).

use crate::prelude::*;
use crate::ufunc;
use rustynumpy_core::gufuncs::fft::all;

pub fn pocketfft_umath(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".fft._pocketfft_umath"))?;
    for entry in all() {
        let object = ufunc::with_doc(py, entry.ufunc.clone(), Some(entry.doc))?;
        m.setattr(&*entry.ufunc.name, object)?;
    }
    Ok(m)
}
