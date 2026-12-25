//! Python's `repr` and `str` of arrays as `Debug` and `Display`
//! (`arrayprint.py`).

use std::fmt;

use super::NdArray;

/// Placeholder until arrays can be printed like in NumPy.
impl fmt::Debug for NdArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NdArray(shape={:?}, dtype={})", self.shape(), self.dtype())
    }
}
