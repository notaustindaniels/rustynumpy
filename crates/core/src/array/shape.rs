//! Reshaping and rearranging axes (`shape.c`, `fromnumeric.py`).

use super::NdArray;

impl NdArray {
    /// Reverse the axes (`a.T`).
    pub fn t(&self) -> NdArray {
        let mut v = self.view();
        v.shape.reverse();
        v.strides.reverse();
        v.update_flags();
        v
    }
}
