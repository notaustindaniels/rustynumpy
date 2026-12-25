//! Indexing with integers, slices, `...` and new axes, which gives views.

use super::Index;
use crate::args::{Dims, Strides};
use crate::array::NdArray;
use crate::error::Result;

/// `a[index]` for an index without arrays and field names.
pub(super) fn view(a: &NdArray, index: &[Index]) -> Result<NdArray> {
    let used = index.iter().filter(|i| matches!(i, Index::Int(_) | Index::Slice(_))).count();
    if index.iter().filter(|i| matches!(i, Index::Ellipsis)).count() > 1 {
        crate::bail!(Index, "an index can only have a single ellipsis ('...')");
    }
    if used > a.ndim() {
        crate::bail!(
            Index,
            "too many indices for array: array is {}-dimensional, but {used} were indexed",
            a.ndim()
        );
    }
    let (mut shape, mut strides) = (Dims::new(), Strides::new());
    let (mut offset, mut axis) = (0isize, 0);
    let keep = |shape: &mut Dims, strides: &mut Strides, axis: usize| {
        shape.push(a.shape()[axis]);
        strides.push(a.strides()[axis]);
    };
    for entry in index {
        match *entry {
            Index::NewAxis => {
                shape.push(1);
                strides.push(0);
            }
            Index::Ellipsis => {
                for _ in used..a.ndim() {
                    keep(&mut shape, &mut strides, axis);
                    axis += 1;
                }
            }
            Index::Int(i) => {
                let n = a.shape()[axis] as isize;
                if i < -n || i >= n {
                    crate::bail!(Index, "index {i} is out of bounds for axis {axis} with size {n}");
                }
                offset += (if i < 0 { i + n } else { i }) * a.strides()[axis];
                axis += 1;
            }
            Index::Slice(s) => {
                let (start, step, count) = s.indices(a.shape()[axis])?;
                if count == 0 {
                    // As in NumPy: no offset, and the old stride.
                    strides.push(a.strides()[axis]);
                } else {
                    offset += start * a.strides()[axis];
                    strides.push(a.strides()[axis].wrapping_mul(step));
                }
                shape.push(count);
                axis += 1;
            }
            Index::Array(_) | Index::Field(_) | Index::Fields(_) => {
                unreachable!("not a basic index")
            }
        }
    }
    while axis < a.ndim() {
        keep(&mut shape, &mut strides, axis);
        axis += 1;
    }
    a.view_layout(offset, shape, strides)
}
