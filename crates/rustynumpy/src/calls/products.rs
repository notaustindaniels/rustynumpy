//! Products of matrices and vectors.

use super::*;

/// `np.dot(a, b)`
pub fn dot(a: &ArrayView<'_>, b: &ArrayView<'_>) -> Result<Array> {
    // SAFETY: the arrays can be read, and the result was written completely.
    unsafe { wrap(engine::products::dot(a.raw(), b.raw())?) }
}

/// `np.inner(a, b)`
pub fn inner(a: &ArrayView<'_>, b: &ArrayView<'_>) -> Result<Array> {
    // SAFETY: as above.
    unsafe { wrap(engine::products::inner(a.raw(), b.raw())?) }
}

/// `np.vdot(a, b)`
pub fn vdot(a: &ArrayView<'_>, b: &ArrayView<'_>) -> Result<Array> {
    // SAFETY: as above.
    unsafe { wrap(engine::products::vdot(a.raw(), b.raw())?) }
}

/// `np.correlate(a, v, mode)`
pub fn correlate(a: &ArrayView<'_>, v: &ArrayView<'_>, mode: CorrelateMode) -> Result<Array> {
    // SAFETY: as above.
    unsafe { wrap(engine::products::correlate(a.raw(), v.raw(), mode)?) }
}

/// `np.einsum(subscripts, *operands)`, as a single step.
pub fn einsum<'a>(
    subscripts: &str,
    operands: &[ArrayView<'a>],
    dtype: Option<&DType>,
    order: Order,
    casting: Casting,
) -> Result<ArrayView<'a>> {
    use engine::einsum::{Options, Sum};
    let raws: Vec<RawArray> = operands.iter().map(|array| array.raw().clone()).collect();
    let options = Options {
        dtype: dtype.map(DType::engine),
        order,
        casting,
        out: None,
    };
    // SAFETY: the operands can be read. A view is one of the only operand, and a new array was
    // written completely.
    unsafe {
        match engine::einsum::einsum(subscripts.as_bytes(), &raws, options)? {
            Sum::View(view) => Ok(operands[0].with_raw(view)),
            Sum::New(array) => Ok(wrap(array)?.into()),
            Sum::Written => unreachable!("there is no `out`"),
        }
    }
}
