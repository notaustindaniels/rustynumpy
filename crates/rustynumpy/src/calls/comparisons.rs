//! Comparisons of whole arrays.

use super::*;

/// `np.array_equal(a, b)`: whether the shapes are the same, and all elements are equal.
pub fn array_equal(a: &Operand<'_>, b: &Operand<'_>) -> Result<bool> {
    let (x, y) = (to_array(a), to_array(b));
    if x.raw().shape != y.raw().shape {
        return Ok(false);
    }
    let equal = equal(a, b, true)?;
    let all = reduce(
        crate::ufunc::LOGICAL_AND.engine(),
        &equal,
        &Reduce::default(),
    )?;
    Ok(count_nonzero(&all)? > 0)
}

/// `a == b`, element by element, or `a != b` if `expected` is false (`array_richcompare`).
///
/// Unlike the ufuncs, this compares structured arrays, and elements without a common dtype are
/// not equal.
pub fn equal(a: &Operand<'_>, b: &Operand<'_>, expected: bool) -> Result<Array> {
    let is_void = |operand: &Operand<'_>| match op_type(operand) {
        OpType::Concrete(dtype) => dtype.num() == TypeNum::Void,
        _ => false,
    };
    match (is_void(a), is_void(b)) {
        (false, false) => {}
        (true, true) => return equal_voids(&to_array(a), &to_array(b), expected),
        _ => {
            return Err(Error::type_(
                "Cannot compare structured or void to non-void arrays.",
            ));
        }
    }
    let function = match expected {
        true => crate::ufunc::EQUAL.engine(),
        false => crate::ufunc::NOT_EQUAL.engine(),
    };
    match ufunc_ref(function, &[a, b]) {
        Ok(mut results) => Ok(results.pop().expect("there is one result")),
        Err(error) if is_without_loop(&error) => {
            filled_with_bool(&broadcast_shape(&[&to_array(a), &to_array(b)])?, !expected)
        }
        Err(error) => Err(error),
    }
}

/// Whether a ufunc failed because it has no loop for these dtypes.
fn is_without_loop(error: &Error) -> bool {
    matches!(
        error.ufunc_details(),
        Some(engine::error::UFuncError::NoLoop { .. })
    )
}

/// A new array of booleans that are all the same.
fn filled_with_bool(shape: &[isize], value: bool) -> Result<Array> {
    let mut result = Array::zeroed(shape, &crate::dtype::bool)?;
    if value {
        assign(
            &mut *result.elements_mut()?,
            &Operand::Number(Number::Int(1)),
        )?;
    }
    Ok(result)
}

/// Compares elements that have fields, or are only bytes (`_void_compare`).
fn equal_voids(a: &ArrayView<'_>, b: &ArrayView<'_>, expected: bool) -> Result<Array> {
    let (Some(a_fields), Some(b_fields)) = (a.raw().dtype.fields(), b.raw().dtype.fields()) else {
        if a.raw().dtype.fields().is_some() || b.raw().dtype.fields().is_some() {
            return Err(Error::type_(
                "Cannot compare structured with unstructured void arrays. (unreachable error, \
                 please report to NumPy devs.)",
            ));
        }
        if a.itemsize() != b.itemsize() {
            return Err(Error::type_(
                "cannot compare unstructured voids of different length. Use bytes to compare. \
                 (This may return array of False in the future.)",
            ));
        }
        let op = match expected {
            true => CompareOp::Eq,
            false => CompareOp::Ne,
        };
        // SAFETY: the arrays can be read, and the result was written completely.
        return unsafe {
            let result = engine::strings::compare_arrays(a.raw(), b.raw(), op, false)?;
            wrap(result.expect("both are of the same type"))
        };
    };
    if engine::dtype::promote_types(&a.raw().dtype, &b.raw().dtype).is_err() {
        return Err(Error::type_(
            "Cannot compare structured arrays unless they have a common dtype.  I.e. \
             `np.result_type(arr1, arr2)` must be defined.",
        ));
    }
    let ndim = a.ndim().max(b.ndim());
    // All fields have to be equal, or one of them different.
    let combine = match expected {
        true => crate::ufunc::LOGICAL_AND.engine(),
        false => crate::ufunc::LOGICAL_OR.engine(),
    };
    let mut result: Option<Array> = None;
    for (a_field, b_field) in a_fields.iter().zip(b_fields) {
        let (a, b) = (field(a, &a_field.name)?, field(b, &b_field.name)?);
        let mut fields_equal = equal(&Operand::Borrowed(&a), &Operand::Borrowed(&b), expected)?;
        if fields_equal.ndim() > ndim {
            // So do all elements of a subarray.
            let axes: Vec<usize> = (ndim..fields_equal.ndim()).collect();
            fields_equal = reduce(combine, &fields_equal, &Reduce::new().axis(axes))?;
        }
        result = Some(match result {
            Some(result) => {
                let operands = [
                    &Operand::Borrowed(&result),
                    &Operand::Borrowed(&fields_equal),
                ];
                ufunc_ref(combine, &operands)?
                    .pop()
                    .expect("there is one result")
            }
            None => fields_equal,
        });
    }
    match result {
        Some(result) => Ok(result),
        // Without fields everything is equal.
        None => filled_with_bool(&broadcast_shape(&[a, b])?, expected),
    }
}
