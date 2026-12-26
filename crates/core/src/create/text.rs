//! Rust values as elements of `StringDType` arrays: which of them NumPy stores as `str(value)`
//! (`PyArray_Pack`) and what that is for lists.

use super::nested::Nested;
use super::pack::{row, text_with_nulls};
use crate::array::NdArray;
use crate::dtype::{NaKind, TypeNum};
use crate::error::Result;
use crate::object::runtime;
use crate::operand::WeakScalar;
use crate::printing::{array_repr, array_str, scalar_repr};
use crate::pytext;
use crate::scalar::Scalar;
use crate::strings::vstring::setitem::{set_number, set_scalar, set_text};

/// Store single values and blocks of them in the `StringDType` array `out`, which may have more
/// dimensions at the end, along which they are repeated.
pub(super) fn store_texts(out: &NdArray, value: &Nested) -> Result<()> {
    let (values, typed) = match value {
        Nested::Int(number) => {
            let number = WeakScalar::Int(number.clone());
            for i in 0..out.size() {
                // SAFETY: an element of `out`.
                unsafe { set_number(out.dtype(), &number, out.ptr_flat(i))? };
            }
            return Ok(());
        }
        Nested::Values(a) => (a, false),
        Nested::Scalars(a) => (a, true),
        _ => unreachable!("not a block of values"),
    };
    let num = values.dtype().num();
    let na_is_text = out
        .dtype()
        .vstring_params()
        .na
        .as_ref()
        .is_some_and(|na| matches!(na.kind, NaKind::Str(_)));
    // Scalars of these types have no `setitem` function of their own.
    let is_cast = typed && matches!(num, TypeNum::String | TypeNum::Void | TypeNum::User);
    let is_block = num == TypeNum::Unicode && values.ndim() > 0 && !na_is_text && !typed;
    if is_cast || is_block {
        return out.assign(&values.with_inner_ones(out.ndim() - values.ndim())?);
    }
    let n = values.size();
    let repeat = out.size().checked_div(n).unwrap_or(0);
    let with_nulls = text_with_nulls(values);
    for i in 0..n {
        // SAFETY: an element of `values`.
        let value = match &with_nulls {
            Some(text) => text.clone(),
            None => unsafe { values.scalar_at(values.ptr_flat(i))? },
        };
        for k in 0..repeat {
            let dst = out.ptr_flat(i * repeat + k);
            // SAFETY: an element of `out`.
            unsafe {
                match &value {
                    Scalar::Object(value) => runtime().store(value, out.dtype(), dst)?,
                    value => set_scalar(out.dtype(), value, typed, dst)?,
                }
            }
        }
    }
    Ok(())
}

/// Store a list or an array with dimensions in the only element of `out`.
pub(super) fn store_list(out: &NdArray, value: &Nested) -> Result<()> {
    // SAFETY: the element of `out`.
    unsafe {
        set_text(out.dtype(), out.data_ptr(), || match value {
            Nested::Array(a) => array_str(a),
            value => repr(value),
        })
    }
}

/// Python's `repr` of a value.
fn repr(value: &Nested) -> Result<String> {
    let a = match value {
        Nested::Object(_, inner) => {
            return Err(crate::err!(NotImplemented, "eval {}", {
                let _ = inner;
                0
            }));
        }
        Nested::List(items) => {
            let items = items.iter().map(repr).collect::<Result<Vec<_>>>()?;
            return Ok(format!("[{}]", items.join(", ")));
        }
        Nested::Tuple(items) => {
            let items = items.iter().map(repr).collect::<Result<Vec<_>>>()?;
            let comma = if items.len() == 1 { "," } else { "" };
            return Ok(format!("({}{comma})", items.join(", ")));
        }
        Nested::Int(v) => return Ok(v.to_string()),
        Nested::Array(a) => return array_repr(a),
        Nested::Scalars(a) | Nested::Values(a) => a,
    };
    if a.ndim() > 0 {
        let rows = (0..a.shape()[0]).map(|i| repr(&value.same_kind(row(a, i)?)));
        return Ok(format!("[{}]", rows.collect::<Result<Vec<_>>>()?.join(", ")));
    }
    let scalar = match text_with_nulls(a) {
        Some(text) => text,
        None => a.to_scalar()?,
    };
    if matches!(value, Nested::Scalars(_)) {
        return scalar_repr(&scalar);
    }
    Ok(match &scalar {
        Scalar::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
        Scalar::F64(v) => pytext::repr_f64(*v),
        Scalar::C128(v) => pytext::repr_complex(v.re, v.im),
        Scalar::Str(v) => pytext::repr_str(v),
        Scalar::Bytes(v) => pytext::repr_bytes(v),
        Scalar::I32(v) => v.to_string(),
        Scalar::I64(v) => v.to_string(),
        other => scalar_repr(other)?,
    })
}
