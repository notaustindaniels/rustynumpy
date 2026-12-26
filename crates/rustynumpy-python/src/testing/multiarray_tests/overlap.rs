//! The equations behind `np.shares_memory` (`mem_overlap.c`).

use crate::array::ctors::as_any_array;
use crate::prelude::*;
use crate::support::convert::{parsed_index, parsed_int, parsed_ssize, wrong_argument};
use crate::support::detach_if;
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyValueError};
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::overlap::{
    self, MAY_SHARE_EXACT, Overlap, Term, solve_may_have_internal_overlap,
};

/// The most terms that comparing two arrays can lead to.
const MAX_TERMS: usize = 2 * MAXDIMS + 2;

/// `solve_diophantine(A, U, b, max_work=-1, simplify=0, require_ub_nontrivial=0)`:
/// integers with `sum(A[i] * x[i]) == b` and `0 <= x[i] <= U[i]`, or `None`.
pub fn solve_diophantine<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let tuple = |obj: &Obj<'py>, position| {
        obj.cast::<PyTuple>()
            .cloned()
            .map_err(|_| wrong_argument("", position, "tuple", obj))
    };
    let (a, ub, b, max_work, simplify, nontrivial) = args.parse_c_with(
        "",
        ["A", "U", "b"],
        ["max_work", "simplify", "require_ub_nontrivial"],
        |[a, ub, b], [max_work, simplify, nontrivial]| {
            Ok((
                tuple(a?, 1)?,
                tuple(ub?, 2)?,
                parsed_ssize(b?)? as i64,
                max_work.map_or(Ok(MAY_SHARE_EXACT), parsed_ssize)?,
                simplify.map_or(Ok(0), parsed_int)? != 0,
                nontrivial.map_or(Ok(0), parsed_int)? != 0,
            ))
        },
    )?;
    if a.len() > MAX_TERMS {
        return Err(PyValueError::new_err("too many terms in equation"));
    }
    if a.len() != ub.len() {
        return Err(PyValueError::new_err("A, U must be tuples of equal length"));
    }
    let mut terms = a
        .iter()
        .zip(ub.iter())
        .map(|(a, ub)| {
            Ok(Term {
                a: parsed_index(&a)? as i64,
                ub: parsed_index(&ub)? as i64,
            })
        })
        .collect::<PyResult<SmallVec<[Term; 12]>>>()?;
    let mut x: SmallVec<[i64; 12]> = SmallVec::from_elem(0, terms.len());
    let answer = py.detach(|| {
        if simplify && !nontrivial && overlap::simplify(&mut terms, b).is_none() {
            return Overlap::Overflow;
        }
        overlap::solve_diophantine(&terms, b, max_work, nontrivial, &mut x)
    });
    match answer {
        Overlap::Yes => Ok(PyTuple::new(py, &x[..terms.len()])?.into_any()),
        Overlap::No => Ok(py.None().into_bound(py)),
        Overlap::Error => Err(PyValueError::new_err("Invalid arguments")),
        Overlap::Overflow => Err(PyOverflowError::new_err("Integer overflow")),
        Overlap::TooHard => Err(PyRuntimeError::new_err("Too much work done")),
    }
}

/// `internal_overlap(self, max_work=-1)`: whether two elements of an array share
/// memory.
pub fn internal_overlap<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([array], [max_work]) = args.parse_c("", ["self"], ["max_work"])?;
    let array = as_any_array(array)?;
    let max_work = max_work.map_or(Ok(MAY_SHARE_EXACT), parsed_ssize)?;
    if max_work < -2 {
        return Err(PyValueError::new_err("Invalid value for max_work"));
    }
    let raw = array.raw();
    let answer = detach_if(py, max_work != 0, || {
        solve_may_have_internal_overlap(&raw, max_work)
    });
    match answer {
        Overlap::Yes | Overlap::No => Ok(PyBool::new(py, answer == Overlap::Yes)
            .to_owned()
            .into_any()),
        Overlap::Overflow => Err(PyOverflowError::new_err(
            "Integer overflow in computing overlap",
        )),
        Overlap::TooHard => Err(PyValueError::new_err("Exceeded max_work")),
        Overlap::Error => Err(PyRuntimeError::new_err("Error in computing overlap")),
    }
}
