//! `solve_diophantine` and `internal_overlap`: the solver behind `shares_memory`
//! (`_core/src/common/mem_overlap.c`).

use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};
use rustynumpy_core::args::MAXDIMS;
use rustynumpy_core::array::overlap::{self, Overlap, Term};
use smallvec::SmallVec;

use crate::coerce;
use crate::parse_tuple;
use crate::runtime::args::{number, typed, with};
use crate::runtime::{Method, Object};

/// `PyLong_AsSsize_t`, which only takes integers.
pub(super) fn exact_index(object: &Object<'_>) -> PyResult<isize> {
    // SAFETY: a valid object.
    let value = unsafe { pyo3::ffi::PyLong_AsSsize_t(object.as_ptr()) };
    match PyErr::take(object.py()) {
        Some(error) if value == -1 => Err(error),
        _ => Ok(value),
    }
}

/// `solve_diophantine(A, U, b, max_work=-1, simplify=0, require_ub_nontrivial=0)`: integers with
/// `sum(A[i] * x[i]) == b` and `0 <= x[i] <= U[i]`, or `None`.
pub const SOLVE_DIOPHANTINE: Method =
    Method::varargs_keywords(c"solve_diophantine", |_, args, kwargs| {
        let py = args.py();
        let tuple = py.get_type::<PyTuple>();
        parse_tuple!(args, kwargs, c"O!O!n|nii",
            [c"A", c"U", c"b", c"max_work", c"simplify", c"require_ub_nontrivial"],
            a: typed(&tuple), ub: typed(&tuple), b: number(0isize), max_work: number(-1isize),
            simplify: number(0i32), require_ub_nontrivial: number(0i32));
        let (Some(a), Some(ub)) = (a, ub) else { unreachable!("required arguments") };
        let (a, ub) = (a.cast::<PyTuple>()?, ub.cast::<PyTuple>()?);
        if a.len() > 2 * MAXDIMS + 2 {
            return Err(PyValueError::new_err("too many terms in equation"));
        }
        if ub.len() != a.len() {
            return Err(PyValueError::new_err("A, U must be tuples of equal length"));
        }
        let mut terms: SmallVec<[Term; 10]> = SmallVec::new();
        for (a, ub) in a.iter().zip(ub.iter()) {
            terms.push(Term { a: exact_index(&a)? as i64, ub: exact_index(&ub)? as i64 });
        }
        let nontrivial = require_ub_nontrivial != 0;
        let solved = py.detach(|| {
            if simplify != 0 && !nontrivial {
                overlap::diophantine_simplify(&mut terms, b as i64)
                    .map_err(|_| Overlap::Overflow)?;
            }
            let mut x = vec![0i64; terms.len()];
            match overlap::solve_diophantine(&terms, b as i64, max_work, nontrivial, &mut x) {
                Overlap::Yes => Ok(x),
                other => Err(other),
            }
        });
        match solved {
            Ok(x) => Ok(PyTuple::new(py, x)?.into_any()),
            Err(Overlap::Invalid) => Err(PyValueError::new_err("Invalid arguments")),
            Err(Overlap::Overflow) => Err(PyOverflowError::new_err("Integer overflow")),
            Err(Overlap::TooHard) => Err(PyRuntimeError::new_err("Too much work done")),
            Err(Overlap::No | Overlap::Yes) => Ok(py.None().into_bound(py)),
        }
    });

/// `internal_overlap(self, max_work=-1)`: do different elements of an array share memory?
pub const INTERNAL_OVERLAP: Method =
    Method::varargs_keywords(c"internal_overlap", |_, args, kwargs| {
        let py = args.py();
        parse_tuple!(args, kwargs, c"O&|n", [c"self", c"max_work"],
            array: with(|object| coerce::to_array(object, None)), max_work: number(-1isize));
        let Some(array) = array else { unreachable!("a required argument") };
        if max_work < -2 {
            return Err(PyValueError::new_err("Invalid value for max_work"));
        }
        match overlap::solve_may_have_internal_overlap(&array, max_work) {
            Overlap::No => Ok(PyBool::new(py, false).to_owned().into_any()),
            Overlap::Yes => Ok(PyBool::new(py, true).to_owned().into_any()),
            Overlap::Overflow => {
                Err(PyOverflowError::new_err("Integer overflow in computing overlap"))
            }
            Overlap::TooHard => Err(PyValueError::new_err("Exceeded max_work")),
            Overlap::Invalid => Err(PyRuntimeError::new_err("Error in computing overlap")),
        }
    });
