//! The functions of `numpy.linalg.lapack_lite` (`linalg/lapack_litemodule.c`,
//! `linalg/lapack_lite/python_xerbla.c`).
//!
//! Wrong arguments are a `ValueError` with the text of NumPy's `xerbla`. In NumPy the one of the
//! BLAS library may take its place: that of OpenBLAS prints the text and goes on. NumPy
//! believes the dimensions it is told; here arrays that are too small for them are a `LapackError`,
//! as is a read-only array for results.

use std::ffi::c_long;

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustynumpy_core::array::ArrayFlags;
use rustynumpy_core::element::Element;
use rustynumpy_core::{NdArray, c128};
use rustynumpy_linalg::lapack::lite::{self, Failure, GelsdArrays, LiteScalar, Memory};

use crate::array;
use crate::module::linalg::lapack_error;
use crate::parse_tuple;
use crate::runtime::Object;
use crate::runtime::args::{number, required};

/// The name of a type in the messages.
trait Named: Element {
    const NAME: &'static str;
}
impl Named for f64 {
    const NAME: &'static str = "NPY_DOUBLE";
}
impl Named for c128 {
    const NAME: &'static str = "NPY_CDOUBLE";
}
impl Named for i32 {
    const NAME: &'static str = "NPY_INT";
}

fn refuse(py: Python<'_>, message: String) -> PyErr {
    match lapack_error(py) {
        Ok(class) => match class.cast_into() {
            Ok(class) => PyErr::from_type(class, message),
            Err(error) => error.into(),
        },
        Err(error) => error,
    }
}

/// An array argument with elements of type `T` (`check_object`). The handle keeps the memory.
fn check<T: Named>(object: &Object<'_>, name: &str, function: &str) -> PyResult<NdArray> {
    let refuse = |message: String| Err(refuse(object.py(), message));
    let Some(array) = array::extract(object) else {
        return refuse(format!("Expected an array for parameter {name} in lapack_lite.{function}"));
    };
    if !array.flags().contains(ArrayFlags::C_CONTIGUOUS) {
        return refuse(format!("Parameter {name} is not contiguous in lapack_lite.{function}"));
    }
    if array.dtype().num() != T::NUM {
        let expected = T::NAME;
        return refuse(format!(
            "Parameter {name} is not of type {expected} in lapack_lite.{function}"
        ));
    }
    if !array.dtype().is_native() {
        return refuse(format!(
            "Parameter {name} has non-native byte order in lapack_lite.{function}"
        ));
    }
    Ok(array)
}

/// The memory of an argument that results are written to.
fn memory<T: Named>(
    object: &Object<'_>,
    array: &NdArray,
    name: &'static str,
    function: &str,
) -> PyResult<Memory<T>> {
    array::require_writeable(object, &format!("Parameter {name} in lapack_lite.{function}"))
        .map_err(|error| match error.is_instance_of::<PyValueError>(object.py()) {
            true => refuse(object.py(), error.value(object.py()).to_string()),
            false => error,
        })?;
    // SAFETY: a contiguous array of this type, which lives as long as the caller's handle.
    Ok(unsafe { Memory::new(name, array.data_ptr().cast(), array.size()) })
}

/// Check the arrays in this order, and give the memory of each.
macro_rules! arrays {
    ($function:literal: $($name:ident: $ty:ty),*) => {
        let handles = [$(check::<$ty>(&$name, stringify!($name), $function)?),*];
        let mut rest = handles.iter();
        $(
            let handle = rest.next().expect("one for each name");
            let $name = memory::<$ty>(&$name, handle, stringify!($name), $function)?;
        )*
    };
}

/// The exception for a failure.
fn raise(py: Python<'_>, function: &str, failure: Failure) -> PyErr {
    match failure {
        Failure::IllegalValue { routine, parameter } => illegal_value(routine, parameter),
        Failure::TooSmall(name) => {
            refuse(py, format!("Parameter {name} is too small in lapack_lite.{function}"))
        }
        Failure::OutOfMemory => PyMemoryError::new_err(()),
    }
}

/// `xerbla`
fn illegal_value(routine: &str, parameter: i32) -> PyErr {
    PyValueError::new_err(format!(
        "On entry to {routine} parameter number {parameter} had an illegal value"
    ))
}

/// The dictionary of results. The first entry is the return value of a Fortran subroutine, which has
/// none.
fn results<'py>(py: Python<'py>, items: &[(&str, c_long)]) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in items {
        dict.set_item(name, value)?;
    }
    Ok(dict)
}

/// `$name => $format, $type`: `dgeqrf` and `zgeqrf`
macro_rules! geqrf {
    ($name:ident, $text:literal, $key:literal, $format:literal, $ty:ty) => {
        #[doc = concat!("`", $text, "(m, n, a, lda, tau, work, lwork, info)`")]
        pub fn $name<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
            parse_tuple!(args, $format,
                m: number(0 as c_long), n: number(0 as c_long), a: required(),
                lda: number(0 as c_long), tau: required(), work: required(),
                lwork: number(0 as c_long), _info: number(0 as c_long));
            arrays!($text: a: $ty, tau: $ty, work: $ty);
            let done = lite::geqrf::<$ty>(m, n, a, lda, tau, work, lwork);
            done.map_err(|failure| raise(slf.py(), $text, failure))?;
            let items =
                [($key, 0), ("m", m), ("n", n), ("lda", lda), ("lwork", lwork), ("info", 0)];
            Ok(results(slf.py(), &items)?.into_any())
        }
    };
}
geqrf!(dgeqrf, "dgeqrf", "dgeqrf_", c"llOlOOll:dgeqrf", f64);
geqrf!(zgeqrf, "zgeqrf", "zgeqrf_", c"llOlOOll:zgeqrf", c128);

macro_rules! orgqr {
    ($name:ident, $text:literal, $key:literal, $format:literal, $ty:ty) => {
        #[doc = concat!("`", $text, "(m, n, k, a, lda, tau, work, lwork, info)`")]
        pub fn $name<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
            parse_tuple!(args, $format,
                m: number(0 as c_long), n: number(0 as c_long), k: number(0 as c_long),
                a: required(), lda: number(0 as c_long), tau: required(), work: required(),
                lwork: number(0 as c_long), _info: number(0 as c_long));
            arrays!($text: a: $ty, tau: $ty, work: $ty);
            let done = lite::orgqr::<$ty>(m, n, k, a, lda, tau, work, lwork);
            done.map_err(|failure| raise(slf.py(), $text, failure))?;
            Ok(results(slf.py(), &[($key, 0), ("info", 0)])?.into_any())
        }
    };
}
orgqr!(dorgqr, "dorgqr", "dorgqr_", c"lllOlOOll:dorgqr", f64);
orgqr!(zungqr, "zungqr", "zungqr_", c"lllOlOOll:zungqr", c128);

/// `dgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work, lwork, iwork, info)`
pub fn dgelsd<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"lllOlOlOdlOlOl:dgelsd",
        m: number(0 as c_long), n: number(0 as c_long), nrhs: number(0 as c_long), a: required(),
        lda: number(0 as c_long), b: required(), ldb: number(0 as c_long), s: required(),
        rcond: number(0.0), rank: number(0 as c_long), work: required(), lwork: number(0 as c_long),
        iwork: required(), _info: number(0 as c_long));
    arrays!("dgelsd": a: f64, b: f64, s: f64, work: f64, iwork: i32);
    let arrays = GelsdArrays { a, b, s, work, rwork: None, iwork };
    let (info, rank) =
        gelsd(slf.py(), "dgelsd", [m, n, nrhs, lda, ldb], &arrays, rcond, rank, lwork)?;
    let dict = results(
        slf.py(),
        &[("dgelsd_", 0), ("m", m), ("n", n), ("nrhs", nrhs), ("lda", lda), ("ldb", ldb)],
    )?;
    dict.set_item("rcond", rcond)?;
    for (name, value) in [("rank", rank), ("lwork", lwork), ("info", info)] {
        dict.set_item(name, value)?;
    }
    Ok(dict.into_any())
}

/// `zgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work, lwork, rwork, iwork, info)`
pub fn zgelsd<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"lllOlOlOdlOlOOl:zgelsd",
        m: number(0 as c_long), n: number(0 as c_long), nrhs: number(0 as c_long), a: required(),
        lda: number(0 as c_long), b: required(), ldb: number(0 as c_long), s: required(),
        rcond: number(0.0), rank: number(0 as c_long), work: required(), lwork: number(0 as c_long),
        rwork: required(), iwork: required(), _info: number(0 as c_long));
    arrays!("zgelsd": a: c128, b: c128, s: f64, work: c128, rwork: f64, iwork: i32);
    let arrays = GelsdArrays { a, b, s, work, rwork: Some(rwork), iwork };
    let (info, rank) =
        gelsd(slf.py(), "zgelsd", [m, n, nrhs, lda, ldb], &arrays, rcond, rank, lwork)?;
    let items = [
        ("zgelsd_", 0),
        ("m", m),
        ("n", n),
        ("nrhs", nrhs),
        ("lda", lda),
        ("ldb", ldb),
        ("rank", rank),
        ("lwork", lwork),
        ("info", info),
    ];
    Ok(results(slf.py(), &items)?.into_any())
}

/// `info` and the rank.
fn gelsd<T: LiteScalar>(
    py: Python<'_>,
    function: &str,
    [m, n, nrhs, lda, ldb]: [c_long; 5],
    arrays: &GelsdArrays<T>,
    rcond: f64,
    mut rank: c_long,
    lwork: c_long,
) -> PyResult<(c_long, c_long)> {
    let info = lite::gelsd(m, n, nrhs, lda, ldb, arrays, rcond, &mut rank, lwork)
        .map_err(|failure| raise(py, function, failure))?;
    Ok((info, rank))
}

/// `xerbla()`: the error handler, called as LAPACK would.
pub fn xerbla<'py>(_: &Object<'py>, _: &Object<'py>) -> PyResult<Object<'py>> {
    Err(illegal_value("test", -1))
}
