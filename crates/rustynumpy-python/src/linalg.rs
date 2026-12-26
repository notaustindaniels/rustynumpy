//! The modules `numpy.linalg._umath_linalg` (`umath_linalg.cpp`) and
//! `numpy.linalg.lapack_lite` (`lapack_litemodule.c`).

use crate::prelude::*;
use crate::ufunc;
use pyo3::exceptions::PyValueError;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;
use rustynumpy_core::gufuncs::linalg::{ILP64, VERSION, all};
use rustynumpy_core::linalg_kernels::{Mat, Scalar, lapack};
use rustynumpy_core::math::c128;
use rustynumpy_core::{DType, Element};

/// `_umath_linalg`: ufuncs that work on stacks of matrices.
pub fn umath_linalg(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".linalg._umath_linalg"))?;
    m.setattr("__version__", VERSION)?;
    for entry in all() {
        let object = ufunc::with_doc(py, entry.ufunc.clone(), Some(entry.doc))?;
        m.setattr(&*entry.ufunc.name, object)?;
    }
    m.setattr("_ilp64", ILP64)?;
    Ok(m)
}

/// `lapack_lite`: some LAPACK functions with nothing but a check of their arguments.
pub fn lapack_lite(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!(".linalg.lapack_lite"))?;
    functions!(&m => {
        "dgelsd" => dgelsd,
        "dgeqrf" => dgeqrf,
        "dorgqr" => dorgqr,
        "zgelsd" => zgelsd,
        "zgeqrf" => zgeqrf,
        "zungqr" => zungqr,
        "xerbla" => xerbla,
    })?;
    m.setattr("LapackError", lapack_error(py)?)?;
    m.setattr("_ilp64", ILP64)?;
    Ok(m)
}

fn lapack_error(py: Python<'_>) -> PyResult<&Bound<'_, PyType>> {
    static LAPACK_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let error = LAPACK_ERROR.get_or_try_init(py, || {
        let name = std::ffi::CString::new(full_name!(".linalg.lapack_lite.LapackError"))?;
        PyErr::new_type(py, &name, None, None, None)
    });
    Ok(error?.bind(py))
}

/// The types that these functions are for.
trait Number: Scalar + Element {
    const NAME: &'static str;
}

impl Number for f64 {
    const NAME: &'static str = "NPY_DOUBLE";
}

impl Number for c128 {
    const NAME: &'static str = "NPY_CDOUBLE";
}

/// The function that is running, for messages.
#[derive(Clone, Copy)]
struct Function(&'static str);

impl Function {
    fn fail(self, py: Python<'_>, text: String) -> PyErr {
        match lapack_error(py) {
            Ok(error) => PyErr::from_type(error.clone(), format!("{text} lapack_lite.{}", self.0)),
            Err(err) => err,
        }
    }

    /// The array of a parameter (`check_object`). The contents can only be used as long
    /// as nobody else does.
    fn array<'a, 'py, T: Element>(
        self,
        obj: &'a Obj<'py>,
        name: &str,
        dtype: &str,
    ) -> PyResult<&'a Arr<'py>> {
        let py = obj.py();
        let Ok(array) = obj.cast::<PyArray>() else {
            return Err(self.fail(py, format!("Expected an array for parameter {name} in")));
        };
        if !array.flags().contains(ArrayFlags::C_CONTIGUOUS) {
            return Err(self.fail(py, format!("Parameter {name} is not contiguous in")));
        }
        if array.dtype().num() != DType::of::<T>().num() {
            return Err(self.fail(py, format!("Parameter {name} is not of type {dtype} in")));
        }
        if array.dtype().is_swapped() {
            return Err(self.fail(py, format!("Parameter {name} has non-native byte order in")));
        }
        // NumPy does not look at these flags.
        if !array.flags().contains(ArrayFlags::ALIGNED) {
            return Err(self.fail(py, format!("Parameter {name} is not aligned in")));
        }
        Ok(array)
    }

    /// The array of a parameter that the function writes to.
    fn output<'a, 'py, T: Element>(
        self,
        obj: &'a Obj<'py>,
        name: &str,
        dtype: &str,
    ) -> PyResult<&'a Arr<'py>> {
        let array = self.array::<T>(obj, name, dtype)?;
        if !array.flags().contains(ArrayFlags::WRITEABLE) {
            return Err(self.fail(obj.py(), format!("Parameter {name} is read-only in")));
        }
        Ok(array)
    }

    /// The first elements of an array. NumPy trusts the caller that there are as many.
    ///
    /// # Safety
    /// The array must have been checked, and nothing else may use these elements.
    #[allow(clippy::mut_from_ref)]
    unsafe fn elements<'a, T>(
        self,
        array: &'a Arr<'_>,
        name: &str,
        len: usize,
    ) -> PyResult<&'a mut [T]> {
        if array.size() < len {
            return Err(self.fail(array.py(), format!("Parameter {name} is too small in")));
        }
        if len == 0 {
            return Ok(&mut []);
        }
        // SAFETY: guaranteed by the caller.
        Ok(unsafe { std::slice::from_raw_parts_mut(array.data().cast(), len) })
    }

    /// Complains about parameter number `parameter`, as LAPACK does (`XERBLA`).
    fn illegal(self, parameter: usize) -> PyErr {
        PyValueError::new_err(format!(
            "On entry to {} parameter number {parameter} had an illegal value",
            self.0.to_uppercase()
        ))
    }

    /// The number of the first parameter for which the condition is true.
    fn check(self, illegal: &[(bool, usize)]) -> PyResult<()> {
        match illegal.iter().find(|(is_illegal, _)| *is_illegal) {
            Some(&(_, parameter)) => Err(self.illegal(parameter)),
            None => Ok(()),
        }
    }
}

/// The number of elements of a matrix with the given leading dimension.
fn extent(rows: usize, cols: usize, ld: usize) -> usize {
    if rows == 0 || cols == 0 {
        0
    } else {
        (cols - 1).saturating_mul(ld).saturating_add(rows)
    }
}

/// The block size that LAPACK recommends.
const BLOCK: i64 = 32;

fn dict<'py>(py: Python<'py>, entries: &[(&str, i64)]) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in entries {
        dict.set_item(name, value)?;
    }
    Ok(dict)
}

/// Whether two arrays have memory in common, which LAPACK does not allow.
fn overlap(a: &Arr<'_>, b: &Arr<'_>) -> bool {
    let range = |array: &Arr<'_>| {
        let start = array.data() as usize;
        start..start + array.size() * array.dtype().itemsize()
    };
    let (a, b) = (range(a), range(b));
    a.start < b.end && b.start < a.end
}

/// `xGEQRF(m, n, a, lda, tau, work, lwork, info)`
fn geqrf<'py, T: Number>(func: Function, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [m, n, a, lda, tau, work, lwork, info] = args.exactly::<8>(func.0)?;
    let [m, n, lda, lwork, _] = ints([m, n, lda, lwork, info])?;
    let a = func.output::<T>(a, "a", T::NAME)?;
    let tau = func.output::<T>(tau, "tau", T::NAME)?;
    let work = func.output::<T>(work, "work", T::NAME)?;
    let is_query = lwork == -1;
    func.check(&[
        (m < 0, 1),
        (n < 0, 2),
        (lda < m.max(1), 4),
        (lwork < n.max(1) && !is_query, 7),
    ])?;
    if !is_query {
        let (rows, cols) = (m as usize, n as usize);
        let count = rows.min(cols);
        if overlap(a, tau) {
            return Err(func.fail(a.py(), "Parameters a and tau overlap in".to_owned()));
        }
        // SAFETY: the arrays were checked, and the GIL is held.
        let (a, tau) = unsafe {
            let a = func.elements::<T>(a, "a", extent(rows, cols, lda as usize))?;
            (a, func.elements::<T>(tau, "tau", count)?)
        };
        lapack::geqrf(Mat::new(a, rows, cols, lda as usize), tau);
    }
    // SAFETY: as above; the slices are not used any more.
    unsafe { func.elements::<T>(work, "work", 1)?[0] = T::from_real(best_size(n)) };
    let name = format!("{}_", func.0);
    let entries = [
        (&*name, 0),
        ("m", m),
        ("n", n),
        ("lda", lda),
        ("lwork", lwork),
        ("info", 0),
    ];
    Ok(dict(args.py(), &entries)?.into_any())
}

/// The size of the work space LAPACK would like to have.
fn best_size<R: rustynumpy_core::linalg_kernels::Real>(n: i64) -> R {
    R::from_f64(n.max(1).saturating_mul(BLOCK) as f64)
}

/// `xORGQR(m, n, k, a, lda, tau, work, lwork, info)`
fn orgqr<'py, T: Number>(func: Function, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [m, n, k, a, lda, tau, work, lwork, info] = args.exactly::<9>(func.0)?;
    let [m, n, k, lda, lwork, _] = ints([m, n, k, lda, lwork, info])?;
    let a = func.output::<T>(a, "a", T::NAME)?;
    let tau = func.array::<T>(tau, "tau", T::NAME)?;
    let work = func.output::<T>(work, "work", T::NAME)?;
    let is_query = lwork == -1;
    func.check(&[
        (m < 0, 1),
        (n < 0 || n > m, 2),
        (k < 0 || k > n, 3),
        (lda < m.max(1), 5),
        (lwork < n.max(1) && !is_query, 8),
    ])?;
    if !is_query {
        let (rows, cols) = (m as usize, n as usize);
        // SAFETY: the arrays were checked, and the GIL is held. The factors are copied,
        // so it does not matter whether the arrays overlap.
        let (a, tau) = unsafe {
            let tau = func.elements::<T>(tau, "tau", k as usize)?.to_vec();
            (
                func.elements::<T>(a, "a", extent(rows, cols, lda as usize))?,
                tau,
            )
        };
        lapack::orgqr(Mat::new(a, rows, cols, lda as usize), &tau);
    }
    // SAFETY: as above.
    unsafe { func.elements::<T>(work, "work", 1)?[0] = T::from_real(best_size(n)) };
    let name = format!("{}_", func.0);
    Ok(dict(args.py(), &[(&*name, 0), ("info", 0)])?.into_any())
}

/// `xGELSD(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work, lwork, [rwork,] iwork, info)`
fn gelsd<'py, T: Number<Real = f64>>(
    func: Function,
    [
        m,
        n,
        nrhs,
        a,
        lda,
        b,
        ldb,
        s,
        rcond,
        work,
        lwork,
        iwork,
        info,
    ]: [&Obj<'py>; 13],
    rwork: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    let [m, n, nrhs, lda, ldb, lwork, _] = ints([m, n, nrhs, lda, ldb, lwork, info])?;
    let rcond: f64 = rcond.extract()?;
    let a = func.output::<T>(a, "a", T::NAME)?;
    let b = func.output::<T>(b, "b", T::NAME)?;
    let s = func.output::<f64>(s, "s", "NPY_DOUBLE")?;
    let work = func.output::<T>(work, "work", T::NAME)?;
    if let Some(rwork) = rwork {
        func.array::<f64>(rwork, "rwork", "NPY_DOUBLE")?;
    }
    func.array::<i64>(iwork, "iwork", "NPY_INT64")?;
    let py = a.py();
    let is_query = lwork == -1;
    func.check(&[
        (m < 0, 1),
        (n < 0, 2),
        (nrhs < 0, 3),
        (lda < m.max(1), 5),
        (ldb < m.max(n).max(1), 7),
        (lwork < 1 && !is_query, 12),
    ])?;
    let (mut rank, mut info) = (0, 0);
    if !is_query {
        let (rows, cols, right) = (m as usize, n as usize, nrhs as usize);
        let long = rows.max(cols);
        if overlap(a, b) || overlap(a, s) || overlap(b, s) {
            return Err(func.fail(py, "Parameters overlap in".to_owned()));
        }
        // SAFETY: the arrays were checked, and the GIL is held.
        let (a, b, s) = unsafe {
            let a = func.elements::<T>(a, "a", extent(rows, cols, lda as usize))?;
            let b = func.elements::<T>(b, "b", extent(long, right, ldb as usize))?;
            (a, b, func.elements::<f64>(s, "s", rows.min(cols))?)
        };
        let a = Mat::new(a, rows, cols, lda as usize);
        let b = Mat::new(b, long, right, ldb as usize);
        match lapack::gelsd(a, b, s, rcond) {
            Ok(found) => rank = found as i64,
            Err(lapack::Error::NoConvergence(count)) => info = count as i64,
            Err(_) => info = 1,
        }
    }
    // SAFETY: as above; the slices are not used any more.
    unsafe {
        let size = best_size(m.max(n).saturating_mul(4).saturating_add(nrhs));
        func.elements::<T>(work, "work", 1)?[0] = T::from_real(size);
    }
    let name = format!("{}_", func.0);
    let result = dict(
        py,
        &[
            (&*name, 0),
            ("m", m),
            ("n", n),
            ("nrhs", nrhs),
            ("lda", lda),
            ("ldb", ldb),
        ],
    )?;
    if rwork.is_none() {
        result.set_item("rcond", rcond)?;
    }
    for (name, value) in [("rank", rank), ("lwork", lwork), ("info", info)] {
        result.set_item(name, value)?;
    }
    Ok(result.into_any())
}

fn ints<const N: usize>(values: [&Obj<'_>; N]) -> PyResult<[i64; N]> {
    let mut out = [0; N];
    for (out, value) in out.iter_mut().zip(values) {
        *out = value.extract()?;
    }
    Ok(out)
}

fn dgeqrf<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    geqrf::<f64>(Function("dgeqrf"), args)
}

fn zgeqrf<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    geqrf::<c128>(Function("zgeqrf"), args)
}

fn dorgqr<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    orgqr::<f64>(Function("dorgqr"), args)
}

fn zungqr<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    orgqr::<c128>(Function("zungqr"), args)
}

fn dgelsd<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [
        m,
        n,
        nrhs,
        a,
        lda,
        b,
        ldb,
        s,
        rcond,
        _,
        work,
        lwork,
        iwork,
        info,
    ] = args.exactly::<14>("dgelsd")?;
    let args = [
        m, n, nrhs, a, lda, b, ldb, s, rcond, work, lwork, iwork, info,
    ];
    gelsd::<f64>(Function("dgelsd"), args, None)
}

fn zgelsd<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [
        m,
        n,
        nrhs,
        a,
        lda,
        b,
        ldb,
        s,
        rcond,
        _,
        work,
        lwork,
        rwork,
        iwork,
        info,
    ] = args.exactly::<15>("zgelsd")?;
    let args = [
        m, n, nrhs, a, lda, b, ldb, s, rcond, work, lwork, iwork, info,
    ];
    gelsd::<c128>(Function("zgelsd"), args, Some(rwork))
}

/// Shows what an error looks like.
fn xerbla<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("xerbla")?;
    let [] = args.exactly("")?;
    Err(PyValueError::new_err(
        "On entry to test parameter number -1 had an illegal value",
    ))
}
