//! Private kernel adapters for the recorded calls. Only built with the
//! replay feature. In particular, none of these are part of the wheel ABI.
//! Public C functions are exercised via their actual capsule slots instead.

use crate::datetime::convert::to_pyerr;
use crate::prelude::*;
use pyo3::exceptions::PyValueError;
use rustynumpy_core::datetime::{
    calendar::{self, DatetimeStruct},
    error::{CastSource, TimeKind},
    meta::{self, DatetimeMetaData as Meta},
    unit::{Casting, DatetimeUnit as Unit},
};

type Pair = (i32, i32);

fn pair(m: Meta) -> Pair {
    (m.base.raw(), m.num)
}

fn metadata((unit, multiple): Pair) -> PyResult<Meta> {
    let unit = Unit::from_raw(unit).ok_or_else(|| PyValueError::new_err("invalid unit"))?;
    Ok(Meta::new(unit, multiple))
}

fn rule(casting: i32) -> PyResult<Casting> {
    Casting::from_raw(casting).ok_or_else(|| PyValueError::new_err("invalid casting"))
}

#[pyo3::pyfunction]
fn factor(a: Pair, b: Pair) -> PyResult<(i64, i64)> {
    meta::get_datetime_conversion_factor(&metadata(a)?, &metadata(b)?).map_err(to_pyerr)
}

#[pyo3::pyfunction]
fn gcd(a: Pair, b: Pair, left: i32, right: i32) -> PyResult<Pair> {
    meta::compute_datetime_metadata_greatest_common_divisor(
        &metadata(a)?,
        &metadata(b)?,
        left != 0,
        right != 0,
    )
    .map(pair)
    .map_err(to_pyerr)
}

#[pyo3::pyfunction]
fn divides(a: Pair, b: Pair, strict: i32) -> PyResult<bool> {
    Ok(meta::datetime_metadata_divides(
        &metadata(a)?,
        &metadata(b)?,
        strict != 0,
    ))
}

#[pyo3::pyfunction]
fn can_cast(time: bool, units: bool, src: Pair, dst: Pair, casting: i32) -> PyResult<bool> {
    let (a, b, c) = (metadata(src)?, metadata(dst)?, rule(casting)?);
    Ok(match (time, units) {
        (true, true) => meta::can_cast_datetime64_units(a.base, b.base, c),
        (true, false) => meta::can_cast_datetime64_metadata(&a, &b, c),
        (false, true) => meta::can_cast_timedelta64_units(a.base, b.base, c),
        (false, false) => meta::can_cast_timedelta64_metadata(&a, &b, c),
    })
}

#[pyo3::pyfunction]
fn check_cast(time: bool, a: Pair, b: Pair, casting: i32) -> PyResult<()> {
    let kind = if time {
        TimeKind::Datetime
    } else {
        TimeKind::Timedelta
    };
    meta::check_metadata_cast(
        kind,
        CastSource::NumpyScalar,
        &metadata(a)?,
        &metadata(b)?,
        rule(casting)?,
    )
    .map_err(to_pyerr)
}

#[pyo3::pyfunction]
fn parse_metadata(text: &[u8], bracketed: bool) -> PyResult<Pair> {
    let parse = if bracketed {
        meta::parse_datetime_metadata_from_metastr
    } else {
        meta::convert_string_to_datetime_metadata
    };
    parse(text).map(pair).map_err(to_pyerr)
}

#[pyo3::pyfunction]
fn cast(time: bool, a: Pair, b: Pair, value: i64) -> PyResult<i64> {
    let convert = if time {
        calendar::cast_datetime_to_datetime
    } else {
        calendar::cast_timedelta_to_timedelta
    };
    convert(&metadata(a)?, &metadata(b)?, value).map_err(to_pyerr)
}

#[pyo3::pyfunction]
fn calendar_count(fields: [i64; 9], minutes: bool) -> i64 {
    let [year, month, day, hour, min, sec, us, ps, atto] = fields;
    let d = DatetimeStruct {
        year,
        month: month as i32,
        day: day as i32,
        hour: hour as i32,
        min: min as i32,
        sec: sec as i32,
        us: us as i32,
        ps: ps as i32,
        as_: atto as i32,
    };
    if minutes {
        calendar::get_datetimestruct_minutes(&d)
    } else {
        calendar::get_datetimestruct_days(&d)
    }
}

#[pyo3::pyfunction]
fn leapyear(year: i64) -> bool {
    calendar::is_leapyear(year)
}

#[pyo3::pyfunction]
fn ascii_strtod(input: &[u8]) -> (f64, usize) {
    rustynumpy_core::format::parse::numpyos::ascii_strtod(input)
}

type Buffers<'py> = (Bound<'py, PyBytes>, Bound<'py, PyBytes>);

// The standard Linux build uses libm for most of these functions. Test the
// alternative Rust kernels on the same bits as the original fallback build.
#[pyo3::pyfunction]
fn complex_fallback<'py>(
    py: Python<'py>,
    name: &str,
    single: bool,
    x: &[u8],
    y: &[u8],
) -> PyResult<Buffers<'py>> {
    use rustynumpy_core::math::{Complex, cmath::msun, fpstatus};
    let mut result = Vec::with_capacity(x.len());
    let mut flags = Vec::new();
    macro_rules! apply {
        ($ty:ty) => {{
            const PART: usize = size_of::<$ty>();
            const WIDTH: usize = 2 * PART;
            if x.len() != y.len() || !x.len().is_multiple_of(WIDTH) {
                return Err(PyValueError::new_err("bad complex vector lengths"));
            }
            let decode = |bytes: &[u8]| {
                Complex::new(
                    <$ty>::from_ne_bytes(bytes[..PART].try_into().unwrap()),
                    <$ty>::from_ne_bytes(bytes[PART..].try_into().unwrap()),
                )
            };
            type C = Complex<$ty>;
            let kernel: fn(C, C) -> C = match name {
                // The driver calls npy_cpow, which wraps the math library's cpow.
                "cpow" => msun::power,
                "cexp" => |a, _| msun::cexp(a),
                "clog" => |a, _| msun::clog(a),
                "csqrt" => |a, _| msun::csqrt(a),
                "ccos" => |a, _| msun::ccos(a),
                "csin" => |a, _| msun::csin(a),
                "ctan" => |a, _| msun::ctan(a),
                "ccosh" => |a, _| msun::ccosh(a),
                "csinh" => |a, _| msun::csinh(a),
                "ctanh" => |a, _| msun::ctanh(a),
                "cacos" => |a, _| msun::cacos(a),
                "casin" => |a, _| msun::casin(a),
                "catan" => |a, _| msun::catan(a),
                "cacosh" => |a, _| msun::cacosh(a),
                "casinh" => |a, _| msun::casinh(a),
                "catanh" => |a, _| msun::catanh(a),
                _ => return Err(PyValueError::new_err("unknown complex operation")),
            };
            for (a, b) in x.chunks_exact(WIDTH).zip(y.chunks_exact(WIDTH)) {
                let (z, status) = fpstatus::capture(|| kernel(decode(a), decode(b)));
                result.extend_from_slice(&z.re.to_ne_bytes());
                result.extend_from_slice(&z.im.to_ne_bytes());
                flags.push(status.0 as u8);
            }
        }};
    }
    if single {
        apply!(f32);
    } else {
        apply!(f64);
    }
    Ok((PyBytes::new(py, &result), PyBytes::new(py, &flags)))
}

#[pyo3::pyfunction]
fn linear_algebra<'py>(
    py: Python<'py>,
    kind: u8,
    name: &str,
    arguments: Vec<Bound<'py, PyBytes>>,
) -> PyResult<(f64, Vec<Bound<'py, PyBytes>>)> {
    use rustynumpy_core::linalg_kernels::replay;
    let buffers = arguments.iter().map(|v| v.as_bytes().to_vec()).collect();
    let (value, arrays) = replay::run(kind, name, buffers).ok_or_else(|| {
        pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "no adapter for {}{name}",
            char::from(kind)
        ))
    })?;
    Ok((value, arrays.iter().map(|b| PyBytes::new(py, b)).collect()))
}

#[pyo3::pyfunction]
fn simd_level(level: u8) -> PyResult<u8> {
    use rustynumpy_core::linalg_kernels::blas::{SimdLevel, set_simd_level};
    let level = match level {
        1 => SimdLevel::Portable,
        2 => SimdLevel::Avx2,
        3 => SimdLevel::Avx512,
        _ => return Err(PyValueError::new_err("unknown SIMD level")),
    };
    Ok(set_simd_level(level) as u8)
}

#[pyo3::pyfunction]
fn reset_dispatch_cache(ufunc: &Bound<'_, crate::ufunc::PyUfunc>) {
    use crate::ufunc::UfuncMethods;
    ufunc.ufunc().reset_dispatch_cache();
}

pub fn create(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!("._rust._replay"))?;
    macro_rules! add {
        ($($function:ident),+) => {$(m.add_function(pyo3::wrap_pyfunction!($function, &m)?)?;)+};
    }
    add!(
        factor,
        gcd,
        divides,
        can_cast,
        check_cast,
        parse_metadata,
        cast,
        calendar_count,
        leapyear,
        ascii_strtod,
        complex_fallback,
        linear_algebra,
        reset_dispatch_cache,
        simd_level
    );
    Ok(m)
}
