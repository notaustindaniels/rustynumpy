//! Elementary functions, rounding and floating point inspection as ufuncs, against
//! `tools/golden/gen_math_loops.py`.

mod calls;
mod layouts;
mod values;

use rustynumpy_core::ufunc::{UFunc, table};

fn ufunc(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|u| u.name() == name).expect("a ufunc of the table")
}

/// Is this function computed by the C library? The others are exact on every platform.
fn uses_libc(name: &str) -> bool {
    const OTHERS: [&str; 24] = [
        "ceil",
        "copysign",
        "deg2rad",
        "degrees",
        "fabs",
        "floor",
        "fmod",
        "frexp",
        "heaviside",
        "isfinite",
        "isinf",
        "isnan",
        "ldexp",
        "modf",
        "nextafter",
        "rad2deg",
        "radians",
        "rint",
        "signbit",
        "spacing",
        "sqrt",
        "trunc",
        "real",
        "imag",
    ];
    !OTHERS.contains(&name)
}

/// Is the C library the one NumPy used? glibc picks a version of its functions by the CPU;
/// those with FMA differ in the last bit from those without. Other libraries differ by a few
/// units in the last place.
fn same_libc() -> bool {
    #[cfg(all(target_arch = "x86_64", target_env = "gnu", not(miri)))]
    {
        unsafe extern "C" {
            safe fn gnu_get_libc_version() -> *const std::ffi::c_char;
        }
        // SAFETY: the function returns a static string.
        let version = unsafe { std::ffi::CStr::from_ptr(gnu_get_libc_version()) };
        let recorded = &rustynumpy_testkit::golden_records!("math_values")[0];
        return recorded["version"].as_str() == version.to_str().ok()
            && is_x86_feature_detected!("fma");
    }
    #[allow(unreachable_code)]
    false
}
