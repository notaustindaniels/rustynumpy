//! What NumPy tells about the CPU, and the environment variables that limit which of its
//! instructions are used (`common/npy_cpu_features.c`).

use crate::prelude::*;
use pyo3::exceptions::{PyImportError, PyImportWarning, PyRuntimeError};
use rustynumpy_core::cpu::{self, Level};
use std::ffi::CString;

/// Every feature that NumPy knows, on all platforms.
const FEATURES: [&str; 68] = [
    "MMX",
    "SSE",
    "SSE2",
    "SSE3",
    "SSSE3",
    "SSE41",
    "POPCNT",
    "SSE42",
    "X86_V2",
    "AVX",
    "F16C",
    "XOP",
    "FMA4",
    "FMA3",
    "AVX2",
    "LAHF",
    "CX16",
    "MOVBE",
    "BMI",
    "BMI2",
    "LZCNT",
    "GFNI",
    "VPCLMULQDQ",
    "VAES",
    "X86_V3",
    "AVX512F",
    "AVX512CD",
    "AVX512ER",
    "AVX512PF",
    "AVX5124FMAPS",
    "AVX5124VNNIW",
    "AVX512VPOPCNTDQ",
    "AVX512VL",
    "AVX512BW",
    "AVX512DQ",
    "AVX512VNNI",
    "AVX512IFMA",
    "AVX512VBMI",
    "AVX512VBMI2",
    "AVX512BITALG",
    "AVX512FP16",
    "AVX512BF16",
    "AVX512_KNL",
    "AVX512_KNM",
    "AVX512_SKX",
    "X86_V4",
    "AVX512_CLX",
    "AVX512_CNL",
    "AVX512_ICL",
    "AVX512_SPR",
    "VSX",
    "VSX2",
    "VSX3",
    "VSX4",
    "VX",
    "VXE",
    "VXE2",
    "NEON",
    "NEON_FP16",
    "NEON_VFPV4",
    "ASIMD",
    "FPHP",
    "ASIMDHP",
    "ASIMDDP",
    "ASIMDFHM",
    "SVE",
    "RVV",
    "LSX",
];

/// The groups of features that this program was compiled for, and needs.
const BASELINE: &[&str] = if cfg!(all(
    target_arch = "x86_64",
    target_feature = "sse4.2",
    target_feature = "popcnt",
    target_feature = "cmpxchg16b",
)) {
    &["X86_V2"]
} else if cfg!(all(target_arch = "x86_64", target_feature = "sse2")) {
    // Ordinary Rust x86-64 builds can use SSE and SSE2 even in scalar code.
    // These instructions cannot be switched off by a dispatch mask.
    &["SSE", "SSE2"]
} else if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
    &["NEON", "NEON_FP16", "NEON_VFPV4", "ASIMD"]
} else {
    &[]
};

/// NumPy feature groups accepted by the runtime masks and the highest
/// engine level for each one. A group need not have its own vector
/// module. On AArch64 both NumPy 2.5.3 wheels have only baseline NEON
/// loops, but they expose additional feature groups to callers.
const DISPATCH: &[(&str, Level)] = if cfg!(target_arch = "x86_64") {
    &[
        ("X86_V3", Level::X86V3),
        ("X86_V4", Level::X86V4),
        ("AVX512_ICL", Level::Avx512Icl),
        ("AVX512_SPR", Level::Avx512Spr),
    ]
} else if cfg!(target_arch = "aarch64") {
    &[
        ("ASIMDHP", Level::Baseline),
        ("ASIMDDP", Level::Baseline),
        ("ASIMDFHM", Level::Baseline),
        #[cfg(target_os = "linux")]
        ("SVE", Level::Baseline),
    ]
} else {
    &[]
};

/// The longest value of the environment variables, with the zero at its end.
const MAX_VAR_LEN: usize = 1024;

/// Whether the CPU has a feature, and the operating system supports it.
#[cfg(target_arch = "x86_64")]
fn has(name: &str) -> bool {
    use std::arch::is_x86_feature_detected as detected;
    let all = |names: &[&str]| names.iter().all(|name| has(name));
    // The leaf exists on every x86-64 processor.
    let extended = || std::arch::x86_64::__cpuid(0x8000_0001).ecx;
    // Those of the last two generations of Xeon Phi are not known to the standard library.
    let phi = || std::arch::x86_64::__cpuid_count(7, 0);
    match name {
        "MMX" => detected!("mmx"),
        "SSE" => detected!("sse"),
        "SSE2" => detected!("sse2"),
        "SSE3" => detected!("sse3"),
        "SSSE3" => detected!("ssse3"),
        "SSE41" => detected!("sse4.1"),
        "POPCNT" => detected!("popcnt"),
        "SSE42" => detected!("sse4.2"),
        "AVX" => detected!("avx"),
        "F16C" => detected!("f16c"),
        "XOP" => detected!("avx") && extended() & 1 << 11 != 0,
        "FMA4" => detected!("avx") && extended() & 1 << 16 != 0,
        "FMA3" => detected!("fma"),
        "AVX2" => detected!("avx2"),
        "LAHF" => extended() & 1 != 0,
        "CX16" => detected!("cmpxchg16b"),
        "MOVBE" => detected!("movbe"),
        "BMI" => detected!("bmi1"),
        "BMI2" => detected!("bmi2"),
        "LZCNT" => detected!("lzcnt"),
        "GFNI" => detected!("gfni"),
        "VPCLMULQDQ" => detected!("vpclmulqdq"),
        "VAES" => detected!("vaes"),
        "AVX512F" => detected!("avx512f"),
        "AVX512CD" => detected!("avx512cd"),
        "AVX512PF" => detected!("avx512f") && phi().ebx & 1 << 26 != 0,
        "AVX512ER" => detected!("avx512f") && phi().ebx & 1 << 27 != 0,
        "AVX5124VNNIW" => detected!("avx512f") && phi().edx & 1 << 2 != 0,
        "AVX5124FMAPS" => detected!("avx512f") && phi().edx & 1 << 3 != 0,
        "AVX512VPOPCNTDQ" => detected!("avx512vpopcntdq"),
        "AVX512VL" => detected!("avx512vl"),
        "AVX512BW" => detected!("avx512bw"),
        "AVX512DQ" => detected!("avx512dq"),
        "AVX512VNNI" => detected!("avx512vnni"),
        "AVX512IFMA" => detected!("avx512ifma"),
        "AVX512VBMI" => detected!("avx512vbmi"),
        "AVX512VBMI2" => detected!("avx512vbmi2"),
        "AVX512BITALG" => detected!("avx512bitalg"),
        "AVX512FP16" => detected!("avx512fp16"),
        "AVX512BF16" => detected!("avx512bf16"),
        "X86_V2" => all(&[
            "SSE", "SSE2", "SSE3", "SSSE3", "SSE41", "SSE42", "POPCNT", "CX16", "LAHF",
        ]),
        "X86_V3" => all(&[
            "X86_V2", "AVX", "AVX2", "F16C", "FMA3", "BMI", "BMI2", "LZCNT", "MOVBE",
        ]),
        "X86_V4" | "AVX512_SKX" => all(&[
            "X86_V3", "AVX512F", "AVX512CD", "AVX512BW", "AVX512DQ", "AVX512VL",
        ]),
        "AVX512_ICL" => all(&[
            "AVX512_CLX",
            "AVX512_CNL",
            "AVX512VBMI2",
            "AVX512BITALG",
            "AVX512VPOPCNTDQ",
            "GFNI",
            "VAES",
            "VPCLMULQDQ",
        ]),
        "AVX512_SPR" => all(&["AVX512_ICL", "AVX512FP16", "AVX512BF16"]),
        "AVX512_KNL" => all(&["AVX512F", "AVX512CD", "AVX512ER", "AVX512PF"]),
        "AVX512_KNM" => all(&[
            "AVX512_KNL",
            "AVX5124FMAPS",
            "AVX5124VNNIW",
            "AVX512VPOPCNTDQ",
        ]),
        "AVX512_CLX" => all(&["X86_V4", "AVX512VNNI"]),
        "AVX512_CNL" => all(&["X86_V4", "AVX512IFMA", "AVX512VBMI"]),
        _ => false,
    }
}

#[cfg(target_arch = "aarch64")]
fn has(name: &str) -> bool {
    use std::arch::is_aarch64_feature_detected as detected;
    match name {
        "NEON" | "NEON_FP16" | "NEON_VFPV4" | "ASIMD" => true,
        "FPHP" | "ASIMDHP" => detected!("fp16"),
        "ASIMDDP" => detected!("dotprod"),
        // NumPy on macOS uses the wheel's compile-time feature set.
        // It lists FHM as a possible target but its baseline lacks FHM.
        "ASIMDFHM" => !cfg!(target_os = "macos") && detected!("fhm"),
        "SVE" => detected!("sve"),
        _ => false,
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn has(_name: &str) -> bool {
    false
}

/// A module's CPU features after applying both environment masks.
/// The private extensions read the environment independently when
/// imported. Their choices must not depend on a mutable Python dict
/// or change which loops the engine has already installed.
pub(crate) struct Features([bool; FEATURES.len()]);

impl Features {
    fn detect() -> Features {
        Features(FEATURES.map(has))
    }

    pub(crate) fn get(&self, name: &str) -> bool {
        FEATURES
            .iter()
            .position(|x| *x == name)
            .is_some_and(|i| self.0[i])
    }

    fn set(&mut self, name: &str, value: bool) {
        for (feature, slot) in FEATURES.iter().zip(&mut self.0) {
            // Two names of the same thing.
            let alias = name == "X86_V4" && *feature == "AVX512_SKX";
            if *feature == name || alias {
                *slot = value;
            }
        }
    }
}

/// The value of an environment variable that is set, and not empty.
fn variable(name: &str) -> Option<String> {
    let value = std::env::var_os(name)?;
    (!value.is_empty()).then(|| value.to_string_lossy().into_owned())
}

/// Checks that the CPU can run this program (`npy__cpu_validate_baseline`).
fn check_baseline(features: &Features) -> PyResult<()> {
    let missing: Vec<&str> = BASELINE
        .iter()
        .copied()
        .filter(|name| !features.get(name))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(PyRuntimeError::new_err(format!(
        "NumPy was built with baseline optimizations: \n({}) but your machine doesn't support:\n({}).",
        BASELINE.join(" "),
        missing.join(" ")
    )))
}

/// Enables or disables what an environment variable lists (`npy__cpu_check_env`).
fn apply_variable(
    py: Python<'_>,
    features: &mut Features,
    disable: bool,
    value: &str,
) -> PyResult<()> {
    let (action, variable) = if disable {
        ("disable", "NPY_DISABLE_CPU_FEATURES")
    } else {
        ("enable", "NPY_ENABLE_CPU_FEATURES")
    };
    let heading = format!("During parsing environment variable: '{variable}':\n");
    if DISPATCH.is_empty() {
        let message = format!(
            "{heading}You cannot use environment variable '{variable}', since the NumPy library \
             was compiled without any dispatched optimizations."
        );
        return warn(py, &message);
    }
    if value.len() + 1 > MAX_VAR_LEN {
        return Err(PyRuntimeError::new_err(format!(
            "Length of environment variable '{variable}' is {}, only {MAX_VAR_LEN} accepted",
            value.len() + 1
        )));
    }
    let dispatched: Vec<&str> = DISPATCH.iter().map(|(name, _)| *name).collect();
    let (mut unknown, mut unsupported, mut listed) = (Vec::new(), Vec::new(), Vec::new());
    let names = value
        .split([',', ' ', '\t', '\x0b', '\r', '\n', '\x0c'])
        .filter(|name| !name.is_empty());
    for name in names {
        if BASELINE.contains(&name) {
            if disable {
                return Err(PyRuntimeError::new_err(format!(
                    "{heading}You cannot disable CPU feature '{name}', since it is part of the \
                     baseline optimizations:\n({}).",
                    BASELINE.join(" ")
                )));
            }
        } else if !dispatched.contains(&name) {
            unknown.push(name);
        } else if !features.get(name) {
            // Also if the variable has disabled it already.
            unsupported.push(name);
        } else {
            listed.push(name);
            if disable {
                features.set(name, false);
            }
        }
    }
    if !disable {
        for name in &dispatched {
            features.set(name, listed.contains(name));
        }
    }
    if !unknown.is_empty() {
        let message = format!(
            "{heading}You cannot {action} CPU features ({}), since they are not part of the \
             dispatched optimizations\n({}).",
            unknown.join(" "),
            dispatched.join(" ")
        );
        warn(py, &message)?;
    }
    if !disable && !unsupported.is_empty() {
        return Err(PyRuntimeError::new_err(format!(
            "{heading}You cannot {action} CPU features ({}), since they are not supported by \
             your machine.",
            unsupported.join(" ")
        )));
    }
    Ok(())
}

fn warn(py: Python<'_>, message: &str) -> PyResult<()> {
    let message = CString::new(message).unwrap_or_default();
    PyErr::warn(py, &py.get_type::<PyImportWarning>(), &message, 1)
}

/// Like NumPy's npy_cpu_init, run once per compiled module.
pub(crate) fn from_env(py: Python<'_>) -> PyResult<Features> {
    let mut features = Features::detect();
    check_baseline(&features)?;
    match (
        variable("NPY_ENABLE_CPU_FEATURES"),
        variable("NPY_DISABLE_CPU_FEATURES"),
    ) {
        (None, None) => {}
        (Some(_), Some(_)) => {
            return Err(PyImportError::new_err(
                "Both NPY_DISABLE_CPU_FEATURES and NPY_ENABLE_CPU_FEATURES environment variables \
                 cannot be set simultaneously.",
            ));
        }
        (Some(value), None) => apply_variable(py, &mut features, false, &value)?,
        (None, Some(value)) => apply_variable(py, &mut features, true, &value)?,
    }
    Ok(features)
}

/// Finds out what the CPU can do, restricts the engine to what the user allows, and adds
/// the result to `_multiarray_umath` (`npy_cpu_init`).
///
/// This has to come before anything that uses the engine.
pub fn add_to_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let features = from_env(py)?;
    // Code for one group of features also needs the smaller ones.
    let best = DISPATCH
        .iter()
        .take_while(|(name, _)| features.get(name))
        .last();
    cpu::limit(best.map_or(Level::Baseline, |(_, level)| *level));

    let table = PyDict::new(py);
    for (name, value) in FEATURES.iter().zip(features.0) {
        table.set_item(name, value)?;
    }
    m.setattr("__cpu_features__", table)?;
    m.setattr("__cpu_baseline__", PyList::new(py, BASELINE)?)?;
    let dispatched = DISPATCH.iter().map(|(name, _)| *name);
    m.setattr("__cpu_dispatch__", PyList::new(py, dispatched)?)
}

/// The generated `numpy.lib.introspect.opt_func_info` filters this table
/// by function and signature. A separate dict for each signature lets
/// callers inspect or edit the result without affecting loop selection.
pub(super) fn targets_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    use rustynumpy_core::math::simd::Level;
    let baseline = format!("baseline({})", BASELINE.join(" "));
    let label = |level: Level| match level {
        Level::X86V3 => "X86_V3",
        Level::X86V4 => "X86_V4",
        Level::Baseline => baseline.as_str(),
    };
    let info = PyDict::new(py);
    let mut previous = "";
    let mut signatures = PyDict::new(py);
    for (name, types, targets) in rustynumpy_core::loops::targets() {
        if name != previous {
            previous = name;
            signatures = PyDict::new(py);
            info.set_item(name, &signatures)?;
        }
        let line = PyDict::new(py);
        let available = targets
            .available
            .iter()
            .copied()
            .map(label)
            .collect::<Vec<_>>();
        line.set_item("current", label(targets.current))?;
        line.set_item("available", available.join(" "))?;
        signatures.set_item(types.replace("->", ""), line)?;
    }
    Ok(info)
}
