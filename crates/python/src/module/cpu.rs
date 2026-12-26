//! `__cpu_features__`, `__cpu_baseline__`, `__cpu_dispatch__` and `__cpu_targets_info__`, with the
//! environment variables that switch features off
//! (`_core/src/common/npy_cpu_features.c`, `npy_cpu_dispatch.c`).

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use pyo3::exceptions::{PyImportError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustynumpy_core::warnings::Category;

use super::cpu_targets::{AVAILABLE, LOOPS};
use crate::runtime::{Object, warnings};

macro_rules! features {
    ($($name:ident)*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        enum Feature { $($name),* }
        use Feature::*;
        /// In the order of `__cpu_features__`.
        const NAMES: &[&str] = &[$(stringify!($name)),*];
        const FEATURES: &[Feature] = &[$($name),*];
    };
}

features! {
    MMX SSE SSE2 SSE3 SSSE3 SSE41 POPCNT SSE42 X86_V2 AVX F16C XOP FMA4 FMA3 AVX2 LAHF CX16 MOVBE
    BMI BMI2 LZCNT GFNI VPCLMULQDQ VAES X86_V3 AVX512F AVX512CD AVX512ER AVX512PF AVX5124FMAPS
    AVX5124VNNIW AVX512VPOPCNTDQ AVX512VL AVX512BW AVX512DQ AVX512VNNI AVX512IFMA AVX512VBMI
    AVX512VBMI2 AVX512BITALG AVX512FP16 AVX512BF16 AVX512_KNL AVX512_KNM AVX512_SKX X86_V4
    AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR VSX VSX2 VSX3 VSX4 VX VXE VXE2 NEON NEON_FP16
    NEON_VFPV4 ASIMD FPHP ASIMDHP ASIMDDP ASIMDFHM SVE RVV LSX
}

/// What NumPy's wheels are compiled for.
const BASELINE: &[Feature] = if cfg!(target_arch = "x86_64") { &[X86_V2] } else { &[] };
/// What they choose at run time, lowest first.
const DISPATCH: &[Feature] =
    if cfg!(target_arch = "x86_64") { &[X86_V3, X86_V4, AVX512_ICL, AVX512_SPR] } else { &[] };

/// Which features the machine has and the user did not switch off.
#[derive(Clone)]
struct Have([u8; NAMES.len()]);

impl Have {
    fn has(&self, feature: Feature) -> bool {
        self.0[feature as usize] != 0
    }
    fn set(&mut self, feature: Feature, value: bool) {
        self.0[feature as usize] = value.into();
    }
    fn all(&self, features: &[Feature]) -> bool {
        features.iter().all(|f| self.has(*f))
    }
}

#[cfg(target_arch = "x86_64")]
fn detect() -> Have {
    use std::arch::x86_64::{__cpuid_count, _xgetbv};
    #[target_feature(enable = "xsave")]
    unsafe fn xcr0() -> u64 {
        unsafe { _xgetbv(0) }
    }
    let mut have = Have([0; NAMES.len()]);
    // Every x86-64 processor has the instruction; unknown leaves return zeros or the last one.
    let cpuid = |leaf, sub| __cpuid_count(leaf, sub);
    let bit = |register: u32, n: u32| register & (1 << n) != 0;
    if cpuid(0, 0).eax == 0 {
        for f in [MMX, SSE, SSE2, SSE3, X86_V2] {
            have.set(f, true);
        }
        return have;
    }
    let r = cpuid(1, 0);
    for (f, n) in [(MMX, 23), (SSE, 25), (SSE2, 26)] {
        have.set(f, bit(r.edx, n));
    }
    for (f, n) in [
        (SSE3, 0),
        (SSSE3, 9),
        (SSE41, 19),
        (POPCNT, 23),
        (SSE42, 20),
        (CX16, 13),
        (F16C, 29),
        (MOVBE, 22),
        (FMA3, 12),
    ] {
        have.set(f, bit(r.ecx, n));
    }
    // SAFETY: the bit says that the instruction exists and the system allows it.
    let xcr = if bit(r.ecx, 27) { unsafe { xcr0() } } else { 0 };
    let avx = bit(r.ecx, 28) && xcr & 6 == 6;
    have.set(AVX, avx);

    let r = cpuid(0x8000_0001, 0);
    have.set(LAHF, bit(r.ecx, 0));
    have.set(LZCNT, bit(r.ecx, 5));
    have.set(POPCNT, have.has(POPCNT) || have.has(LZCNT));
    have.set(XOP, bit(r.ecx, 11) && avx);
    have.set(FMA4, bit(r.ecx, 16) && avx);

    let r = cpuid(7, 0);
    have.set(AVX2, bit(r.ebx, 5) && avx);
    have.set(BMI, bit(r.ebx, 3));
    have.set(BMI2, bit(r.ebx, 8) && bit(r.ebx, 3));
    have.set(GFNI, bit(r.ecx, 8));
    have.set(VAES, bit(r.ecx, 9));
    have.set(VPCLMULQDQ, bit(r.ecx, 10));
    if bit(r.ebx, 16) && xcr & 0xe6 == 0xe6 {
        have.set(AVX512F, true);
        for (f, n) in [
            (AVX512CD, 28),
            (AVX512PF, 26),
            (AVX512ER, 27),
            (AVX512DQ, 17),
            (AVX512BW, 30),
            (AVX512VL, 31),
            (AVX512IFMA, 21),
        ] {
            have.set(f, bit(r.ebx, n));
        }
        for (f, n) in [
            (AVX512VPOPCNTDQ, 14),
            (AVX512VNNI, 11),
            (AVX512VBMI, 1),
            (AVX512VBMI2, 6),
            (AVX512BITALG, 12),
        ] {
            have.set(f, bit(r.ecx, n));
        }
        for (f, n) in [(AVX5124VNNIW, 2), (AVX5124FMAPS, 3), (AVX512FP16, 23)] {
            have.set(f, bit(r.edx, n));
        }
        have.set(AVX512BF16, bit(cpuid(7, 1).eax, 5));
    }

    let groups: [(Feature, &[Feature]); 9] = [
        (X86_V2, &[SSE, SSE2, SSE3, SSSE3, SSE41, SSE42, POPCNT, CX16, LAHF]),
        (X86_V3, &[X86_V2, AVX, AVX2, F16C, FMA3, BMI, BMI2, LZCNT, MOVBE]),
        (X86_V4, &[X86_V3, AVX512F, AVX512CD, AVX512BW, AVX512DQ, AVX512VL]),
        (
            AVX512_ICL,
            &[
                X86_V4,
                AVX512VNNI,
                AVX512IFMA,
                AVX512VBMI,
                AVX512VBMI2,
                AVX512BITALG,
                AVX512VPOPCNTDQ,
                GFNI,
                VAES,
                VPCLMULQDQ,
            ],
        ),
        (AVX512_SPR, &[AVX512_ICL, AVX512FP16, AVX512BF16]),
        (AVX512_KNL, &[AVX512F, AVX512CD, AVX512ER, AVX512PF]),
        (AVX512_KNM, &[AVX512_KNL, AVX5124FMAPS, AVX5124VNNIW, AVX512VPOPCNTDQ]),
        (AVX512_CLX, &[X86_V4, AVX512VNNI]),
        (AVX512_CNL, &[X86_V4, AVX512IFMA, AVX512VBMI]),
    ];
    for (group, members) in groups {
        have.set(group, have.all(members));
    }
    // Another name of the same thing.
    have.set(AVX512_SKX, have.has(X86_V4));
    have
}

#[cfg(target_arch = "aarch64")]
fn detect() -> Have {
    use std::arch::is_aarch64_feature_detected as detected;
    let mut have = Have([0; NAMES.len()]);
    for (f, value) in [
        (NEON, true),
        (NEON_FP16, true),
        (NEON_VFPV4, true),
        (ASIMD, true),
        (FPHP, detected!("fp16")),
        (ASIMDHP, detected!("fp16")),
        (ASIMDDP, detected!("dotprod")),
        (ASIMDFHM, detected!("fhm")),
        (SVE, detected!("sve")),
    ] {
        have.set(f, value);
    }
    have
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect() -> Have {
    Have([0; NAMES.len()])
}

static HAVE: [AtomicU8; NAMES.len()] = [const { AtomicU8::new(0) }; NAMES.len()];

/// The names in parentheses that end most of the messages.
fn listed(features: &[Feature]) -> String {
    features.iter().map(|f| NAMES[*f as usize]).collect::<Vec<_>>().join(" ")
}

/// Look at the processor and the environment (`npy_cpu_init`). Each module that uses the features
/// calls this, as in NumPy, and gives the same warnings and errors again.
pub fn init(py: Python<'_>) -> PyResult<()> {
    let mut have = detect();
    let lacking: Vec<Feature> = BASELINE.iter().copied().filter(|f| !have.has(*f)).collect();
    if !lacking.is_empty() {
        return Err(PyRuntimeError::new_err(format!(
            "NumPy was built with baseline optimizations: \n({}) but your machine doesn't \
             support:\n({}).",
            listed(BASELINE),
            listed(&lacking),
        )));
    }
    let variable = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    let (enable, disable) =
        (variable("NPY_ENABLE_CPU_FEATURES"), variable("NPY_DISABLE_CPU_FEATURES"));
    match (enable, disable) {
        (Some(_), Some(_)) => {
            return Err(PyImportError::new_err(
                "Both NPY_DISABLE_CPU_FEATURES and NPY_ENABLE_CPU_FEATURES environment variables \
                 cannot be set simultaneously.",
            ));
        }
        (Some(value), None) => apply(py, &mut have, value.as_encoded_bytes(), false)?,
        (None, Some(value)) => apply(py, &mut have, value.as_encoded_bytes(), true)?,
        (None, None) => {}
    }
    have.set(AVX512_SKX, have.has(X86_V4));
    for (cell, value) in HAVE.iter().zip(have.0) {
        cell.store(value, Relaxed);
    }
    Ok(())
}

/// `npy__cpu_check_env`
fn apply(py: Python<'_>, have: &mut Have, value: &[u8], disable: bool) -> PyResult<()> {
    const MAX_LENGTH: usize = 1024;
    let action = if disable { "disable" } else { "enable" };
    let variable = format!("NPY_{}_CPU_FEATURES", action.to_uppercase());
    let head = format!("During parsing environment variable: '{variable}':\n");
    if DISPATCH.is_empty() {
        let text = format!(
            "{head}You cannot use environment variable '{variable}', since the NumPy library was \
             compiled without any dispatched optimizations."
        );
        return warnings::warn(py, Category::Import, &text);
    }
    let length = value.len() + 1;
    if length > MAX_LENGTH {
        return Err(PyRuntimeError::new_err(format!(
            "Length of environment variable '{variable}' is {length}, only {MAX_LENGTH} accepted"
        )));
    }
    let find =
        |list: &[Feature], name: &str| list.iter().copied().find(|f| NAMES[*f as usize] == name);
    let (mut unknown, mut unsupported, mut wanted) = (Vec::new(), Vec::new(), Vec::new());
    let words = value
        .split(|b| matches!(b, b',' | b' ' | b'\t' | 0x0b | b'\r' | b'\n' | 0x0c))
        .filter(|word| !word.is_empty())
        .map(|word| String::from_utf8_lossy(word).into_owned());
    for word in words {
        if find(BASELINE, &word).is_some() {
            if disable {
                return Err(PyRuntimeError::new_err(format!(
                    "{head}You cannot disable CPU feature '{word}', since it is part of the \
                     baseline optimizations:\n({}).",
                    listed(BASELINE)
                )));
            }
        } else if let Some(feature) = find(DISPATCH, &word) {
            // When features are disabled one by one, a second mention counts as unsupported, but
            // that is only an error when enabling.
            match (have.has(feature), disable) {
                (false, _) => unsupported.push(word),
                (true, true) => have.set(feature, false),
                (true, false) => wanted.push(feature as usize),
            }
        } else {
            unknown.push(word);
        }
    }
    if !disable {
        for f in DISPATCH.iter().filter(|f| !wanted.contains(&(**f as usize))) {
            have.set(*f, false);
        }
    }
    if !unknown.is_empty() {
        let text = format!(
            "{head}You cannot {action} CPU features ({}), since they are not part of the \
             dispatched optimizations\n({}).",
            unknown.join(" "),
            listed(DISPATCH),
        );
        warnings::warn(py, Category::Import, &text)?;
    }
    if !unsupported.is_empty() && !disable {
        return Err(PyRuntimeError::new_err(format!(
            "{head}You cannot {action} CPU features ({}), since they are not supported by your \
             machine.",
            unsupported.join(" "),
        )));
    }
    Ok(())
}

/// Would NumPy use what it compiled for `target` here? A target needs all targets below it.
pub fn target_enabled(target: &str) -> bool {
    let end = DISPATCH.iter().position(|f| NAMES[*f as usize] == target);
    end.is_some_and(|end| DISPATCH[..=end].iter().all(|f| HAVE[*f as usize].load(Relaxed) != 0))
}

pub fn features(py: Python<'_>) -> PyResult<Object<'_>> {
    let dict = PyDict::new(py);
    for f in FEATURES {
        dict.set_item(NAMES[*f as usize], HAVE[*f as usize].load(Relaxed) != 0)?;
    }
    Ok(dict.into_any())
}

pub fn baseline(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(PyList::new(py, BASELINE.iter().map(|f| NAMES[*f as usize]))?.into_any())
}

pub fn dispatch(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(PyList::new(py, DISPATCH.iter().map(|f| NAMES[*f as usize]))?.into_any())
}

/// `__cpu_targets_info__`: `{function: {types: {"current": target, "available": targets}}}`
pub fn targets_info(py: Python<'_>) -> PyResult<Object<'_>> {
    let info = PyDict::new(py);
    if DISPATCH.is_empty() {
        return Ok(info.into_any());
    }
    let current = AVAILABLE.map(|available| {
        available
            .split(' ')
            .find(|t| target_enabled(t))
            .unwrap_or(available.rsplit(' ').next().unwrap_or(""))
    });
    for (function, loops) in LOOPS {
        let dict = PyDict::new(py);
        for group in loops.split(' ') {
            let (index, signatures) = group.split_once(':').expect("index:signatures");
            let index: usize = index.parse().expect("an index");
            for signature in signatures.split(',') {
                let targets = PyDict::new(py);
                targets.set_item("current", current[index])?;
                targets.set_item("available", AVAILABLE[index])?;
                dict.set_item(signature, targets)?;
            }
        }
        info.set_item(*function, dict)?;
    }
    Ok(info.into_any())
}
