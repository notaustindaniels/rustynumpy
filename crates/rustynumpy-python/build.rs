use std::env;
use std::process::Command;

fn main() {
    pyo3_build_config::add_extension_module_link_args();
    pyo3_build_config::use_pyo3_cfgs();
    println!("cargo::rustc-check-cfg=cfg(rnp_memory_sanitizer)");
    if env::var_os("CARGO_CFG_SANITIZE").is_some()
        || env::var("CARGO_ENCODED_RUSTFLAGS").is_ok_and(|flags| flags.contains("sanitizer="))
    {
        println!("cargo::rustc-cfg=rnp_memory_sanitizer");
    }

    // For `np.show_config()`.
    let rustc = env::var("RUSTC").expect("set by cargo");
    let version = Command::new(rustc)
        .arg("--version")
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|text| Some(text.split_whitespace().nth(1)?.to_owned()))
        .unwrap_or_default();
    println!("cargo::rustc-env=BUILD_RUSTC={version}");
    for name in ["PROFILE", "TARGET", "HOST"] {
        let value = env::var(name).expect("set by cargo");
        println!("cargo::rustc-env=BUILD_{name}={value}");
    }
    println!("cargo::rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_STATIC_LIBS").is_some() {
        static_library("rnp-math", "npymath");
        static_library("rnp-random", "npyrandom");
    }
}

// Maturin copies the archives from OUT_DIR into the wheel. Neither crate has
// dependencies, so rustc can build it directly for Cargo's target. Recursively
// invoking Cargo here would try to acquire the parent's build directory lock.
fn static_library(package: &str, name: &str) {
    let directory = std::path::Path::new("..").join(package).join("src");
    println!("cargo::rerun-if-changed={}", directory.display());
    let out = env::var_os("OUT_DIR").expect("Cargo output directory");
    let mut compiler = Command::new(env::var_os("RUSTC").expect("Cargo compiler"));
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // Pull in the .drectve section with any requested exported symbol.
        compiler.arg("-Ccodegen-units=1");
    }
    let result = compiler
        .arg("--crate-name")
        .arg(name)
        .arg("--target")
        .arg(env::var_os("TARGET").expect("Cargo target"))
        .arg("--out-dir")
        .arg(out)
        .args([
            "--edition=2024",
            "--crate-type=staticlib",
            "--cfg",
            r#"feature="c-api""#,
        ])
        .args([
            "-Copt-level=2",
            "-Cpanic=abort",
            "-Cstrip=debuginfo",
            "-Crelocation-model=pic",
        ])
        .arg(directory.join("lib.rs"))
        .status()
        .expect("run rustc for the standalone library");
    assert!(result.success(), "could not build {name}");
}
