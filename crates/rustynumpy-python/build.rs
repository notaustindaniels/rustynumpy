use std::env;
use std::process::Command;

fn main() {
    pyo3_build_config::add_extension_module_link_args();
    pyo3_build_config::use_pyo3_cfgs();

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
}
