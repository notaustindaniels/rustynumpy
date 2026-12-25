//! Optimised builds compile every kernel of `loops` for several CPU levels.
//! Debug builds have the portable version only, so that they stay quick to build.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(all_cpu_levels)");
    if std::env::var("OPT_LEVEL").is_ok_and(|level| level != "0") {
        println!("cargo::rustc-cfg=all_cpu_levels");
    }
}
