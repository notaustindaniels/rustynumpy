//! Tells the compiler about the Python version, and the linker on macOS to leave the symbols of the
//! interpreter undefined. See `.cargo/config.toml` for the other half of the set-up.

fn main() {
    pyo3_build_config::use_pyo3_cfgs();
    pyo3_build_config::add_extension_module_link_args();
}
