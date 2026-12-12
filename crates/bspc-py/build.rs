//! Configure platform-specific Python extension-module linker arguments
//! (such as `-undefined dynamic_lookup` on macOS) when building via `cargo`.

fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
