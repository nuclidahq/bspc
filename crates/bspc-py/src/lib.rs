//! Python bindings for `bspc` powered by PyO3 and `rust-numpy`.

use pyo3::prelude::*;

/// Return the compiled Rust engine version string.
#[pyfunction]
fn version() -> &'static str {
    bspc_engine::VERSION
}

/// Python extension module `bspc._bspc`.
#[pymodule]
fn _bspc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
