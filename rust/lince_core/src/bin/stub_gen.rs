fn main() -> pyo3_stub_gen::Result<()> {
    let mut stubs = lince_core::stub_info()?;
    if let Some(output_directory) = std::env::args_os().nth(1) {
        stubs.python_root = output_directory.into();
    }
    stubs.generate()?;
    let path = stubs.python_root.join("lince_core.pyi");
    let source = std::fs::read_to_string(&path)?;
    // Keep one terminal newline for the repository's whitespace checks.
    std::fs::write(path, format!("{}\n", source.trim_end()))?;
    Ok(())
}
