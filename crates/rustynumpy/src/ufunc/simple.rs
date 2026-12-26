//! Calling the built-in ufuncs by name, for use from Rust.

use super::exec::{CallArgs, Input, prepare};
use super::reduce::{ReduceArgs, prepare_reduce};
use super::reduction::ReduceAxes;
use super::{Ufunc, registry};
use crate::alloc::Allocated;
use crate::error::{Error, Result};
use crate::raw::RawArray;

fn find(name: &str) -> Result<&'static Ufunc> {
    registry::get(name)
        .map(|ufunc| &**ufunc)
        .ok_or_else(|| Error::attribute(format!("there is no ufunc '{name}'")))
}

/// Computes `np.<name>(*inputs)` for a ufunc with one output.
///
/// # Safety
/// The inputs must be readable, and nobody may write to them meanwhile. Arrays of
/// objects need the host.
pub unsafe fn call(name: &str, inputs: &[Input<'_>]) -> Result<Allocated> {
    // SAFETY: forwarded.
    let outputs = unsafe { prepare(find(name)?, &CallArgs::new(inputs))?.run()? };
    match outputs.into_iter().next().flatten() {
        Some(output) => Ok(output),
        None => Err(Error::value(format!("ufunc '{name}' has no output"))),
    }
}

/// Computes `np.<name>(*inputs, out=out)` for a ufunc with one output.
///
/// # Safety
/// As for [`call`]; `out` must be writable, and not be used by others meanwhile.
pub unsafe fn call_into(name: &str, inputs: &[Input<'_>], out: &RawArray) -> Result<()> {
    let args = CallArgs {
        outputs: &[Some(out)],
        ..CallArgs::new(inputs)
    };
    // SAFETY: forwarded.
    unsafe { prepare(find(name)?, &args)?.run()? };
    Ok(())
}

/// Computes `np.<name>.reduce(array, axis=axes, keepdims=keepdims)`.
///
/// # Safety
/// As for [`call`].
pub unsafe fn reduce(
    name: &str,
    array: &RawArray,
    axes: ReduceAxes<'_>,
    keepdims: bool,
) -> Result<Allocated> {
    let args = ReduceArgs {
        axes,
        keepdims,
        ..ReduceArgs::new(array)
    };
    // SAFETY: forwarded.
    let result = unsafe { prepare_reduce(find(name)?, &args)?.run()? };
    result.ok_or_else(|| Error::runtime("a reduction has no result"))
}
