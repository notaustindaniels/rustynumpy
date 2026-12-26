//! Arguments as `PyArg_ParseTuple` takes them apart in the C code.

use crate::prelude::*;

/// A fixed number of positional arguments. `name` is that of the function, which
/// only shows up in the message about keywords, because the formats in the C code
/// do not have it.
pub fn unpack<'a, 'py, const N: usize>(
    args: &Args<'a, 'py>,
    name: &str,
) -> PyResult<&'a [Obj<'py>; N]> {
    args.no_keywords(name)?;
    args.exactly("")
}

/// Like [`unpack`], with some more arguments that can be left out.
pub fn unpack_optional<'a, 'py, const N: usize, const M: usize>(
    args: &Args<'a, 'py>,
    name: &str,
) -> PyResult<([&'a Obj<'py>; N], [Option<&'a Obj<'py>>; M])> {
    args.no_keywords(name)?;
    args.between("", N, N + M)?;
    let given = args.positional;
    Ok((
        std::array::from_fn(|i| &given[i]),
        std::array::from_fn(|i| given.get(N + i)),
    ))
}

/// The argument of a function that takes just one (`METH_O`).
pub fn single<'a, 'py>(args: &Args<'a, 'py>, name: &str) -> PyResult<&'a Obj<'py>> {
    args.one(&qualified(name))
}

/// Fails if there are any arguments (`METH_NOARGS`).
pub fn no_arguments(args: &Args<'_, '_>, name: &str) -> PyResult<()> {
    args.none(&qualified(name))
}

/// What Python itself calls a function in its messages.
fn qualified(name: &str) -> String {
    format!("{}.{name}", full_name!("._core._multiarray_tests"))
}
