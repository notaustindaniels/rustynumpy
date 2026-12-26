//! Calculations with matrices.

use super::*;

/// The one function of the engine's module that writes to its operand.
const QR_RAW: &str = "qr_r_raw";

/// `_umath_linalg.name(*operands, signature=types)`, with the types as NumPy writes them:
/// `"DD->D"`.
pub fn matrix_ufunc(name: &str, operands: &[&ArrayView<'_>], types: &str) -> Result<Results> {
    if name == QR_RAW {
        return Err(Error::value("use `qr_raw`"));
    }
    let raws: SmallVec<[&RawArray; 3]> = operands.iter().map(|array| array.raw()).collect();
    // SAFETY: the operands can be read, and only the function that was ruled out writes to one.
    unsafe { call(name, &raws, types) }
}

/// The factors of a QR decomposition as LAPACK returns them (`geqrf`): `R` with the vectors of the
/// reflections below, and the scalars of these. This calculates with complex numbers or with
/// `float64`.
pub fn qr_raw(a: &ArrayView<'_>, is_complex: bool) -> Result<(Array, Array)> {
    let (dtype, types) = match is_complex {
        true => (crate::complex128, "D->D"),
        false => (crate::float64, "d->d"),
    };
    let mut factors = copy(a, Some(&dtype), Order::Keep)?;
    let mut results = {
        let mut elements = factors.elements_mut()?;
        // SAFETY: nobody else has these elements. The new array is aligned and has the dtype of the
        // loop, which therefore gets it as it is, and not a copy.
        unsafe { call(QR_RAW, &[elements.raw_mut()], types)? }
    };
    let scalars = results.pop().expect("there is one result");
    Ok((factors, scalars))
}

/// # Safety
/// The operands must be readable. That of [`QR_RAW`] must be writable, too, and nobody else may use
/// it.
unsafe fn call(name: &str, operands: &[&RawArray], types: &str) -> Result<Results> {
    let ufunc = engine::gufuncs::linalg::get(name).expect("a function of the module");
    let inputs: SmallVec<[Input<'_>; 3]> = operands.iter().map(|raw| Input::Array(raw)).collect();
    let signature: SmallVec<[Option<DTypeClass>; 7]> = types
        .bytes()
        .filter(u8::is_ascii_alphabetic)
        .map(|char| TypeNum::from_char(char).map(DTypeClass::Num))
        .collect();
    let args = CallArgs {
        signature: &signature,
        ..CallArgs::new(&inputs)
    };
    let prepared = prepare(ufunc, &args)?;
    check_dtypes(prepared.dtypes())?;
    // SAFETY: passed on.
    unsafe { finish(prepared) }
}
