//! `astype` and `copyto` in their simplest form, on top of the public cast functions.

use rustynumpy_core::cast::{self, CastOpts};
use rustynumpy_core::errstate::ErrMode::Raise;
use rustynumpy_core::errstate::{self, ErrState};
use rustynumpy_core::strided::{LoopNest, NestOrder};
use rustynumpy_core::{DType, NdArray, Result};

/// `np.copyto(dst, src, casting="unsafe")` for equal shapes.
pub fn copy(src: &NdArray, dst: &NdArray, opts: CastOpts) -> Result<()> {
    assert_eq!(src.shape(), dst.shape());
    let kernel = cast::get_cast(src.dtype(), dst.dtype(), opts)?;
    let nest = LoopNest::new(
        dst.shape(),
        &[(dst.data_ptr(), dst.strides()), (src.data_ptr(), src.strides())],
        NestOrder::Any,
    );
    // SAFETY: the arrays have the same shape and share no memory.
    kernel.checked(|| unsafe { nest.run(|p, s, n| kernel.call(p[1], s[1], p[0], s[0], n)) })
}

/// `src.astype(to, casting="unsafe")`
pub fn astype(src: &NdArray, to: &DType) -> Result<NdArray> {
    let dst = NdArray::zeros(src.shape(), to)?;
    copy(src, &dst, CastOpts::default())?;
    Ok(dst)
}

/// `astype` where `S0`, `U0` and `V0` stand for "as long as needed", as in NumPy.
pub fn astype_sized(src: &NdArray, to: &DType) -> Result<NdArray> {
    let to = if to.is_unsized() { &cast::adapt_dtype(src, to.class())? } else { to };
    astype(src, to)
}

/// Run `f` like code in `with np.errstate(all="raise")`.
pub fn raising<R>(f: impl FnOnce() -> R) -> R {
    let state = ErrState {
        divide: Raise,
        over: Raise,
        under: Raise,
        invalid: Raise,
        ..ErrState::default()
    };
    errstate::with(state, f)
}
