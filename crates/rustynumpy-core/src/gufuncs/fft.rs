//! `fft`, `ifft`, `rfft_n_even`, `rfft_n_odd` and `irfft`.

use super::{Documented, types_of};
use crate::error::{Error, Result};
use crate::ufunc::{LoopCtx, LoopFn, Ufunc};
use rnp_fft::umath::{
    try_fft_loop, try_ifft_loop, try_irfft_loop, try_rfft_n_even_loop, try_rfft_n_odd_loop,
};
use rnp_fft::{ErrorClass, FftError};
use std::sync::{Arc, LazyLock};

/// `wrap_legacy_cpp_ufunc`
fn translate(result: std::result::Result<(), FftError>) -> Result<()> {
    result.map_err(|err| match err.class() {
        ErrorClass::Memory => Error::memory(""),
        _ => Error::runtime(err.to_string()),
    })
}

/// Loops for the types of NumPy's tables, in their order.
macro_rules! loops {
    ($kernel:ident: $($types:literal => $t:ty),+) => {
        [$(($types, {
            /// # Safety
            /// See [`StridedLoop`](crate::ufunc::StridedLoop).
            unsafe fn run(_: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
                // SAFETY: the kernels have the conventions of ufunc loops.
                translate(unsafe { $kernel::<$t>(args, dims, steps) })
            }
            LoopFn::Strided(run)
        })),+]
    };
}

fn build(
    name: &'static str,
    doc: &'static str,
    signature: &str,
    loops: [(&str, LoopFn); 3],
) -> Documented {
    let ufunc = Ufunc::new(name, 2, 1).and_then(|ufunc| ufunc.with_signature(signature));
    let mut ufunc = ufunc.expect("a valid signature");
    for (types, func) in loops {
        // SAFETY: the types belong to the kernels, see `loops!`.
        unsafe { ufunc.add_loop(&types_of(types), func, None) };
    }
    Documented {
        ufunc: Arc::new(ufunc),
        doc,
    }
}

/// The ufuncs of `numpy.fft._pocketfft_umath`.
///
/// Their operands are the data, the factor to scale the result with, and the output,
/// which is what determines the length of the transform.
pub fn all() -> &'static [Documented] {
    static ALL: LazyLock<[Documented; 5]> = LazyLock::new(|| {
        [
            build(
                "fft",
                "complex forward FFT\n",
                "(n),()->(m)",
                loops!(try_fft_loop: "DdD" => f64, "FfF" => f32, "GgG" => rnp_math::LongDouble),
            ),
            build(
                "ifft",
                "complex backward FFT\n",
                "(m),()->(n)",
                loops!(try_ifft_loop: "DdD" => f64, "FfF" => f32, "GgG" => rnp_math::LongDouble),
            ),
            build(
                "rfft_n_even",
                "real forward FFT for even n\n",
                "(n),()->(m)",
                loops!(try_rfft_n_even_loop: "ddD" => f64, "ffF" => f32, "ggG" => rnp_math::LongDouble),
            ),
            build(
                "rfft_n_odd",
                "real forward FFT for odd n\n",
                "(n),()->(m)",
                loops!(try_rfft_n_odd_loop: "ddD" => f64, "ffF" => f32, "ggG" => rnp_math::LongDouble),
            ),
            build(
                "irfft",
                "real backward FFT\n",
                "(m),()->(n)",
                loops!(try_irfft_loop: "Ddd" => f64, "Fff" => f32, "Ggg" => rnp_math::LongDouble),
            ),
        ]
    });
    &*ALL
}

/// The ufunc of this name.
pub fn get(name: &str) -> Option<&'static Arc<Ufunc>> {
    all()
        .iter()
        .map(|entry| &entry.ufunc)
        .find(|ufunc| ufunc.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::Allocated;
    use crate::dtype::DType;
    use crate::flags::Order;
    use crate::math::{Complex, c128};
    use crate::ufunc::exec::{CallArgs, Input, prepare};

    #[test]
    fn length_of_the_output() {
        let input = Allocated::zeros(&[1, 2], DType::of::<c128>(), Order::C).unwrap();
        let factor = Allocated::zeros(&[], DType::of::<f64>(), Order::C).unwrap();
        let output = Allocated::zeros(&[1, 4], DType::of::<c128>(), Order::C).unwrap();
        // SAFETY: the arrays have these elements.
        unsafe {
            let data = input.raw().data.cast::<c128>();
            data.write(Complex::new(1., 0.));
            data.add(1).write(Complex::new(2., 0.));
            factor.raw().data.cast::<f64>().write(0.5);
        }
        let inputs = [Input::Array(input.raw()), Input::Array(factor.raw())];
        let outputs = [Some(output.raw())];
        let args = CallArgs {
            outputs: &outputs,
            ..CallArgs::new(&inputs)
        };
        // SAFETY: the arrays are alive.
        unsafe { prepare(get("fft").unwrap(), &args).unwrap().run().unwrap() };
        // SAFETY: as above.
        let result = unsafe { std::slice::from_raw_parts(output.raw().data.cast::<c128>(), 4) };
        let expected = [(1.5, 0.), (0.5, -1.), (-0.5, 0.), (0.5, 1.)];
        assert_eq!(result, expected.map(|(re, im)| Complex::new(re, im)));
    }
}
