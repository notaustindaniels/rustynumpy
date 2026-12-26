//! Structures, subarrays and plain `void`.

use rustynumpy_core::cast::{self, CastOpts};
use rustynumpy_core::{DType, NdArray, Result};
use rustynumpy_testkit::{Case, Outcome, run_golden, unknown};

use crate::common::{astype_sized, copy};

fn bytes(a: &NdArray) -> Vec<u8> {
    // SAFETY: a contiguous array of plain data.
    unsafe { std::slice::from_raw_parts(a.data_ptr(), a.shape()[0] * a.itemsize()) }.to_vec()
}

/// Converting elements where they are gives the same as converting them to a copy of them.
fn check_in_place(src: &NdArray, to: &DType) -> Result<()> {
    let n = src.shape()[0];
    let size = src.itemsize();
    if size != to.itemsize() || src.strides() != [size as isize] {
        return Ok(());
    }
    let [expected, in_place] = [(); 2].map(|_| NdArray::zeros(n, to).unwrap());
    for a in [&expected, &in_place] {
        // SAFETY: both arrays have `n` contiguous elements of `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src.data_ptr(), a.data_ptr(), n * size) };
    }
    copy(src, &expected, CastOpts::default())?;
    let kernel = cast::get_cast(src.dtype(), to, CastOpts::default())?;
    let (p, s) = (in_place.data_ptr(), size as isize);
    // SAFETY: the array holds valid elements of both dtypes.
    unsafe { kernel.call(p, s, p, s, n)? };
    assert_eq!(bytes(&in_place), bytes(&expected), "{:?} to {to:?} in place", src.dtype());
    Ok(())
}

fn replay(case: &Case) -> Result<Outcome> {
    Ok(match case.op() {
        "copyto" => {
            let (dst, src) = (case.arg(0).array(), case.arg(1).array());
            copy(&src, &dst, CastOpts::default())?;
            check_in_place(&src, dst.dtype())?;
            ().into()
        }
        "astype" => astype_sized(&case.arg(0).array(), &case.arg(1).dtype())?.into(),
        "possible" => {
            let (from, to) = (case.arg(0).array(), case.arg(1).dtype());
            cast::cast_info(from.dtype(), &to)?.is_some().into()
        }
        other => return unknown(other),
    })
}

#[test]
fn fields_subarrays_and_bytes() {
    run_golden!("casting_structured", replay);
}
