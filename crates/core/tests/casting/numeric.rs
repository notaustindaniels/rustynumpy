//! bool, integers, floats and complex numbers.

use rustynumpy_core::cast::{self, CastOpts};
use rustynumpy_core::dtype::ByteOrder;
use rustynumpy_core::{DType, ErrorKind, NdArray, Result};
use rustynumpy_math::fpe;
use rustynumpy_testkit::adapt;
use rustynumpy_testkit::{Case, Outcome, Value, run_golden, unknown};

use crate::common::{astype, copy, raising};

/// Pointer to each element of a one-dimensional array, and the stride.
fn elements(a: &NdArray) -> impl Iterator<Item = *mut u8> + '_ {
    (0..a.shape()[0] as isize).map(|i| a.data_ptr().wrapping_offset(i * a.strides()[0]))
}

/// The recorded function: errors by converting `n` copies of each element.
fn flags(src: &NdArray, to: &DType, lengths: &[usize]) -> Result<NdArray> {
    let kernel = cast::get_cast(src.dtype(), to, CastOpts::default())?;
    let size = src.itemsize();
    let mut out = Vec::new();
    for element in elements(src) {
        for &n in lengths {
            // Aligned and contiguous.
            let (many, target) = (NdArray::zeros(n, src.dtype())?, NdArray::zeros(n, to)?);
            let (from, dst) = (many.data_ptr(), target.data_ptr());
            for i in 0..n {
                // SAFETY: the array has `n` elements of `size` bytes.
                unsafe { std::ptr::copy_nonoverlapping(element, from.add(i * size), size) };
            }
            let strides = (size as isize, to.itemsize() as isize);
            // SAFETY: both arrays have `n` contiguous elements.
            let convert = || unsafe { kernel.call(from, strides.0, dst, strides.1, n) };
            let (result, raised) = fpe::with(convert);
            result?;
            out.push(raised.bits());
        }
    }
    NdArray::from_shape_vec((src.shape()[0], lengths.len()), out)
}

/// The recorded function: 0 converted, 1 other value, 2 imaginary part lost; and the message.
fn same_value(src: &NdArray, to: &DType) -> Result<Outcome> {
    let mut out = Vec::new();
    let mut name = Value::None;
    for i in 0..src.shape()[0] {
        let one = NdArray::zeros(1, src.dtype())?;
        let from = elements(src).nth(i).unwrap();
        // SAFETY: one element of plain data.
        unsafe { std::ptr::copy_nonoverlapping(from, one.data_ptr(), src.itemsize()) };
        let target = NdArray::zeros(1, to)?;
        out.push(match copy(&one, &target, CastOpts { same_value: true }) {
            Ok(()) => 0u8,
            Err(e) => {
                assert_eq!(e.kind(), ErrorKind::Value);
                let message = e.message().into_owned();
                let (message, code) = match message.strip_suffix(": imag is not 0") {
                    Some(message) => (message, 2),
                    None => (&*message, 1),
                };
                name = message.into();
                code
            }
        });
    }
    Ok((NdArray::from_vec(out), name).into())
}

fn replay(case: &Case) -> Result<Outcome> {
    Ok(match case.op() {
        "copyto" => copy(&case.arg(1).array(), &case.arg(0).array(), CastOpts::default())?.into(),
        "to_longdouble" => {
            let to = case.arg(1).dtype();
            let recorded = if to.num().is_complex() { DType::C128 } else { DType::F64 };
            astype(&astype(&case.arg(0).array(), &to)?, &recorded)?.into()
        }
        "flags" | "same_value" => {
            let (src, to) = (case.arg(0).array(), case.arg(1).dtype());
            let result = match case.op() {
                "flags" => flags(&src, &to, &case.arg(2).shape())?.into(),
                _ => same_value(&src, &to)?,
            };
            // The recorded functions switch off warnings about the many conversions they do.
            adapt::begin_warnings();
            result
        }
        "strict" => {
            let (src, to) = (case.arg(0).array(), case.arg(1).dtype());
            let info = cast::cast_info(src.dtype(), &to)?.unwrap();
            let rule = rustynumpy_core::Casting::SameValue;
            if !rule.allows(&info) {
                return Err(cast::cast_error(src.dtype(), &to, rule, false));
            }
            let dst = NdArray::zeros(src.shape(), &to)?;
            copy(&src, &dst, CastOpts { same_value: true })?;
            dst.into()
        }
        other => return unknown(other),
    })
}

#[test]
fn values_flags_and_exact_conversions() {
    run_golden!("casting_numeric", replay);
}

#[test]
fn layouts_and_byte_orders() {
    run_golden!("casting_layout", replay);
}

/// NumPy widens halves by their bits: `np.uint16([0x7c01]).view("f2").astype("f8")` gives no
/// warning for any length or byte order.
#[test]
fn signalling_halves_are_silent() {
    for n in [1, 3, 8, 48, 200] {
        for from in [DType::F16, DType::F16.with_byteorder(ByteOrder::Swapped)] {
            let bits = NdArray::zeros(n, DType::U16).unwrap();
            // SAFETY: the array has `n` elements.
            unsafe { bits.data_ptr().cast::<u16>().add(n / 2).write(0x7c01) };
            let halves = bits.view_dtype(DType::F16).unwrap().astype(from).unwrap();
            for to in [DType::F32, DType::F64, DType::C64, DType::C128] {
                let wide = raising(|| halves.astype(&to)).unwrap();
                assert_eq!(wide.shape(), [n]);
            }
        }
    }
}
