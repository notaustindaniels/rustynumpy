//! The vector loops for contiguous elements against the plain loops for elements with
//! gaps, which the recorded cases check: every length, distance and alignment.
//! `RUSTYNUMPY_CPU` chooses the level.

use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit};
use rustynumpy_core::dtype_ops::{any_nonzero, count_nonzero_run, dtype_ops, first_nonzero};
use rustynumpy_core::{DType, Element, c64, f16};

/// All answers about `n` elements.
unsafe fn answers(dtype: &DType, p: *const u8, stride: isize, n: usize) -> [Option<usize>; 4] {
    let ops = dtype_ops(dtype);
    unsafe {
        let first = first_nonzero(dtype, p, stride, n).unwrap();
        assert_eq!(any_nonzero(dtype, p, stride, n).unwrap(), first.is_some());
        [
            Some(ops.argmax.unwrap()(dtype, p, stride, n).unwrap()),
            Some(ops.argmin.unwrap()(dtype, p, stride, n).unwrap()),
            first,
            Some(count_nonzero_run(dtype, p, stride, n).unwrap()),
        ]
    }
}

/// `pool` has the values to choose from: mostly one of the first two, rarely others.
fn check<T: Element>(dtype: DType, pool: &[T]) {
    let z = size_of::<T>();
    let mut seed = 1u32;
    let mut pick = |limit: usize| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as usize % limit
    };
    let sizes: &[usize] = if cfg!(miri) {
        &[1, 8, 17, 33, 270]
    } else {
        &[1, 2, 3, 7, 8, 9, 16, 31, 33, 64, 65, 127, 128, 129, 255, 256, 300, 1000, 4500, 9001]
    };
    for &n in sizes {
        for round in 0..if cfg!(miri) { 1 } else { 12 } {
            // Both start one byte off alignment.
            let (mut dense, mut spread) = (vec![0u8; n * z + 1], vec![0u8; 2 * n * z + 1]);
            for i in 0..n {
                let rare = pick(n + 1) < round / 2;
                let x = pool[if rare { pick(pool.len()) } else { round % 2 }];
                unsafe {
                    (dense[1 + i * z..].as_mut_ptr() as *mut T).write_unaligned(x);
                    (spread[1 + 2 * i * z..].as_mut_ptr() as *mut T).write_unaligned(x);
                }
            }
            let (p, q) = (dense[1..].as_ptr(), spread[1..].as_ptr());
            unsafe {
                assert_eq!(
                    answers(&dtype, p, z as isize, n),
                    answers(&dtype, q, 2 * z as isize, n),
                    "{dtype}, {n} elements, round {round}"
                );
            }
        }
    }
}

#[test]
fn vector_loops_match_plain_loops() {
    check(DType::I8, &[0i8, 1, -1, i8::MAX, i8::MIN]);
    check(DType::U8, &[0u8, 1, 2, u8::MAX]);
    check(DType::I16, &[0i16, 1, i16::MAX, i16::MIN]);
    check(DType::U16, &[0u16, 1, u16::MAX]);
    check(DType::I32, &[0i32, 1, i32::MAX, i32::MIN]);
    check(DType::U32, &[0u32, 1, u32::MAX]);
    check(DType::I64, &[0i64, 1, i64::MAX, i64::MIN]);
    check(DType::U64, &[0u64, 1, u64::MAX]);
    check(DType::BOOL, &[false, true]);
    check(DType::F64, &[0.0f64, 1.0, -0.0, -1.0, f64::INFINITY, f64::NAN]);
    check(DType::F32, &[-0.0f32, 1.0, 0.0, -1.0, f32::NEG_INFINITY, f32::NAN]);
    let half = [0.0, 1.0, -0.0, -1.0, 65504.0, f32::INFINITY, f32::NAN];
    check(DType::F16, &half.map(f16::from_f32));
    check(DType::C64, &[(0.0, 0.0), (0.0, 1.0), (f32::NAN, 0.0)].map(|(r, i)| c64::new(r, i)));
    // Ticks: the smallest number is NaT.
    let seconds = DateTimeMeta::new(DateTimeUnit::S, 1);
    for dtype in [DType::datetime(seconds), DType::timedelta(seconds)] {
        check(dtype, &[0i64, 1, -1, i64::MAX, i64::MIN]);
    }
}

/// The counters of the lanes are only a byte wide.
#[test]
#[cfg_attr(miri, ignore)]
fn counters_do_not_overflow() {
    for n in [255 * 128, 256 * 128, 257 * 128 + 5, 255 * 64 * 3 + 1] {
        let ones = vec![1u8; n];
        for dtype in [DType::U8, DType::I8, DType::BOOL] {
            assert_eq!(unsafe { count_nonzero_run(&dtype, ones.as_ptr(), 1, n) }.unwrap(), n);
        }
        let ones = vec![1u16; n];
        let p = ones.as_ptr() as *const u8;
        assert_eq!(unsafe { count_nonzero_run(&DType::U16, p, 2, n) }.unwrap(), n);
    }
}
