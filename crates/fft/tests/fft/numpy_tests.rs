//! What `numpy/fft/tests/test_pocketfft.py` checks without fixed numbers: inverse transforms,
//! `out=` and threads.

use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::{DType, NdArray, c64, c128, s};
use rustynumpy_fft::*;

const NORMS: [Norm; 3] = [Norm::Backward, Norm::Ortho, Norm::Forward];

fn numbers(seed: u64, count: usize) -> Vec<f64> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        })
        .collect()
}

fn complex_numbers(seed: u64, count: usize) -> Vec<c128> {
    numbers(seed, 2 * count).as_chunks::<2>().0.iter().map(|&[re, im]| c128::new(re, im)).collect()
}

fn assert_close(a: &[c128], b: &[c128], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).norm() <= tolerance, "element {i}: {a} and {b}");
    }
}

/// Elements as `complex128`.
fn values(a: &NdArray) -> Vec<c128> {
    a.astype(DType::C128).unwrap().to_vec().unwrap()
}

/// `TestFFT1D.test_identity`, `test_ifft`, `test_irfft`, `test_hfft` and `test_ihfft`
#[test]
fn inverse_transforms_restore_the_input() -> Result<()> {
    for n in 1..160 {
        let norm = NORMS[n % 3];
        let opts = FftOpts { n: Some(n as isize), norm, ..Default::default() };
        let x = complex_numbers(n as u64, n);
        let a = NdArray::from_slice(&x);
        assert_close(&values(&ifft_with(&fft_with(&a, &opts)?, &opts)?), &x, 1e-13);
        assert_close(&values(&fft_with(&ifft_with(&a, &opts)?, &opts)?), &x, 1e-13);

        let a = NdArray::from_vec(numbers(n as u64, n));
        let x = values(&a);
        assert_close(&values(&irfft_with(&rfft_with(&a, &opts)?, &opts)?), &x, 1e-13);
        // `hfft` goes with `ihfft`, whose input is the spectrum.
        assert_close(&values(&hfft_with(&ihfft_with(&a, &opts)?, &opts)?), &x, 1e-13);
        let single = a.astype(DType::F32)?;
        let back = irfft_with(&rfft_with(&single, &opts)?, &opts)?;
        assert_eq!(back.dtype(), &DType::F32);
        assert_close(&values(&back), &x, 5e-7);
    }
    Ok(())
}

/// `test_fftn` to `test_irfftn`, `test_axes`
#[test]
fn several_axes_are_transformed_one_by_one() -> Result<()> {
    let a = NdArray::from_shape_vec([6, 5, 4], complex_numbers(1, 120))?;
    for norm in NORMS {
        let along = |a: &NdArray, axis: isize, f: fn(&NdArray, &FftOpts) -> Result<NdArray>| {
            f(a, &FftOpts { axis: axis.into(), norm, ..Default::default() })
        };
        let opts = FftnOpts { norm, ..Default::default() };
        let one_by_one = along(&along(&along(&a, 2, fft_with)?, 1, fft_with)?, 0, fft_with)?;
        assert_eq!(values(&one_by_one), values(&fftn_with(&a, &opts)?));
        assert_close(&values(&ifftn_with(&one_by_one, &opts)?), &values(&a), 1e-14);

        let real = a.real()?;
        assert_close(
            &values(&irfftn_with(&rfftn_with(&real, &opts)?, &opts)?),
            &values(&real),
            1e-14,
        );
        let opts = Fft2Opts { norm, ..Default::default() };
        assert_close(
            &values(&irfft2_with(&rfft2_with(&real, &opts)?, &opts)?),
            &values(&real),
            1e-14,
        );
        assert_close(&values(&ifft2_with(&fft2_with(&a, &opts)?, &opts)?), &values(&a), 1e-14);
    }
    Ok(())
}

/// The short forms use NumPy's defaults.
#[test]
fn short_forms() -> Result<()> {
    let x = NdArray::from_shape_vec([3, 4, 6], numbers(3, 72))?;
    let one: [(fn(&NdArray) -> Result<NdArray>, fn(&NdArray, &FftOpts) -> Result<NdArray>); 6] = [
        (fft, fft_with),
        (ifft, ifft_with),
        (rfft, rfft_with),
        (irfft, irfft_with),
        (hfft, hfft_with),
        (ihfft, ihfft_with),
    ];
    for (short, long) in one {
        let opts = FftOpts { axis: 2.into(), ..Default::default() };
        assert_eq!(values(&short(&x)?), values(&long(&x, &opts)?));
    }
    let many: [(fn(&NdArray) -> Result<NdArray>, fn(&NdArray, &FftnOpts) -> Result<NdArray>); 4] =
        [(fftn, fftn_with), (ifftn, ifftn_with), (rfftn, rfftn_with), (irfftn, irfftn_with)];
    let two: [fn(&NdArray) -> Result<NdArray>; 4] = [fft2, ifft2, rfft2, irfft2];
    for ((short, long), short2) in many.into_iter().zip(two) {
        let opts = FftnOpts { axes: [0, 1, 2].into(), ..Default::default() };
        assert_eq!(values(&short(&x)?), values(&long(&x, &opts)?));
        let opts = FftnOpts { axes: [1, 2].into(), ..Default::default() };
        assert_eq!(values(&short2(&x)?), values(&long(&x, &opts)?));
    }
    Ok(())
}

/// `test_fft_out_argument`: the result is `out` itself.
#[test]
fn out_is_returned() -> Result<()> {
    let a = NdArray::from_vec(vec![c64::new(1.0, 2.0); 6]);
    let opts = FftOpts { out: Some(a.clone()), ..Default::default() };
    let result = fft_with(&a, &opts)?;
    assert!(result.storage().ptr_eq(a.storage()) && result.data_ptr() == a.data_ptr());
    assert_eq!(a.get::<c64>(&[0])?, c64::new(6.0, 12.0));
    Ok(())
}

/// `test_fft_inplace_out`: transforms into parts of the input, padded, cut, reversed, transposed.
/// The rest of the array stays as it is. Small enough for Miri.
#[test]
fn outputs_that_overlap_the_input() -> Result<()> {
    let y = NdArray::from_shape_vec([6, 6], complex_numbers(4, 36))?;
    for axis in [0, 1] {
        // Input, output, both along the axis.
        let parts = [
            (s![..], s![..]),
            (s![..], s![..4]),
            (s![2..], s![1..5]),
            (s![..3], s![..5]),
            (s![..], s![..;-1]),
            (s![1..;2], s![..2]),
        ];
        for (from, to) in parts {
            let z = y.copy()?;
            let along = |a: &NdArray| if axis == 0 { a.clone() } else { a.t() };
            let (a, out) = (along(&z).i(from)?, along(&z).i(to.clone())?);
            // In the array itself, or in its transpose.
            let (a, out) = (along(&a), along(&out));
            let n = Some(out.shape()[axis] as isize);
            let opts = FftOpts { n, axis: (axis as isize).into(), ..Default::default() };
            let expected = fft_with(&a.copy()?, &opts)?;
            fft_with(&a, &FftOpts { out: Some(out.clone()), ..opts })?;
            assert_eq!(values(&out), values(&expected));

            let expected = y.copy()?;
            along(&expected).i(to)?.assign(&along(&out))?;
            assert_eq!(values(&z), values(&expected));
        }
        let z = y.copy()?;
        let opts = FftOpts { n: Some(6), axis: (axis as isize).into(), ..Default::default() };
        let expected = fft_with(&y, &opts)?;
        fft_with(&z, &FftOpts { out: Some(z.t()), ..opts })?;
        assert_eq!(values(&z.t()), values(&expected));
    }
    Ok(())
}

/// `TestFFTThreadSafe`
#[test]
fn threads_do_not_disturb_each_other() {
    let compute = |i: u64| {
        let shape = [200, 77 + (i % 5) as usize];
        let a = NdArray::from_shape_vec(shape, numbers(i % 5, shape[0] * shape[1])).unwrap();
        let spectrum = rfft(&a).unwrap();
        let both = [fft(&a).unwrap(), irfft(&spectrum).unwrap(), ifft(&spectrum).unwrap()];
        both.map(|a| values(&a))
    };
    let expected: Vec<_> = (0..5).map(compute).collect();
    std::thread::scope(|scope| {
        for i in 0..16 {
            let expected = &expected;
            scope.spawn(move || assert!(compute(i) == expected[i as usize % 5]));
        }
    });
}

/// NumPy cannot be asked: its arrays have to be smaller than 2**63 bytes, but strides of zero
/// allow for this one, whose spectrum would belong to more points than fit an `isize`.
#[test]
fn enormous_inputs_are_errors() -> Result<()> {
    let a = NdArray::zeros([1], DType::I8)?.broadcast_to([(1usize << 62) + 2])?;
    for f in [irfft, hfft, irfftn] {
        assert_eq!(f(&a).unwrap_err().message(), "Maximum allowed dimension exceeded");
    }
    assert!(fft(&a).unwrap_err().message().starts_with("array is too big"));
    Ok(())
}

/// NumPy does nothing for two or more of these transforms, so that a result that has to be
/// converted comes out of a buffer without contents.
#[test]
fn spectra_of_nothing_are_errors() -> Result<()> {
    for count in 1..6 {
        let a = NdArray::zeros([count, 3], DType::F32)?;
        for dtype in [DType::C64, DType::C128] {
            let out = NdArray::zeros([count, 1], dtype)?;
            let opts = UFuncOpts { out: [Some(out)].into_iter().collect(), ..Default::default() };
            let factor = NdArray::from_elem(1f32);
            let error = gufuncs::RFFT_N_EVEN.call_with(&[(&a).into(), factor.into()], &opts);
            assert_eq!(error.unwrap_err().message(), "zero-length FFT requested");
        }
    }
    Ok(())
}
