//! The inner loops of the ufuncs: operands of any layout, input that does not have
//! the length of the transform, errors, and floating point exceptions.

mod common;

use common::{Floats, Real, bits, complexes, reals};
use rnp_fft::umath::*;
use rnp_fft::{FftError, c2c, c2r, r2c};
use rnp_math::Complex;

type TryLoop = unsafe fn(&[*mut u8], &[isize], &[isize]) -> Result<(), FftError>;

/// Steps between lines and between points, counted in elements.
#[derive(Clone, Copy, Debug)]
struct Steps {
    outer: isize,
    core: isize,
}

/// Calls a loop on arrays of `outer` lines, whose first points are the numbers
/// `start.0` of the input and `start.1` of the output.
#[allow(clippy::too_many_arguments)]
fn call<T: Real, A: Copy, B: Copy>(
    function: TryLoop,
    dims: [usize; 3],
    input: &[A],
    fct: &[T],
    output: &mut [B],
    start: (usize, usize),
    steps: (Steps, Steps),
) -> Result<(), FftError> {
    let [outer, n_in, n_out] = dims;
    let check = |len: usize, start: usize, steps: Steps, points: usize| {
        for (i, j) in [(0, 0), (outer, 0), (0, points), (outer, points)] {
            let (i, j) = (i.max(1) as isize - 1, j.max(1) as isize - 1);
            let at = start as isize + i * steps.outer + j * steps.core;
            assert!(
                outer * points == 0 || (0..len as isize).contains(&at),
                "bad test"
            );
        }
    };
    check(input.len(), start.0, steps.0, n_in);
    check(output.len(), start.1, steps.1, n_out);
    assert!(fct.len() == 1 || fct.len() >= outer, "bad test");

    let args = [
        input.as_ptr().wrapping_add(start.0).cast_mut().cast::<u8>(),
        fct.as_ptr().cast_mut().cast(),
        output.as_mut_ptr().wrapping_add(start.1).cast(),
    ];
    let (size_a, size_b) = (size_of::<A>() as isize, size_of::<B>() as isize);
    let step_fct = if fct.len() == 1 {
        0
    } else {
        size_of::<T>() as isize
    };
    let steps = [
        steps.0.outer * size_a,
        step_fct,
        steps.1.outer * size_b,
        steps.0.core * size_a,
        steps.1.core * size_b,
    ];
    // SAFETY: all elements are inside the slices, as checked above.
    unsafe { function(&args, &dims.map(|n| n as isize), &steps) }
}

/// Calls a loop on contiguous lines, one after the other.
fn call_rows<T: Real, A: Copy, B: Copy>(
    function: TryLoop,
    outer: usize,
    input: &[A],
    fct: &[T],
    output: &mut [B],
) -> Result<(), FftError> {
    let count = outer.max(1);
    let (n_in, n_out) = (input.len() / count, output.len() / count);
    let rows = |n: usize| Steps {
        outer: n as isize,
        core: 1,
    };
    call(
        function,
        [outer, n_in, n_out],
        input,
        fct,
        output,
        (0, 0),
        (rows(n_in), rows(n_out)),
    )
}

/// Compares a loop with `single`, which transforms one line of any length. Lines
/// have different lengths, layouts and factors.
fn compare<T: Real, A: Copy, B: Copy + Default + Floats<T = T>>(
    function: TryLoop,
    data: impl Fn(usize, usize) -> Vec<A>,
    single: impl Fn(&[A], &mut [B], T),
) {
    let mut case = 0;
    for n_out in [1, 2, 3, 5, 8, 13, 24, 61] {
        for n_in in [
            1,
            2,
            n_out / 2 + 1,
            n_out,
            2 * n_out - 1,
            2 * n_out,
            2 * n_out + 3,
        ] {
            for outer in [1, 2, 7, 18] {
                case += 1;
                let input = data(case, outer * n_in * 3);
                // By rows and by columns, forwards and backwards, with and without
                // gaps.
                let layout = |way: usize, n: usize| {
                    let (outer, points) = (outer as isize, n as isize);
                    let (start, outer, core) = [
                        (0, points, 1),
                        (0, 1, outer),
                        ((points - 1) * 2, 2 * points, -2),
                        (outer - 1, -1, outer * 2),
                        (1, 3, 3 * outer),
                    ][way % 5];
                    (start as usize, Steps { outer, core })
                };
                let (start_in, steps_in) = layout(case, n_in);
                let (start_out, steps_out) = layout(case / 5, n_out);
                let fcts: Vec<T> = (0..if case % 3 == 0 { outer.max(2) } else { 1 })
                    .map(|i| T::from_f64(0.5 + i as f64))
                    .collect();

                let mut expected = vec![B::default(); outer * n_out * 3];
                for i in 0..outer {
                    let at = |start: usize, steps: Steps, j: usize| {
                        (start as isize + i as isize * steps.outer + j as isize * steps.core)
                            as usize
                    };
                    let line: Vec<A> = (0..n_in)
                        .map(|j| input[at(start_in, steps_in, j)])
                        .collect();
                    let mut out = vec![B::default(); n_out];
                    single(&line, &mut out, fcts[i.min(fcts.len() - 1)]);
                    for (j, x) in out.into_iter().enumerate() {
                        expected[at(start_out, steps_out, j)] = x;
                    }
                }
                let mut output = vec![B::default(); expected.len()];
                let (starts, steps) = ((start_in, start_out), (steps_in, steps_out));
                call(
                    function,
                    [outer, n_in, n_out],
                    &input,
                    &fcts,
                    &mut output,
                    starts,
                    steps,
                )
                .unwrap();
                assert!(
                    bits(&output) == bits(&expected),
                    "{outer} lines, {n_in} -> {n_out}, {starts:?}, {steps:?}"
                );
            }
        }
    }
}

/// `x` with exactly `n` elements, padded with zeros if necessary.
fn fit<A: Copy + Default>(x: &[A], n: usize) -> Vec<A> {
    let mut x = x.to_vec();
    x.resize(n, A::default());
    x
}

fn check_all_loops<T: Real>() {
    compare::<T, _, _>(try_fft_loop::<T>, complexes, |z, out, fct| {
        c2c(&fit(z, out.len()), out, true, fct).unwrap()
    });
    compare::<T, _, _>(try_ifft_loop::<T>, complexes, |z, out, fct| {
        c2c(&fit(z, out.len()), out, false, fct).unwrap()
    });
    compare::<T, _, _>(try_rfft_n_odd_loop::<T>, reals, |x, out, fct| {
        let n = 2 * out.len() - 1;
        r2c(n, &fit(x, n), out, true, fct).unwrap()
    });
    compare::<T, _, _>(try_irfft_loop::<T>, complexes, |z, out, fct| {
        c2r(&fit(z, out.len() / 2 + 1), out, false, fct).unwrap()
    });
}

#[test]
fn input_of_any_length_and_layout() {
    check_all_loops::<f32>();
    check_all_loops::<f64>();
}

#[test]
fn rfft_n_even() {
    fn check<T: Real>() {
        for n in [2, 4, 6, 10, 16, 58] {
            for n_in in [1, n - 1, n, n + 1] {
                let input: Vec<T> = reals(n, 5 * n_in);
                let mut output = vec![Complex::<T>::default(); 5 * (n / 2 + 1)];
                let half = T::from_f64(0.5);
                call_rows(try_rfft_n_even_loop::<T>, 5, &input, &[half], &mut output).unwrap();
                for (x, out) in input.chunks(n_in).zip(output.chunks(n / 2 + 1)) {
                    let mut expected = vec![Complex::default(); n / 2 + 1];
                    r2c(n, &fit(x, n), &mut expected, true, half).unwrap();
                    assert_eq!(bits(out), bits(&expected), "{n_in} -> {n}");
                }
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

/// The first number of a spectrum is real, and so is the last one if the number of
/// points is even. Whatever else the input claims is ignored.
#[test]
fn imaginary_parts_that_have_to_be_zero() {
    for n in [1, 2, 3, 4, 9, 10] {
        for outer in [1, 9] {
            let input: Vec<Complex<f64>> = complexes(n, outer * (n / 2 + 1));
            let mut changed = input.clone();
            for z in changed.chunks_mut(n / 2 + 1) {
                z[0].im = f64::NAN;
                if n % 2 == 0 {
                    z[n / 2].im = f64::INFINITY;
                }
            }
            let (mut a, mut b) = (vec![0.0; outer * n], vec![0.0; outer * n]);
            call_rows(try_irfft_loop::<f64>, outer, &input, &[1.0], &mut a).unwrap();
            call_rows(try_irfft_loop::<f64>, outer, &changed, &[1.0], &mut b).unwrap();
            assert_eq!(bits(&a), bits(&b), "{outer} lines of {n} points");

            // Positive zeros come out, even if everything is multiplied by -1.
            let f: TryLoop = if n % 2 == 0 {
                try_rfft_n_even_loop::<f64>
            } else {
                try_rfft_n_odd_loop::<f64>
            };
            let m = n / 2 + 1;
            let input: Vec<f64> = reals(n, outer * n);
            let mut out = vec![Complex::new(7.0f64, 7.0); outer * m];
            call_rows(f, outer, &input, &[-1.0], &mut out).unwrap();
            for z in out.chunks(m) {
                assert_eq!(z[0].im.to_bits(), 0);
                assert!(n % 2 == 1 || z[m - 1].im.to_bits() == 0);
            }
        }
    }
}

#[test]
fn output_in_place_of_the_input() {
    fn check<T: Real>() {
        for (outer, n) in [(1, 5), (2, 16), (9, 12), (20, 53)] {
            for function in [try_fft_loop::<T> as TryLoop, try_ifft_loop::<T>] {
                // By rows and by columns.
                for steps in [(n as isize, 1), (1, outer as isize)] {
                    let input: Vec<Complex<T>> = complexes(n, outer * n);
                    let steps = Steps {
                        outer: steps.0,
                        core: steps.1,
                    };
                    let dims = [outer, n, n];
                    let mut expected = vec![Complex::<T>::default(); outer * n];
                    let fct = [T::from_f64(1.5)];
                    call(
                        function,
                        dims,
                        &input,
                        &fct,
                        &mut expected,
                        (0, 0),
                        (steps, steps),
                    )
                    .unwrap();

                    let mut data = input;
                    let size = size_of::<Complex<T>>() as isize;
                    let p = data.as_mut_ptr().cast::<u8>();
                    let args = [p, fct.as_ptr().cast_mut().cast(), p];
                    let (outer_step, core_step) = (steps.outer * size, steps.core * size);
                    // SAFETY: input and output are the same array with the same strides.
                    unsafe {
                        function(
                            &args,
                            &dims.map(|n| n as isize),
                            &[outer_step, 0, outer_step, core_step, core_step],
                        )
                    }
                    .unwrap();
                    assert_eq!(bits(&data), bits(&expected), "{outer} lines of {n} points");
                }
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

/// pocketfft refuses to transform an array in place if the strides change. NumPy
/// never asks for that.
#[test]
fn in_place_with_other_strides() {
    let mut data = vec![Complex::new(1.0, 2.0); 64];
    let p = data.as_mut_ptr().cast::<u8>();
    let fct = 1.0f64;
    let args = [p, (&raw const fct).cast_mut().cast(), p];
    // SAFETY: the array has room for the transposed one, and nothing is written.
    let result = unsafe { try_fft_loop::<f64>(&args, &[4, 4, 4], &[64, 0, 16, 16, 64]) };
    assert_eq!(result, Err(FftError::StrideMismatch));
}

/// Transforms without points fail when their plan is made, which happens unless
/// NumPy passes the operands on to a function that does nothing if there is
/// nothing to do. That one is for full registers, a common factor and complete
/// input.
#[test]
fn transforms_without_points() {
    fn check<T: Real>(lanes: usize) {
        let fail = Err(FftError::ZeroLength);
        let one = [T::ONE];
        let many = vec![T::ONE; 2 * lanes];
        let z = vec![Complex::<T>::default(); 2 * lanes];
        let x = vec![T::ONE; 2 * lanes];
        let no_z: &mut [Complex<T>] = &mut [];
        let no_x: &mut [T] = &mut [];
        for f in [try_fft_loop::<T> as TryLoop, try_ifft_loop::<T>] {
            for (outer, expected) in [
                (0, fail.clone()),
                (1, fail.clone()),
                (lanes - 1, fail.clone()),
                (lanes, Ok(())),
            ] {
                assert_eq!(
                    call_rows(f, outer, &z[..outer], &one, no_z),
                    expected,
                    "{outer} lines"
                );
            }
            assert_eq!(call_rows(f, lanes, &z[..lanes], &many, no_z), fail);
            // No input is needed for no points.
            assert_eq!(
                call_rows::<T, Complex<T>, _>(f, lanes, &[], &one, no_z),
                Ok(())
            );
        }

        // One output point is that of a transform of no points for `rfft_n_even`.
        let even = try_rfft_n_even_loop::<T>;
        let marked = Complex::new(T::ONE, T::ONE);
        let mut out = vec![marked; 2 * lanes];
        assert_eq!(
            call_rows(even, lanes, &x[..lanes], &one, &mut out[..lanes]),
            Ok(())
        );
        assert_eq!(
            call_rows::<T, T, _>(even, lanes, &[], &one, &mut out[..lanes]),
            Ok(())
        );
        assert_eq!(
            call_rows(even, lanes, &x[..lanes], &many, &mut out[..lanes]),
            fail
        );
        assert_eq!(call_rows(even, 1, &x[..1], &one, &mut out[..1]), fail);
        assert!(out.iter().all(|&z| z == marked), "nothing must be written");

        let irfft = try_irfft_loop::<T>;
        assert_eq!(call_rows(irfft, lanes, &z[..lanes], &one, no_x), Ok(()));
        assert_eq!(call_rows(irfft, lanes, &z[..lanes], &many, no_x), fail);
        assert_eq!(call_rows(irfft, 1, &z[..1], &one, no_x), fail);
        // Even no output takes one point of input here.
        assert_eq!(
            call_rows::<T, Complex<T>, _>(irfft, lanes, &[], &one, no_x),
            fail
        );

        // The C++ code does not check this and crashes.
        for f in [
            try_rfft_n_even_loop::<T> as TryLoop,
            try_rfft_n_odd_loop::<T>,
        ] {
            assert_eq!(call_rows(f, lanes, &x[..lanes], &one, no_z), fail);
        }
    }
    check::<f32>(4);
    check::<f64>(2);
    assert_eq!(
        FftError::ZeroLength.to_string(),
        "zero-length FFT requested"
    );
}

#[test]
fn no_lines() {
    let no_z: &mut [Complex<f64>] = &mut [];
    let steps = Steps { outer: 0, core: 1 };
    for f in [try_fft_loop::<f64> as TryLoop, try_ifft_loop::<f64>] {
        let z: [Complex<f64>; 0] = [];
        assert_eq!(
            call(f, [0, 5, 5], &z, &[1.0], no_z, (0, 0), (steps, steps)),
            Ok(())
        );
    }
}

/// Without any input, everything is zero. The C++ code reads a number that is not
/// there in the case of `irfft`.
#[test]
fn no_input() {
    fn check<T: Real>() {
        for outer in [1, 9] {
            for n in [1, 2, 7, 12] {
                let mut out = vec![Complex::new(T::ONE, T::ONE); outer * n];
                for f in [
                    try_fft_loop::<T> as TryLoop,
                    try_ifft_loop::<T>,
                    try_rfft_n_odd_loop::<T>,
                ] {
                    call_rows::<T, Complex<T>, _>(f, outer, &[], &[T::ONE], &mut out).unwrap();
                    assert!(out.iter().all(|z| z.re == T::ZERO && z.im == T::ZERO));
                    out.fill(Complex::new(T::ONE, T::ONE));
                }
                let mut out = vec![T::ONE; outer * n];
                let f = try_irfft_loop::<T>;
                call_rows::<T, Complex<T>, _>(f, outer, &[], &[T::ONE], &mut out).unwrap();
                assert!(out.iter().all(|&x| x == T::ZERO));
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn plain_loops() {
    let z = [Complex::new(1.0f64, 2.0), Complex::new(3.0, 5.0)];
    let mut out = [Complex::default(); 2];
    let fct = 1.0f64;
    let args = [
        z.as_ptr().cast_mut().cast::<u8>(),
        (&raw const fct).cast_mut().cast(),
        out.as_mut_ptr().cast(),
    ];
    let steps = [0, 0, 0, 16, 16];
    // SAFETY: the operands are one line of two numbers each.
    unsafe { fft_loop::<f64>(&args, &[1, 2, 2], &steps) };
    assert_eq!(out, [Complex::new(4.0, 7.0), Complex::new(-2.0, -3.0)]);
    // SAFETY: as before.
    unsafe { ifft_loop::<f64>(&args, &[1, 2, 2], &steps) };
    assert_eq!(out, [Complex::new(4.0, 7.0), Complex::new(-2.0, -3.0)]);
    // SAFETY: two real numbers in the place of a complex one.
    unsafe { rfft_n_even_loop::<f64>(&args, &[1, 2, 2], &[0, 0, 0, 8, 16]) };
    assert_eq!(out, [Complex::new(3.0, 0.0), Complex::new(-1.0, 0.0)]);
    // SAFETY: as before, for three numbers.
    unsafe { rfft_n_odd_loop::<f64>(&args, &[1, 3, 2], &[0, 0, 0, 8, 16]) };
    assert_eq!(out[0], Complex::new(6.0, 0.0));
    // SAFETY: two real numbers fit into the place of a complex one.
    unsafe { irfft_loop::<f64>(&args, &[1, 2, 2], &[0, 0, 0, 16, 8]) };
    assert_eq!(out[0], Complex::new(4.0, -2.0));

    type Loop = unsafe fn(&[*mut u8], &[isize], &[isize]);
    for (f, m) in [
        (fft_loop::<f64> as Loop, 0),
        (ifft_loop::<f64>, 0),
        (rfft_n_even_loop::<f64>, 1),
        (rfft_n_odd_loop::<f64>, 0),
        (irfft_loop::<f64>, 0),
    ] {
        // SAFETY: the loop fails before accessing anything.
        let result = std::panic::catch_unwind(|| unsafe { f(&args, &[1, 0, m], &steps) });
        let message = result.unwrap_err();
        assert_eq!(
            message.downcast_ref::<String>().unwrap(),
            "zero-length FFT requested"
        );
    }
}

/// The flags NumPy looks at after a loop. Other platforms have no such flags.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn floating_point_exceptions() {
    use rnp_math::fpstatus::{self, FpFlags};

    fn flags<T: Real>(data: &[f64], fct: f64) -> FpFlags {
        let z: Vec<Complex<T>> = data
            .iter()
            .map(|&x| Complex::new(T::from_f64(x), T::ZERO))
            .collect();
        let mut out = vec![Complex::<T>::default(); data.len()];
        let fct = [T::from_f64(fct)];
        fpstatus::clear();
        call_rows(try_fft_loop::<T>, 1, &z, &fct, &mut out).unwrap();
        let flags = fpstatus::get();
        fpstatus::clear();
        std::hint::black_box(out);
        flags
    }
    assert_eq!(
        flags::<f64>(&[1.0, 2.0, -3.0, 0.5, 4.0], 1.0),
        FpFlags::NONE
    );
    assert_eq!(
        flags::<f32>(&[1.0, 2.0, -3.0, 0.5, 4.0], 1.0),
        FpFlags::NONE
    );
    // Quiet NaNs are data like any other.
    assert_eq!(flags::<f64>(&[f64::NAN, 1.0], 1.0), FpFlags::NONE);
    assert_eq!(
        flags::<f64>(&[f64::INFINITY, f64::INFINITY], 1.0),
        FpFlags::INVALID
    );
    assert_eq!(flags::<f64>(&[1.7e308, 1.7e308], 1.0), FpFlags::OVERFLOW);
    assert_eq!(flags::<f32>(&[3e38, 3e38], 1.0), FpFlags::OVERFLOW);
    assert_eq!(flags::<f64>(&[1.0, 1.0], 1e-310), FpFlags::NONE);
    assert_eq!(flags::<f64>(&[1.1e-300, 1.0], 1.1e-20), FpFlags::NONE);
    assert_eq!(
        flags::<f64>(&[1.1e-300, 1.2e-300], 1.1e-20),
        FpFlags::UNDERFLOW
    );
}
