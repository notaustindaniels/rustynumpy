//! Transforms over several axes of strided arrays.

mod common;

use common::{Real, bits, complexes, reals};
use rnp_fft::nd::*;
use rnp_fft::{FftError, c2c, c2r, r2c};
use rnp_math::Complex;

/// An array with strides in elements.
#[derive(Clone, Debug)]
struct Layout {
    shape: Vec<usize>,
    strides: Vec<isize>,
    /// Where the element with all indices zero is.
    start: usize,
    /// Number of elements from the lowest to the highest address.
    len: usize,
}

impl Layout {
    /// Axes in the order given by `order`, the innermost last. `gap` elements are
    /// left out after every element, and the axes in `reversed` run backwards.
    fn new(shape: &[usize], order: &[usize], gap: usize, reversed: &[usize]) -> Layout {
        let mut strides = vec![0; shape.len()];
        let mut step = 1 + gap;
        let mut start = 0;
        for &axis in order.iter().rev() {
            strides[axis] = step as isize;
            if reversed.contains(&axis) {
                strides[axis] = -strides[axis];
                start += step * (shape[axis] - 1);
            }
            step = step * shape[axis] + gap;
        }
        let extent = |(&n, &s): (&usize, &isize)| (n - 1) * s.unsigned_abs();
        let len = shape.iter().zip(&strides).map(extent).sum::<usize>() + 1;
        Layout {
            shape: shape.to_vec(),
            strides,
            start,
            len,
        }
    }

    /// The elements of a C-contiguous array of this shape, in memory order.
    fn places(&self) -> Vec<usize> {
        let mut places = vec![self.start as isize];
        for (&n, &stride) in self.shape.iter().zip(&self.strides) {
            places = places
                .iter()
                .flat_map(|p| (0..n as isize).map(move |i| p + i * stride))
                .collect();
        }
        places.into_iter().map(|p| p as usize).collect()
    }

    fn gather<A: Copy>(&self, data: &[A]) -> Vec<A> {
        self.places().into_iter().map(|p| data[p]).collect()
    }
}

/// Applies `f` to every line along `axis` of a C-contiguous array, whose length
/// along that axis changes to `n_out`.
fn along_axis<A: Copy, B: Copy + Default>(
    data: &[A],
    shape: &[usize],
    axis: usize,
    n_out: usize,
    f: impl Fn(&[A], &mut [B]),
) -> Vec<B> {
    let (n, inner) = (shape[axis], shape[axis + 1..].iter().product::<usize>());
    let outer: usize = shape[..axis].iter().product();
    let mut out = vec![B::default(); outer * n_out * inner];
    for i in 0..outer {
        for k in 0..inner {
            let line: Vec<A> = (0..n).map(|j| data[(i * n + j) * inner + k]).collect();
            let mut result = vec![B::default(); n_out];
            f(&line, &mut result);
            for (j, x) in result.into_iter().enumerate() {
                out[(i * n_out + j) * inner + k] = x;
            }
        }
    }
    out
}

/// One axis after the other in the given order; the first step applies the factor.
fn complex_axes<T: Real>(
    mut data: Vec<Complex<T>>,
    shape: &[usize],
    axes: &[usize],
    forward: bool,
    fct: T,
) -> Vec<Complex<T>> {
    let mut fct = fct;
    for &axis in axes {
        data = along_axis(&data, shape, axis, shape[axis], |a, b| {
            c2c(a, b, forward, fct).unwrap()
        });
        fct = T::ONE;
    }
    data
}

fn halved(shape: &[usize], axis: usize) -> Vec<usize> {
    let mut shape = shape.to_vec();
    shape[axis] = shape[axis] / 2 + 1;
    shape
}

/// Shapes and axes, followed by the order, gap and reversed axes of the layouts of
/// the input and the output.
type Case<'a> = (
    &'a [usize],
    &'a [usize],
    [(&'a [usize], usize, &'a [usize]); 2],
);

const CASES: &[Case] = &[
    (&[12], &[0], [(&[0], 0, &[]), (&[0], 2, &[0])]),
    (&[5, 8], &[0, 1], [(&[0, 1], 0, &[]), (&[0, 1], 0, &[])]),
    (&[5, 8], &[1, 0], [(&[1, 0], 0, &[]), (&[0, 1], 0, &[])]),
    (&[17, 6], &[1], [(&[0, 1], 1, &[0]), (&[1, 0], 0, &[1])]),
    (&[9, 20], &[0], [(&[1, 0], 0, &[0, 1]), (&[1, 0], 3, &[])]),
    (
        &[4, 1, 7],
        &[2, 1],
        [(&[2, 0, 1], 0, &[2]), (&[0, 1, 2], 0, &[0])],
    ),
    (
        &[3, 10, 11],
        &[1, 2, 0],
        [(&[0, 1, 2], 0, &[]), (&[0, 1, 2], 0, &[])],
    ),
    (
        &[8, 9, 10],
        &[0, 2],
        [(&[2, 1, 0], 0, &[1]), (&[0, 2, 1], 1, &[0, 2])],
    ),
    (
        &[2, 3, 5, 4],
        &[3, 0, 1],
        [(&[1, 3, 0, 2], 0, &[3]), (&[0, 1, 2, 3], 0, &[])],
    ),
    // Bluestein's algorithm, and more points than fit into a batch.
    (&[3, 211], &[1, 0], [(&[1, 0], 0, &[]), (&[0, 1], 0, &[])]),
    (&[2, 16400], &[1], [(&[1, 0], 0, &[]), (&[1, 0], 0, &[])]),
];

fn check_case<T: Real>(&(shape, axes, [from, to]): &Case, forward: bool) {
    let fct = T::from_f64(0.6);
    let what = format!("{shape:?}, axes {axes:?}, {from:?}, {to:?}, forward: {forward}");
    let (&last, others) = axes.split_last().unwrap();
    let half = halved(shape, last);
    let layout = |shape: &[usize], (order, gap, reversed): (&[usize], usize, &[usize])| {
        Layout::new(shape, order, gap, reversed)
    };
    let untouched = T::from_f64(77.0);

    /// Compares the elements of the array, and those in between with `untouched`.
    #[track_caller]
    fn compare<T: Real, A: common::Floats<T = T> + Copy>(
        layout: &Layout,
        out: &[A],
        expected: &[A],
        untouched: A,
        what: &str,
    ) {
        let mut all = vec![untouched; out.len()];
        for (p, &x) in layout.places().into_iter().zip(expected) {
            all[p] = x;
        }
        assert!(bits(out) == bits(&all), "{what}");
    }

    // Complex to complex.
    let (a, b) = (layout(shape, from), layout(shape, to));
    let input = complexes::<T>(1, a.len);
    let expected = complex_axes(a.gather(&input), shape, axes, forward, fct);
    let gap = Complex::new(untouched, untouched);
    let mut out = vec![gap; b.len + 3];
    c2c_nd(
        shape, &a.strides, &b.strides, axes, forward, &input, &mut out, fct,
    )
    .unwrap();
    compare(&b, &out, &expected, gap, &format!("c2c: {what}"));
    let mut data = input;
    c2c_nd_in_place(shape, &a.strides, axes, forward, &mut data, fct).unwrap();
    assert_eq!(
        bits(&a.gather(&data)),
        bits(&expected),
        "c2c in place: {what}"
    );

    // Real to complex: the last axis comes first.
    let (a, b) = (layout(shape, from), layout(&half, to));
    let input = reals::<T>(2, a.len);
    let expected = along_axis(&a.gather(&input), shape, last, half[last], |x, z| {
        r2c(shape[last], x, z, forward, fct).unwrap()
    });
    let expected = complex_axes(expected, &half, others, forward, T::ONE);
    let mut out = vec![gap; b.len + 3];
    r2c_nd(
        shape, &a.strides, &b.strides, axes, forward, &input, &mut out, fct,
    )
    .unwrap();
    compare(&b, &out, &expected, gap, &format!("r2c: {what}"));

    // Complex to real: the last axis comes last.
    let (a, b) = (layout(&half, from), layout(shape, to));
    let input = complexes::<T>(3, a.len);
    let expected = complex_axes(a.gather(&input), &half, others, forward, T::ONE);
    let expected = along_axis(&expected, &half, last, shape[last], |z, x| {
        c2r(z, x, forward, fct).unwrap()
    });
    let mut out = vec![untouched; b.len + 3];
    c2r_nd(
        shape, &a.strides, &b.strides, axes, forward, &input, &mut out, fct,
    )
    .unwrap();
    compare(&b, &out, &expected, untouched, &format!("c2r: {what}"));
}

#[test]
fn one_axis_after_the_other() {
    for case in CASES {
        for forward in [true, false] {
            check_case::<f32>(case, forward);
            check_case::<f64>(case, forward);
        }
    }
}

/// Without any axes, all that is left is the factor.
#[test]
fn no_axes() {
    let input = complexes::<f64>(1, 6);
    let mut out = vec![Complex::default(); 6];
    c2c_nd(&[2, 3], &[3, 1], &[1, 2], &[], true, &input, &mut out, 0.5).unwrap();
    let expected = [0, 3, 1, 4, 2, 5].map(|i| input[i].scale(0.5));
    assert_eq!(out, expected);
    let mut data = input.clone();
    c2c_nd_in_place(&[2, 3], &[3, 1], &[], true, &mut data, 0.5).unwrap();
    assert_eq!(data, input.iter().map(|z| z.scale(0.5)).collect::<Vec<_>>());

    // Which axis should be halved?
    let x = [1.0; 6];
    let mut out = vec![Complex::default(); 6];
    let error = r2c_nd(&[2, 3], &[3, 1], &[3, 1], &[], true, &x, &mut out, 0.5).unwrap_err();
    assert_eq!(error, FftError::BadAxis);
    let mut out = vec![0.0; 6];
    let error = c2r_nd(&[2, 3], &[3, 1], &[3, 1], &[], true, &input, &mut out, 0.5).unwrap_err();
    assert_eq!(error, FftError::BadAxis);
}

/// The checks of `sanity_check` in the C++ code, in the same order.
#[test]
fn errors_of_pocketfft() {
    let z = complexes::<f64>(1, 6);
    let x = reals::<f64>(1, 6);
    let check = |shape: &[usize],
                 stride_in: &[isize],
                 stride_out: &[isize],
                 axes: &[usize],
                 error: FftError,
                 text: &str| {
        let mut out = vec![Complex::default(); 6];
        let result = c2c_nd(shape, stride_in, stride_out, axes, true, &z, &mut out, 1.0);
        assert_eq!(result, Err(error.clone()));
        let result = r2c_nd(shape, stride_in, stride_out, axes, true, &x, &mut out, 1.0);
        assert_eq!(result, Err(error.clone()));
        let mut out = vec![0.0; 6];
        let result = c2r_nd(shape, stride_in, stride_out, axes, true, &z, &mut out, 1.0);
        assert_eq!(result, Err(error.clone()));
        assert_eq!(error.to_string(), text);
    };
    check(
        &[],
        &[],
        &[],
        &[0],
        FftError::NoDimensions,
        "ndim must be >= 1",
    );
    let mismatch = "stride dimension mismatch";
    check(
        &[2, 3],
        &[1],
        &[3, 1],
        &[7],
        FftError::StrideDimensionMismatch,
        mismatch,
    );
    check(
        &[2, 3],
        &[3, 1],
        &[1, 1, 1],
        &[7],
        FftError::StrideDimensionMismatch,
        mismatch,
    );
    check(
        &[2, 3],
        &[3, 1],
        &[3, 1],
        &[0, 2, 0],
        FftError::BadAxis,
        "bad axis number",
    );
    check(
        &[2, 3],
        &[3, 1],
        &[3, 1],
        &[0, 0, 2],
        FftError::RepeatedAxis,
        "axis specified repeatedly",
    );

    // SAFETY: nothing is accessed before the strides are compared.
    let result = unsafe {
        let mut data = z.clone();
        let p = data.as_mut_ptr();
        c2c_nd_raw(
            &[2, 3],
            &[48, 16],
            &[16, 32],
            &[0],
            true,
            p.cast_const(),
            p,
            1.0,
        )
    };
    assert_eq!(result, Err(FftError::StrideMismatch));
    assert_eq!(FftError::StrideMismatch.to_string(), "stride mismatch");
}

/// If there is no data, nothing else matters.
#[test]
fn empty_arrays() {
    let mut z: Vec<Complex<f32>> = Vec::new();
    assert_eq!(
        c2c_nd(&[3, 0], &[], &[5], &[9, 9], true, &[], &mut z, 1.0),
        Ok(())
    );
    assert_eq!(c2c_nd_in_place(&[0], &[1], &[0], true, &mut z, 1.0), Ok(()));
    assert_eq!(
        r2c_nd(&[0, 2], &[], &[], &[], true, &[], &mut z, 1.0f32),
        Ok(())
    );
    let mut x: Vec<f32> = Vec::new();
    assert_eq!(c2r_nd(&[0], &[], &[], &[], true, &z, &mut x, 1.0), Ok(()));
}

#[test]
fn arrays_that_leave_their_slice() {
    let z = vec![Complex::<f64>::default(); 40];
    let x = vec![0.0f64; 40];
    let (mut z_out, mut x_out) = (z.clone(), x.clone());
    let short = Err(FftError::OutOfBounds);

    // The highest index is 3 * 5 + 2 * 1 = 17, whatever the sign of the strides.
    for strides in [[5, 1], [-5, 1], [5, -1], [-5, -1]] {
        let mut run = |n_in: usize, n_out: usize| {
            c2c_nd(
                &[4, 3],
                &strides,
                &strides,
                &[0, 1],
                true,
                &z[..n_in],
                &mut z_out[..n_out],
                1.0,
            )
        };
        assert_eq!(
            [run(18, 18), run(17, 18), run(18, 17)],
            [Ok(()), short.clone(), short.clone()]
        );
        let mut run = |n| c2c_nd_in_place(&[4, 3], &strides, &[0], true, &mut z_out[..n], 1.0);
        assert_eq!([run(18), run(17)], [Ok(()), short.clone()]);
        // Two numbers make a spectrum of three.
        let mut run = |n_in: usize, n_out: usize| {
            r2c_nd(
                &[4, 3],
                &strides,
                &strides,
                &[1],
                true,
                &x[..n_in],
                &mut z_out[..n_out],
                1.0,
            )
        };
        assert_eq!(
            [run(18, 17), run(17, 17), run(18, 16)],
            [Ok(()), short.clone(), short.clone()]
        );
        let mut run = |n_in: usize, n_out: usize| {
            c2r_nd(
                &[4, 3],
                &strides,
                &strides,
                &[1],
                true,
                &z[..n_in],
                &mut x_out[..n_out],
                1.0,
            )
        };
        assert_eq!(
            [run(17, 18), run(16, 18), run(17, 17)],
            [Ok(()), short.clone(), short.clone()]
        );
    }

    // Arithmetic must not wrap around.
    for (shape, stride) in [
        ([4, 3], [isize::MAX, 1]),
        ([2, 3], [isize::MAX, isize::MAX]),
        ([2, 3], [isize::MIN, isize::MIN]),
        ([usize::MAX, 3], [2, 1]),
        ([usize::MAX, usize::MAX], [1, 1]),
        ([usize::MAX, usize::MAX], [-1, 1]),
    ] {
        let result = c2c_nd(&shape, &stride, &[5, 1], &[1], true, &z, &mut z_out, 1.0);
        assert_eq!(result, short, "{shape:?} {stride:?}");
        let result = c2c_nd(&shape, &[5, 1], &stride, &[1], true, &z, &mut z_out, 1.0);
        assert_eq!(result, short, "{shape:?} {stride:?}");
        assert_eq!(
            c2c_nd_in_place(&shape, &stride, &[1], true, &mut z_out, 1.0),
            short
        );
        assert_eq!(
            r2c_nd(&shape, &stride, &[5, 1], &[1], true, &x, &mut z_out, 1.0),
            short
        );
        assert_eq!(
            c2r_nd(&shape, &stride, &[5, 1], &[1], true, &z, &mut x_out, 1.0),
            short
        );
    }

    // The stride of an axis with a single element is never used.
    let mut z_out = [Complex::default(); 3];
    let strides = [isize::MIN, 1];
    c2c_nd(
        &[1, 3],
        &strides,
        &[isize::MAX, 1],
        &[0, 1],
        true,
        &z,
        &mut z_out,
        1.0,
    )
    .unwrap();
}

/// Elements of the input may be used more than once.
#[test]
fn broadcast_input() {
    let row = complexes::<f64>(4, 7);
    let mut out = vec![Complex::default(); 5 * 7];
    c2c_nd(&[5, 7], &[0, 1], &[7, 1], &[1], true, &row, &mut out, 1.0).unwrap();
    let mut expected = vec![Complex::default(); 7];
    c2c(&row, &mut expected, true, 1.0).unwrap();
    for line in out.chunks(7) {
        assert_eq!(bits(line), bits(&expected));
    }
}
