use super::*;
use crate::dtype::DType;
use crate::element::Element;
use crate::flags::CorrelateMode;

/// The first integers, as an array of this shape.
fn numbers<T: Element + Copy>(shape: &[isize], from: impl Fn(i32) -> T) -> Allocated {
    let array = Allocated::uninit(shape, DType::of::<T>(), Order::C).unwrap();
    for i in 0..array.raw().size() {
        // SAFETY: the array has this many elements.
        unsafe { array.raw().data.cast::<T>().add(i).write(from(i as i32)) };
    }
    array
}

fn values<T: Element + Copy>(array: &Allocated) -> Vec<T> {
    let raw = array.raw();
    assert!(raw.is_c_contiguous() && raw.dtype == DType::of::<T>());
    // SAFETY: a contiguous array of this type.
    unsafe { std::slice::from_raw_parts(raw.data.cast::<T>(), raw.size()) }.to_vec()
}

/// The elements of `dot(a, b)` by definition, for arrays with axes.
fn expected(a: &RawArray, b: &RawArray) -> Vec<f64> {
    let at = |array: &RawArray, index: &[isize]| {
        let offset: isize = index.iter().zip(&array.strides).map(|(i, s)| i * s).sum();
        // SAFETY: an element of the array.
        unsafe { array.data.offset(offset).cast::<f64>().read() }
    };
    let positions = |shape: &[isize]| -> Vec<Vec<isize>> {
        shape.iter().fold(vec![vec![]], |all, &dim| {
            all.iter()
                .flat_map(|index| (0..dim).map(move |i| [&index[..], &[i]].concat()))
                .collect()
        })
    };
    let axis = b.ndim().saturating_sub(2);
    let mut rest = b.shape.to_vec();
    rest.remove(axis);
    let mut out = vec![];
    for row in positions(&a.shape[..a.ndim() - 1]) {
        for column in positions(&rest) {
            let term = |k: isize| {
                let mut other = column.clone();
                other.insert(axis, k);
                at(a, &[&row[..], &[k]].concat()) * at(b, &other)
            };
            out.push((0..b.shape[axis]).map(term).sum());
        }
    }
    out
}

#[test]
fn shapes_of_products() {
    let shape = |a: &[isize], b: &[isize]| dot_shape(a, b).map(|shape| shape.to_vec());
    assert_eq!(shape(&[3], &[3]).unwrap(), []);
    assert_eq!(shape(&[2, 3], &[3]).unwrap(), [2]);
    assert_eq!(shape(&[4, 2, 3], &[5, 3, 6]).unwrap(), [4, 2, 5, 6]);
    assert_eq!(shape(&[], &[5, 0]).unwrap(), [5, 0]);
    assert_eq!(
        shape(&[2, 3], &[4]).unwrap_err().to_string(),
        "shapes (2,3) and (4,) not aligned: 3 (dim 1) != 4 (dim 0)"
    );
    assert_eq!(
        shape(&[1; 40], &[1; 40]).unwrap_err().to_string(),
        "dot: too many dimensions in result"
    );
}

#[test]
fn all_kinds_of_operands() {
    let shapes: [&[isize]; 13] = [
        &[1],
        &[4],
        &[4, 1],
        &[1, 4],
        &[1, 1],
        &[4, 4],
        &[4, 3],
        &[3, 4],
        &[0, 4],
        &[4, 0],
        &[0],
        &[2, 3, 4],
        &[2, 4, 3],
    ];
    let mut compared = 0;
    for a in shapes {
        for b in shapes {
            if dot_shape(a, b).is_err() {
                continue;
            }
            let a = numbers(a, |i| f64::from(i) - 5.0);
            let b = numbers(b, |i| f64::from(i * i % 7));
            for (a, b) in [
                (a.raw().clone(), b.raw().clone()),
                (reversed(a.raw()), reversed(b.raw())),
            ] {
                // SAFETY: the arrays are readable.
                let result = unsafe { dot(&a, &b).unwrap() };
                assert_eq!(
                    values::<f64>(&result),
                    expected(&a, &b),
                    "{:?} {:?}",
                    a.shape,
                    b.shape
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 80);
}

/// The same elements, from the last to the first along every axis.
fn reversed(array: &RawArray) -> RawArray {
    let mut array = array.clone();
    for axis in 0..array.ndim() {
        if array.shape[axis] > 0 {
            array.data = array
                .data
                .wrapping_offset((array.shape[axis] - 1) * array.strides[axis]);
        }
        array.strides[axis] *= -1;
    }
    array.update_flags();
    array
}

#[test]
fn other_types() {
    // SAFETY (all): the arrays are readable.
    let a = numbers::<i16>(&[2, 3], |i| i as i16 * 100);
    let b = numbers::<i16>(&[3, 2], |i| i as i16);
    let result = unsafe { dot(&a, &b).unwrap() };
    // Sums wrap: the last one is 40 * 100, others stay small.
    assert_eq!(values::<i16>(&result), [1000, 1300, 2800, 4000]);

    let a = numbers::<c64>(&[2], |i| Complex {
        re: 1.0,
        im: i as f32,
    });
    let result = unsafe { dot(&a, &a).unwrap() };
    assert_eq!(values::<c64>(&result), [Complex { re: 1.0, im: 2.0 }]);
    let result = unsafe { vdot(&a, &a).unwrap() };
    assert_eq!(values::<c64>(&result), [Complex { re: 3.0, im: 0.0 }]);
    let result = unsafe { vdot(&reversed(&a), &a).unwrap() };
    assert_eq!(values::<c64>(&result), [Complex { re: 2.0, im: 0.0 }]);
}

#[test]
fn inner_products() {
    let (a, b) = (
        numbers::<f64>(&[2, 3], f64::from),
        numbers::<f64>(&[2, 2, 3], f64::from),
    );
    // SAFETY: the arrays are readable.
    let result = unsafe { inner(&a, &b).unwrap() };
    assert_eq!(&result.raw().shape[..], [2, 2, 2]);
    assert_eq!(
        values::<f64>(&result),
        [5., 14., 23., 32., 14., 50., 86., 122.]
    );
}

#[test]
fn a_number_times_an_array() {
    let a = numbers::<f64>(&[3], |i| [f64::INFINITY, -0.0, 2.0][i as usize]);
    let zero = numbers::<f64>(&[], |_| 0.0);
    // SAFETY: the arrays are readable.
    let result = unsafe { dot(&a, &zero).unwrap() };
    // Not NaN, because BLAS does not look at the elements if the factor is zero.
    assert_eq!(values::<f64>(&result), [0.0, 0.0, 0.0]);
    let a = numbers::<i32>(&[3], |i| i);
    let two = numbers::<i32>(&[], |_| 2);
    // SAFETY: as above.
    let result = unsafe { dot(&two, &a).unwrap() };
    assert_eq!(values::<i32>(&result), [0, 2, 4]);
}

#[test]
fn numbers_are_swapped_for_blas() {
    let float = |shape: &[isize]| numbers::<f64>(shape, f64::from);
    assert!(swaps_operands(&float(&[]), &float(&[3])));
    assert!(swaps_operands(&float(&[1, 1]), &float(&[2, 3])));
    assert!(!swaps_operands(&float(&[3]), &float(&[])));
    // These do not go to BLAS.
    let int = |shape: &[isize]| numbers::<i64>(shape, i64::from);
    assert!(!swaps_operands(&int(&[]), &int(&[3])));
    assert!(!swaps_operands(&float(&[1]), &float(&[1, 2, 3])));
}

#[test]
fn results_in_other_arrays() {
    let a = numbers::<f64>(&[2, 2], f64::from);
    let product = |out: &RawArray| {
        // SAFETY: the arrays are readable, and the output is writable.
        match unsafe { dot_to(&a, &a, out) } {
            Ok(()) => "done".into(),
            Err(err) => err.message().to_string(),
        }
    };
    let out = numbers::<f64>(&[2, 2], |_| 7.0);
    assert_eq!(product(&out), "done");
    assert_eq!(values::<f64>(&out), [2.0, 3.0, 6.0, 11.0]);
    let unacceptable = "output array is not acceptable (must have the right datatype, number of \
                        dimensions, and be a C-Array)";
    assert_eq!(product(&out.reversed()), unacceptable);
    assert_eq!(
        product(&numbers::<f32>(&[2, 2], |i| i as f32)),
        unacceptable
    );
    assert_eq!(product(&numbers::<f64>(&[4], f64::from)), unacceptable);
    assert_eq!(
        product(&numbers::<f64>(&[2, 3], f64::from)),
        "output array has wrong dimensions"
    );
    // An operand is replaced only after the last access to it.
    assert_eq!(product(&a), "done");
    assert_eq!(values::<f64>(&a), [2.0, 3.0, 6.0, 11.0]);

    // This is a multiplication, which converts the result.
    let a = numbers::<i32>(&[3], |i| i);
    let two = numbers::<i32>(&[], |_| 2);
    let out = numbers::<f64>(&[3], |_| 7.0);
    // SAFETY: as above.
    unsafe { dot_to(&two, &a, &out).unwrap() };
    assert_eq!(values::<f64>(&out), [0.0, 2.0, 4.0]);
}

#[test]
fn correlations() {
    let correlate = |n: usize, m: usize, mode| {
        let (a, v) = (
            numbers::<f64>(&[n as isize], |i| f64::from(i + 1)),
            numbers::<f64>(&[m as isize], |i| f64::from(i) / 2.0),
        );
        // SAFETY: the arrays are readable.
        let floats = values::<f64>(&unsafe { super::correlate(&a, &v, mode).unwrap() });
        let (a, v) = (
            numbers::<i64>(&[n as isize], |i| i64::from(i + 1)),
            numbers::<i64>(&[m as isize], i64::from),
        );
        // SAFETY: as above.
        let integers = values::<i64>(&unsafe { super::correlate(&a, &v, mode).unwrap() });
        assert!(
            floats
                .iter()
                .zip(&integers)
                .all(|(x, y)| 2.0 * x == *y as f64)
        );
        integers
    };
    use CorrelateMode::*;
    assert_eq!(correlate(3, 3, Valid), [8]);
    assert_eq!(correlate(3, 3, Same), [5, 8, 3]);
    assert_eq!(correlate(3, 3, Full), [2, 5, 8, 3, 0]);
    assert_eq!(correlate(5, 2, Valid), [2, 3, 4, 5]);
    assert_eq!(correlate(5, 2, Same), [1, 2, 3, 4, 5]);
    assert_eq!(correlate(2, 5, Full), [4, 11, 8, 5, 2, 0]);
    assert_eq!(correlate(2, 5, Same), [11, 8, 5, 2, 0]);
    // Longer than what is computed at once, and with a long second vector.
    let long = correlate(1000, 3, Valid);
    assert!((0..998).all(|i| long[i] == (i as i64 + 2) + 2 * (i as i64 + 3)));
    assert_eq!(correlate(20, 14, Valid).len(), 7);
    assert_eq!(
        Correlation::new(0, 0, Valid).unwrap_err().to_string(),
        "first array argument cannot be empty"
    );
}
