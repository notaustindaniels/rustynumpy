//! The expected values come from NumPy 2.5.3.

use super::*;
use crate::alloc::Allocated;
use crate::error::{ErrorKind, Result};
use crate::math::c128;
use crate::select::testing::{awkward, both_ways, message, values, view, with_type};

/// Bits of numbers, all those of NaN being the same.
fn bits(numbers: &[f64]) -> Vec<u64> {
    let bits = |x: &f64| if x.is_nan() { f64::NAN } else { *x }.to_bits();
    numbers.iter().map(bits).collect()
}

fn value_error(text: &str) -> (ErrorKind, String) {
    (ErrorKind::Value, text.into())
}

fn type_error(text: &str) -> (ErrorKind, String) {
    (ErrorKind::Type, text.into())
}

#[test]
fn counts_and_adds_up() {
    both_ways(&view(&[1i16, 3, 3, 0, 1, 3], &[6]), |numbers| {
        // SAFETY: the arrays are valid.
        unsafe {
            let counts = bincount(numbers, None, 6).unwrap();
            assert_eq!(counts.dtype, DType::intp());
            assert_eq!(values::<isize>(&counts), [1, 2, 0, 3, 0, 0]);
            both_ways(
                &view(&[0.5f32, 1.0, 2.0, 3.0, 4.0, f32::NAN], &[6]),
                |weights| {
                    let sums = bincount(numbers, Some(weights), 0).unwrap();
                    assert_eq!(
                        bits(&values::<f64>(&sums)),
                        bits(&[3.0, 4.5, 0.0, f64::NAN])
                    );
                },
            );
        }
    });
    // Without values the weights do not matter.
    let (none, weights) = (view::<u8>(&[], &[0]), view(&[1.5f64], &[1]));
    // SAFETY: as above.
    let zeros = unsafe { bincount(&none, Some(&weights), 2) }.unwrap();
    assert_eq!(
        (zeros.dtype.clone(), values::<isize>(&zeros)),
        (DType::intp(), vec![0, 0])
    );
}

#[test]
fn bincount_checks_its_arguments() {
    let error = |numbers: &RawArray, weights: Option<&RawArray>, minlength| {
        // SAFETY: the arrays are valid.
        message(unsafe { bincount(numbers, weights, minlength) })
    };
    let (numbers, weights) = (view(&[1i64, 0], &[2]), view(&[1.0f64], &[1]));
    let negative = value_error("'list' argument must have no negative elements");
    assert_eq!(error(&view(&[1i8, -1], &[2]), Some(&weights), 0), negative);
    // The cast wraps around.
    assert_eq!(error(&view(&[u64::MAX], &[1]), None, 0), negative);
    assert_eq!(
        error(&numbers, None, -1),
        value_error("'minlength' must not be negative")
    );
    let length = "The weights and list don't have the same length.";
    assert_eq!(error(&numbers, Some(&weights), 0), value_error(length));
    let deep = view(&[1i64, 0], &[1, 2]);
    assert_eq!(
        error(&deep, None, 0),
        value_error("object too deep for desired array")
    );
    let cast = "Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'";
    assert_eq!(error(&weights, None, -1), type_error(cast));
    assert_eq!(error(&view(&[i64::MAX], &[1]), None, 0).0, ErrorKind::Value);
}

#[test]
fn direction_of_bins() {
    let nan = f64::NAN;
    let cases: [(&[f64], i32); 9] = [
        (&[], 1),
        (&[1.0, 1.0], 1),
        (&[1.0, 2.0, 2.0], 1),
        (&[3.0, 3.0, 1.0], -1),
        (&[1.0, 3.0, 2.0], 0),
        (&[3.0, 1.0, 2.0], 0),
        (&[nan, 1.0, 2.0], 0),
        (&[1.0, nan, 0.0], -1),
        (&[1.0, 2.0, nan, 3.0], 1),
    ];
    for (bins, expected) in cases {
        both_ways(&view(bins, &[bins.len() as isize]), |bins| {
            // SAFETY: the array is valid.
            assert_eq!(unsafe { monotonicity(bins) }.unwrap(), expected);
        });
    }
    // Longer than the blocks in which pairs are compared.
    let mut bins: Vec<i32> = (0..1000).collect();
    for i in [1, 255, 256, 257, 999] {
        bins[i] -= 2;
        // SAFETY: as above.
        assert_eq!(unsafe { monotonicity(&view(&bins, &[1000])) }.unwrap(), 0);
        bins[i] += 2;
    }
}

const XP: [f64; 5] = [0.0, 1.0, 1.0, 3.0, f64::INFINITY];
const FP: [f64; 5] = [1.0, 2.0, 5.0, f64::INFINITY, 0.0];

#[test]
fn interpolates_real_numbers() {
    let run = |x: &[f64], xp: &[f64], fp: &[f64], left, right| {
        let (x, xp, fp) = (
            view(x, &[1, x.len() as isize]),
            view(xp, &[xp.len() as isize]),
            view(fp, &[fp.len() as isize]),
        );
        // SAFETY: the arrays are valid.
        let result = unsafe { interp::<f64>(&x, &xp, &fp, left, right) }.unwrap();
        assert_eq!(result.shape, x.shape);
        // SAFETY: as above.
        let same = unsafe {
            interp(
                &awkward(&x).0,
                &awkward(&xp).0,
                &awkward(&fp).0,
                left,
                right,
            )
        };
        let numbers = values::<f64>(&result);
        assert_eq!(bits(&values(&same.unwrap())), bits(&numbers));
        numbers
    };
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let x = [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, inf, nan];
    let expected = [1.0, 1.0, 1.5, 5.0, inf, inf, nan, 0.0, nan];
    assert_eq!(bits(&run(&x, &XP, &FP, None, None)), bits(&expected));
    let expected = [-9.0, 1.0, 1.5, 5.0, inf, inf, nan, 0.0, nan];
    assert_eq!(
        bits(&run(&x, &XP, &FP, Some(-9.0), Some(9.0))),
        bits(&expected)
    );

    let (xp, fp) = ([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], [1.0, 1.0 / 3.0, 0.1, 7.0]);
    let expected = [
        1.0,
        0.7999999999999999,
        0.5999999999999999,
        0.7899999999999998,
        7.0,
    ];
    assert_eq!(
        run(&[0.0, 0.1, 0.2, 0.7, 1.3], &xp, &fp, None, None),
        expected
    );
    assert_eq!(run(&[0.1, 0.2], &xp, &fp, None, None), expected[1..3]);

    assert_eq!(
        run(&[1.0, 2.0, 3.0], &[2.0], &[5.0], Some(-1.0), Some(1.0)),
        [-1.0, 5.0, 1.0]
    );
    assert_eq!(run(&[1.0, 2.0, 3.0], &[2.0], &[5.0], None, None), [5.0; 3]);

    // Far from the previous position, in both directions.
    let xp: Vec<f64> = (0..20).map(|i| f64::from(i * i)).collect();
    let fp: Vec<f64> = (0..20).map(f64::from).collect();
    let x = [
        3.0, 400.0, 17.0, 361.0, 5.0, 250.0, 4.0, 9.0, -1.0, 0.0, 100.0,
    ];
    let expected = [
        1.6666666666666665,
        19.0,
        4.111111111111111,
        19.0,
        2.2,
        15.806451612903226,
        2.0,
        3.0,
        0.0,
        0.0,
        10.0,
    ];
    assert_eq!(run(&x, &xp, &fp, None, None), expected);
}

#[test]
fn interpolates_complex_numbers() {
    let c = |re, im| c128 { re, im };
    let xp = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    let fp = [c(1.0, 0.0), c(1.0 / 3.0, 1.0), c(0.1, -0.3), c(7.0, 0.0)];
    let x = [0.0, 0.1, 0.2, 0.7, 1.3, f64::NAN];
    let expected = [
        c(1.0, 0.0),
        c(0.8, 0.30000000000000004),
        c(0.6, 0.6000000000000001),
        c(0.7899999999999998, -0.27),
        c(7.0, 0.0),
        c(f64::NAN, 0.0),
    ];
    let parts = |numbers: &[c128]| {
        let parts: Vec<f64> = numbers.iter().flat_map(|z| [z.re, z.im]).collect();
        bits(&parts)
    };
    for n in [6, 3] {
        let (x, xp, fp) = (
            view(&x[..n], &[n as isize]),
            view(&xp, &[4]),
            view(&fp, &[4]),
        );
        // SAFETY: the arrays are valid.
        let result = unsafe { interp::<c128>(&x, &xp, &fp, None, None) }.unwrap();
        assert_eq!(parts(&values(&result)), parts(&expected[..n]));
    }
}

#[test]
fn interp_checks_its_arguments() {
    let run = |x: &RawArray, xp: &RawArray, fp: &RawArray| -> Result<Allocated> {
        // SAFETY: the arrays are valid.
        unsafe { interp::<f64>(x, xp, fp, None, None) }
    };
    let (x, none) = (view(&[1.0f64, 2.0], &[2]), view::<f64>(&[], &[0]));
    let empty = value_error("array of sample points is empty");
    assert_eq!(message(run(&x, &none, &x)), empty);
    let lengths = value_error("fp and xp are not of the same length.");
    assert_eq!(message(run(&x, &x, &none)), lengths);
    assert_eq!(message(run(&none, &none, &x)), lengths);
    assert_eq!(run(&none, &x, &x).unwrap().shape[..], [0]);
    assert_eq!(run(&none, &none, &none).unwrap().shape[..], [0]);
    let deep = view(&[1.0f64, 2.0], &[2, 1]);
    assert_eq!(
        message(run(&x, &deep, &x)),
        value_error("object too deep for desired array")
    );
    let complex = view(&[c128 { re: 0.0, im: 0.0 }; 2], &[2]);
    assert_eq!(message(run(&complex, &x, &x)).0, ErrorKind::Type);
}

const FLAGS: [u8; 20] = [1, 0, 0, 2, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 255, 0, 1];

#[test]
fn packs_bits() {
    use BitOrder::{Big, Little};
    let pack = |array: &RawArray, axis, order| {
        // SAFETY: the array is valid.
        let result = unsafe { packbits(array, axis, order) }.unwrap();
        (result.shape.to_vec(), values::<u8>(&result))
    };
    both_ways(&view(&FLAGS, &[2, 10]), |a| {
        assert_eq!(pack(a, Some(-1), Big), (vec![2, 2], vec![144, 192, 97, 64]));
        assert_eq!(pack(a, Some(-1), Little), (vec![2, 2], vec![9, 3, 134, 2]));
        let expected = vec![128, 64, 64, 128, 0, 0, 0, 64, 128, 192];
        assert_eq!(pack(a, Some(0), Big), (vec![1, 10], expected));
        assert_eq!(pack(a, None, Big), (vec![3], vec![144, 216, 80]));
    });
    both_ways(&view(&[256i64, 0, -1], &[3]), |a| {
        assert_eq!(pack(a, None, Big).1, [160]);
    });
    assert_eq!(pack(&view(&[3u8], &[]), Some(0), Big), (vec![1], vec![128]));
    assert_eq!(
        pack(&view::<u8>(&[], &[2, 0]), Some(1), Big),
        (vec![2, 0], vec![])
    );

    let long: Vec<bool> = (0..100).map(|i| i % 7 == 0).collect();
    both_ways(&view(&long, &[100]), |a| {
        let expected = [129, 2, 4, 8, 16, 32, 64, 129, 2, 4, 8, 16, 32];
        assert_eq!(pack(a, None, Big).1, expected);
        let expected = [129, 64, 32, 16, 8, 4, 2, 129, 64, 32, 16, 8, 4];
        assert_eq!(pack(a, None, Little).1, expected);
    });
    // Every bit of a block ends up where it belongs.
    for i in 0..128 {
        let mut one = [0u8; 128];
        one[i] = 1 << (i % 8);
        let mut expected = [0; 16];
        expected[i / 8] = 1 << (i % 8);
        assert_eq!(pack(&view(&one, &[128]), None, Little).1, expected);
    }
    let floats = view(&[1.0f64], &[1]);
    // SAFETY: as above.
    let error = message(unsafe { packbits(&floats, Some(5), Big) });
    assert_eq!(
        error,
        type_error("Expected an input array of integer or boolean data type")
    );
}

#[test]
fn unpacks_bits() {
    use BitOrder::{Big, Little};
    let unpack = |array: &RawArray, axis, count, order| {
        // SAFETY: the array is valid.
        let result = unsafe { unpackbits(array, axis, count, order) }?;
        Ok((result.shape.to_vec(), values::<u8>(&result)))
    };
    let bytes = [5u8, 131];
    both_ways(&view(&bytes, &[2, 1]), |a| {
        let expected = [0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1];
        let result = unpack(a, Some(1), None, Big).unwrap();
        assert_eq!(result, (vec![2, 8], expected.to_vec()));
        let result = unpack(a, None, Some(-6), Little).unwrap();
        assert_eq!(result, (vec![10], vec![1, 0, 1, 0, 0, 0, 0, 0, 1, 1]));
        let result = unpack(a, None, Some(19), Big).unwrap();
        assert_eq!(result, (vec![19], [&expected[..], &[0; 3]].concat()));
        // Across several lanes at once.
        let result = unpack(a, Some(0), Some(17), Big).unwrap();
        assert_eq!(result, (vec![17, 1], [&expected[..], &[0]].concat()));
        let error = message(unpack(a, Some(1), Some(-9), Big));
        assert_eq!(error, value_error("-count larger than number of elements"));
    });
    // NumPy leaves these elements uninitialised.
    let result = unpack(&view::<u8>(&[], &[0]), None, Some(3), Big).unwrap();
    assert_eq!(result, (vec![3], vec![0; 3]));
    let signed = with_type(&view(&bytes, &[2]), "i1");
    let error = message(unpack(&signed, None, None, Big));
    assert_eq!(
        error,
        type_error("Expected an input array of unsigned byte data type")
    );
    // More bits than can be counted. The result of NumPy would be empty for the longer array.
    for len in [1 << 60, 1 << 61] {
        let data = bytes.as_ptr().cast_mut();
        let huge = RawArray::new(data, &[len], &[0], DType::of::<u8>(), false);
        let error = message(unpack(&huge, None, None, Big));
        assert_eq!(error, value_error("negative dimensions are not allowed"));
    }
}

#[test]
fn bit_order_names() {
    use BitOrder::{Big, Little};
    let pack = |name| BitOrder::for_packing(name);
    assert_eq!(
        (pack("big").unwrap(), pack("little").unwrap()),
        (Big, Little)
    );
    let expected = "'order' must be either 'little' or 'big'";
    assert_eq!(message(pack("b")), value_error(expected));
    let unpack = |name| BitOrder::for_unpacking(name);
    assert_eq!(
        (unpack("b").unwrap(), unpack("long").unwrap()),
        (Big, Little)
    );
    assert_eq!(
        message(unpack("")),
        value_error("'order' must begin with 'l' or 'b'")
    );
}

#[test]
fn new_arrays_keep_a_fortran_layout() {
    let array = Allocated::zeros(&[3, 9], DType::of::<u8>(), crate::Order::F).unwrap();
    // SAFETY: the array is valid.
    unsafe {
        let packed = packbits(&array, Some(1), BitOrder::Big).unwrap();
        assert_eq!(packed.strides[..], [1, 3]);
        let unpacked = unpackbits(&array, Some(0), None, BitOrder::Big).unwrap();
        assert_eq!(unpacked.strides[..], [1, 24]);
    }
}
