//! Tests of the functions that work on whole arrays. The expected values come from
//! NumPy 2.5.3.

use super::testing::{awkward, both_ways, message, values, view, view_mut, with_type};
use super::*;
use crate::alloc::Allocated;
use crate::dtype::{ByteOrderChange, DType, TypeNum};
use crate::error::{ErrorKind, Result};
use crate::flags::{ArrayFlags, Order, SearchSide, SortFlags};
use crate::math::c128;
use crate::object::HostObject;
use crate::raw::RawArray;
use crate::transfer::to_new;
use crate::vstring::{self, Missing, VStringInfo};

const QUICK: SortFlags = SortFlags::NONE;
const STABLE: SortFlags = SortFlags::STABLE;

fn indices(result: Result<Allocated>) -> Vec<isize> {
    values(&result.unwrap())
}

const MATRIX: [i32; 12] = [3, 1, 2, 1, 0, 3, 0, 3, 2, 2, 5, 0];

#[test]
fn sorts_along_any_axis() {
    let copy = |a: &RawArray| values::<i32>(a);
    for flags in [QUICK, STABLE] {
        let mut data = MATRIX;
        both_ways(&view_mut(&mut data, &[3, 4]), |a| {
            // SAFETY: the array is valid.
            unsafe { sort(a, 0, flags) }.unwrap();
            assert_eq!(copy(a), [0, 1, 0, 0, 2, 2, 2, 1, 3, 3, 5, 3]);
        });
        let mut data = MATRIX;
        both_ways(&view_mut(&mut data, &[3, 4]), |a| {
            // SAFETY: as above.
            unsafe { sort(a, -1, flags) }.unwrap();
            assert_eq!(copy(a), [1, 1, 2, 3, 0, 0, 3, 3, 0, 2, 2, 5]);
        });
    }
}

#[test]
fn argsort_along_any_axis() {
    both_ways(&view(&MATRIX, &[3, 4]), |a| {
        // SAFETY: the array is valid.
        unsafe {
            assert_eq!(
                indices(argsort(a, Some(0), STABLE)),
                [1, 0, 1, 2, 2, 2, 0, 0, 0, 1, 2, 1]
            );
            let descending = STABLE.with(SortFlags::DESCENDING);
            assert_eq!(
                indices(argsort(a, Some(1), descending)),
                [0, 2, 1, 3, 1, 3, 0, 2, 2, 0, 1, 3]
            );
            let flat = argsort(a, None, STABLE).unwrap();
            assert_eq!(flat.shape[..], [12]);
            assert_eq!(
                values::<isize>(&flat),
                [4, 6, 11, 1, 3, 2, 8, 9, 0, 5, 7, 10]
            );
        }
    });
    let scalar = view(&[7i32], &[]);
    // SAFETY: as above.
    let result = unsafe { argsort(&scalar, Some(-1), QUICK) }.unwrap();
    assert_eq!(result.shape[..], [1]);
    // SAFETY: as above.
    let error = message(unsafe { argsort(&scalar, Some(1), QUICK) });
    assert_eq!(error.1, "axis 1 is out of bounds for array of dimension 1");
    // SAFETY: as above.
    let error = message(unsafe { sort(&scalar, 0, QUICK) });
    assert_eq!(
        error,
        (
            ErrorKind::Axis,
            "axis 0 is out of bounds for array of dimension 0".into()
        )
    );
}

#[test]
fn flattening_can_run_out_of_memory() {
    let zero = 0i8;
    let data = (&raw const zero).cast_mut().cast();
    let array = RawArray::new(data, &[1 << 31, 1 << 31], &[0, 0], DType::of::<i8>(), false);
    // SAFETY: all elements are the same one.
    let error = message(unsafe { argsort(&array, None, QUICK) });
    let expected = "Unable to allocate 4.00 EiB for an array with shape (4611686018427387904,) and data type int8";
    assert_eq!(error, (ErrorKind::Memory, expected.into()));
}

#[test]
fn sorting_is_limited_to_32_axes() {
    let mut data = [2i8, 1];
    let mut shape = [1; 33];
    shape[0] = 2;
    let array = view_mut(&mut data, &shape);
    let expected = "this function only supports up to 32 dimensions but the array has 33.";
    // SAFETY: the array is valid.
    unsafe {
        for error in [
            message(sort(&array, 0, QUICK)),
            message(argsort(&array, Some(0), STABLE)),
            message(lexsort(&[&array], 0)),
        ] {
            assert_eq!(error, (ErrorKind::Runtime, expected.into()));
        }
        // There is nothing to do along an axis of length 1.
        sort(&array, 1, QUICK).unwrap();
    }
}

#[test]
fn nan_goes_last_in_both_directions() {
    let data = [1.5, f64::NAN, -0.0, 0.0, f64::NEG_INFINITY, 2.0, f64::NAN];
    both_ways(&view(&data, &[7]), |a| {
        // SAFETY: the array is valid.
        unsafe {
            assert_eq!(indices(argsort(a, None, STABLE)), [4, 2, 3, 0, 5, 1, 6]);
            let descending = STABLE.with(SortFlags::DESCENDING);
            assert_eq!(indices(argsort(a, None, descending)), [5, 0, 2, 3, 4, 1, 6]);
        }
    });
}

/// The order of equal elements shows which algorithm it was. The one for vectors leaves
/// them in another order.
#[test]
fn long_doubles_are_sorted_one_at_a_time() {
    use rnp_math::{Float, LongDouble as L};
    let x: Vec<L> = (0..24).map(|i| L::from_i64(i * 7 % 3)).collect();
    let x = with_type(&view(&x, &[24]), "g");
    both_ways(&x, |x| {
        // SAFETY: valid arrays.
        unsafe {
            assert_eq!(
                indices(argsort(x, Some(0), QUICK)),
                [
                    0, 18, 21, 3, 12, 6, 15, 9, 13, 22, 19, 7, 4, 1, 10, 16, 20, 11, 14, 8, 5, 2,
                    17, 23
                ]
            );
            assert_eq!(
                indices(argpartition(x, &view(&[9isize], &[]), Some(0))),
                [
                    21, 9, 0, 6, 12, 15, 18, 3, 13, 19, 16, 1, 10, 7, 4, 22, 20, 11, 17, 14, 8, 5,
                    2, 23
                ]
            );
        }
    });

    let mut zeros = [0.0f64, -0.0, 1.0, -1.0].map(L::from_f64).repeat(5);
    let array = with_type(&view_mut(&mut zeros, &[20]), "g");
    // SAFETY: the array is writable.
    unsafe { sort(&array, 0, QUICK) }.unwrap();
    let signs: Vec<u8> = zeros[5..15]
        .iter()
        .map(|x| x.is_sign_negative().into())
        .collect();
    assert_eq!(signs, [1, 0, 1, 0, 0, 0, 1, 0, 1, 1]);
}

#[test]
fn structs_are_sorted_field_by_field() {
    let dtype = DType::structured(
        [
            ("n", DType::of::<i16>().new_byteorder(ByteOrderChange::Swap)),
            ("s", DType::bytes(1)),
            ("f", DType::of::<f64>()),
        ],
        false,
    )
    .unwrap();
    let rows = [
        (2i16, b'x', 1.0f64),
        (1, b'y', f64::NAN),
        (2, b'a', 0.5),
        (1, b'y', -1.0),
        (1, 0, 9.0),
    ];
    let mut memory = Vec::new();
    for (n, s, f) in rows {
        memory.extend(n.swap_bytes().to_ne_bytes());
        memory.push(s);
        memory.extend(f.to_ne_bytes());
    }
    let array = RawArray::contiguous(memory.as_mut_ptr(), &[5], dtype.clone(), true);
    let by = |order: &[&str]| {
        let mut array = array.clone();
        array.dtype = with_field_order(&dtype, order).unwrap();
        // SAFETY: the memory holds as many rows of this type.
        indices(unsafe { argsort(&array, Some(0), STABLE) })
    };
    assert_eq!(by(&[]), [4, 3, 1, 2, 0]);
    assert_eq!(by(&["f"]), [3, 2, 0, 4, 1]);
    assert_eq!(by(&["s", "f"]), [4, 2, 0, 3, 1]);
    let error = |order: &[&str]| message(with_field_order(&dtype, order)).1;
    assert_eq!(error(&["f", "q"]), "unknown field name: q");
    assert_eq!(error(&["f", "f"]), "duplicate field name: f");

    // SAFETY: as above.
    unsafe { sort(&array, 0, QUICK) }.unwrap();
    let numbers: Vec<u8> = memory.chunks(11).map(|row| row[2]).collect();
    assert_eq!(numbers, [0, b'y', b'y', b'a', b'x']);
    // SAFETY: as above.
    let error = message(unsafe { sort(&array, 0, SortFlags::DESCENDING) });
    let expected = "no current sort function meets the requirements";
    assert_eq!(error, (ErrorKind::Type, expected.into()));
}

fn ucs4<const N: usize>(strings: &[&str]) -> Vec<[u32; N]> {
    let characters = |s: &&str| {
        let mut chars = s.chars();
        std::array::from_fn(|_| chars.next().map_or(0, |c| c as u32))
    };
    strings.iter().map(characters).collect()
}

#[test]
fn strings_are_sorted_by_characters() {
    let data = ucs4::<2>(&["b", "ab", "a", "B", "", "aa"]);
    let array = RawArray::contiguous(
        data.as_ptr().cast_mut().cast(),
        &[6],
        DType::unicode(2),
        true,
    );
    both_ways(&array, |a| {
        // SAFETY: the array is valid.
        unsafe {
            assert_eq!(indices(argsort(a, None, QUICK)), [4, 3, 2, 5, 1, 0]);
            let descending = STABLE.with(SortFlags::DESCENDING);
            assert_eq!(indices(argsort(a, None, descending)), [0, 1, 5, 2, 3, 4]);
            assert_eq!(indices(argsort(a, None, STABLE)), [4, 3, 2, 5, 1, 0]);
        }
    });
    let mut data = *b"b\0ab\xffa";
    let array = RawArray::contiguous(data.as_mut_ptr(), &[3], DType::bytes(2), true);
    // SAFETY: as above.
    unsafe { sort(&array, 0, QUICK) }.unwrap();
    assert_eq!(&data, b"abb\0\xffa");
}

/// Compares with the sorts of the standard library. The arrays are long enough for all
/// algorithms of the kernels.
#[test]
fn long_arrays_of_many_types() {
    const N: usize = 700;
    let mut state = 1u64;
    let mut random = |n: u64| {
        state = state
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        (state >> 33) % n
    };
    // All of these are different in all types and have three digits.
    let major: Vec<i64> = (0..N).map(|_| random(28) as i64 + 100).collect();
    let minor: Vec<i8> = (0..N).map(|_| random(5) as i8).collect();

    let mut sorted = major.clone();
    sorted.sort();
    let mut order: Vec<isize> = (0..N as isize).collect();
    order.sort_by_key(|&i| major[i as usize]);
    let mut order_by_both = order.clone();
    order_by_both.sort_by_key(|&i| (major[i as usize], minor[i as usize]));
    let positions: Vec<isize> = major
        .iter()
        .map(|x| sorted.partition_point(|y| y < x) as isize)
        .collect();

    let minor = view(&minor, &[N as isize]);
    let order_array = view(&order, &[N as isize]);
    for dtype in [
        "b", "B", "h", "H", "e", "i", "f", "q", "Q", "d", "g", "F", "D", "M8[s]", "m8[us]", "S3",
        "S8", "S11", "S20", "U3", "U4", "U7",
    ] {
        let dtype: DType = dtype.parse().unwrap();
        // SAFETY: the arrays are valid, and the copies writable.
        unsafe {
            let array = to_new(&view(&major, &[N as isize]), &dtype, Order::C).unwrap();
            both_ways(&array, |a| {
                assert_eq!(indices(argsort(a, None, STABLE)), order, "{dtype:?}");
                let quick = indices(argsort(a, None, QUICK));
                let quick: Vec<i64> = quick.iter().map(|&i| major[i as usize]).collect();
                assert_eq!(quick, sorted, "{dtype:?}");
                // NumPy confuses the characters of byte-swapped strings here.
                if dtype.num() != TypeNum::Unicode || !a.dtype.is_swapped() {
                    let result = indices(lexsort(&[&minor, a], 0));
                    assert_eq!(result, order_by_both, "{dtype:?}");
                }
                let result = searchsorted(a, a, SearchSide::Left, Some(&order_array));
                assert_eq!(indices(result), positions, "{dtype:?}");
                for flags in [QUICK, STABLE] {
                    let copy = to_new(a, &a.dtype, Order::C).unwrap();
                    sort(&copy, 0, flags).unwrap();
                    assert_eq!(values::<i64>(&copy), sorted, "{dtype:?}");
                    let result = searchsorted(&copy, a, SearchSide::Left, None);
                    assert_eq!(indices(result), positions, "{dtype:?}");
                }
            });
        }
    }
}

#[test]
fn partition_moves_the_kth_elements() {
    let data = [5i64, 3, 9, 1, 7, 1, 8];
    let kth = |k: &[i16]| {
        // SAFETY: the arrays are valid.
        let result =
            unsafe { argpartition(&view(&data, &[7]), &view(k, &[k.len() as isize]), None) };
        indices(result)
            .into_iter()
            .map(|i| data[i as usize])
            .collect::<Vec<_>>()
    };
    assert_eq!(kth(&[2])[..3].iter().max(), Some(&3));
    assert_eq!(kth(&[2])[2], 3);
    assert_eq!(kth(&[-1])[6], 9);
    let two = kth(&[4, 1]);
    assert_eq!((two[1], two[4]), (1, 7));
    for k in 0..7 {
        let mut copy = data;
        both_ways(&view_mut(&mut copy, &[7]), |a| {
            // SAFETY: as above.
            unsafe { partition(a, &view(&[k as u8], &[]), 0) }.unwrap();
            let result = values::<i64>(a);
            assert_eq!(result[k], [1, 1, 3, 5, 7, 8, 9][k]);
            assert!(result[..k].iter().all(|x| *x <= result[k]));
            assert!(result[k..].iter().all(|x| *x >= result[k]));
        });
    }
}

#[test]
fn partition_checks_its_arguments() {
    let mut data = [3.0f32, 1.0, 2.0];
    let array = view_mut(&mut data, &[3]);
    // SAFETY: the arrays are valid.
    let error =
        |array: &RawArray, kth: &RawArray, axis| message(unsafe { partition(array, kth, axis) });
    let value = |text: &str| (ErrorKind::Value, text.to_string());
    let bools = RawArray::contiguous([1u8].as_ptr().cast_mut(), &[1], DType::boolean(), true);
    assert_eq!(
        error(&array, &bools, 0),
        value("Booleans unacceptable as partition index")
    );
    let floats = view(&[1.0f64], &[1]);
    let expected = (ErrorKind::Type, "Partition index must be integer".into());
    assert_eq!(error(&array, &floats, 0), expected);
    let deep = view(&[1i64], &[1, 1]);
    assert_eq!(
        error(&array, &deep, 5),
        value("object too deep for desired array")
    );
    assert_eq!(
        error(&array, &view(&[3i64], &[]), 0),
        value("kth(=3) out of bounds (3)")
    );
    assert_eq!(
        error(&array, &view(&[1i64, -4], &[2]), 0),
        value("kth(=-1) out of bounds (3)")
    );
    let mut locked = array.clone();
    locked.flags.set(ArrayFlags::WRITEABLE, false);
    assert_eq!(
        error(&locked, &floats, 0),
        value("partition array is read-only")
    );
    // SAFETY: as above.
    let sort_error = message(unsafe { sort(&locked, 0, QUICK) });
    assert_eq!(sort_error, value("sort array is read-only"));
    // Without elements there is nothing to check positions against.
    let empty = view_mut::<f32>(&mut [], &[0]);
    // SAFETY: as above.
    unsafe { partition(&empty, &view(&[9i64], &[]), 0) }.unwrap();
}

#[test]
fn searchsorted_converts_to_a_common_type() {
    let nan = f64::NAN;
    let (left, right) = (SearchSide::Left, SearchSide::Right);
    both_ways(&view(&[1.0, 2.0, 2.0, 3.0, nan], &[5]), |a| {
        both_ways(&view(&[2i16, 0, 9, 3], &[2, 2]), |keys| {
            // SAFETY: the arrays are valid.
            unsafe {
                let result = searchsorted(a, keys, left, None).unwrap();
                assert_eq!(result.shape[..], [2, 2]);
                assert_eq!(values::<isize>(&result), [1, 0, 4, 3]);
                assert_eq!(indices(searchsorted(a, keys, right, None)), [3, 0, 4, 4]);
            }
        });
        // SAFETY: as above.
        unsafe {
            assert_eq!(
                indices(searchsorted(a, &view(&[nan], &[]), left, None)),
                [4]
            );
            assert_eq!(
                indices(searchsorted(a, &view(&[nan], &[]), right, None)),
                [5]
            );
        }
    });
}

#[test]
fn searchsorted_finds_times_without_a_unit_among_others() {
    let (times, keys) = (view(&[1i64, 2, 5], &[3]), view(&[5i64, 0], &[2]));
    let search = |times: &RawArray, keys: &RawArray| {
        // SAFETY: the arrays are valid.
        unsafe { searchsorted(times, keys, SearchSide::Left, None) }
    };
    let dates = with_type(&times, "M8");
    assert_eq!(indices(search(&dates, &with_type(&keys, "m8"))), [2, 0]);
    assert_eq!(
        message(search(&dates, &with_type(&keys, "m8[s]"))).1,
        "Cannot cast array data from dtype('<m8[s]') to dtype('<M8[s]') according to the rule 'safe'"
    );
}

#[test]
fn searchsorted_with_a_sorter() {
    let (array, keys) = ([30i64, 10, 20], [5i64, 10, 15, 20, 30, 31]);
    let (array, keys) = (view(&array, &[3]), view(&keys, &[6]));
    let search = |side, sorter: &RawArray| {
        // SAFETY: the arrays are valid.
        unsafe { searchsorted(&array, &keys, side, Some(sorter)) }
    };
    both_ways(&view(&[1i32, 2, 0], &[3]), |sorter| {
        assert_eq!(
            indices(search(SearchSide::Left, sorter)),
            [0, 0, 1, 1, 2, 3]
        );
        assert_eq!(
            indices(search(SearchSide::Right, sorter)),
            [0, 1, 1, 2, 3, 3]
        );
    });
    let error = |sorter: &RawArray| message(search(SearchSide::Left, sorter));
    let value = |text: &str| (ErrorKind::Value, text.to_string());
    let type_ = |text: &str| (ErrorKind::Type, text.to_string());
    assert_eq!(
        error(&view(&[1i64, 3, 0], &[3])),
        value("Sorter index out of range.")
    );
    assert_eq!(
        error(&view(&[1i64, 0], &[2])),
        value("sorter.size must equal a.size")
    );
    assert_eq!(
        error(&view(&[1u64, 2, 0], &[3])),
        value("could not parse sorter argument")
    );
    assert_eq!(
        error(&view(&[1i64, 2, 0], &[3, 1])),
        type_("could not parse sorter argument")
    );
    assert_eq!(
        error(&view(&[1f64, 2.0, 0.0], &[3])),
        type_("sorter must only contain integers")
    );
    // SAFETY: as above.
    let error = |a: &RawArray| message(unsafe { searchsorted(a, &keys, SearchSide::Left, None) });
    let deep = view(&[1i64, 2], &[1, 2]);
    assert_eq!(error(&deep), value("object too deep for desired array"));
    let shallow = view(&[1i64], &[]);
    assert_eq!(
        error(&shallow),
        value("object of too small depth for desired array")
    );
}

#[test]
fn lexsort_puts_the_last_key_first() {
    let x = [1i64, 1, 0, 0, 0, 1];
    let y = [2.0f32, f32::NAN, 2.0, 1.0, 0.0, 1.0];
    both_ways(&view(&x, &[2, 3]), |x| {
        both_ways(&view(&y, &[2, 3]), |y| {
            // SAFETY: the arrays are valid.
            unsafe {
                assert_eq!(indices(lexsort(&[x, y], -1)), [2, 0, 1, 1, 0, 2]);
                assert_eq!(indices(lexsort(&[y, x], 1)), [2, 0, 1, 1, 0, 2]);
                assert_eq!(indices(lexsort(&[y, x], 0)), [1, 1, 0, 0, 0, 1]);
            }
        });
    });
}

#[test]
fn lexsort_checks_its_arguments() {
    let x = [1i64, 1, 0, 0, 0, 1];
    // SAFETY: the arrays are valid.
    let error = |keys: &[&RawArray], axis| message(unsafe { lexsort(keys, axis) });
    let expected = "need sequence of keys with len > 0 in lexsort";
    assert_eq!(error(&[], 0), (ErrorKind::Type, expected.into()));
    let (a, b) = (view(&x, &[2, 3]), view(&x, &[6]));
    assert_eq!(
        error(&[&a, &b], 7),
        (
            ErrorKind::Value,
            "all keys need to be the same shape".into()
        )
    );
    assert_eq!(error(&[&a], 2).0, ErrorKind::Axis);

    let scalar = view(&x[..1], &[]);
    // SAFETY: as above.
    let result = unsafe { lexsort(&[&scalar, &scalar], -1) }.unwrap();
    assert_eq!((result.ndim(), values(&result)), (0, vec![0isize]));
    assert_eq!(error(&[&scalar], 1).0, ErrorKind::Axis);
    // The axis is checked before there has to be memory for the result.
    let huge = RawArray::new(
        a.data,
        &[1 << 31, 1 << 31],
        &[0, 0],
        DType::of::<i8>(),
        false,
    );
    assert_eq!(error(&[&huge], 2).0, ErrorKind::Axis);
    assert_eq!(error(&[&huge], 1).0, ErrorKind::Value);
}

/// NumPy reverses the bytes of whole elements here, although the parts of complex
/// numbers and the characters of strings are stored one by one.
#[test]
fn lexsort_mixes_up_bytes_like_numpy() {
    let c = |re, im| c128 { re, im };
    let data = [c(1.0, 2.0), c(1.0, -2.0), c(2.0, -1.0), c(0.0, 5.0)];
    let array = view(&data, &[4]);
    // SAFETY: the arrays are valid.
    unsafe {
        assert_eq!(indices(lexsort(&[&array], 0)), [3, 1, 0, 2]);
        assert_eq!(indices(lexsort(&[&awkward(&array).0], 0)), [1, 2, 0, 3]);
    }
    let data = ucs4::<2>(&["ab", "ba", "aa", "bb"]);
    let array = RawArray::contiguous(
        data.as_ptr().cast_mut().cast(),
        &[4],
        DType::unicode(2),
        true,
    );
    // SAFETY: as above.
    unsafe {
        assert_eq!(indices(lexsort(&[&array], 0)), [2, 0, 1, 3]);
        assert_eq!(indices(lexsort(&[&awkward(&array).0], 0)), [2, 1, 0, 3]);
    }
}

#[test]
fn argmax_and_argmin_of_every_shape() {
    let data = MATRIX;
    let find = |a: &RawArray, axis, keepdims| {
        // SAFETY: the array is valid.
        let (max, min) = unsafe {
            (
                argmax(a, axis, None, keepdims).unwrap(),
                argmin(a, axis, None, keepdims).unwrap(),
            )
        };
        let (max, min) = (max.unwrap(), min.unwrap());
        assert_eq!(max.shape, min.shape);
        (
            max.shape.to_vec(),
            values::<isize>(&max),
            values::<isize>(&min),
        )
    };
    both_ways(&view(&data, &[3, 4]), |a| {
        assert_eq!(find(a, None, false), (vec![], vec![10], vec![4]));
        assert_eq!(find(a, None, true), (vec![1, 1], vec![10], vec![4]));
        assert_eq!(
            find(a, Some(0), false),
            (vec![4], vec![0, 1, 2, 1], vec![1, 0, 1, 2])
        );
        assert_eq!(
            find(a, Some(-1), true),
            (vec![3, 1], vec![0, 1, 2], vec![1, 0, 3])
        );
    });
    let scalar = view(&[7u8], &[]);
    assert_eq!(find(&scalar, Some(0), true), (vec![], vec![0], vec![0]));

    let strings = ucs4::<2>(&["b", "ab", "bb", "", "bb", ""]);
    let data = strings.as_ptr().cast_mut().cast();
    both_ways(
        &RawArray::contiguous(data, &[6], DType::unicode(2), true),
        |a| {
            assert_eq!(find(a, None, false), (vec![], vec![2], vec![3]));
        },
    );

    let empty = view::<f64>(&[], &[0, 3]);
    // SAFETY: as above.
    unsafe {
        let error = message(argmax(&empty, Some(0), None, false));
        let expected = "attempt to get argmax of an empty sequence";
        assert_eq!(error, (ErrorKind::Value, expected.into()));
        let error = message(argmin(&empty, None, None, false));
        assert_eq!(error.1, "attempt to get argmin of an empty sequence");
        assert_eq!(
            argmax(&empty, Some(1), None, false).unwrap().unwrap().shape[..],
            [0]
        );
        let void = RawArray::contiguous(
            MATRIX.as_ptr().cast_mut().cast(),
            &[2],
            DType::void(3),
            true,
        );
        let error = message(argmax(&void, None, None, false));
        assert_eq!(error, (ErrorKind::Type, "data type not ordered".into()));
    }
}

#[test]
fn argmax_writes_to_an_existing_array() {
    let data = MATRIX;
    let array = view(&data, &[3, 4]);
    let run = |a: &RawArray, axis, out: &RawArray| {
        // SAFETY: the arrays are valid.
        unsafe { argmax(a, axis, Some(out), false) }.map(|result| assert!(result.is_none()))
    };
    both_ways(&view_mut(&mut [0isize; 4], &[4]), |out| {
        run(&array, Some(0), out).unwrap();
        assert_eq!(values::<isize>(out), [0, 1, 2, 1]);
    });
    let mut small = [9i8; 3];
    run(&array, Some(1), &view_mut(&mut small, &[3])).unwrap();
    assert_eq!(small, [0, 1, 2]);
    let error = message(run(&array, Some(1), &view(&small, &[1, 3])));
    let expected = "output array does not match result of np.argmax.";
    assert_eq!(error, (ErrorKind::Value, expected.into()));
    let error = message(run(&array, Some(1), &view(&[0.0f64; 3], &[3])));
    let expected = "Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'";
    assert_eq!(error, (ErrorKind::Type, expected.into()));

    // Everything is read before the first result is written, unless the elements are
    // already next to each other.
    let mut shared = [5isize, 1, 7, 2, 6, 3];
    let whole = view_mut(&mut shared, &[3, 2]);
    run(&whole, Some(0), &whole.index_axis(0, 0)).unwrap();
    assert_eq!(shared, [1, 2, 7, 2, 6, 3]);
}

/// An array of type `StringDType`.
fn variable_width(strings: &[Option<&str>], missing: Missing) -> Allocated {
    let dtype = DType::vstring(VStringInfo::without_host(missing, true));
    let array = Allocated::zeros(&[strings.len() as isize], dtype, Order::C).unwrap();
    for (i, string) in strings.iter().enumerate() {
        // SAFETY: the array has as many elements, and they are valid.
        unsafe { vstring::set(array.data.add(i * vstring::ITEMSIZE), *string) }.unwrap();
    }
    array
}

/// Two missing strings are both larger than the other, which makes a difference between
/// the stable sorts.
#[test]
fn missing_strings_are_merged_like_in_numpy() {
    let array = variable_width(&[None, None, Some("a")], Missing::nan());
    // SAFETY: the array is valid.
    unsafe {
        assert_eq!(indices(argsort(&array, None, STABLE)), [2, 0, 1]);
        assert_eq!(indices(lexsort(&[&array], 0)), [2, 1, 0]);
    }
}

#[test]
fn missing_strings_go_last() {
    let strings = [
        Some("b"),
        None,
        Some("a string that is stored elsewhere"),
        Some(""),
        None,
    ];
    let run = |missing, check: &dyn Fn(&RawArray)| check(&variable_width(&strings, missing));
    run(Missing::nan(), &|a| {
        // SAFETY: the array is valid.
        unsafe {
            assert_eq!(indices(argsort(a, None, STABLE)), [3, 2, 0, 1, 4]);
            assert_eq!(
                values::<isize>(&argmax(a, None, None, false).unwrap().unwrap()),
                [4]
            );
            assert_eq!(
                values::<isize>(&argmin(a, None, None, false).unwrap().unwrap()),
                [3]
            );
            let error = message(argsort(a, None, SortFlags::DESCENDING));
            assert_eq!(error, (ErrorKind::Runtime, "unsupported sort kind".into()));
            sort(a, 0, QUICK).unwrap();
            let sorted: Vec<_> = (0..5)
                .map(|i| vstring::text(a.data.add(i * vstring::ITEMSIZE)))
                .collect();
            let text = strings.map(|s| s.map(str::as_bytes));
            assert_eq!(sorted, [text[3], text[2], text[0], None, None]);
        }
    });
    run(Missing::string("ab"), &|a| {
        // SAFETY: as above.
        unsafe {
            assert_eq!(indices(argsort(a, None, STABLE)), [3, 2, 1, 4, 0]);
            let unique = unique_hash(a, true).unwrap().unwrap();
            let text = |i| vstring::get(unique.data.add(i * vstring::ITEMSIZE));
            let expected = [strings[3], None, strings[2], strings[0]];
            assert_eq!([0, 1, 2, 3].map(text), expected);
            assert_eq!(
                indices(searchsorted(
                    a,
                    a,
                    SearchSide::Left,
                    Some(&view(&[3isize, 2, 1, 4, 0], &[5]))
                )),
                [4, 2, 1, 0, 2]
            );
        }
    });
}

/// NumPy sorts all lanes before it looks for errors.
#[test]
fn an_error_in_a_lane_of_strings_does_not_stop_the_others() {
    let strings = [Some("b"), None, Some("b"), Some("a")];
    // SAFETY: nobody looks at the object, as there is no host.
    let missing = Missing::Other(unsafe { HostObject::from_owned(std::ptr::dangling_mut()) });
    let array = variable_width(&strings, missing);
    let lanes = RawArray::contiguous(array.data, &[2, 2], array.dtype.clone(), true);
    // SAFETY: the array is valid.
    unsafe {
        let error = message(sort(&lanes, 1, QUICK));
        let expected = "Cannot compare null that is not a nan-like value";
        assert_eq!(error, (ErrorKind::Value, expected.into()));
        let text = |i| vstring::get(array.data.add(i * vstring::ITEMSIZE));
        assert_eq!(
            [0, 1, 2, 3].map(text),
            [Some("b"), None, Some("a"), Some("b")]
        );
    }
}

#[test]
fn unique_elements_come_in_the_order_of_libstdcxx() {
    let unique = |array: &RawArray, equal_nan| {
        // SAFETY: the array is valid.
        unsafe { unique_hash(array, equal_nan) }.unwrap()
    };
    let numbers = [3i32, 1, 2, 3, 1, 100, -5];
    let result = unique(&view(&numbers, &[7]), true).unwrap();
    assert_eq!(result.dtype, DType::of::<i32>());
    assert_eq!(values::<i32>(&result), [-5, 100, 2, 1, 3]);

    // More elements than buckets at the start.
    let numbers: Vec<u16> = (0..3000).map(|i| i * 21).collect();
    let result = values::<u16>(&unique(&view(&numbers, &[3000]), true).unwrap());
    assert_eq!(result.len(), 3000);
    assert_eq!(result[..5], [62958, 62937, 62853, 62832, 62811]);
    assert_eq!(result[2996..], [12810, 39585, 45654, 45696]);

    let strings = ucs4::<1>(&["b", "a", "", "b", "c"]);
    let data = strings.as_ptr().cast_mut().cast();
    let strings = RawArray::contiguous(data, &[5], DType::unicode(1), false);
    let result = unique(&strings, false).unwrap();
    // SAFETY: the result has as many elements.
    let result = unsafe { std::slice::from_raw_parts(result.data.cast::<[u32; 1]>(), 4) };
    assert_eq!(result, ucs4::<1>(&["", "a", "c", "b"]));

    for unsupported in [
        view(&[1.5f64], &[1]),
        with_type(&view(&[1i64], &[1]), "m8[s]"),
    ] {
        assert!(unique(&unsupported, true).is_none());
    }
    assert_eq!(unique(&view::<u8>(&[], &[0]), true).unwrap().shape[..], [0]);
}

#[test]
fn unique_complex_numbers() {
    let nan = f64::NAN;
    let data = [
        (1.0, 0.0),
        (nan, 1.0),
        (-0.0, 0.0),
        (0.0, 0.0),
        (2.0, nan),
        (1.0, 0.0),
    ];
    let data = data.map(|(re, im)| c128 { re, im });
    let unique = |equal_nan| {
        // SAFETY: the array is valid.
        let result = unsafe { unique_hash(&view(&data, &[6]), equal_nan) }.unwrap();
        let bits = |z: c128| (z.re.to_bits(), z.im.to_bits());
        values::<c128>(&result.unwrap())
            .into_iter()
            .map(bits)
            .collect::<Vec<_>>()
    };
    let expect = |indices: &[usize]| {
        indices
            .iter()
            .map(|&i| (data[i].re.to_bits(), data[i].im.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(unique(true), expect(&[2, 1, 0]));
    assert_eq!(unique(false), expect(&[4, 2, 1, 0]));
}
