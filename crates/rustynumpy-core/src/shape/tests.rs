//! The expected values are those of NumPy.

use super::*;
use crate::alloc::Allocated;
use crate::dims::c_strides;
use crate::dtype::{DType, OpType, TypeNum};
use crate::element::Element;
use crate::error::{Error, ErrorKind, Result};
use crate::flags::{ArrayFlags, Casting, CopyMode, Order};
use crate::object::{ObjPtr, testing};
use crate::raw::{RawArray, StridedLoop};

/// The first integers in an array of this shape.
fn numbers<T: Element + Copy>(shape: &[isize], from: impl Fn(i32) -> T) -> Allocated {
    let array = Allocated::uninit(shape, DType::of::<T>(), Order::C).unwrap();
    for i in 0..array.size() {
        // SAFETY: the array has this many elements.
        unsafe { array.raw().data.cast::<T>().add(i).write(from(i as i32)) };
    }
    array
}

fn doubles(shape: &[isize]) -> Allocated {
    numbers(shape, f64::from)
}

/// The elements in C order.
fn values<T: Element + Copy>(array: &RawArray) -> Vec<T> {
    assert_eq!(array.dtype, DType::of::<T>());
    let mut out = vec![];
    StridedLoop::new_c_order(&array.shape, [(array.data, &array.strides)])
        .for_each(|[data], [step], n| {
            // SAFETY: elements of the array.
            out.extend(
                (0..n as isize).map(|i| unsafe { data.offset(i * step).cast::<T>().read() }),
            );
            Ok(())
        })
        .unwrap();
    out
}

fn integers(array: &RawArray) -> Vec<i32> {
    values::<f64>(array).into_iter().map(|x| x as i32).collect()
}

fn message<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => "no error".into(),
        Err(err) => format!("{:?}: {}", err.kind(), err.message()),
    }
}

/// An array that is only looked at from outside.
fn layout(shape: &[isize], strides: &[isize]) -> RawArray {
    RawArray::new(4096 as *mut u8, shape, strides, DType::of::<f64>(), true)
}

#[test]
fn reshaping_without_a_copy() {
    use Order::{C, F};
    let cases: &[(Order, &[isize], &[isize], &[isize], Option<&[isize]>)] = &[
        (C, &[2, 3, 4], &[96, 32, 8], &[6, 4], Some(&[32, 8])),
        (F, &[2, 3, 4], &[96, 32, 8], &[24], None),
        (F, &[4, 3, 2], &[8, 32, 96], &[12, 2], Some(&[8, 96])),
        (C, &[4, 3, 2], &[8, 32, 96], &[12, 2], None),
        (C, &[2, 3, 4], &[200, 32, 8], &[2, 12], Some(&[200, 8])),
        (C, &[2, 3, 4], &[200, 32, 8], &[6, 4], None),
        (
            C,
            &[2, 3, 4],
            &[200, 32, 8],
            &[2, 2, 6],
            Some(&[200, 48, 8]),
        ),
        (C, &[6, 4], &[64, 8], &[2, 3, 2, 2], Some(&[192, 64, 16, 8])),
        (C, &[6, 4], &[-64, 8], &[2, 3, 4], Some(&[-192, -64, 8])),
        (
            C,
            &[6, 4],
            &[-64, 8],
            &[3, 2, 1, 4, 1],
            Some(&[-128, -64, 32, 8, 8]),
        ),
        (
            F,
            &[6, 4],
            &[16, -96],
            &[2, 3, 1, 4],
            Some(&[16, 32, -96, -96]),
        ),
        (F, &[6, 4], &[16, -96], &[24], None),
        (C, &[6, 4], &[16, -96], &[1, 24], None),
        (C, &[1, 6, 1], &[999, 16, 777], &[2, 3], Some(&[48, 16])),
        (
            F,
            &[1, 6, 1],
            &[999, 16, 777],
            &[6, 1, 1],
            Some(&[16, 96, 96]),
        ),
        (C, &[3, 4], &[0, 8], &[12], None),
        (C, &[3, 4], &[0, 8], &[3, 2, 2], Some(&[0, 16, 8])),
        (C, &[3, 4], &[0, 0], &[12], Some(&[0])),
        (F, &[3, 4], &[0, 0], &[2, 6], Some(&[0, 0])),
        (F, &[4], &[16], &[2, 2], Some(&[16, 32])),
        (F, &[4], &[-16], &[4, 1], Some(&[-16, -64])),
        (C, &[4], &[-16], &[1, 4, 1], Some(&[-64, -16, -16])),
    ];
    for &(order, shape, strides, wanted, expected) in cases {
        let array = layout(shape, strides);
        let plan = Reshape::new(&array, wanted, order, CopyMode::Never);
        let found = plan.as_ref().ok().map(|plan| &plan.strides[..]);
        assert_eq!(
            found, expected,
            "{shape:?} {strides:?} to {wanted:?} in {order:?} order"
        );
        if let Err(err) = plan {
            assert_eq!(
                err.message(),
                "Unable to avoid creating a copy while reshaping."
            );
            let plan = Reshape::new(&array, wanted, order, CopyMode::IfNeeded).unwrap();
            assert_eq!(plan.copy, Some(order));
        }
    }
    // Only shapes for the same number of elements have strides.
    let array = layout(&[6, 4], &[64, 8]);
    assert_eq!(nocopy_strides(&array, &[6, 3], Order::C), None);
    assert_eq!(nocopy_strides(&array, &[-1, 4], Order::C), None);
    let empty = layout(&[0, 4], &[64, 8]);
    assert_eq!(
        nocopy_strides(&empty, &[3, 0], Order::C).unwrap()[..],
        [8, 8]
    );
}

#[test]
fn unknown_and_impossible_shapes() {
    let array = layout(&[2, 3, 4], &[96, 32, 8]);
    let resolve = |shape: &[isize]| {
        Reshape::new(&array, shape, Order::C, CopyMode::IfNeeded).map(|plan| plan.shape.to_vec())
    };
    assert_eq!(resolve(&[-1]).unwrap(), [24]);
    assert_eq!(resolve(&[4, -5, 2]).unwrap(), [4, 3, 2]);
    let message = |shape: &[isize]| message(resolve(shape));
    assert_eq!(
        message(&[5, -1]),
        "Value: cannot reshape array of size 24 into shape (5,newaxis)"
    );
    assert_eq!(
        message(&[0, -1]),
        "Value: cannot reshape array of size 24 into shape (0,newaxis)"
    );
    assert_eq!(
        message(&[]),
        "Value: cannot reshape array of size 24 into shape ()"
    );
    let n = 1 << 40;
    assert_eq!(
        message(&[-1, n, n]),
        "Value: cannot reshape array of size 24 into shape (1099511627776,1099511627776)"
    );
    assert_eq!(
        message(&[-1, 2, -1]),
        "Value: can only specify one unknown dimension"
    );
    let mut long = vec![1; 65];
    long[3] = 24;
    assert_eq!(
        message(&long),
        "Value: number of dimensions must be within [0, 64]"
    );
    let keep = Reshape::new(&array, &[2, 3, 4], Order::Keep, CopyMode::IfNeeded);
    assert_eq!(
        keep.unwrap_err().message(),
        "order 'K' is not permitted for reshaping"
    );
}

#[test]
fn reshaping_with_a_copy() {
    let array = doubles(&[3, 4]);
    let reshape = |array: &RawArray, order, copy| {
        // SAFETY: the array is readable.
        let result = unsafe { reshape(array, &[2, 6], order, copy).unwrap() };
        let is_copy = matches!(result, Reshaped::Copy(_));
        (integers(&result), result.strides.to_vec(), is_copy)
    };
    let if_needed = CopyMode::IfNeeded;
    assert_eq!(
        reshape(&array, Order::F, if_needed),
        (
            vec![0, 8, 5, 2, 10, 7, 4, 1, 9, 6, 3, 11],
            vec![8, 16],
            true
        )
    );
    let transposed = array.reversed();
    assert_eq!(
        reshape(&transposed, Order::C, if_needed),
        (
            vec![0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11],
            vec![48, 8],
            true
        )
    );
    let in_fortran_order = vec![0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11];
    assert_eq!(
        reshape(&transposed, Order::Any, if_needed),
        (in_fortran_order.clone(), vec![8, 16], false)
    );
    assert_eq!(
        reshape(&transposed, Order::Any, CopyMode::Always),
        (in_fortran_order, vec![8, 16], true)
    );
}

#[test]
fn flat_arrays() {
    let array = doubles(&[2, 3, 4]);
    let swapped = array.transpose(&[1, 0, 2]);
    let mut strided = array.with_layout(&[2, 3, 2], &[96, -32, 16]);
    strided.data = array.data.wrapping_add(64);
    let ravel = |array: &RawArray, order| {
        // SAFETY: the array is readable.
        let result = unsafe { ravel(array, order).unwrap() };
        assert_eq!(result.strides[..], [8]);
        (integers(&result), matches!(result, Reshaped::View(_)))
    };
    let in_order: Vec<i32> = (0..24).collect();
    assert_eq!(ravel(&array, Order::C), (in_order.clone(), true));
    assert_eq!(ravel(&array, Order::Any), (in_order.clone(), true));
    assert_eq!(
        ravel(&array.reversed(), Order::Any),
        (in_order.clone(), true)
    );
    assert_eq!(ravel(&array.reversed(), Order::F), (in_order.clone(), true));
    assert_eq!(ravel(&swapped, Order::Keep), (in_order, true));
    let by_rows = [
        0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 16, 17, 18, 19, 8, 9, 10, 11, 20, 21, 22, 23,
    ];
    assert_eq!(ravel(&swapped, Order::C), (by_rows.to_vec(), false));
    assert_eq!(ravel(&swapped, Order::Any), (by_rows.to_vec(), false));
    let by_columns = vec![8, 20, 4, 16, 0, 12, 10, 22, 6, 18, 2, 14];
    assert_eq!(ravel(&strided, Order::F), (by_columns, false));
    let in_memory_order = vec![8, 10, 4, 6, 0, 2, 20, 22, 16, 18, 12, 14];
    assert_eq!(ravel(&strided, Order::Keep), (in_memory_order, false));
}

#[test]
fn resizing_in_place() {
    let mut array = doubles(&[2, 3]);
    array.resize(&[2, 4]).unwrap();
    assert_eq!(integers(&array), [0, 1, 2, 3, 4, 5, 0, 0]);
    assert_eq!(array.strides[..], [32, 8]);
    array.resize(&[3]).unwrap();
    assert_eq!(integers(&array), [0, 1, 2]);
    array.resize(&[0]).unwrap();
    array.resize(&[1, 2]).unwrap();
    assert_eq!(integers(&array), [0, 0]);

    // Fortran order stays.
    let mut array = Allocated::zeros(&[2, 3], DType::of::<f64>(), Order::F).unwrap();
    array.resize(&[4, 5]).unwrap();
    assert_eq!(array.strides[..], [8, 32]);
    array.resize(&[]).unwrap();
    assert!(array.is_f_contiguous() && !array.is_c_contiguous());

    let array = layout(&[2, 3], &[24, 8]);
    let resize = |shape: &[isize]| message(Resize::new(&array, shape));
    let n = 1 << 40;
    assert_eq!(resize(&[3, 2]), "no error");
    assert_eq!(resize(&[3, -2]), "Value: negative dimensions not allowed");
    assert_eq!(resize(&[n, n, 0]), "Memory: ");
    assert_eq!(resize(&[1 << 62]), "Memory: ");
    let not_owned = "Value: cannot resize this array: it does not own its data";
    assert_eq!(resize(&[0, n, n]), not_owned);
    let gaps = layout(&[2, 3], &[32, 8]);
    assert_eq!(
        message(Resize::new(&gaps, &[6])),
        "Value: resize only works on single-segment arrays"
    );
}

#[test]
fn resizing_arrays_of_objects() {
    let _host = testing::install();
    let dtype = DType::builtin(TypeNum::Object);
    let mut array = Allocated::zeros(&[2, 2], dtype, Order::C).unwrap();
    let objects = |array: &Allocated| -> Vec<testing::Value> {
        // SAFETY: valid objects in contiguous memory.
        unsafe {
            std::slice::from_raw_parts(array.raw().data.cast::<ObjPtr>(), array.size())
                .iter()
                .map(|&object| testing::value(object))
                .collect()
        }
    };
    array.resize(&[3, 2]).unwrap();
    assert_eq!(objects(&array), vec![testing::Value::Int(0); 6]);
    array.resize(&[1]).unwrap();
    assert_eq!(objects(&array), [testing::Value::Int(0)]);
    // The host counts the references when it goes.
}

#[test]
fn moving_memory_can_fail() {
    let array = doubles(&[4]);
    let mut raw = array.raw().clone();
    raw.flags |= ArrayFlags::OWNDATA;
    let resize = Resize::new(&raw, &[1 << 40]).unwrap();
    assert!(resize.moves_memory());
    // SAFETY: nothing happens to the memory.
    let result = unsafe {
        resize.run(&mut raw, |_, size| {
            assert_eq!(size, 8 << 40);
            std::ptr::null_mut()
        })
    };
    assert_eq!(message(result), "Memory: cannot allocate memory for array");
    assert_eq!((raw.data, &raw.shape[..]), (array.data, &[4isize][..]));
}

#[test]
fn rearranged_axes() {
    let array = layout(&[2, 3, 4], &[96, 32, 8]);
    let strides = |result: Result<RawArray>| result.unwrap().strides.to_vec();
    assert_eq!(strides(transpose(&array, None)), [8, 32, 96]);
    assert_eq!(strides(transpose(&array, Some(&[1, 0, -1]))), [32, 96, 8]);
    assert_eq!(
        strides(transpose(&array, Some(&[1 << 32, 1, 2]))),
        [96, 32, 8]
    );
    assert_eq!(strides(swap_axes(&array, 0, -1)), [8, 32, 96]);
    assert_eq!(strides(matrix_transpose(&array)), [96, 8, 32]);

    let transposed = |axes| message(transpose(&array, Some(axes)));
    assert_eq!(transposed(&[0, 1]), "Value: axes don't match array");
    assert_eq!(transposed(&[0, 1, -2]), "Value: repeated axis in transpose");
    assert_eq!(
        transposed(&[0, 1, 3]),
        "Axis: axis 3 is out of bounds for array of dimension 3"
    );
    let err: Error = swap_axes(&array, 0, -4).unwrap_err();
    assert_eq!(
        err.message(),
        "axis2: axis -4 is out of bounds for array of dimension 3"
    );
    assert_eq!(err.axis_details(), Some((-4, 3, Some("axis2"))));
    assert_eq!(
        message(matrix_transpose(&layout(&[3], &[8]))),
        "Value: matrix transpose with ndim < 2 is undefined"
    );
}

#[test]
fn removed_and_added_axes() {
    let shape = [1, 3, 1, 2, 1];
    let array = layout(&shape, &c_strides(&shape, 8));
    let squeeze = |array: &RawArray, axes: Option<&[isize]>| -> Result<(Vec<isize>, Vec<isize>)> {
        let marked = axes.map(|axes| mark_axes(axes, array.ndim())).transpose()?;
        let result = squeeze(array, marked.as_deref())?;
        Ok((result.shape.to_vec(), result.strides.to_vec()))
    };
    assert_eq!(squeeze(&array, None).unwrap(), (vec![3, 2], vec![16, 8]));
    assert_eq!(
        squeeze(&array, Some(&[0, -1])).unwrap(),
        (vec![3, 1, 2], vec![16, 16, 8])
    );
    assert_eq!(
        message(squeeze(&array, Some(&[1]))),
        "Value: cannot select an axis to squeeze out which has size not equal to one"
    );
    assert_eq!(
        message(squeeze(&array, Some(&[0, -5]))),
        "Value: duplicate value in 'axis'"
    );
    assert_eq!(mark_axis(-1, 0).unwrap().len(), 0);
    assert_eq!(mark_axis(1, 2).unwrap()[..], [false, true]);
    assert_eq!(
        message(mark_axes(&[0], 0)),
        "Axis: axis 0 is out of bounds for array of dimension 0"
    );

    let added = |array: &RawArray, ndim, order| prepend_ones(array, ndim, order).strides.to_vec();
    let array = layout(&[2, 3, 4], &[96, 32, 8]);
    assert_eq!(added(&array, 5, Order::Keep), [192, 192, 96, 32, 8]);
    assert_eq!(added(&array.reversed(), 5, Order::Keep), [8, 8, 8, 32, 96]);
    assert_eq!(added(&layout(&[2, 4], &[96, 8]), 3, Order::C), [192, 96, 8]);
    assert_eq!(added(&layout(&[], &[]), 2, Order::Keep), [8, 8]);
    assert_eq!(added(&array, 2, Order::Keep), [96, 32, 8]);
}

#[test]
fn strides_within_memory() {
    let owner = layout(&[2, 3, 4], &[96, 32, 8]);
    let part = owner.index_axis(0, 1);
    let change = |strides: &[isize]| message(with_strides(&part, strides, &owner, None));
    assert_eq!(change(&[32, 8]), "no error");
    assert_eq!(change(&[-48, 24]), "no error");
    let too_far = "Value: strides is not compatible with available memory";
    assert_eq!(change(&[-48, 32]), too_far);
    assert_eq!(change(&[-56, 24]), too_far);
    assert_eq!(change(&[isize::MIN, 0]), too_far);
    assert_eq!(
        change(&[8]),
        "Value: strides must be  same length as shape (2)"
    );
    // The owner may be a view of more memory.
    assert!(with_strides(&part, &[-48, 32], &owner, Some(-96..104)).is_ok());
    // Without elements anything goes.
    let empty = layout(&[0, 3], &[24, 8]);
    assert!(with_strides(&empty, &[1000, 1000], &empty, None).is_ok());
    assert!(!strides_fit(&[0], &[8], 8, -10..-7));
    assert!(strides_fit(&[], &[], 8, 0..8) && !strides_fit(&[], &[], 8, 0..7));
}

#[test]
fn strides_that_keep_references() {
    let mut owner = layout(&[6], &[24]);
    let fields = ["a", "b", "c"].map(|name| (name, DType::object()));
    owner.dtype = DType::structured(fields, false).unwrap();
    owner.flags = owner.flags | ArrayFlags::OWNDATA;
    let mut field = layout(&[2, 2], &[72, 24]);
    field.dtype = DType::object();
    let change = |strides: &[isize]| message(with_strides(&field, strides, &owner, None));
    assert_eq!(change(&[72, 24]), "no error");
    assert_eq!(change(&[0, 48]), "no error");
    let elsewhere = "Value: strides is not compatible with the references in memory";
    assert_eq!(change(&[72, 8]), elsewhere);
    // Of other memory nothing is known.
    owner.flags = owner.flags.without(ArrayFlags::OWNDATA);
    let change = |strides: &[isize]| message(with_strides(&field, strides, &owner, None));
    assert_eq!(change(&[72, 24]), "no error");
    assert_eq!(change(&[24, 24]), elsewhere);
    // The flags that are not about the layout stay.
    owner.flags = owner.flags | ArrayFlags::OWNDATA;
    let changed = with_strides(&owner, &[0], &owner, None).unwrap();
    assert!(changed.flags.contains(ArrayFlags::OWNDATA) && !changed.is_c_contiguous());
}

#[test]
fn shapes_set_in_place() {
    let array = layout(&[2, 3, 4], &[96, 32, 8]);
    assert_eq!(with_shape(&array, &[4, -1]).unwrap().strides[..], [48, 8]);
    let wide = layout(&[2, 2, 4], &[96, 32, 8]);
    assert_eq!(with_shape(&wide, &[2, 8]).unwrap().strides[..], [96, 8]);
    let err = with_shape(&wide, &[4, 4]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Attribute);
    assert_eq!(
        err.message(),
        "Incompatible shape for in-place modification. Use `.reshape()` to make a copy with the \
         desired shape."
    );
}

/// Concatenates arrays and tells the shape and strides of the result.
fn joined_layout(arrays: &[RawArray], axis: isize) -> (Vec<isize>, Vec<isize>) {
    // SAFETY: the arrays are readable.
    let result = unsafe { concatenate(arrays, Some(axis), None, None, Casting::SameKind) };
    let result = result.unwrap().unwrap();
    (result.shape.to_vec(), result.strides.to_vec())
}

#[test]
fn layouts_of_joined_arrays() {
    let array = doubles(&[2, 3, 4]);
    let (c, f) = (array.raw(), {
        // SAFETY: the array is readable.
        unsafe { crate::transfer::to_new(&array, &array.dtype, Order::F).unwrap() }
    });
    let joined = |arrays: [&RawArray; 2], axis| joined_layout(&arrays.map(Clone::clone), axis);
    assert_eq!(joined([c, c], 0), (vec![4, 3, 4], vec![96, 32, 8]));
    assert_eq!(joined([&f, &f], 0), (vec![4, 3, 4], vec![8, 32, 96]));
    assert_eq!(joined([c, &f], 0), (vec![4, 3, 4], vec![96, 32, 8]));
    assert_eq!(joined([&f, c], 2), (vec![2, 3, 8], vec![192, 64, 8]));
    let swapped = c.transpose(&[1, 0, 2]);
    assert_eq!(
        joined([&swapped, &swapped], 1),
        (vec![3, 4, 4], vec![32, 96, 8])
    );
    let rotated = c.transpose(&[2, 0, 1]);
    let part = rotated.with_layout(&[4, 1, 3], &rotated.strides);
    assert_eq!(
        joined([&rotated, &part], 1),
        (vec![4, 3, 3], vec![8, 96, 32])
    );
    // Axes of length 1 say nothing.
    let thin = c
        .transpose(&[1, 2, 0])
        .with_layout(&[1, 4, 2], &[32, 8, 96]);
    assert_eq!(joined([&thin, &thin], 0), (vec![2, 4, 2], vec![64, 8, 32]));
    let empty = Allocated::zeros(&[0, 3], DType::of::<f64>(), Order::F).unwrap();
    assert_eq!(joined([&empty, &empty], 0), (vec![0, 3], vec![0, 0]));
}

#[test]
fn joined_elements() {
    let a = doubles(&[2, 3]);
    let b = numbers(&[2, 1], |i| (i + 6) as f32);
    let arrays = [a.raw(), b.raw()];
    let join = |axis, out, dtype| {
        // SAFETY: the arrays are readable, and the output is writable.
        unsafe { concatenate(&arrays, axis, out, dtype, Casting::SameKind) }
    };
    let result = join(Some(-1), None, None).unwrap().unwrap();
    assert_eq!(integers(&result), [0, 1, 2, 6, 3, 4, 5, 7]);
    let result = join(None, None, None).unwrap().unwrap();
    assert_eq!(integers(&result), [0, 1, 2, 3, 4, 5, 6, 7]);
    let single = DType::of::<f32>();
    let result = join(None, None, Some(&single)).unwrap().unwrap();
    assert_eq!(values::<f32>(&result), [0., 1., 2., 3., 4., 5., 6., 7.]);

    let out = Allocated::zeros(&[4, 2], DType::of::<f64>(), Order::C).unwrap();
    let by_columns = out.reversed();
    assert!(join(Some(1), Some(&by_columns), None).unwrap().is_none());
    assert_eq!(integers(&out), [0, 3, 1, 4, 2, 5, 6, 7]);
    assert_eq!(
        message(join(Some(1), Some(&out), Some(&single))),
        "Type: concatenate() only takes `out` or `dtype` as an argument, but both were provided."
    );
}

#[test]
fn arrays_that_cannot_be_joined() {
    let array = doubles(&[2, 3, 4]);
    let part = array.with_layout(&[2, 2, 4], &array.strides);
    let join = |arrays: &[&RawArray], axis: Option<isize>| {
        // SAFETY: the arrays are readable.
        message(unsafe { concatenate(arrays, axis, None, None, Casting::SameKind) })
    };
    assert_eq!(
        join(&[], Some(0)),
        "Value: need at least one array to concatenate"
    );
    let number = doubles(&[]);
    assert_eq!(
        join(&[&number, &number], Some(0)),
        "Value: zero-dimensional arrays cannot be concatenated"
    );
    assert_eq!(
        join(&[&array, &array], Some(3)),
        "Axis: axis 3 is out of bounds for array of dimension 3"
    );
    assert_eq!(
        join(&[&array, &array.index_axis(0, 0)], Some(0)),
        "Value: all the input arrays must have same number of dimensions, but the array at index \
         0 has 3 dimension(s) and the array at index 1 has 2 dimension(s)"
    );
    assert_eq!(
        join(&[&array, &part], Some(0)),
        "Value: all the input array dimensions except for the concatenation axis must match \
         exactly, but along dimension 1, the array at index 0 has size 3 and the array at index \
         1 has size 2"
    );
    // Nothing is copied before the size is known.
    let endless = RawArray::new(array.data, &[1 << 62], &[0], DType::of::<i8>(), false);
    for n in 2..6 {
        let arrays = vec![&endless; n];
        assert_eq!(
            join(&arrays, Some(0)),
            "Value: negative dimensions are not allowed"
        );
        assert_eq!(
            join(&arrays, None),
            "Value: total number of elements too large to concatenate"
        );
    }
}

#[test]
fn results_whose_class_changed_the_shape() {
    // `np.matrix` makes a row out of a new array with one axis.
    let join = |lengths: &[isize], axis: Option<isize>| {
        let arrays: Vec<Allocated> = lengths.iter().map(|&len| doubles(&[len])).collect();
        let arrays: Vec<&RawArray> = arrays.iter().map(Allocated::raw).collect();
        let ops = vec![OpType::Concrete(DType::of::<f64>()); arrays.len()];
        let joined = Concatenation::new(&arrays, &ops, axis)?;
        let len = lengths.iter().sum();
        let out = Allocated::zeros(&[1, len], DType::of::<f64>(), Order::C)?;
        let fits = joined.fits(&out)?;
        if fits {
            // SAFETY: the arrays are readable, and the output is writable.
            unsafe { joined.run(&out, Casting::SameKind)? };
        }
        Ok(fits)
    };
    assert!(join(&[0], None).unwrap());
    assert!(join(&[1], None).unwrap());
    // The length of an array takes the place of the first one.
    assert_eq!(
        message(join(&[2], None)),
        "Value: cannot copy from array of size 2 into an array of size 4"
    );
    // The second one would be copied to a row that does not exist.
    assert!(!join(&[1, 1], Some(0)).unwrap());
    assert_eq!(
        message(join(&[2, 3], Some(0))),
        "Value: could not broadcast input array from shape (2,) into shape (2,5)"
    );
}

#[test]
fn unsuitable_outputs() {
    let array = doubles(&[2, 3]);
    let out = |shape: &[isize], dtype: DType| Allocated::zeros(shape, dtype, Order::C).unwrap();
    let double = DType::of::<f64>();
    let join = |out: &RawArray, op: OpType, axis: Option<isize>| {
        let ops = [op, OpType::Concrete(DType::of::<f64>())];
        let arrays = [array.raw(), array.raw()];
        let joined = Concatenation::new(&arrays, &ops, axis)?;
        joined.check_output(out)?;
        // SAFETY: the arrays are readable, and the output is writable.
        unsafe { joined.run(out, Casting::SameKind) }
    };
    let op = || OpType::Concrete(double.clone());
    let message = |out: Allocated, op, axis| message(join(&out, op, axis));
    assert_eq!(
        message(out(&[4], double.clone()), op(), Some(0)),
        "Value: Output array has wrong dimensionality"
    );
    assert_eq!(
        message(out(&[2, 3], double.clone()), op(), Some(0)),
        "Value: Output array is the wrong shape"
    );
    assert_eq!(
        message(out(&[4, 3], double.clone()), op(), None),
        "Value: Output array must be 1D"
    );
    assert_eq!(
        message(out(&[4], double.clone()), op(), None),
        "Value: Output array is the wrong size"
    );
    let int = DType::of::<i64>();
    let cast = "from dtype('float64') to dtype('int64') according to the rule 'same_kind'";
    assert_eq!(
        message(out(&[4, 3], int.clone()), op(), Some(0)),
        format!("Type: Cannot cast array data {cast}")
    );
    assert_eq!(
        message(out(&[12], int.clone()), op(), None),
        format!("Type: Cannot cast array data {cast}")
    );
    // Elements are judged by what they are, if they come from Python.
    assert_eq!(
        message(out(&[12], int), OpType::PyInt, None),
        format!("Type: Cannot cast array data {cast}")
    );
    let mut read_only = out(&[4, 3], double.clone()).raw().clone();
    read_only.flags = read_only.flags.without(ArrayFlags::WRITEABLE);
    assert_eq!(
        super::tests::message(join(&read_only, op(), Some(0))),
        "Value: assignment destination is read-only"
    );
}
