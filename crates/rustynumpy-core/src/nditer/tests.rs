//! Expected values come from NumPy 2.5.3 unless a comment says otherwise.

use super::*;
use crate::dims::product;
use crate::dtype::{Field, TitleKey};
use crate::flags::{Casting, Order};
use crate::transfer::assign_array;

mod buffers;
mod moves;

fn dt(text: &str) -> DType {
    DType::parse(text).unwrap()
}

/// `np.arange(n).reshape(shape)` in the given dtype.
fn arange(shape: &[isize], dtype: &str) -> Allocated {
    let mut numbers: Vec<i64> = (0..product(shape) as i64).collect();
    let numbers = RawArray::contiguous(
        numbers.as_mut_ptr().cast(),
        shape,
        DType::of::<i64>(),
        false,
    );
    let array = Allocated::zeros(shape, dt(dtype), Order::C).unwrap();
    // SAFETY: both arrays are alive.
    unsafe { assign_array(&array, &numbers, None, Casting::Unsafe).unwrap() };
    array
}

fn zeros(shape: &[isize], dtype: &str) -> Allocated {
    Allocated::zeros(shape, dt(dtype), Order::C).unwrap()
}

/// The elements in C order.
fn read(array: &RawArray) -> Vec<f64> {
    let mut out = vec![0.0; array.size()];
    let target = RawArray::contiguous(
        out.as_mut_ptr().cast(),
        &array.shape,
        DType::of::<f64>(),
        true,
    );
    // SAFETY: the tests keep their arrays alive.
    unsafe { assign_array(&target, array, None, Casting::Unsafe).unwrap() };
    out
}

/// `array[start:stop:step]` along an axis, with positions as `range` has them.
fn slice(array: &RawArray, axis: usize, start: isize, len: isize, step: isize) -> RawArray {
    let mut shape = array.shape.clone();
    let mut strides = array.strides.clone();
    let data = array.data.wrapping_offset(start * strides[axis]);
    shape[axis] = len;
    strides[axis] *= step;
    RawArray::new(data, &shape, &strides, array.dtype.clone(), true)
}

fn reverse(array: &RawArray, axis: usize) -> RawArray {
    slice(array, axis, array.shape[axis] - 1, array.shape[axis], -1)
}

const R: OpFlags = OpFlags::READONLY;
const W: OpFlags = OpFlags::WRITEONLY;
const RW: OpFlags = OpFlags::READWRITE;

fn op(array: &RawArray, flags: OpFlags) -> IterOperand {
    IterOperand {
        array: Some(array.clone()),
        flags,
        dtype: None,
    }
}

fn op_as(array: &RawArray, flags: OpFlags, dtype: &str) -> IterOperand {
    IterOperand {
        dtype: Some(dt(dtype)),
        ..op(array, flags)
    }
}

fn missing(flags: OpFlags) -> IterOperand {
    IterOperand {
        array: None,
        flags: flags | OpFlags::ALLOCATE,
        dtype: None,
    }
}

fn build(
    ops: &[IterOperand],
    flags: IterFlags,
    order: Order,
    options: IterOptions<'_>,
) -> Result<NdIter> {
    // SAFETY: the tests keep their arrays alive.
    unsafe { NdIter::new(ops, flags, order, Casting::SameKind, options) }
}

fn iter(ops: &[IterOperand], flags: IterFlags) -> NdIter {
    build(ops, flags, Order::Keep, IterOptions::default()).unwrap()
}

fn with_buffer(buffer_size: usize) -> IterOptions<'static> {
    IterOptions {
        buffer_size,
        ..IterOptions::default()
    }
}

fn message<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => "no error".to_owned(),
        Err(error) => error.message().to_owned(),
    }
}

/// Calls `f` at every position until the end.
fn walk<T>(iter: &mut NdIter, mut f: impl FnMut(&NdIter) -> T) -> Vec<T> {
    let mut out = Vec::new();
    let (start, end) = iter.iter_index_range();
    if start == end {
        return out;
    }
    loop {
        out.push(f(iter));
        if !iter.iternext().unwrap() {
            return out;
        }
    }
}

/// What the inner loop sees of an operand.
fn chunk(iter: &NdIter, i: usize) -> Vec<f64> {
    let (n, stride) = if iter.has_external_loop() {
        (iter.inner_size(), iter.inner_strides()[i])
    } else {
        (1, 0)
    };
    let dtype = iter.dtypes()[i].clone();
    read(&RawArray::new(
        iter.data_ptrs()[i],
        &[n],
        &[stride],
        dtype,
        false,
    ))
}

fn chunks(iter: &mut NdIter) -> Vec<Vec<f64>> {
    walk(iter, |iter| chunk(iter, 0))
}

fn sizes(iter: &mut NdIter) -> Vec<isize> {
    walk(iter, NdIter::inner_size)
}

/// Adds the first operand to the second, which have float64 elements.
fn add(iter: &mut NdIter) {
    walk(iter, |iter| {
        let external = iter.has_external_loop();
        let n = if external { iter.inner_size() } else { 1 };
        for i in 0..n {
            let at = |operand: usize| {
                let stride = if external {
                    iter.inner_strides()[operand]
                } else {
                    0
                };
                iter.data_ptrs()[operand]
                    .wrapping_offset(i * stride)
                    .cast::<f64>()
            };
            // SAFETY: the inner loop has `n` elements.
            unsafe { *at(1) += *at(0) };
        }
    });
}

#[test]
fn order_of_iteration() {
    let a = arange(&[2, 3], "f8");
    let both = reverse(&reverse(&a, 0), 1);
    let cases = [
        (
            a.raw().clone(),
            Order::Keep,
            vec![0, 1, 2, 3, 4, 5],
            vec![6],
        ),
        (
            a.raw().clone(),
            Order::F,
            vec![0, 3, 1, 4, 2, 5],
            vec![2, 2, 2],
        ),
        (a.reversed(), Order::Keep, vec![0, 1, 2, 3, 4, 5], vec![6]),
        (
            a.reversed(),
            Order::C,
            vec![0, 3, 1, 4, 2, 5],
            vec![2, 2, 2],
        ),
        (a.reversed(), Order::Any, vec![0, 1, 2, 3, 4, 5], vec![6]),
        (reverse(&a, 0), Order::Keep, vec![0, 1, 2, 3, 4, 5], vec![6]),
        (
            reverse(&a, 0),
            Order::Any,
            vec![3, 4, 5, 0, 1, 2],
            vec![3, 3],
        ),
        (
            reverse(&a, 1),
            Order::F,
            vec![2, 5, 1, 4, 0, 3],
            vec![2, 2, 2],
        ),
        (both.clone(), Order::C, vec![5, 4, 3, 2, 1, 0], vec![6]),
        (both, Order::F, vec![5, 2, 4, 1, 3, 0], vec![2, 2, 2]),
    ];
    for (array, order, values, lens) in cases {
        let ops = [op(&array, R)];
        let mut it = build(&ops, IterFlags::NONE, order, IterOptions::default()).unwrap();
        let seen: Vec<i32> = chunks(&mut it).concat().iter().map(|&x| x as i32).collect();
        assert_eq!(seen, values, "{:?} {order:?}", array.strides);
        let mut it = build(
            &ops,
            IterFlags::EXTERNAL_LOOP,
            order,
            IterOptions::default(),
        )
        .unwrap();
        assert_eq!(sizes(&mut it), lens, "{:?} {order:?}", array.strides);
    }
    // Axes are not walked backwards if the caller says so.
    let flipped = reverse(&a, 1);
    let mut it = iter(&[op(&flipped, R)], IterFlags::DONT_NEGATE_STRIDES);
    assert_eq!(chunks(&mut it).concat(), [2., 1., 0., 5., 4., 3.]);
}

#[test]
fn tracked_indices() {
    let a = arange(&[2, 3], "f8");
    let flags = IterFlags::MULTI_INDEX | IterFlags::C_INDEX;
    let mut it = iter(&[op(&a.reversed(), R)], flags);
    let position = |it: &NdIter| {
        let multi_index = it.multi_index().unwrap();
        (
            multi_index[0],
            multi_index[1],
            it.index().unwrap(),
            chunk(it, 0)[0] as i32,
        )
    };
    let expected = [
        (0, 0, 0, 0),
        (1, 0, 2, 1),
        (2, 0, 4, 2),
        (0, 1, 1, 3),
        (1, 1, 3, 4),
        (2, 1, 5, 5),
    ];
    assert_eq!(walk(&mut it, position), expected);

    let flags = IterFlags::MULTI_INDEX | IterFlags::F_INDEX;
    let mut it = iter(&[op(&reverse(&a, 0), R)], flags);
    let expected = [
        (1, 0, 1, 0),
        (1, 1, 3, 1),
        (1, 2, 5, 2),
        (0, 0, 0, 3),
        (0, 1, 2, 4),
        (0, 2, 4, 5),
    ];
    assert_eq!(walk(&mut it, position), expected);
    assert_eq!(it.shape()[..], [2, 3]);

    // NumPy mistakes a range together with an index for an external loop, and
    // leaves the array.
    let mut it = iter(&[op(&reverse(&a, 0), R)], flags | IterFlags::RANGED);
    assert_eq!(walk(&mut it, position), expected);
    it.reset_to_iter_index_range(2, 5).unwrap();
    assert_eq!(walk(&mut it, position), expected[2..5]);
}

#[test]
fn moving_around() {
    let b = arange(&[2, 3, 4], "f8");
    let mut it = iter(&[op(&b, R)], IterFlags::MULTI_INDEX | IterFlags::RANGED);
    it.goto_multi_index(&[1, 2, 3]).unwrap();
    assert_eq!((it.iter_index(), chunk(&it, 0)[0]), (23, 23.0));
    let out_of_bounds = "Iterator GotoMultiIndex called with an out-of-bounds multi-index";
    assert_eq!(message(it.goto_multi_index(&[1, 3, 3])), out_of_bounds);
    assert_eq!(message(it.goto_multi_index(&[-1, 0, 0])), out_of_bounds);
    for index in [-1, 24] {
        assert_eq!(
            message(it.goto_iter_index(index)),
            "Iterator GotoIterIndex called with an iterindex outside the iteration range."
        );
    }
    it.reset_to_iter_index_range(3, 7).unwrap();
    let seen = walk(&mut it, |it| {
        (it.multi_index().unwrap().to_vec(), it.iter_index())
    });
    let expected = [
        (vec![0, 0, 3], 3),
        (vec![0, 1, 0], 4),
        (vec![0, 1, 1], 5),
        (vec![0, 1, 2], 6),
    ];
    assert_eq!(seen, expected);
    assert_eq!(
        message(it.goto_multi_index(&[1, 2, 3])),
        "Iterator GotoMultiIndex called with a multi-index outside the restricted iteration range"
    );
    assert_eq!(
        message(it.reset_to_iter_index_range(3, 25)),
        "Out-of-bounds range [3, 25) passed to ResetToIterIndexRange"
    );
    assert_eq!(
        message(it.reset_to_iter_index_range(5, 3)),
        "Invalid range [5, 3) passed to ResetToIterIndexRange"
    );

    let mut it = iter(&[op(&reverse(&b, 1), R)], IterFlags::C_INDEX);
    assert_eq!(
        message(it.goto_index(24)),
        "Iterator GotoIndex called with an out-of-bounds index"
    );
    it.goto_index(13).unwrap();
    assert_eq!(
        (it.iter_index(), chunk(&it, 0)[0], it.index()),
        (21, 21.0, Some(13))
    );
    it.goto_index(4).unwrap();
    assert_eq!(
        (it.iter_index(), chunk(&it, 0)[0], it.index()),
        (4, 4.0, Some(4))
    );
    let transposed = reverse(&b.transpose(&[1, 0, 2]), 2);
    let mut it = iter(&[op(&transposed, R)], IterFlags::F_INDEX);
    it.goto_index(5).unwrap();
    assert_eq!(
        (it.iter_index(), chunk(&it, 0)[0], it.index()),
        (23, 23.0, Some(5))
    );

    let mut it = iter(&[op(&b, R)], IterFlags::EXTERNAL_LOOP);
    assert_eq!(
        message(it.goto_iter_index(0)),
        "Cannot call GotoIterIndex on an iterator which has the flag EXTERNAL_LOOP"
    );
    assert_eq!(
        message(it.goto_multi_index(&[0, 0, 0])),
        "Cannot call GotoMultiIndex on an iterator without requesting a multi-index in the constructor"
    );
    assert_eq!(
        message(it.goto_index(0)),
        "Cannot call GotoIndex on an iterator without requesting a C or Fortran index in the \
         constructor"
    );
    assert_eq!(
        message(it.reset_to_iter_index_range(0, 1)),
        "Cannot call ResetToIterIndexRange on an iterator without requesting ranged iteration \
         support in the constructor"
    );
}

#[test]
fn removing_axes() {
    let b = arange(&[2, 3, 4], "f8");
    let mut it = iter(&[op(&reverse(&b, 1), R)], IterFlags::MULTI_INDEX);
    it.remove_axis(1).unwrap();
    assert_eq!((&it.shape()[..], it.iter_size()), (&[2, 4][..], 8));
    assert_eq!(
        chunks(&mut it).concat(),
        [8., 9., 10., 11., 20., 21., 22., 23.]
    );
    assert_eq!(
        message(it.remove_axis(2)),
        "axis out of bounds in iterator RemoveAxis"
    );
    it.remove_axis(1).unwrap();
    it.remove_axis(0).unwrap();
    assert_eq!((it.ndim(), it.iter_size()), (0, 1));
    assert_eq!(chunks(&mut it), [[8.0]]);

    let mut it = iter(&[op(&b, R)], IterFlags::MULTI_INDEX);
    let tracked =
        "Iterator flag EXTERNAL_LOOP cannot be used if an index or multi-index is being tracked";
    assert_eq!(message(it.enable_external_loop()), tracked);
    it.remove_multi_index().unwrap();
    it.enable_external_loop().unwrap();
    assert_eq!((sizes(&mut it), it.ndim()), (vec![24], 1));

    let remove = |flags| message(iter(&[op(&b, R)], flags).remove_axis(0));
    let multi_index = IterFlags::MULTI_INDEX;
    assert_eq!(
        remove(IterFlags::NONE),
        "Iterator RemoveAxis may only be called if a multi-index is being tracked"
    );
    assert_eq!(
        remove(multi_index | IterFlags::C_INDEX),
        "Iterator RemoveAxis may not be called on an index is being tracked"
    );
    assert_eq!(
        remove(multi_index | IterFlags::BUFFERED),
        "Iterator RemoveAxis may not be called on a buffered iterator"
    );
}

#[test]
fn iterations_that_are_too_large() {
    let element = zeros(&[], "f8");
    let n = 1 << 32;
    let a = RawArray::new(element.raw().data, &[n, 1], &[0, 0], dt("f8"), false);
    let b = RawArray::new(element.raw().data, &[1, n], &[0, 0], dt("f8"), false);
    let ops = [op(&a, R), op(&b, R)];
    let plain = build(&ops, IterFlags::NONE, Order::Keep, IterOptions::default());
    assert_eq!(message(plain), "iterator is too large");
    // With a multi-index one can still remove axes.
    let mut it = iter(&ops, IterFlags::MULTI_INDEX | IterFlags::RANGED);
    assert_eq!(it.iter_size(), -1);
    for error in [
        it.check_iterable(),
        it.iternext().map(drop),
        it.remove_multi_index(),
        it.goto_multi_index(&[0, 0]),
        it.goto_iter_index(0),
        it.reset_to_iter_index_range(0, 1),
    ] {
        assert_eq!(message(error), "iterator is too large");
    }
    it.remove_axis(0).unwrap();
    assert_eq!(it.iter_size(), n);
    it.check_iterable().unwrap();
}

#[test]
fn broadcasting() {
    let shapes = |shapes: &[&[isize]], flags: IterFlags, ops_flags: &[OpFlags], axes| {
        let arrays: Vec<Allocated> = shapes.iter().map(|shape| zeros(shape, "f8")).collect();
        let ops: Vec<IterOperand> = arrays
            .iter()
            .zip(ops_flags)
            .map(|(array, &flags)| op(array, flags))
            .collect();
        let op_axes: Option<&[Option<&[i32]>]> = axes;
        let options = IterOptions {
            op_axes,
            oa_ndim: op_axes.map(|_| 2),
            ..IterOptions::default()
        };
        message(build(&ops, flags, Order::Keep, options))
    };
    let none = IterFlags::NONE;
    assert_eq!(shapes(&[&[2, 1], &[3]], none, &[R, R], None), "no error");
    assert_eq!(
        shapes(&[&[2, 1], &[3], &[3, 3]], none, &[R, R, R], None),
        "operands could not be broadcast together with shapes (2,1) (3,) (3,3) "
    );
    let columns: &[Option<&[i32]>] = &[Some(&[0, 1]), Some(&[-1, 0])];
    assert_eq!(
        shapes(&[&[2, 3], &[3]], none, &[R, R], Some(columns)),
        "no error"
    );
    assert_eq!(
        shapes(&[&[2, 3], &[4]], none, &[R, R], Some(columns)),
        "operands could not be broadcast together with remapped shapes [original->remapped]: \
         (2,3)->(2,3) (4,)->(4) "
    );
    assert_eq!(
        shapes(&[&[2, 3], &[2, 1]], none, &[R, RW], None),
        "output operand requires a reduction along dimension 0, but the reduction is not enabled. \
         The dimension size of 1 does not match the expected output shape."
    );
    assert_eq!(
        shapes(&[&[2, 3], &[2, 1]], IterFlags::REDUCE_OK, &[R, W], None),
        "output operand requires a reduction, but is flagged as write-only, not read-write"
    );
    let no_broadcast = R | OpFlags::NO_BROADCAST;
    assert_eq!(
        shapes(&[&[2, 3], &[2, 1]], none, &[R, no_broadcast], None),
        "non-broadcastable operand with shape (2,1) doesn't match the broadcast shape (2,3)"
    );
    let swapped: &[Option<&[i32]>] = &[Some(&[0, 1]), Some(&[1, 0])];
    assert_eq!(
        shapes(&[&[3, 2], &[1, 3]], none, &[R, no_broadcast], Some(swapped)),
        "non-broadcastable operand with shape (1,3) [remapped to (1,3)] doesn't match the \
         broadcast shape (3,2)"
    );
    assert_eq!(
        shapes(
            &[&[2, 3], &[2, 3]],
            none,
            &[R, R],
            Some(&[Some(&[0, 1]), Some(&[0, 2])])
        ),
        "Iterator input op_axes[1][0] (==2) is not a valid axis of op[1], which has 2 dimensions "
    );
    assert_eq!(
        shapes(
            &[&[2, 3], &[2, 3]],
            none,
            &[R, R],
            Some(&[Some(&[0, 0]), Some(&[0, 1])])
        ),
        "The 'op_axes' provided to the iterator constructor for operand 0 contained duplicate \
         value 0"
    );
    assert_eq!(
        shapes(&[&[0, 3]], none, &[R], None),
        "Iteration of zero-sized operands is not enabled"
    );
    let reduced: &[Option<&[i32]>] = &[Some(&[0, 1]), Some(&[0, reduction_axis(-1)])];
    let reduce = IterFlags::REDUCE_OK;
    assert_eq!(
        shapes(&[&[2, 3], &[2]], reduce, &[R, RW], Some(reduced)),
        "no error"
    );
    let reduced: &[Option<&[i32]>] = &[Some(&[0, 1]), Some(&[0, reduction_axis(1)])];
    assert_eq!(
        shapes(&[&[2, 3], &[2, 3]], reduce, &[R, RW], Some(reduced)),
        "operand was set up as a reduction along axis 1, but the length of the axis is 3 (it has to \
         be 1)"
    );
}

#[test]
fn shape_of_the_iterator() {
    let a = arange(&[2, 3], "f8");
    let v = arange(&[3], "f8");
    let axes: &[Option<&[i32]>] = &[Some(&[0, 1]), Some(&[-1, 0])];
    let with_shape = |itershape| {
        let options = IterOptions {
            op_axes: Some(axes),
            itershape: Some(itershape),
            oa_ndim: Some(2),
            ..IterOptions::default()
        };
        build(
            &[op(&a, R), op(&v, R)],
            IterFlags::MULTI_INDEX,
            Order::Keep,
            options,
        )
    };
    assert_eq!(with_shape(&[-1, 3]).unwrap().shape()[..], [2, 3]);
    assert_eq!(
        message(with_shape(&[4, 3])),
        "operands could not be broadcast together with remapped shapes [original->remapped]: \
         (2,3)->(2,3) (3,)->(3)  and requested shape (4,3)"
    );
    let options = IterOptions {
        oa_ndim: Some(2),
        ..IterOptions::default()
    };
    assert_eq!(
        message(build(&[op(&a, R)], IterFlags::NONE, Order::Keep, options)),
        "If 'oa_ndim' is zero or greater in the iterator constructor, then op_axes cannot be NULL"
    );
}

#[test]
fn allocation() {
    let b = arange(&[2, 3, 4], "f8");
    let layout = |array: &RawArray, order, axes: Option<&[i32]>| {
        let op_axes = [None, axes];
        let options = IterOptions {
            op_axes: axes.map(|_| &op_axes[..]),
            oa_ndim: axes.map(<[i32]>::len),
            ..IterOptions::default()
        };
        let ops = [op(array, R), missing(RW)];
        let it = build(&ops, IterFlags::REDUCE_OK, order, options)?;
        assert_eq!(it.operand_kind(1), OperandKind::Allocated);
        let out = it.operand(1).unwrap();
        Ok((out.shape.to_vec(), out.strides.to_vec()))
    };
    let t = b.transpose(&[2, 0, 1]);
    let ok = |result: Result<(Vec<isize>, Vec<isize>)>| result.unwrap();
    assert_eq!(
        ok(layout(&t, Order::Keep, None)),
        (vec![4, 2, 3], vec![8, 96, 32])
    );
    assert_eq!(
        ok(layout(&t, Order::C, None)),
        (vec![4, 2, 3], vec![48, 24, 8])
    );
    assert_eq!(
        ok(layout(&t, Order::F, None)),
        (vec![4, 2, 3], vec![8, 32, 64])
    );
    // New arrays do not take over negative strides.
    let flipped = reverse(&reverse(&b, 0), 2);
    assert_eq!(
        ok(layout(&flipped, Order::Keep, None)),
        (vec![2, 3, 4], vec![96, 32, 8])
    );
    let axes = |axes: &[i32]| layout(&b, Order::Keep, Some(axes));
    assert_eq!(ok(axes(&[1, 0, 2])), (vec![3, 2, 4], vec![32, 96, 8]));
    assert_eq!(ok(axes(&[0, -1, 1])), (vec![2, 4], vec![32, 8]));
    // np.add.reduce(..., keepdims=True)
    assert_eq!(
        ok(axes(&[0, reduction_axis(1), 2])),
        (vec![2, 1, 4], vec![32, 32, 8])
    );
    assert_eq!(
        message(axes(&[1, 2, 3])),
        "automatically allocated output array specified with an inconsistent axis mapping; the axis \
         mapping cannot include dimension 3 which is too large for the iterator dimension of 3."
    );
    assert_eq!(
        message(axes(&[0, 2, -1])),
        "automatically allocated output array specified with an inconsistent axis mapping; the axis \
         mapping is missing an entry for dimension 1."
    );
}

#[test]
fn handing_over_memory() {
    let a = arange(&[3], "f8");
    let mut it = iter(&[op(&a, R), missing(RW)], IterFlags::EXTERNAL_LOOP);
    let new = it.operand(1).unwrap();
    // SAFETY: both arrays are alive.
    unsafe { assign_array(new, &zeros(&[], "f8"), None, Casting::Safe).unwrap() };
    let mut copy = it.try_clone().unwrap();
    assert!(it.take_allocated(0).is_none());
    assert!(it.take_allocated(1).is_none(), "the copy shares it");
    add(&mut copy);
    copy.close().unwrap();
    let out = it.take_allocated(1).unwrap();
    assert!(it.take_allocated(1).is_none());
    // The iterator goes on using the array.
    add(&mut it);
    it.close().unwrap();
    assert_eq!(read(&out), [0., 2., 4.]);
}

#[test]
fn common_dtypes() {
    let dtypes = |ops: &[IterOperand], flags| -> Vec<String> {
        iter(ops, flags)
            .dtypes()
            .iter()
            .map(DType::typestr)
            .collect()
    };
    let copy = R | OpFlags::COPY;
    let common = IterFlags::COMMON_DTYPE;
    let (f8, f4, i2) = (
        arange(&[2, 3], "f8"),
        arange(&[2, 3], "f4"),
        arange(&[2, 3], "i2"),
    );
    let i4 = arange(&[2, 3], "i4");
    assert_eq!(
        dtypes(&[op(&f8, copy), op(&i4, copy)], common),
        ["<f8", "<f8"]
    );
    let scalar = arange(&[], "i8");
    assert_eq!(
        dtypes(&[op(&f4, copy), op(&scalar, copy)], common),
        ["<f8", "<f8"]
    );
    let row = arange(&[3], "i8");
    let ops = [op(&f4, copy), op(&row, copy), missing(W)];
    assert_eq!(dtypes(&ops, IterFlags::NONE), ["<f4", "<i8", "<f8"]);
    // Only inputs decide about the dtype of missing operands.
    let ops = [op(&i2, R), op(&f4, W), missing(W)];
    assert_eq!(dtypes(&ops, IterFlags::NONE), ["<i2", "<f4", "<i2"]);
    // Operands with the same dtype keep it as it is, but for the byte order.
    let swapped = zeros(&[2, 3], ">f8");
    let ops = [op(&swapped, copy), op(&swapped, copy)];
    assert_eq!(dtypes(&ops[..1], common), [">f8"]);
    assert_eq!(dtypes(&ops, common), ["<f8", "<f8"]);
    let field = |offset| Field {
        name: "a".into(),
        title: None,
        title_key: TitleKey::None,
        offset,
        dtype: dt(">i2"),
    };
    let with_gap = || DType::structured_at(vec![field(2)], 8, 1, false);
    let [a, b] = [with_gap(), with_gap()]
        .map(|dtype| Allocated::zeros(&[2, 3], dtype, Order::C).unwrap())
        .map(|array| (op(&array, copy), array));
    let size = |ops: [&IterOperand; 2]| iter(&ops.map(Clone::clone), common).dtypes()[0].itemsize();
    assert_eq!(size([&a.0, &a.0]), 8);
    assert_eq!(size([&a.0, &b.0]), 2);
    // The size of a string is found out.
    let text = zeros(&[2, 3], "S3");
    assert_eq!(dtypes(&[op_as(&text, copy, "U")], IterFlags::NONE), ["<U3"]);
}

#[test]
fn casting_rules() {
    let check = |from: &str, to: &str, flags: OpFlags, casting| {
        let array = arange(&[3], from);
        let ops = [op_as(&array, flags, to)];
        let buffered = IterFlags::BUFFERED;
        // SAFETY: the array lives until the end.
        message(unsafe {
            NdIter::new(&ops, buffered, Order::Keep, casting, IterOptions::default())
        })
    };
    assert_eq!(
        check("f8", "f4", R, Casting::Safe),
        "Iterator operand 0 dtype could not be cast from dtype('float64') to dtype('float32') \
         according to the rule 'safe'"
    );
    assert_eq!(
        check("f4", "f8", RW, Casting::Safe),
        "Iterator requested dtype could not be cast from dtype('float64') to dtype('float32'), the \
         operand 0 dtype, according to the rule 'safe'"
    );
    assert_eq!(
        check(">f8", "f8", R, Casting::No),
        "Iterator operand 0 dtype could not be cast from dtype('>f8') to dtype('float64') according \
         to the rule 'no'"
    );
    assert_eq!(check(">f8", "f8", R, Casting::Equiv), "no error");
    let f4 = arange(&[3], "f4");
    assert_eq!(
        message(build(
            &[op_as(&f4, R, "f8")],
            IterFlags::NONE,
            Order::Keep,
            IterOptions::default()
        )),
        "Iterator operand required copying or buffering, but neither copying nor buffering was \
         enabled"
    );
}

#[test]
fn flags_are_checked() {
    let b = arange(&[2, 3, 4], "f8");
    let global = |flags| {
        message(build(
            &[op(&b, R)],
            flags,
            Order::Keep,
            IterOptions::default(),
        ))
    };
    let tracked =
        "Iterator flag EXTERNAL_LOOP cannot be used if an index or multi-index is being tracked";
    let external = IterFlags::EXTERNAL_LOOP;
    assert_eq!(
        global(IterFlags::C_INDEX | IterFlags::F_INDEX),
        "Iterator flags C_INDEX and F_INDEX cannot both be specified"
    );
    assert_eq!(global(external | IterFlags::MULTI_INDEX), tracked);
    assert_eq!(global(external | IterFlags::F_INDEX), tracked);
    assert_eq!(
        global(external | IterFlags::RANGED),
        "Iterator flag RANGED cannot be used with the flag EXTERNAL_LOOP unless BUFFERED is also \
         enabled"
    );
    assert_eq!(
        global(IterFlags(OpFlags::READONLY.0)),
        "A per-operand flag was passed as a global flag to the iterator constructor"
    );

    let none = IterFlags::NONE;
    let single = |op| message(build(&[op], none, Order::Keep, IterOptions::default()));
    let present = |flags| single(op(&b, flags));
    assert_eq!(
        present(OpFlags(IterFlags::RANGED.0)),
        "A global iterator flag was passed as a per-operand flag to the iterator constructor"
    );
    assert_eq!(
        present(OpFlags::NONE),
        "None of the iterator flags READWRITE, READONLY, or WRITEONLY were specified for an operand"
    );
    assert_eq!(
        present(R | RW),
        "Only one of the iterator flags READWRITE, READONLY, and WRITEONLY may be specified for an \
         operand"
    );
    assert_eq!(
        present(RW | OpFlags::COPY),
        "If an iterator operand is writeable, must use the flag UPDATEIFCOPY instead of COPY"
    );
    assert_eq!(
        present(R | OpFlags::WRITEMASKED),
        "The iterator flag WRITEMASKED may only be used with READWRITE or WRITEONLY"
    );
    assert_eq!(
        present(RW | OpFlags::WRITEMASKED | OpFlags::ARRAYMASK),
        "The iterator flag WRITEMASKED may not be used together with ARRAYMASK"
    );
    assert_eq!(
        present(RW | OpFlags::WRITEMASKED),
        "An iterator operand was flagged as WRITEMASKED, but no ARRAYMASK operand was given to \
         supply the mask"
    );
    assert_eq!(
        present(R | OpFlags::ARRAYMASK),
        "An iterator operand was flagged as the ARRAYMASK, but no WRITEMASKED operands were given to \
         use the mask"
    );
    assert_eq!(
        present(R | OpFlags::VIRTUAL),
        "The iterator flag VIRTUAL should be be used together with READWRITE"
    );
    assert_eq!(
        present(RW | OpFlags::VIRTUAL),
        "Iterator operand flag VIRTUAL was specified, but the operand was not NULL"
    );
    assert_eq!(
        single(missing(R)),
        "Automatic allocation was requested for an iterator operand, but it wasn't flagged for \
         writing"
    );
    assert_eq!(
        single(IterOperand {
            flags: RW,
            ..missing(RW)
        }),
        "Iterator operand was NULL, but neither the ALLOCATE nor the VIRTUAL flag was specified"
    );
    assert_eq!(
        message(build(
            &[op(&b, R), missing(RW)],
            IterFlags::BUFFERED,
            Order::Keep,
            IterOptions::default()
        )),
        "Automatic allocation was requested for an iterator operand, and it was flagged as readable, \
         but buffering  without delayed allocation was enabled"
    );
    // A null pointer stands for `None`.
    let mut element = std::ptr::null_mut::<u8>();
    let objects = RawArray::new((&raw mut element).cast(), &[1], &[8], dt("O"), false);
    assert_eq!(
        single(op(&objects, R)),
        "Iterator operand or requested dtype holds references, but the NPY_ITER_REFS_OK flag was not \
         enabled"
    );
    let mut constant = b.raw().clone();
    constant
        .flags
        .set(crate::flags::ArrayFlags::WRITEABLE, false);
    assert_eq!(
        single(op(&constant, RW)),
        "operand array with iterator write flag set is read-only"
    );
    assert_eq!(single(op(&constant, R)), "no error");
}

#[test]
fn names_of_flags() {
    assert_eq!(
        IterFlags::from_name("grow_inner").unwrap(),
        IterFlags::GROWINNER
    );
    assert_eq!(OpFlags::from_name("nbo").unwrap(), OpFlags::NBO);
    assert_eq!(
        message(IterFlags::from_name("nbo")),
        "Unexpected iterator global flag \"nbo\""
    );
    assert_eq!(
        message(OpFlags::from_name("x")),
        "Unexpected per-op iterator flag \"x\""
    );
}

#[test]
fn overlapping_operands() {
    let x = arange(&[10], "i8");
    let (from, to) = (slice(&x, 0, 0, 9, 1), slice(&x, 0, 1, 9, 1));
    let flags = IterFlags::COPY_IF_OVERLAP;
    let mut it = iter(&[op(&from, R), op(&to, W)], flags);
    let copied = OperandKind::Copied { write_back: true };
    assert_eq!(
        (it.operand_kind(0), it.operand_kind(1)),
        (OperandKind::Original, copied)
    );
    walk(&mut it, |it| {
        let ptrs = it.data_ptrs();
        // SAFETY: the operands are int64.
        unsafe { *ptrs[1].cast::<i64>() = *ptrs[0].cast::<i64>() + 1 };
    });
    assert!(it.has_write_back(1) && !it.has_write_back(0));
    it.close().unwrap();
    assert_eq!(read(&x), [0., 1., 2., 3., 4., 5., 6., 7., 8., 9.]);

    // Whoever takes the copy has to write it back.
    let mut it = iter(&[op(&from, R), op(&to, W)], flags);
    let copy = it.take_allocated(1).unwrap();
    walk(&mut it, |it| {
        // SAFETY: the operand is int64.
        unsafe { *it.data_ptrs()[1].cast::<i64>() = 7 };
    });
    assert!(it.has_write_back(1));
    it.close().unwrap();
    assert_eq!(read(copy.raw()), [7.; 9]);
    assert_eq!(read(&x), [0., 1., 2., 3., 4., 5., 6., 7., 8., 9.]);

    // The same elements are fine if the caller promises to go through them in order.
    let elementwise = OpFlags::OVERLAP_ASSUME_ELEMENTWISE;
    let it = iter(&[op(&x, R | elementwise), op(&x, W | elementwise)], flags);
    assert_eq!(it.operand_kind(1), OperandKind::Original);
    let it = iter(&[op(&x, R), op(&x, W)], flags);
    assert_eq!(it.operand_kind(1), copied);

    let ops = [op(&x, R), op(&x, W), op(&x, W)];
    let options = IterOptions {
        objects: Some(&[1, 1, 1]),
        ..IterOptions::default()
    };
    assert_eq!(
        message(build(&ops, flags, Order::Keep, options)),
        "WRITEBACKIFCOPY base is read-only"
    );
}

#[test]
fn temporary_copies() {
    let x = zeros(&[3], "f4");
    let new = || {
        iter(
            &[op_as(&x, RW | OpFlags::UPDATEIFCOPY, "f8")],
            IterFlags::NONE,
        )
    };
    let write = |it: &NdIter, value: f64| {
        // SAFETY: the operand is a copy with float64 elements.
        unsafe { *it.data_ptrs()[0].cast::<f64>() = value }
    };
    let it = new();
    let copy = it.try_clone().unwrap();
    write(&it, 5.0);
    assert_eq!(read(&x), [0., 0., 0.]);
    it.close().unwrap();
    assert_eq!(read(&x), [5., 0., 0.]);
    // It is written back only once.
    write(&copy, 6.0);
    copy.close().unwrap();
    assert_eq!(read(&x), [5., 0., 0.]);
    // Without `close` the caller has run into an error.
    let it = new();
    write(&it, 7.0);
    drop(it);
    assert_eq!(read(&x), [5., 0., 0.]);
}

#[test]
fn views_and_strides() {
    let b = arange(&[2, 3, 4], "f8");
    let row = arange(&[4], "f8");
    let it = iter(
        &[op(&reverse(&b, 1), R), op(&row, RW)],
        IterFlags::MULTI_INDEX | IterFlags::REDUCE_OK,
    );
    let view = it.iter_view(0).unwrap();
    assert_eq!(
        (&view.shape[..], &view.strides[..]),
        (&[2, 3, 4][..], &[96, 32, 8][..])
    );
    assert!(view.data == b.raw().data && !view.is_writeable());
    let view = it.iter_view(1).unwrap();
    assert_eq!(
        (&view.shape[..], &view.strides[..]),
        (&[2, 3, 4][..], &[0, 0, 8][..])
    );
    assert!(view.is_writeable());
    assert_eq!(
        message(it.iter_view(2)),
        "index provided for an iterator view was out of bounds"
    );
    let buffered = iter(&[op(&b, R)], IterFlags::BUFFERED);
    assert_eq!(
        message(buffered.iter_view(0)),
        "cannot provide an iterator view when buffering is enabled"
    );

    assert_eq!(it.axis_strides(0).unwrap(), [96, 0]);
    assert_eq!(it.axis_strides(1).unwrap(), [32, 0]);
    assert_eq!(it.axis_strides(2).unwrap(), [8, 8]);
    assert_eq!(
        message(it.axis_strides(3)),
        "axis out of bounds in iterator GetStrideAxisArray"
    );
    assert_eq!(
        message(it.create_compatible_strides(2)),
        "Iterator CreateCompatibleStrides may only be called if DONT_NEGATE_STRIDES was used to \
         prevent reverse iteration of an axis"
    );
    let it = iter(&[op(&b.transpose(&[1, 2, 0]), R)], IterFlags::MULTI_INDEX);
    assert_eq!(it.create_compatible_strides(2).unwrap()[..], [8, 2, 24]);
}

#[test]
fn other_arrays_of_the_same_shape() {
    let (a, b) = (arange(&[2, 3], "i2"), arange(&[2, 3], "i4"));
    let other = zeros(&[2, 3], "i4");
    let from = reverse(&a, 1);
    for flags in [
        IterFlags::EXTERNAL_LOOP,
        IterFlags::EXTERNAL_LOOP | IterFlags::BUFFERED,
    ] {
        let ops = [op(&from, R), op(&reverse(&b, 1), RW)];
        let mut it = iter(&ops, flags);
        let pointers = [from.data, reverse(&other, 1).data];
        // SAFETY: `other` has the shape, strides and dtype of `b`.
        unsafe { it.reset_base_pointers(&pointers).unwrap() };
        assert_eq!(walk(&mut it, |it| chunk(it, 1)).concat(), [0.; 6]);
        it.reset().unwrap();
        assert_eq!(it.initial_data_ptrs(), [a.raw().data, other.raw().data]);
    }
}

#[test]
fn nested_loops() {
    let b = arange(&[2, 3, 4], "f8");
    let nested = |ops: &[IterOperand], levels: &[&[isize]], flags| {
        let mut axes = NestedAxes::new(levels.len())?;
        for level in levels {
            axes.push_level(level)?;
        }
        let options = IterOptions::default();
        // SAFETY: the arrays live until the end.
        let (iters, result) =
            unsafe { nested_iters(ops, &axes, flags, Order::Keep, Casting::SameKind, options) };
        result.map(|()| iters)
    };
    /// Runs the innermost loops and returns what they see of an operand.
    fn run(iters: &mut [NdIter], operand: usize) -> Vec<Vec<f64>> {
        let Some((outer, inner)) = iters.split_first_mut() else {
            return Vec::new();
        };
        if inner.is_empty() {
            return walk(outer, |it| chunk(it, operand));
        }
        let mut out = Vec::new();
        loop {
            out.extend(run(inner, operand));
            if !outer.iternext().unwrap() {
                return out;
            }
            let mut ptrs = outer.data_ptrs().to_vec();
            for it in inner.iter_mut() {
                // SAFETY: the pointers are to elements of the same operands.
                unsafe { it.reset_base_pointers(&ptrs).unwrap() };
                ptrs = it.data_ptrs().to_vec();
            }
        }
    }
    let external = IterFlags::EXTERNAL_LOOP;
    let rows = [
        [0., 1., 2., 3.],
        [12., 13., 14., 15.],
        [4., 5., 6., 7.],
        [16., 17., 18., 19.],
        [8., 9., 10., 11.],
        [20., 21., 22., 23.],
    ];
    let mut iters = nested(&[op(&b, R)], &[&[1], &[0], &[2]], external).unwrap();
    assert_eq!(run(&mut iters, 0), rows);
    let small = arange(&[2, 3, 4], "i2");
    let buffered = external | IterFlags::BUFFERED;
    let mut iters = nested(&[op_as(&small, R, "f8")], &[&[1], &[0], &[2]], buffered).unwrap();
    assert_eq!(run(&mut iters, 0), rows);

    let mut iters = nested(
        &[op(&b, R), missing(RW)],
        &[&[1], &[2, 0]],
        external | IterFlags::REDUCE_OK,
    )
    .unwrap();
    let out = iters[0].take_allocated(1).unwrap();
    assert_eq!((&out.shape[..], &out.strides[..]), (&[3][..], &[8][..]));
    assert_eq!(iters[1].iter_size(), 8);
    assert_eq!(run(&mut iters, 0), rows);

    // Every iterator has its own element that stands in for those that do not exist.
    let empty = zeros(&[0, 3], "f8");
    let flags = IterFlags::ZEROSIZE_OK | IterFlags::BUFFERED | IterFlags::DELAY_BUFALLOC;
    let mut iters = nested(&[op(&empty, R)], &[&[0], &[1]], flags).unwrap();
    assert_eq!((iters[0].iter_size(), iters[1].iter_size()), (0, 3));
    assert!(!iters[1].has_delayed_buffers());
    drop(iters.remove(0));
    assert_eq!(chunks(&mut iters[0]).concat(), [0.0; 3]);

    let ops = [op(&b, R)];
    let error = |levels: &[&[isize]]| message(nested(&ops, levels, IterFlags::NONE));
    assert_eq!(
        error(&[&[0]]),
        "axes must have at least 2 entries for nested iteration"
    );
    assert_eq!(error(&[&[0], &[0]]), "An axis is used more than once");
    assert_eq!(error(&[&[0], &[-1]]), "An axis is out of bounds");
    assert_eq!(error(&[&[0], &[64]]), "An axis is out of bounds");
    assert_eq!(error(&[&[0; 65], &[1]]), "Too many axes given");
}

/// If an axis without elements is not iterated over, there is nothing the pointers
/// could point to. NumPy's lead nowhere then.
#[test]
fn operands_without_elements() {
    let empty = zeros(&[0, 2], "i2");
    let op_axes: [Option<&[i32]>; 1] = [Some(&[1])];
    let options = IterOptions {
        op_axes: Some(&op_axes),
        oa_ndim: Some(1),
        ..IterOptions::default()
    };
    let ops = [op_as(&empty, R, "f8")];
    let flags = IterFlags::ZEROSIZE_OK | IterFlags::BUFFERED;
    let mut it = build(&ops, flags, Order::Keep, options).unwrap();
    assert_eq!(chunks(&mut it), [[0.0], [0.0]]);
    let mut it = iter(
        &[op(&empty, R)],
        IterFlags::ZEROSIZE_OK | IterFlags::MULTI_INDEX,
    );
    it.remove_axis(0).unwrap();
    assert_eq!(chunks(&mut it), [[0.0], [0.0]]);
    let view = it.iter_view(0).unwrap();
    assert!(it.is_stand_in(0));
    assert_eq!((&view.shape[..], &view.strides[..]), (&[2][..], &[0][..]));
}

/// Arrays get the axes of subarrays in addition to their own.
#[test]
fn subarrays() {
    let a = arange(&[4], "f8");
    let dtype = |base: &str, shape: &[isize]| Some(DType::subarray(dt(base), shape).unwrap());
    let output = |ndim: usize| {
        let shape: Vec<isize> = (0..ndim)
            .map(|axis| if axis == 0 { 4 } else { 1 })
            .collect();
        let strides: Vec<isize> = a.strides.iter().copied().cycle().take(ndim).collect();
        let a = RawArray::new(a.data, &shape, &strides, dt("f8"), true);
        let new = IterOperand {
            dtype: dtype("f8", &[2, 3]),
            ..missing(W)
        };
        let ops = [op(&a, R), new];
        let it = build(&ops, IterFlags::NONE, Order::Keep, IterOptions::default())?;
        assert_eq!(it.dtypes()[1].itemsize(), 48);
        Ok(it.operand(1).unwrap().clone())
    };
    let new = output(1).unwrap();
    assert_eq!(new.shape.as_slice(), [4, 2, 3]);
    assert_eq!(new.strides.as_slice(), [48, 24, 8]);
    assert_eq!(new.dtype.typestr(), "<f8");
    assert_eq!(output(62).unwrap().ndim(), 64);
    let message = message(output(63));
    assert_eq!(message, "number of dimensions must be within [0, 64]");

    // What is in such a copy goes back in C order, whatever its shape.
    let write_back = |shape: &[isize], new: &[isize]| {
        let target = zeros(&[4], "f8");
        let ops = [IterOperand {
            dtype: dtype("f4", shape),
            ..op(&target, W | OpFlags::UPDATEIFCOPY)
        }];
        let (flags, options) = (IterFlags::NONE, IterOptions::default());
        // SAFETY: the array is alive.
        let it = unsafe { NdIter::new(&ops, flags, Order::Keep, Casting::Unsafe, options)? };
        assert_eq!(it.operand(0).unwrap().shape.as_slice(), new);
        let values = arange(new, "i4");
        // SAFETY: both arrays are alive.
        unsafe { assign_array(it.operand(0).unwrap(), &values, None, Casting::Unsafe).unwrap() };
        it.close()?;
        Ok(read(&target))
    };
    assert_eq!(write_back(&[1, 1], &[4, 1, 1]).unwrap(), [0., 1., 2., 3.]);
    assert_eq!(
        self::message(write_back(&[2], &[4, 2])),
        "cannot copy from array of size 8 into an array of size 4"
    );
}

/// Each array of strings has a dtype of its own, which owns the memory for them.
#[test]
fn dtypes_that_own_memory() {
    let strings = zeros(&[2], "T");
    let bytes = zeros(&[2], "S3");
    let scalar = zeros(&[], "S3");
    let request = |array: Option<&RawArray>, flags| IterOperand {
        array: array.cloned(),
        flags,
        dtype: Some(strings.dtype.clone()),
    };
    let ops = [
        request(Some(&strings), R),
        request(None, W | OpFlags::ALLOCATE),
        request(Some(&bytes), R | OpFlags::COPY),
        request(Some(&scalar), R),
        request(Some(&bytes), R),
    ];
    let flags = IterFlags::REFS_OK | IterFlags::BUFFERED;
    let options = IterOptions::default();
    // SAFETY: the arrays live until the end.
    let it = unsafe { NdIter::new(&ops, flags, Order::Keep, Casting::Unsafe, options).unwrap() };
    for (i, is_new) in [(0, false), (1, true), (2, true), (3, true), (4, false)] {
        let dtype = &it.dtypes()[i];
        assert_eq!(dtype.ptr_eq(&strings.dtype), !is_new, "{i}");
        // The last operand is converted in buffers.
        let operand = it.operand(i).unwrap();
        assert_eq!(dtype.ptr_eq(&operand.dtype), i != 4, "{i}");
    }
}

/// Strings of any length live outside of the elements, which have to be cleared.
#[test]
fn elements_that_own_memory() {
    let texts = [
        "a",
        "a text that is too long for the element itself",
        "",
        "x",
    ];
    let width = 48;
    let bytes = zeros(&[4], "S48");
    for (i, text) in texts.iter().enumerate() {
        // SAFETY: each element has room for `width` bytes.
        unsafe {
            let to = bytes.raw().data.add(i * width);
            to.copy_from_nonoverlapping(text.as_ptr(), text.len());
        }
    }
    let strings = zeros(&[4], "T");
    // SAFETY: both arrays are alive.
    unsafe { assign_array(&strings, &bytes, None, Casting::Unsafe).unwrap() };
    let out = zeros(&[4], "S48");
    let flags = IterFlags::BUFFERED | IterFlags::REFS_OK | IterFlags::EXTERNAL_LOOP;
    for buffer_size in [1, 3, 4] {
        // Goes from the buffers of the first operand to those of the second.
        let ops = [op_as(&bytes, R, "T"), op_as(&out, W, "T"), op(&strings, R)];
        // SAFETY: the arrays live until the end.
        let mut it = unsafe {
            let options = with_buffer(buffer_size);
            NdIter::new(&ops, flags, Order::Keep, Casting::Unsafe, options).unwrap()
        };
        let mut copy = it.try_clone().unwrap();
        for it in [&mut it, &mut copy] {
            walk(it, |it| {
                let view = |i: usize| {
                    let (n, stride) = (it.inner_size(), it.inner_strides()[i]);
                    RawArray::new(
                        it.data_ptrs()[i],
                        &[n],
                        &[stride],
                        it.dtypes()[i].clone(),
                        true,
                    )
                };
                // SAFETY: the inner loop has as many elements.
                unsafe { assign_array(&view(1), &view(0), None, Casting::Unsafe).unwrap() };
            });
        }
        // One is closed, the other one dropped in the middle.
        it.close().unwrap();
        copy.reset().unwrap();
        drop(copy);
        // SAFETY: the arrays have the same size.
        let equal = unsafe {
            std::slice::from_raw_parts(out.raw().data, 4 * width)
                == std::slice::from_raw_parts(bytes.raw().data, 4 * width)
        };
        assert!(equal, "{buffer_size}");
    }
}

/// The strings of an operand that is written back stay in the buffers.
#[test]
fn strings_that_are_left_in_buffers() {
    let flags = IterFlags::BUFFERED | IterFlags::REFS_OK;
    for (access, expected) in [(RW, [1., 1.]), (R, [0., 0.])] {
        let digits = arange(&[2], "S1");
        // SAFETY: the array lives until the end.
        let mut it = unsafe {
            let ops = [op_as(&digits, access, "T")];
            let options = with_buffer(0);
            NdIter::new(&ops, flags, Order::Keep, Casting::Unsafe, options).unwrap()
        };
        let dtype = it.dtypes()[0].clone();
        let buffer = RawArray::contiguous(it.data_ptrs()[0], &[2], dtype, true);
        walk(&mut it, |_| ());
        let is_left = zeros(&[2], "?");
        // SAFETY: the iterator still has its buffer.
        unsafe { assign_array(&is_left, &buffer, None, Casting::Unsafe).unwrap() };
        assert_eq!(read(&is_left), expected);
    }
}

/// glibc hands out larger blocks a lot slower.
#[test]
fn size_of_the_state() {
    assert!(size_of::<state::State>() <= 1032);
}

#[test]
fn description() {
    let a = arange(&[2, 3], "i4");
    let out = zeros(&[2, 1], "f8");
    let flags = IterFlags::BUFFERED | IterFlags::EXTERNAL_LOOP | IterFlags::REDUCE_OK;
    let it = iter(&[op_as(&a, R, "f8"), op(&out, RW)], flags);
    let text = it.debug_string();
    let is_address = |line: &&str| {
        let names = [
            "Address", "SizeOf", "Ptrs", "ptrs", "Operands", "Transfer", "Buffers", "0x",
        ];
        !names.iter().any(|name| line.contains(name))
    };
    let lines: Vec<&str> = text.lines().filter(is_address).collect();
    let expected = "
------ BEGIN ITERATOR DUMP ------
| ItFlags: EXLOOP BUFFER REDUCE 
| NDim: 2
| NOp: 2
| IterSize: 6
| IterStart: 0
| IterEnd: 6
| IterIndex: 0
|
| Perm: 0 1 
| DTypes: dtype('float64') dtype('float64') 
| BaseOffsets: 0 0 
| Operand DTypes: dtype('int32') dtype('float64') 
| OpItFlags:
|   Flags[0]: READ CAST BUF_SINGLESTRIDE 
|   Flags[1]: READ WRITE BUFNEVER REDUCE BUF_SINGLESTRIDE 
|
| BufferData:
|   BufferSize: 6
|   Size: 3
|   BufIterEnd: 3
|   BUFFER CoreSize: 3
|   REDUCE Pos: 0
|   REDUCE OuterSize: 2
|   REDUCE OuterDim: 1
|   Strides: 8 0 
|   Fixed Strides: 8 0 
|   REDUCE Outer Strides: 24 8 
|
| AxisData[0]:
|   Shape: 3
|   Index: 0
|   Strides: 4 0 
| AxisData[1]:
|   Shape: 2
|   Index: 0
|   Strides: 12 8 
------- END ITERATOR DUMP -------";
    assert_eq!(lines.join("\n"), expected);
}
