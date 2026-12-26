//! What the recorded cases cannot show: arguments of the Rust functions, views that share
//! memory, and small inputs that reach every kernel.

use rustynumpy_core::create::{arange, zeros};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::index::funcs::*;
use rustynumpy_core::ufunc::table;
use rustynumpy_core::{ArrayFlags, Index, NdArray, s};

fn numbers(n: i64) -> NdArray {
    arange(0, n, 1).unwrap()
}

fn list(a: &NdArray) -> Vec<i64> {
    a.astype(DType::I64).unwrap().ravel().unwrap().to_vec::<i64>().unwrap()
}

#[test]
fn diagonals_share_memory() {
    let a = numbers(12).reshape((3, 4)).unwrap();
    let view = a.diagonal_mut(&DiagonalOpts { offset: 1, ..Default::default() }).unwrap();
    assert!(view.flags().contains(ArrayFlags::WRITEABLE));
    view.fill(-1).unwrap();
    assert_eq!(list(&a), [0, -1, 2, 3, 4, 5, -1, 7, 8, 9, 10, -1]);
    let view = diagonal(&a).unwrap();
    assert!(!view.flags().contains(ArrayFlags::WRITEABLE));
    assert_eq!(list(&view), [0, 5, 10]);
    assert!(view.fill(0).is_err());
}

#[test]
fn sequences() {
    let expected = [22, 41, 37];
    let rows = NdArray::from_shape_vec((2, 3), vec![3i64, 6, 6, 4, 5, 1]).unwrap();
    assert_eq!(list(&ravel_multi_index(&rows, (7, 6)).unwrap()), expected);
    let parts = [vec![3i64, 6, 6], vec![4i64, 5, 1]].map(NdArray::from_vec);
    assert_eq!(list(&ravel_multi_index(parts.clone(), (7, 6)).unwrap()), expected);
    assert_eq!(list(&ravel_multi_index(&parts[..], (7, 6)).unwrap()), expected);
    assert_eq!(list(&ravel_multi_index(parts.to_vec(), (7, 6)).unwrap()), expected);
    assert_eq!(list(&ravel_multi_index([3, 4], (7, 6)).unwrap()), [22]);
    let which = NdArray::from_vec(vec![1i64, 0, 1]);
    assert_eq!(list(&choose(&which, &rows).unwrap()), [4, 6, 1]);
    assert_eq!(list(&choose(&which, [10, 20]).unwrap()), [20, 10, 20]);
}

#[test]
fn modes() {
    assert!(matches!("raise".parse(), Ok(ClipMode::Raise)));
    assert!(matches!("wrap".parse(), Ok(ClipMode::Wrap)));
    assert!(matches!("clip".parse(), Ok(ClipMode::Clip)));
    assert!("oops".parse::<ClipMode>().is_err());
}

/// Shapes with more elements than there can be: nothing is computed, and nothing overflows.
#[test]
fn shapes_that_are_too_large() {
    let zero = NdArray::from_vec(vec![0i64]);
    let column = zero.broadcast_to((1 << 33, 1)).unwrap();
    let row = zero.broadcast_to((1, 1 << 33)).unwrap();
    let index = [Index::from(&column), Index::from(&row)];
    let a = NdArray::from_shape_vec((2, 2), vec![1i64, 2, 3, 4]).unwrap();
    assert!(a.index(&index).is_err());
    assert!(choose(&zero, [column.clone(), row.clone()]).is_err());
    for result in [
        a.set_index(&index, 1),
        table::ADD.at(&a, &index[..], 1),
        where_(&column, &row, 1).map(drop),
        ravel_multi_index([column, row], (2, 2)).map(drop),
    ] {
        assert_eq!(result.unwrap_err().message(), "iterator is too large");
    }
    assert_eq!(list(&a), [1, 2, 3, 4]);
    // Lengths that no axis can have. For NumPy they are negative.
    for mode in [ClipMode::Raise, ClipMode::Wrap, ClipMode::Clip] {
        let opts = RavelMultiIndexOpts { mode: mode.into(), ..Default::default() };
        assert!(ravel_multi_index_with([5], (usize::MAX,), &opts).is_err());
    }
    assert!(unravel_index(&zero, (usize::MAX, usize::MAX)).is_err());
}

/// Every kind of dtype and layout with a few elements: the kernels stay within the memory of
/// their arrays.
#[test]
fn small_arrays() {
    let types = ["?", "i1", "i2", ">i4", "f8", "c16", "S3", "U2", "i4,f8", "T"];
    for name in types {
        let dtype: DType = name.parse().unwrap();
        let has_strings = name == "T";
        // Strings of any length belong to another part of the crate.
        let filled = |a: NdArray| {
            if has_strings { zeros(a.shape(), &dtype) } else { a.astype(&dtype) }.unwrap()
        };
        let line = filled(numbers(10));
        let grid = filled(numbers(12).reshape((3, 4)).unwrap());
        let positions = NdArray::from_vec(vec![3i64, -1, 0, 3]);
        let short = positions.astype(DType::I16).unwrap();
        let flags = NdArray::from_vec((0..10).map(|i| i % 3 == 0).collect());
        for x in [&line, &line.index(&s![..;-1]).unwrap()] {
            for index in [&positions, &short, &flags] {
                let part = x.index(&[index.into()]).unwrap();
                assert_eq!(part.shape(), [4]);
                let copy = x.copy().unwrap();
                copy.set_index(&[index.into()], &part).unwrap();
                copy.set_index(&[index.into()], part.index(&[(0..1).into()]).unwrap()).unwrap();
                put(&copy, &positions, &part).unwrap();
                putmask(&copy, &flags, &part).unwrap();
                place(&copy, &flags, &part).unwrap();
            }
            // Values and positions in the memory that is written to.
            let copy = x.copy().unwrap();
            let part = copy.index(&[(2..6).into()]).unwrap();
            copy.set_index(&[(&positions).into()], &part).unwrap();
            assert_eq!(take(x, &positions, None).unwrap().shape(), [4]);
            let counts = NdArray::from_vec((0..10i64).map(|i| i % 3).collect());
            assert_eq!(repeat(x, &counts, None).unwrap().shape(), [9]);
            assert_eq!(repeat(x, 2, 0).unwrap().shape(), [20]);
            assert_eq!(where_(&flags, x, x).unwrap().shape(), [10]);
            assert_eq!(choose(&flags, [x.clone(), x.clone()]).unwrap().shape(), [10]);
            assert_eq!(compress(&flags, x, None).unwrap().shape(), [4]);
            count_nonzero(x).unwrap();
            nonzero(x).unwrap();
        }
        let turned = grid.t();
        for x in [&grid, &turned] {
            let rows = NdArray::from_shape_vec((2, 1), vec![0i64, 2]).unwrap();
            let columns = NdArray::from_vec(vec![1i64, -1]);
            let all = Index::from(..);
            for index in [
                vec![Index::from(&columns)],
                vec![all.clone(), (&columns).into()],
                vec![(&rows).into(), (&columns).into()],
                vec![(&rows).into(), (1..3).into()],
                vec![(&rows).into(), Index::NewAxis, (&columns).into()],
            ] {
                let part = x.index(&index).unwrap();
                x.copy().unwrap().set_index(&index, &part).unwrap();
            }
            assert_eq!(take(x, &rows, 1).unwrap().shape(), [x.shape()[0], 2, 1]);
            let mask = NdArray::from_shape_vec(x.shape(), (0..12).map(|i| i % 5 < 2).collect());
            let mask = mask.unwrap();
            let part = x.index(&[(&mask).into()]).unwrap();
            assert_eq!(part.shape(), [6]);
            x.copy().unwrap().set_index(&[(&mask).into()], &part).unwrap();
            assert_eq!(nonzero(x).unwrap().len(), 2);
            argwhere(x).unwrap();
        }
    }
}

#[test]
fn at_small_arrays() {
    let positions = NdArray::from_vec(vec![1i64, 1, -1]);
    for name in ["i1", "i4", ">i2", "f4", "f8", "c8"] {
        let a = numbers(6).astype(name).unwrap();
        table::ADD.at(&a, &positions, 1).unwrap();
        table::ADD.at(&a, &positions, NdArray::from_vec(vec![1i64, 2, 3])).unwrap();
        table::ADD
            .at(&a, positions.astype(DType::I8).unwrap(), a.index(&[(..3).into()]).unwrap())
            .unwrap();
        table::ADD.at(&a, .., 1).unwrap();
        let grid = numbers(6).reshape((2, 3)).unwrap().astype(name).unwrap();
        table::ADD
            .at_with(&grid, &[(..).into(), (&positions).into()], Some(&grid.copy().unwrap()))
            .unwrap();
        assert_eq!(list(&grid), [0, 2, 4, 3, 11, 10]);
    }
}

/// NumPy goes on with positions that it has overwritten.
#[test]
fn take_into_the_positions() {
    let block = NdArray::from_vec(vec![2i64, 0, 1, 0]);
    let (positions, out) = (block.i(s![..3]).unwrap(), block.i(s![1..]).unwrap());
    let opts = TakeOpts { out: Some(out), mode: ClipMode::Clip, ..Default::default() };
    let result = take_with(&NdArray::from_vec(vec![7i64, 8, 9]), &positions, None, &opts).unwrap();
    assert_eq!(list(&result), [9, 7, 8]);
}

/// Bytes other than 0 and 1 in masks made from other arrays are true, and count once.
#[test]
fn masks_of_odd_bytes() {
    let n = if cfg!(miri) { 40 } else { 600 };
    let bytes: Vec<u8> = (0..n).map(|i: usize| [2, 0, 1, 255, 0, 0, 128][i % 7]).collect();
    let chosen: Vec<i64> = (0..n).filter(|&i| bytes[i] != 0).map(|i| i as i64).collect();
    let mask = NdArray::from_vec(bytes).view_dtype(DType::BOOL).unwrap();
    let a = numbers(n as i64);
    let index = [Index::Array(mask.clone())];
    assert_eq!(list(&a.index(&index).unwrap()), chosen);
    assert_eq!(list(&nonzero(&mask).unwrap()[0]), chosen);
    assert_eq!(count_nonzero(&mask).unwrap(), chosen.len());
    let new = NdArray::from_vec(chosen.iter().map(|i| -i).collect::<Vec<i64>>());
    a.set_index(&index, &new).unwrap();
    assert_eq!(list(&a.index(&index).unwrap()), list(&new));
}
