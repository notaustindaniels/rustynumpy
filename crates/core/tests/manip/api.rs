//! What the golden cases cannot show: conversions of Rust types to arguments.

use num_bigint::BigInt;
use rustynumpy_core::array::broadcast_to;
use rustynumpy_core::create::arange;
use rustynumpy_core::manip::*;
use rustynumpy_core::object::value::Value;
use rustynumpy_core::{ErrorKind, NdArray, Result, Scalar, s};

fn ints(a: &NdArray) -> Vec<i64> {
    a.to_vec().unwrap()
}

#[test]
fn blocks_of_numbers_and_arrays() -> Result<()> {
    let row = arange(0, 3, 1)?;
    let a = block(vec![vec![Block::from(&row), 7.into()], vec![8.into(), (&row).into()]])?;
    assert_eq!(a.shape(), [2, 4]);
    assert_eq!(ints(&a), [0, 1, 2, 7, 8, 0, 1, 2]);
    assert_eq!(block(5i64)?.shape(), [0usize; 0]);
    assert_eq!(block([[1.5, 2.5], [3.5, 4.5]])?.shape(), [2, 2]);
    Ok(())
}

#[test]
fn deeply_nested_lists_fail() {
    let deep = (0..2000).fold(Block::from(1), |b, _| Block::List(vec![b]));
    assert_eq!(block(deep).unwrap_err().kind(), ErrorKind::Recursion);
    let deep = (0..70).fold(Block::from(1), |b, _| Block::List(vec![b]));
    assert_eq!(block(deep).unwrap_err().kind(), ErrorKind::Value);
}

#[test]
fn positions_of_many_types() -> Result<()> {
    let a = arange(0, 6, 1)?;
    assert_eq!(split(&a, 2usize, -1)?.len(), 2);
    assert_eq!(split(&a, vec![1i64, 2], 0)?.len(), 3);
    assert_eq!(array_split(&a, &[1, -1][..], 0)?[2].size(), 1);
    assert_eq!(ints(&delete(&a, 1..3, None)?), [0, 3, 4, 5]);
    assert_eq!(ints(&delete(&a, ..4, 0)?), [4, 5]);
    assert_eq!(ints(&delete(&a, vec![0usize, 5], 0)?), [1, 2, 3, 4]);
    assert_eq!(ints(&insert(&a, -1, 9.0, 0)?), [0, 1, 2, 3, 4, 9, 5]);
    assert_eq!(ints(&insert(&a.i(..2)?, [1, 1], vec![7, 8], None)?), [0, 7, 8, 1]);
    assert_eq!(ints(&append(&a.i(..1)?, 3, None)?), [0, 3]);
    assert_eq!(ints(&roll(&a, 2, None)?), [4, 5, 0, 1, 2, 3]);
    let huge = Value::Int((BigInt::from(1) << 70u32).into());
    let huge = NdArray::from_scalar(&Scalar::Object(huge.into()));
    assert_eq!(ints(&roll(&a, &huge, None)?), [2, 3, 4, 5, 0, 1]);
    assert_eq!(tile(&a, [2, 1])?.shape(), [2, 6]);
    Ok(())
}

#[test]
fn slices_with_numbers() -> Result<()> {
    assert_eq!(grid_slice(0..3)?.to_vec::<i64>()?, [0, 1, 2]);
    assert_eq!(grid_slice(GridSlice::from(..2).by(0.5))?.to_vec::<f64>()?, [0.0, 0.5, 1.0, 1.5]);
    assert_eq!(grid_slice(GridSlice::new(0, 1).points(2))?.to_vec::<f64>()?, [0.0, 1.0]);
    assert_eq!(ogrid(&[(0..2).into(), (0..3).into()])?[1].shape(), [1, 3]);
    let a = c_(&[(0..2).into(), (2..4).into()])?;
    assert_eq!(ints(&a), [0, 2, 1, 3]);
    let settings = AxisConcatenator { axis: 1, ndmin: 2, ..AxisConcatenator::ROWS };
    assert_eq!(settings.get(&[1.into(), 2.into()])?.shape(), [1, 2]);
    Ok(())
}

/// Views share memory and can be written to.
#[test]
fn writes_go_through_views() -> Result<()> {
    let a = NdArray::zeros([2, 3], "i8")?;
    flip(&a, 1)?.set_i(s![0, 0], 1)?;
    rot90(&a)?.set_i(s![0, 1], 2)?;
    split(&a, 2, 0)?[1].set_i(s![0, 0], 3)?;
    unstack(&a, 1)?[1].set_i(0, 4)?;
    assert_eq!(a.to_vec::<i8>()?, [0, 4, 1, 3, 0, 2]);
    Ok(())
}

/// NumPy returns scalars, which have memory of their own.
#[test]
fn single_elements_are_copies() -> Result<()> {
    let a = arange(0, 3, 1)?;
    unstack(&a, 0)?[1].assign_operand(&7.into())?;
    let one = NdArray::from_elem(1);
    flip(&one, None)?.assign_operand(&7.into())?;
    assert_eq!((ints(&a), ints(&one)), (vec![0, 1, 2], vec![1]));
    Ok(())
}

/// More parts than fit into memory, and more points than an array can have.
#[test]
fn huge_counts_are_errors() -> Result<()> {
    let a = arange(0, 3, 1)?;
    for n in [1usize << 57, 1 << 62, isize::MAX as usize] {
        assert_eq!(array_split(&a, n as isize, 0).unwrap_err().kind(), ErrorKind::Memory);
        assert!(grid_slice(GridSlice::new(0, 1).points(n)).is_err());
        assert!(mgrid(&[GridSlice::new(0, 1).points(n), (0..2).into()]).is_err());
        assert!(r_(&[GridSlice::new(0, 1).points(n).into()]).is_err());
    }
    Ok(())
}

#[test]
fn errors_of_callbacks_are_passed_on() {
    let fail = |_: &NdArray, _| Err(rustynumpy_core::Error::value("mine"));
    assert_eq!(mask_indices(2, fail, 0).unwrap_err().message(), "mine");
    let fail = |_: &[NdArray]| Err::<(), _>(rustynumpy_core::Error::value("mine"));
    assert_eq!(fromfunction(fail, 3).unwrap_err().message(), "mine");
}

/// More rows than an `i32` can count.
#[test]
fn splits_of_many_rows() -> Result<()> {
    let a = broadcast_to(&arange(0, 2, 1)?, [1usize << 32, 2])?;
    let parts = array_split(&a, 4, 0)?;
    assert!(parts.iter().all(|p| p.shape() == [1 << 30, 2]));
    assert_eq!(flip(&a, 0)?.shape(), a.shape());
    Ok(())
}

/// Nothing to do, however many rows or axes there are.
#[test]
fn huge_shapes_without_elements() -> Result<()> {
    let a = NdArray::zeros([1usize << 60, 0], "i1")?;
    fill_diagonal_with(&a, 1, &FillDiagonalOpts { wrap: true, ..Default::default() })?;
    let mut shape = [2; 63];
    shape[62] = 0;
    let a = NdArray::zeros(shape, "i1")?;
    assert_eq!(roll(&a, 1, (0..62).collect::<Vec<isize>>())?.shape(), shape);
    Ok(())
}

/// Sizes that do not fit anywhere are errors, not panics.
#[test]
fn extreme_arguments() -> Result<()> {
    const MAX: isize = isize::MAX;
    const MIN: isize = isize::MIN;
    let a = NdArray::zeros([2, 3], "i2")?;
    let huge = [MAX, MIN, MAX / 2, MIN + 1, 1 << 62];
    for n in huge {
        assert!(linspace(0, 1, n).is_err() && geomspace(1, 2, n).is_err());
        assert!(eye(n).is_err() && identity(n).is_err());
        assert!(eye_with(1, &EyeOpts { m: Some(n), ..Default::default() }).is_err());
        // Counting to negative numbers gives nothing here.
        assert_eq!(tri(n).is_err(), n > 0);
        assert_eq!(tri_with(1, &TriOpts { m: Some(n), ..Default::default() }).is_err(), n > 0);
        assert_eq!(tril_indices(n, 0, None).is_err(), n > 0);
        assert_eq!(triu_indices(1, 0, Some(n)).is_err(), n > 0);
        assert!(diag_indices(n, 2).is_err() || n < 0);
        assert!(vander_with(&a.i(0)?, &VanderOpts { n: Some(n), ..Default::default() }).is_err());
        assert!(diag(&a.i(0)?, n).is_err() && diagflat(&a, n).is_err() && diag(&a, n).is_err());
        assert!(delete(&a, n, 0).is_err() && insert(&a, n, 1, 0).is_err());
        assert!(tile(&a, n).is_err() || n < 0);
        assert!(grid_slice(0..n).is_err() || n < 0);
        assert!(flip(&a, n).is_err() && rot90_with(&a, &rot(n)).is_ok());
        assert_eq!(roll(&a, n, 1)?.shape(), a.shape());
        assert_eq!(delete(&a, n.., 0)?.size() + delete(&a, ..n, 0)?.size(), 6);
        assert_eq!(array_split(&a, vec![n, n], 0)?.len(), 3);
        assert_eq!(
            eye_with(2, &EyeOpts { k: n, ..Default::default() })?.to_vec::<f64>()?,
            [0.0; 4]
        );
        for triangle in [tril(&a, n), triu(&a, n)] {
            assert!(triangle.is_ok_and(|t| t.shape() == a.shape()) || n > MAX - 9 || n < MIN + 9);
        }
    }
    assert!(indices([1usize << 40, 1 << 40]).is_err());
    assert!(ogrid(&[(0..MAX).into()]).is_err());
    Ok(())
}

fn rot(k: isize) -> Rot90Opts {
    Rot90Opts { k, ..Default::default() }
}
