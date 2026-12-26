//! Functions that the Python extension needs from arrays. Expected values are those of NumPy, or
//! follow from the elements.

use rustynumpy_core::args::Order;
use rustynumpy_core::array::ArrayFlags;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::index::{Index, Slice};
use rustynumpy_core::{NdArray, Result, s};

fn matrix() -> Result<NdArray> {
    NdArray::from_shape_vec([2, 3], vec![1i32, 2, 3, 4, 5, 6])
}

#[test]
fn addresses_of_elements() -> Result<()> {
    let a = matrix()?;
    let read = |a: &NdArray, index: &[isize]| -> Result<i32> {
        // SAFETY: the address of an element of an `int32` array.
        Ok(unsafe { a.element_ptr(index)?.cast::<i32>().read() })
    };
    assert_eq!([read(&a, &[0, 0])?, read(&a, &[1, -1])?, read(&a, &[-2, 1])?], [1, 6, 2]);
    let t = a.t();
    assert_eq!([read(&t, &[2, 0])?, read(&t, &[-3, -1])?], [3, 4]);
    let message = |index: &[isize]| a.element_ptr(index).unwrap_err().message().into_owned();
    assert_eq!(message(&[2, 0]), "index 2 is out of bounds for axis 0 with size 2");
    assert_eq!(message(&[0, -4]), "index -4 is out of bounds for axis 1 with size 3");
    assert!(a.element_ptr(&[0]).is_err());
    Ok(())
}

#[test]
fn views_of_single_elements() -> Result<()> {
    let a = matrix()?;
    // `a[1, 2]` would be a copy.
    let element = a.basic_view(&[Index::Int(1), Index::Int(2)])?;
    assert_eq!(element.shape(), [] as [usize; 0]);
    element.fill(9)?;
    assert_eq!(a.to_vec::<i32>()?, [1, 2, 3, 4, 5, 9]);
    let slice = Slice { start: Some(1), stop: None, step: None };
    let view = a.basic_view(&[Index::Ellipsis, Index::Slice(slice)])?;
    assert_eq!((view.shape(), view.to_vec::<i32>()?), (&[2, 2][..], vec![2, 3, 5, 9]));
    // Empty parts of empty arrays, whose first element does not exist.
    let empty = NdArray::zeros([0, 3], "i4")?;
    assert_eq!(empty.i(s![.., 2])?.shape(), [0]);
    assert!(a.basic_view(&[Index::Array(a.clone())]).is_err());
    Ok(())
}

#[test]
fn flags_from_outside() -> Result<()> {
    let mut a = matrix()?;
    let view = a.i(0)?;
    assert!(a.force_writeable(false) && !a.is_writeable() && view.is_writeable());
    assert!(a.fill(1).is_err());
    assert!(a.force_writeable(true) && a.is_writeable());
    assert!(a.force_aligned(false) && !a.flags().contains(ArrayFlags::ALIGNED));
    assert_eq!(a.copy()?.to_vec::<i32>()?, [1, 2, 3, 4, 5, 6]);
    assert!(a.force_aligned(true) && a.flags().contains(ArrayFlags::ALIGNED));

    let bytes = NdArray::from_shape_vec([9], vec![0u8; 9])?;
    let mut odd = bytes.i(s![1..])?.view_dtype("i4")?;
    if odd.data_ptr() as usize % 4 != 0 {
        assert!(!odd.force_aligned(true) && !odd.flags().contains(ArrayFlags::ALIGNED));
    }
    Ok(())
}

/// Fields of size zero can be viewed, but copies of texts have a length of at least one.
#[test]
fn bytes_of_empty_texts() -> Result<()> {
    let a = matrix()?;
    // SAFETY: elements without bytes.
    let texts =
        unsafe { a.view_raw(a.data_ptr(), DType::bytes(0), a.shape().into(), a.strides().into()) };
    for order in [Order::C, Order::F, Order::A, Order::K] {
        assert_eq!(texts.tobytes(order)?, []);
        assert_eq!(texts.t().tobytes(order)?, []);
    }
    Ok(())
}
