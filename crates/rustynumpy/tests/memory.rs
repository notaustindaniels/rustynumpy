//! Tries to break the memory model with safe code. Meant to be run under Miri, too:
//!
//! ```text
//! MIRIFLAGS="-Zmiri-permissive-provenance" cargo +nightly miri test -p rustynumpy --test memory
//! MIRIFLAGS="-Zmiri-permissive-provenance -Zmiri-tree-borrows" cargo +nightly miri test ...
//! ```

use np::lib::stride_tricks::as_strided;
use rustynumpy as np;
use rustynumpy::prelude::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

fn grid(rows: usize, columns: usize) -> Array {
    let numbers: Vec<f64> = (0..rows * columns).map(|i| i as f64).collect();
    np::array(numbers)
        .reshape((rows, columns))
        .unwrap()
        .into_owned()
}

fn first(a: &ArrayView<'_>) -> *const f64 {
    a.typed::<f64>().unwrap().iter().next().unwrap()
}

// ---- Vectors

#[test]
fn a_vector_comes_back() -> np::Result<()> {
    let mut vec = Vec::with_capacity(10);
    vec.extend([1.0, 2.0, 3.0]);
    let (start, capacity) = (vec.as_ptr(), vec.capacity());
    let mut a = np::array(vec);
    a.typed_mut::<f64>()?[1] = 5.0;
    let mut vec = a.into_vec::<f64>()?;
    assert_eq!((vec.as_ptr(), vec.capacity()), (start, capacity));
    // The capacity is there, and can be written to.
    vec.extend([7.0; 7]);
    assert_eq!(vec, [1.0, 5.0, 3.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]);
    assert_eq!(vec.as_ptr(), start);
    vec.push(8.0);
    Ok(())
}

#[test]
fn empty_vectors() -> np::Result<()> {
    for vec in [Vec::new(), Vec::with_capacity(4)] {
        let mut a = np::array::<'_>(vec as Vec<f64>);
        assert_eq!(a.typed::<f64>()?.as_slice(), Some(&[][..]));
        assert_eq!(
            a.typed_mut::<f64>()?.as_slice_mut().map(|s| s.len()),
            Some(0)
        );
        drop(a.clone());
        let mut vec = a.into_vec::<f64>()?;
        vec.push(1.0);
        drop(np::array(vec));
    }
    Ok(())
}

#[test]
fn vectors_that_cannot_come_back() -> np::Result<()> {
    // Shared.
    let a = np::array(vec![1i32, 2, 3]);
    let b = a.clone();
    assert_eq!(a.into_vec::<i32>()?, [1, 2, 3]);
    // A part, whose block has more elements.
    let tail = b.get(1..)?.into_owned();
    drop(b);
    assert_eq!(tail.into_vec::<i32>()?, [2, 3]);
    // The first elements only: they are where the block starts.
    let mut vec = Vec::with_capacity(5);
    vec.extend([1i32, 2, 3]);
    let mut vec = np::array(vec).get(..2)?.into_owned().into_vec::<i32>()?;
    assert_eq!(vec, [1, 2]);
    vec.push(4);
    // Memory of the engine, which is not from Rust's allocator.
    let mut vec = np::zeros(3, np::int32)?.into_vec::<i32>()?;
    vec.extend([4; 100]);
    // Another type.
    let a = np::array(vec![1i32, 2, 3]);
    assert!(a.clone().into_vec::<i8>().is_ok() && a.clone().into_vec::<np::float16>().is_err());
    // One of the same size and alignment is fine.
    let bits = a.view_as(np::float32)?.into_owned();
    drop(a);
    let mut vec = bits.into_vec::<f32>()?;
    vec.push(1.0);
    assert_eq!(vec[0].to_bits(), 1);
    Ok(())
}

// ---- Copy on write

#[test]
fn changes_do_not_show_elsewhere() -> np::Result<()> {
    let a = grid(3, 4);
    let mut b = a.clone();
    let seen = a.typed::<f64>()?;
    let corner = &seen[(0, 0)];
    b.typed_mut::<f64>()?[(0, 0)] = -1.0;
    assert_eq!((*corner, b.at::<f64>((0, 0))?), (0.0, -1.0));
    // A view that is made an array is one of its own.
    let mut column = a.t().get(1..)?.into_owned();
    column.typed_mut::<f64>()?[(0, 2)] = -1.0;
    assert_eq!(column.get(0)?, [1.0, 5.0, -1.0]);
    assert_eq!(a.typed::<f64>()?[(2, 1)], 9.0);
    // The last one can keep the memory, though it only shows a part of it.
    let mut rows = a.get(1..)?.into_owned();
    drop((a, b, column));
    let address = first(&rows);
    rows.typed_mut::<f64>()?[(0, 0)] = 100.0;
    assert_eq!(first(&rows), address);
    assert_eq!(rows.get(0)?, [100, 5, 6, 7]);
    Ok(())
}

/// A small part is copied, so that it does not keep the array from being changed in place.
#[test]
fn small_parts_do_not_share_memory() -> np::Result<()> {
    let mut a = grid(20, 5);
    let address = first(&a);
    for i in 0..19 {
        let next = a.get(i)? + 1;
        a.set(i + 1, next)?;
        let same = a.get(i)?;
        a.set((i, 0), same.at::<f64>(1)?)?;
        assert_eq!(first(&a), address);
        assert_eq!(same.at::<f64>(1)?, i as f64 + 1.0);
    }
    Ok(())
}

/// The elements of these arrays share memory with each other, and nobody else has it.
#[test]
fn elements_that_overlap_are_separated() -> np::Result<()> {
    let mut b = np::broadcast_to(np::array(vec![1.0]), (2, 3))?.into_owned();
    let mut view = b.typed_mut::<f64>()?;
    let mut items: Vec<&mut f64> = view.iter_mut().collect();
    for (i, item) in items.iter_mut().enumerate() {
        **item += i as f64;
    }
    assert_eq!(b, [[1, 2, 3], [4, 5, 6]]);

    let line = np::array(vec![0.0, 1.0, 2.0, 3.0]);
    let mut windows = as_strided(&line, (3, 2), (8, 8))?.into_owned();
    drop(line);
    assert_eq!(windows, [[0, 1], [1, 2], [2, 3]]);
    let rows: Vec<ArrayViewMut<'_>> = (&mut windows).into_iter().collect();
    let rows = rows.into_iter().map(|row| row.into_typed::<f64>());
    let mut rows = rows.collect::<np::Result<Vec<_>>>()?;
    rows[0][1] = 10.0;
    rows[1][0] = 20.0;
    drop(rows);
    assert_eq!(windows, [[0, 10], [20, 2], [2, 3]]);
    Ok(())
}

/// Arrays with gaps, in another order or backwards do not have to move.
#[test]
fn other_layouts_stay() -> np::Result<()> {
    let views: [fn(&Array) -> np::Result<ArrayView<'static>>; 4] = [
        |a| Ok(a.t()),
        |a| a.get(s![:, ::2]),
        |a| a.get(s![1::2, ::-3]),
        |a| a.t().get(s![::-1, 3:0:-2]),
    ];
    for view in views {
        let a = grid(4, 6);
        let mut part = view(&a)?.into_owned();
        let expected = part.copy()? * -1;
        assert!(part.is_shared());
        drop(a);
        assert!(!part.is_shared());
        let address = first(&part);
        part.typed_mut::<f64>()?.iter_mut().for_each(|x| *x = -*x);
        assert_eq!(first(&part), address);
        assert_eq!(part, expected);
    }
    Ok(())
}

// ---- Parts

#[test]
fn parts_at_the_same_time() -> np::Result<()> {
    let mut a = grid(4, 5);
    let (top, bottom) = a.view_mut()?.split_at(2, 0)?;
    let (left, right) = bottom.split_at(3, 1)?;
    let mut top = top.into_typed::<f64>()?;
    let mut left = left.into_typed::<f64>()?;
    let mut right = right.into_typed::<f64>()?;
    let (x, y, z) = (&mut top[(1, 4)], &mut left[(0, 2)], &mut right[(1, 0)]);
    std::mem::swap(x, y);
    std::mem::swap(y, z);
    top[(0, 0)] = -1.0;
    left[(0, 0)] = -2.0;
    right[(0, 0)] = -3.0;
    assert_eq!(a.get((.., 0))?, [-1, 5, -2, 15]);
    assert_eq!((a.at::<f64>((1, 4))?, a.at::<f64>((2, 2))?), (12.0, 18.0));
    assert_eq!((a.at::<f64>((3, 3))?, a.at::<f64>((2, 3))?), (9.0, -3.0));

    let columns: Vec<_> = a.view_mut()?.into_parts(1)?.collect();
    std::thread::scope(|scope| {
        for (i, column) in columns.into_iter().enumerate() {
            scope.spawn(move || {
                let mut column = column.into_typed::<f64>().unwrap();
                column.iter_mut().for_each(|x| *x = i as f64);
            });
        }
    });
    assert_eq!(a, [[0, 1, 2, 3, 4]; 4]);
    let mut turned = a.view_mut()?.into_transposed(())?;
    turned.slice_mut((0, 1..))?.fill(7)?;
    turned.view_mut().into_diagonal(1)?.fill(9)?;
    assert_eq!(a.get((.., 0))?, [0, 9, 7, 7]);
    let mut parts = a.view_mut()?.into_parts(0)?;
    let (first, last) = (parts.next(), parts.next_back());
    parts.next().unwrap().fill(1)?;
    first.unwrap().assign(last.unwrap())?;
    assert_eq!(a.get(0)?, a.get(3)?);
    Ok(())
}

fn record(align: bool) -> np::DType {
    let format = match align {
        // The offsets that C would choose.
        true => np::dtype([
            ("flag", "?"),
            ("", "V7"),
            ("x", "f8"),
            ("n", "i2"),
            ("end", "V6"),
        ]),
        false => np::dtype([("flag", "?"), ("x", "f8"), ("n", "i2")]),
    };
    format.unwrap()
}

#[test]
fn fields_at_the_same_time() -> np::Result<()> {
    let mut a = np::zeros(3, record(true))?;
    let [n, x, flag] = a.view_mut()?.into_fields(["n", "x", "flag"])?;
    let mut n = n.into_typed::<i16>()?;
    let mut x = x.into_typed::<f64>()?;
    let mut flag = flag.into_typed::<bool>()?;
    for ((n, x), flag) in n.iter_mut().zip(x.iter_mut()).zip(flag.iter_mut()) {
        (*n, *x, *flag) = (3, 0.5, true);
    }
    assert_eq!(a.field("flag")?, [true; 3]);
    assert_eq!(a.field("x")?, [0.5; 3]);
    assert!(a.view_mut()?.into_fields(["x", "x"]).is_err());
    assert!(a.view_mut()?.into_fields(["x", "y"]).is_err());

    // Without alignment there are no references, but values.
    let mut packed = np::zeros(3, record(false))?;
    packed.field_mut("x")?.assign(a.field("x")?)?;
    let x = packed.field("x")?;
    assert!(x.typed::<f64>().is_err());
    assert_eq!(x.to_vec::<f64>()?, [0.5; 3]);
    assert_eq!(x.sum(())?, 1.5);
    Ok(())
}

/// The bytes between fields are initialised, whatever the array was made by.
#[test]
fn gaps_between_fields() -> np::Result<()> {
    let format = "{'names': ['flag', 'x'], 'formats': ['?', 'f8'], 'offsets': [0, 8], \
                  'itemsize': 24}";
    // This way of writing it may not be supported.
    let padded = match np::dtype(format) {
        Ok(dtype) => np::zeros(4, dtype)?,
        Err(_) => np::zeros(4, record(true))?,
    };
    let every_other = padded.get(s![::2])?.copy()?;
    let joined = np::concatenate([&padded, &every_other], 0)?;
    let chosen = padded.get([3, 1, 0])?.into_owned();
    for array in [&padded, &every_other, &joined, &chosen] {
        let bytes = array.view_as(np::DType::void(24))?;
        let bytes = bytes.get((np::Ellipsis, np::NewAxis))?.view_as(np::uint8)?;
        assert!(bytes.to_vec::<u8>()?.iter().all(|&byte| byte == 0));
    }
    Ok(())
}

// ---- Booleans

#[test]
fn bytes_are_not_booleans() -> np::Result<()> {
    let bytes = np::array(vec![0u8, 1, 2]);
    let mut flags = bytes.view_as(np::bool_)?.into_owned();
    assert!(flags.typed::<bool>().is_err());
    assert_eq!(flags.to_vec::<bool>()?, [false, true, true]);
    assert_eq!(
        flags.typed_mut::<bool>()?.as_slice_mut().unwrap(),
        [false, true, true]
    );
    assert_eq!(flags.view_as(np::uint8)?, [0, 1, 1]);
    assert_eq!(bytes, [0, 1, 2]);
    let vec = bytes.view_as(np::bool_)?.into_owned().into_vec::<bool>()?;
    assert_eq!(vec, [false, true, true]);

    // Strides that lead a boolean to the byte of its neighbour.
    let pairs = np::zeros(2, [("flag", "?"), ("n", "u1")])?;
    assert!(as_strided(pairs.field("flag")?, 4, 1).is_err());
    assert!(as_strided(pairs.field("flag")?, 2, 2).is_ok());
    assert!(as_strided(pairs.field("flag")?, 3, 2).is_err());
    Ok(())
}

// ---- Sizes

#[test]
fn sizes_that_are_too_large() -> np::Result<()> {
    let none: [f64; 0] = [];
    // The products are 2**64 and 4, if one lets them wrap around.
    assert!(ArrayView::new(&none, (1u64 << 33, 1u64 << 31)).is_err());
    assert!(ArrayView::new(&[1.0; 4], (4, (1u64 << 62) + 1)).is_err());
    assert!(ArrayView::new(&[1.0; 4], (-2, -2)).is_err());
    assert!(ArrayView::new(&[1.0; 4], [1; 65]).is_err());
    assert!(ArrayView::new(&none, (0, -1)).is_err());
    let one = np::array(vec![1.0]);
    assert!(np::broadcast_to(&one, (1u64 << 32, 1u64 << 32)).is_err());
    assert!(np::broadcast_to(&one, (4, (1u64 << 62) + 1)).is_err());
    assert!(np::zeros((1u64 << 32, 1u64 << 32), "V0").is_err());
    assert!(as_strided(&one, (1u64 << 32, 1u64 << 32), (0, 0)).is_err());
    let many = np::broadcast_to(&one, 1u64 << 50)?;
    assert_eq!(many.typed::<f64>()?.iter().len(), 1 << 50);
    assert_eq!(many.typed::<f64>()?[(1 << 50) - 1], 1.0);
    // Miri does not let `malloc` fail.
    assert!(cfg!(miri) || many.copy().is_err());
    Ok(())
}

/// Sizes that are close to the limits of `usize`: the sum of the sizes of the fields must not wrap
/// around, or else a field would be outside of the element.
#[test]
fn fields_that_are_too_large() {
    for size in [
        i32::MAX as usize + 1,
        isize::MAX as usize,
        usize::MAX - 4099,
        usize::MAX,
    ] {
        for dtype in [np::DType::void, np::DType::bytes, np::DType::unicode] {
            assert!(catch_unwind(|| dtype(size)).is_err());
        }
    }
    let large = np::DType::void(i32::MAX as usize - 8);
    let fields = |x| np::dtype([("a", x), ("x", np::float64), ("y", np::int8)]);
    assert!(fields(large).is_err());
    let text = format!(
        "{{'names': ['x'], 'formats': ['f8'], 'offsets': [{}]}}",
        isize::MAX - 4
    );
    assert!(np::dtype(text.as_str()).is_err());
    assert!(np::DType::subarray(np::float64, [1 << 20, 1 << 20]).is_err());
}

// ---- Dtypes whose elements are arrays
//
// NumPy adds their axes to those of the array, so that no array has such a dtype. The engine
// relies on that.

/// A dtype with a gap, whose bytes nobody writes to unless they are looked for.
fn gappy() -> np::DType {
    let whole = np::zeros(1, [("a", np::int8), ("b", np::int8), ("c", np::int16)]).unwrap();
    whole.fields(["a", "c"]).unwrap().dtype()
}

#[test]
fn elements_that_are_arrays() -> np::Result<()> {
    let pair = np::DType::subarray(np::float64, 2)?;
    let a = np::zeros(3, &pair)?;
    assert_eq!((a.shape(), a.dtype()), (&[3, 2][..], np::float64));
    assert_eq!(np::full(2, [1, 2], &pair)?, [[1, 2], [1, 2]]);
    let nested = np::DType::subarray(&pair, 3)?;
    assert_eq!(np::ones(4, nested)?.shape(), [4, 3, 2]);
    // Every element gets repeated.
    let a = np::arange(3)?.astype(&pair)?;
    assert_eq!(a, [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]);
    // The bytes of an element as an array.
    let halves = np::DType::subarray(np::int32, 2)?;
    let a = np::array([1i64, 2]);
    assert_eq!(a.view_as(&halves)?, [[1, 0], [2, 0]]);
    assert!(a.view_as(np::DType::subarray(np::int32, 3)?).is_err());
    assert!(np::array(vec![1i32, 2]).view_as(halves).is_err());
    // A calculation cannot have such a result.
    let options = np::Call::new().dtype(&pair);
    assert!(np::ufunc::ADD.call((&a, 1), options).is_err());
    assert!(np::sum(&a, np::Reduce::new().dtype(&pair)).is_err());
    Ok(())
}

#[test]
fn gaps_in_elements_that_are_arrays() -> np::Result<()> {
    let twice = np::DType::subarray(gappy(), 2)?;
    let a = np::zeros((3, 2), &twice)?;
    assert_eq!(a.shape(), [3, 2, 2]);
    for copy in [
        a.copy()?,
        a.t().reshape(-1)?.into_owned(),
        a.astype(gappy())?,
    ] {
        assert_eq!(
            copy.reshape(-1)?.view_as(np::uint8)?.to_vec::<u8>()?,
            [0; 48]
        );
    }
    let one = np::zeros(3, gappy())?.astype(twice)?;
    assert_eq!(one.view_as(np::uint8)?.to_vec::<u8>()?, [0; 24]);
    Ok(())
}

/// The only way to a struct with strings of any length: NumPy refuses the direct one.
#[test]
fn strings_in_structs() -> np::Result<()> {
    let string: np::DType = "T".parse()?;
    assert!(np::dtype([("a", string.clone())]).is_err());
    let pair = np::DType::subarray(string, 2)?;
    assert_eq!(np::zeros(3, &pair)?.shape(), [3, 2]);
    let record = np::dtype([("names", pair), ("n", np::int32)])?;
    let mut a = np::zeros(3, &record)?;
    a.field_mut("names")?
        .fill("a string that is longer than those that fit into an element")?;
    let copies = [
        a.copy()?,
        a.get([2, 2, 0, 1])?.into_owned(),
        np::concatenate([&a, &a], ())?,
    ];
    a.field_mut("names")?
        .set((.., 0), "another string that is longer than fifteen bytes")?;
    a.set(0, &copies[0].get(1)?)?;
    let names = a.field("names")?;
    drop(a);
    for copy in copies {
        assert!(copy.view_as(np::uint8).is_err());
        assert!(
            copy.field("names")?
                .get(0)?
                .equal(names.get(0)?)
                .all(())?
                .truth()?
        );
    }
    assert!(names.at::<String>((1, 0))?.starts_with("another"));
    Ok(())
}

#[test]
fn elements_without_bytes() -> np::Result<()> {
    let a = np::zeros((3, 2), "V0")?;
    let mut b = a.get(1)?.into_owned();
    drop(b.view_mut()?);
    assert_eq!(b.copy()?.shape(), [2]);
    Ok(())
}

#[test]
fn arrays_without_elements() -> np::Result<()> {
    // `a["x"][0:0]` of packed structs: the pointer is not aligned.
    let a = np::zeros(3, record(false))?;
    let mut x = a.field("x")?.get(0..0)?.into_owned();
    assert_eq!(x.typed::<f64>()?.as_slice(), Some(&[][..]));
    assert_eq!(x.typed::<f64>()?.iter().next(), None);
    assert_eq!(x.typed_mut::<f64>()?.iter_mut().next(), None);
    assert!(x.into_vec::<f64>()?.is_empty());
    let none = np::zeros((0, 3), ())?;
    assert_eq!(none.typed::<f64>()?.iter().count(), 0);
    assert_eq!((&none + &none).shape(), [0, 3]);
    assert_eq!(none.sum(0)?, [0, 0, 0]);
    let mut none = none;
    assert_eq!((&mut none).into_iter().count(), 0);
    Ok(())
}

#[test]
fn an_index_out_of_bounds() -> np::Result<()> {
    let a = grid(2, 3);
    let view = a.typed::<f64>()?;
    assert!(catch_unwind(AssertUnwindSafe(|| view[(2, 0)])).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| view[(0, usize::MAX)])).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| view[0])).is_err());
    assert_eq!((view.get([1, 3]), view.get([1, 2])), (None, Some(&5.0)));
    for index in [isize::MIN, isize::MAX, -4, 3] {
        assert!(a.get(index).is_err() && a.get((0, index)).is_err());
        assert!(a.at::<f64>((index, 0)).is_err() && a.at::<f64>((0, index)).is_err());
        assert!(a.get([0, index]).is_err() && a.get((.., [0, index])).is_err());
    }
    let (min, max) = (isize::MIN, isize::MAX);
    assert_eq!(a.get(s![:, max:min:max])?.shape(), [2, 0]);
    assert_eq!(a.get(s![:, max:min:min])?, [[2], [5]]);
    assert!(a.get(s![:, ::0]).is_err());
    Ok(())
}

// ---- Operations

#[test]
fn results_in_memory_of_the_operands() -> np::Result<()> {
    use np::ufunc::{ADD, MULTIPLY, NEGATIVE, SQUARE};
    let mut a = grid(2, 3);
    let address = first(&a);
    ADD.update(&mut a, [1, 2, 3], ())?;
    NEGATIVE.update(&mut a, ())?;
    assert_eq!(first(&a), address);
    assert_eq!(a, [[-1, -3, -5], [-4, -6, -8]]);
    // The other operand is the same memory in another order.
    let mut square = grid(3, 3);
    let turned = square.t();
    ADD.update(&mut square, &turned, ())?;
    assert_eq!(square, [[0, 4, 8], [4, 8, 12], [8, 12, 16]]);
    assert_eq!(turned.get(0)?, [0, 3, 6]);
    // The operand is converted, a part at a time.
    let mut numbers = np::array((0..5i32).collect::<Vec<_>>());
    MULTIPLY.update(&mut numbers, np::array(vec![3i16]), ())?;
    assert_eq!(numbers, [0, 3, 6, 9, 12]);
    SQUARE.update(&mut a.slice_mut((.., 0))?, ())?;
    assert_eq!(a, [[1, -3, -5], [16, -6, -8]]);
    // An operator takes the memory of an operand that was given away. It has to be large.
    let large = np::arange(2000)?.astype(np::float64)?;
    let address = first(&large);
    let large = 1 + large * 2;
    assert_eq!(first(&large), address);
    let other = large.clone();
    let sum = large + 1;
    assert_ne!(first(&sum), address);
    assert_eq!((other.at::<f64>(0)?, sum.at::<f64>(0)?), (1.0, 2.0));
    let turned = np::arange(2500)?
        .astype(np::float64)?
        .reshape((50, 50))?
        .t()
        .into_owned();
    let sum = turned + np::arange(2500)?.reshape((50, 50))?;
    assert_eq!(
        (sum.at::<f64>((0, 1))?, sum.at::<f64>((1, 0))?),
        (51.0, 51.0)
    );
    Ok(())
}

#[test]
fn a_part_of_a_slice() -> np::Result<()> {
    let mut data = [0.0; 6];
    let a = np::array(vec![1.0, 2.0]);
    {
        let mut view = ArrayViewMut::new(&mut data, (2, 3))?;
        let mut column = view.slice_mut((.., 1))?;
        np::ufunc::ADD.call_into((&a, &a), &mut column, ())?;
        // Reading what was just written, without a copy.
        let sum = &column + &a;
        assert_eq!(sum, [3, 6]);
        view.assign(grid(2, 3))?;
        view.slice_mut(0)?.into_typed::<f64>()?[0] = 9.0;
        view.sort(-1)?;
        view.update(1, |row| row * 2)?;
    }
    data[1] += 1.0;
    assert_eq!(data, [1.0, 3.0, 9.0, 6.0, 8.0, 10.0]);
    Ok(())
}

#[test]
fn a_mask() -> np::Result<()> {
    let a = np::array(vec![1.0, 2.0, 3.0]);
    let options = np::Call::new().where_([true, false, true]);
    assert_eq!(np::ufunc::ADD.call((&a, &a), options)?, [2, 0, 6]);
    let mut flags = np::array([true, false, true]);
    let options = np::Call::new().where_(&flags);
    np::ufunc::LOGICAL_NOT.update(&mut flags, options)?;
    assert_eq!(flags, [false, false, false]);
    Ok(())
}

// ---- Panics, and values that are swapped or forgotten

#[test]
fn a_closure_panics() -> np::Result<()> {
    let mut a = grid(2, 3);
    let mut calls = 0;
    let result = catch_unwind(AssertUnwindSafe(|| {
        a.map(|x: f64| {
            calls += 1;
            assert!(calls < 4);
            x as f32
        })
    }));
    assert!(result.is_err());
    let result = catch_unwind(AssertUnwindSafe(|| {
        a.typed_mut::<f64>().unwrap().iter_mut().for_each(|x| {
            assert!(*x < 3.0);
            *x = -1.0;
        });
    }));
    assert!(result.is_err());
    let result = catch_unwind(AssertUnwindSafe(|| {
        a.update(1, |row| {
            if row.ndim() == 1 {
                panic!("in between")
            } else {
                row
            }
        })
    }));
    assert!(result.is_err());
    assert_eq!(a, [[-1, -1, -1], [3, 4, 5]]);
    assert_eq!(a.map(|x: f64| x as f32)?.dtype(), np::float32);
    Ok(())
}

#[test]
fn views_are_swapped_and_forgotten() -> np::Result<()> {
    let (mut a, mut b) = (grid(2, 2), grid(3, 3));
    {
        let (mut x, mut y) = (a.view_mut()?, b.view_mut()?);
        std::mem::swap(&mut x, &mut y);
        y.into_typed::<f64>()?[(0, 0)] = 10.0;
        x.into_typed::<f64>()?[(0, 0)] = 20.0;
    }
    assert_eq!((a.at::<f64>((0, 0))?, b.at::<f64>((0, 0))?), (10.0, 20.0));
    // Also only the elements, without the arrays they are from.
    {
        let (mut x, mut y) = (a.view_mut()?, b.view_mut()?);
        std::mem::swap(&mut *x, &mut *y);
        x.fill(3)?;
        y.fill(2)?;
    }
    assert_eq!(
        (&a, &b),
        (&np::full((2, 2), 2, ())?, &np::full((3, 3), 3, ())?)
    );
    std::mem::forget(a.view_mut()?);
    let mut typed = a.typed_mut::<f64>()?;
    let mut iter = typed.iter_mut();
    let first = iter.next().unwrap();
    std::mem::forget(iter);
    *first = 1.0;
    std::mem::forget(typed);
    let mut c = a.clone();
    c.typed_mut::<f64>()?[(1, 1)] = 5.0;
    std::mem::swap(&mut a, &mut c);
    assert_eq!(
        (a, c),
        (np::array([[1, 2], [2, 5]]), np::array([[1, 2], [2, 2]]))
    );
    Ok(())
}

/// It keeps its memory for ever, so that the others have to copy.
#[test]
#[cfg_attr(miri, ignore = "it leaks")]
fn a_forgotten_array() -> np::Result<()> {
    let mut a = grid(2, 2);
    std::mem::forget(a.clone());
    a.typed_mut::<f64>()?[(0, 0)] = 7.0;
    assert_eq!(a.at::<f64>((0, 0))?, 7.0);
    Ok(())
}

/// A view of a borrowed slice that stays valid as an owned array.
#[test]
fn borrowed_arrays_are_copied() -> np::Result<()> {
    let data = vec![1.0, 2.0, 3.0];
    let view = ArrayView::from(&data);
    let mut owned = view.clone().into_owned();
    owned.typed_mut::<f64>()?[0] = 5.0;
    assert_eq!((data[0], owned.at::<f64>(0)?), (1.0, 5.0));
    let part = view.get(1..)?.into_owned();
    let sum = &view + &owned;
    drop(view);
    drop(data);
    drop(owned);
    assert_eq!((part, sum), (np::array([2, 3]), np::array([6, 4, 6])));
    Ok(())
}

/// Memory that belongs to something else.
#[test]
fn other_owners() -> np::Result<()> {
    static DATA: [f64; 2] = [1.0, 2.0];
    let shared: Arc<[f64]> = Arc::from(DATA);
    let arrays = [
        Array::from_owner(&DATA),
        Array::from_owner(shared.clone()),
        Array::from_owner(vec![1.0, 2.0]),
        Array::from_owner(Box::<[f64]>::from(DATA)),
        // The memory is inside of the owner itself.
        Array::from_owner(DATA),
    ];
    for mut a in arrays {
        assert!(a.is_shared());
        let mut b = a.clone();
        a.typed_mut::<f64>()?[0] = 3.0;
        drop(a);
        b.typed_mut::<f64>()?[1] = 3.0;
        assert_eq!(b.into_vec::<f64>()?, [1.0, 3.0]);
    }
    assert_eq!(Array::from_owner(DATA).into_vec::<f64>()?, DATA);
    assert_eq!((&*shared, Arc::strong_count(&shared)), (&DATA[..], 1));

    for is_writable in [true, false] {
        let mut owner = Box::new(vec![1.0f64, 2.0, 3.0].into_boxed_slice());
        let start = owner.as_mut_ptr();
        // SAFETY: the owner keeps the elements, which stay where they are when it is moved.
        let mut a = unsafe {
            let (data, dtype) = (start.cast(), np::float64);
            Array::from_raw_parts(data, 2, 16, &dtype, is_writable, Box::new(owner))?
        };
        assert_eq!(
            (first(&a), a.is_shared()),
            (start.cast_const(), !is_writable)
        );
        a.typed_mut::<f64>()?[1] = 5.0;
        assert_eq!(first(&a) == start, is_writable);
        assert_eq!(a, [1, 5]);
    }
    Ok(())
}

// ---- Strings that own memory

const LONG: &str = "a string that is much too long to be stored inside of the element";

fn strings(n: usize) -> Array {
    np::array(vec![LONG; n])
        .astype(np::DType::string())
        .unwrap()
}

#[test]
fn strings_have_one_owner() -> np::Result<()> {
    let long = LONG.len();
    let a = strings(4);
    assert_eq!(
        a.iter::<String>()?
            .map(|text| text.len())
            .collect::<Vec<_>>(),
        [long; 4]
    );
    // Drop everything but a part: the others are still released, once.
    let mut part = a.get(s![::2])?.into_owned();
    drop(a);
    part.set(0, "short")?;
    assert_eq!(part, ["short", LONG]);
    // The copy has strings of its own.
    let mut copy = part.clone();
    copy.fill("other")?;
    assert_eq!(
        (&part, &copy),
        (&np::array(["short", LONG]), &np::array(["other"; 2]))
    );
    copy.set(1, copy.get(0)?)?;
    copy.update(0, |x| np::add(x, &part.get(1)?))?;
    drop(part);
    assert_eq!(
        copy.to_vec::<String>()?,
        [format!("other{LONG}"), "other".to_owned()]
    );
    // Broadcast: the same element many times.
    let mut many = np::broadcast_to(strings(1), 3)?.into_owned();
    many.set(1, "x")?;
    assert_eq!(many, [LONG, "x", LONG]);
    assert!(many.view_as(np::DType::void(16)).is_err());
    assert!(as_strided(&many, 2, 8).is_err());
    let joined = np::concatenate([&many, &copy], 0)?;
    drop((many, copy));
    assert_eq!(joined.get([0, 4])?, [LONG, "other"]);
    Ok(())
}

// ---- Threads

#[test]
fn clones_in_other_threads() -> np::Result<()> {
    let a = np::array((0..8).map(f64::from).collect::<Vec<_>>());
    std::thread::scope(|scope| {
        for id in 0..3 {
            let mut mine = a.clone();
            scope.spawn(move || {
                let before: f64 = mine.typed::<f64>().unwrap().iter().sum();
                mine.typed_mut::<f64>().unwrap()[id] = 100.0;
                assert_eq!(before, 28.0);
                assert_eq!(mine.at::<f64>(id).unwrap(), 100.0);
            });
        }
        assert_eq!(a.typed::<f64>().unwrap()[1], 1.0);
    });
    Ok(())
}

/// The last owner writes to memory that another thread has just read.
#[test]
fn the_last_owner_waits_for_the_others() -> np::Result<()> {
    let mut a = np::array(vec![1.0; 4]);
    let mut b = a.clone();
    let reader = std::thread::spawn(move || {
        let sum: f64 = b.typed::<f64>().unwrap().iter().sum();
        b.typed_mut::<f64>().unwrap()[0] = sum;
        b.at::<f64>(0).unwrap()
    });
    a.typed_mut::<f64>()?[0] = 5.0;
    drop(a);
    assert_eq!(reader.join().unwrap(), 4.0);
    Ok(())
}

/// Elements that own memory are copied, replaced and released by several threads.
#[test]
fn strings_in_other_threads() {
    let a = strings(2);
    let threads: Vec<_> = (0..3)
        .map(|_| {
            let mut mine = a.clone();
            std::thread::spawn(move || {
                mine.set(0, "short").unwrap();
                mine
            })
        })
        .collect();
    drop(a);
    for thread in threads {
        assert_eq!(thread.join().unwrap(), ["short", LONG]);
    }
}

/// The elements of these parts lie apart from each other, so that nothing has to be copied before
/// they are changed.
#[test]
fn parts_stay_where_they_are() {
    let records = np::zeros(5, "i1,(2,)f8,S3").unwrap();
    let field = records.field("f1").unwrap().into_owned();
    let diagonal = np::zeros((5, 7), ())
        .unwrap()
        .diagonal(())
        .unwrap()
        .into_owned();
    let columns = np::zeros((5, 7), ())
        .unwrap()
        .get((.., np::Slice::from(1..).step(2)))
        .unwrap()
        .into_owned();
    drop(records);
    for mut array in [field, diagonal, columns] {
        assert!(!array.is_shared());
        let start = array.as_ptr();
        array.fill(1).unwrap();
        assert_eq!(array.as_ptr(), start, "{array:?}");
    }
}
