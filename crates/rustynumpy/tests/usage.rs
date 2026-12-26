//! What programs look like. Most of these are about types: the compiler has to find out what is
//! meant without annotations, and one more impl of a trait can be enough to prevent that.

use rustynumpy as np;
use rustynumpy::prelude::*;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Mutex;

/// `np.arange(12).reshape(3, 4)`
fn numbers() -> Array {
    let numbers = np::arange(12).and_then(|a| Ok(a.reshape((3, 4))?.into_owned()));
    numbers.unwrap()
}

#[test]
fn shapes() -> np::Result<()> {
    let (a, n, v) = (numbers(), 2usize, vec![1.0, 2.0, 3.0]);
    assert_eq!(np::zeros((), ())?.shape(), []);
    assert_eq!(np::zeros(5, ())?.shape(), [5]);
    assert_eq!(np::zeros(n, ())?.shape(), [2]);
    assert_eq!(np::zeros((2,), ())?.shape(), [2]);
    assert_eq!(np::zeros([2, 3], ())?.shape(), [2, 3]);
    assert_eq!(np::zeros((2, 3), ())?.shape(), [2, 3]);
    assert_eq!(np::zeros((n, 3), ())?.shape(), [2, 3]);
    assert_eq!(np::zeros((n, 3i8, 4u64), ())?.shape(), [2, 3, 4]);
    assert_eq!(np::zeros([2, 3], ())?.shape(), [2, 3]);
    assert_eq!(np::zeros(vec![2usize, 3], ())?.shape(), [2, 3]);
    assert_eq!(np::zeros(vec![2, 3], ())?.shape(), [2, 3]);
    assert_eq!(np::zeros([v.len(), 2 * n], ())?.shape(), [3, 4]);
    assert_eq!(np::zeros(a.shape(), ())?.shape(), [3, 4]);
    assert_eq!(np::zeros(&a.shape()[1..], ())?.shape(), [4]);
    assert_eq!(np::zeros((1, 2, 3, 4, 5, 6, 7, 8), ())?.ndim(), 8);
    assert_eq!(a.reshape(-1)?.shape(), [12]);
    assert_eq!(a.reshape((n, -1))?.shape(), [2, 6]);
    assert_eq!(a.reshape([2, 3, 2])?.t().reshape(12)?.shape(), [12]);
    let [h, w] = a.dims()?;
    assert_eq!((h, w), (3, 4));
    let error = a.dims::<3>().unwrap_err();
    assert_eq!(
        error.message(),
        "not enough values to unpack (expected 3, got 2)"
    );
    Ok(())
}

#[test]
fn indices() -> np::Result<()> {
    let a = numbers();
    let (n, i, j) = (3usize, 1isize, 2i32);
    let (mask, rows) = (a.greater(5), np::array([0, 2]));
    assert_eq!(a.get(0)?, [0, 1, 2, 3]);
    assert_eq!(a.get(-1)?, [8, 9, 10, 11]);
    assert_eq!(a.get((0, 1))?, 1);
    assert_eq!(a.get((i, j))?, 6);
    assert_eq!(a.get((n - 1, ..))?, [8, 9, 10, 11]);
    assert_eq!(a.get((.., -1))?, [3, 7, 11]);
    assert_eq!(a.get((1..3, 0))?, [4, 8]);
    assert_eq!(a.get((1..=2, 0))?, [4, 8]);
    assert_eq!(a.get((n - 1..n, j))?, [10]);
    assert_eq!(a.get(..)?, a);
    assert_eq!(a.get(())?, a);
    assert_eq!(a.get((1..3, np::NewAxis, ..))?.shape(), [2, 1, 4]);
    assert_eq!(a.get((np::Ellipsis, 0))?, [0, 4, 8]);
    assert_eq!(a.get([0, 2])?.shape(), [2, 4]);
    assert_eq!(a.get(&[0usize, 2][..])?.shape(), [2, 4]);
    assert_eq!(a.get(vec![0, 2])?.shape(), [2, 4]);
    assert_eq!(a.get(vec![0, 2])?.shape(), [2, 4]);
    assert_eq!(a.get([true, false, true])?.shape(), [2, 4]);
    assert_eq!(a.get(&rows)?.shape(), [2, 4]);
    assert_eq!(a.get((&rows, [1, 1]))?, [1, 9]);
    assert_eq!(a.get(&mask)?, [6, 7, 8, 9, 10, 11]);
    assert_eq!(a.get(a.greater(5) & a.less(8))?, [6, 7]);
    assert_eq!(a.get(np::nonzero(&mask)?)?, a.get(&mask)?);
    let error = a.get((0, 0, 0)).unwrap_err();
    assert!(error.is(np::ErrorKind::Index));
    // An index that is used several times, and one that is put together at run time.
    let index = (.., 0);
    assert_eq!(a.get(index)?, a.get(index)?);
    let mut index = vec![np::Item::from(..); a.ndim()];
    index[1] = np::Item::from(2);
    assert_eq!(a.get(&index)?, [2, 6, 10]);
    index[0] = (1..).into();
    assert_eq!(a.get(&index[..])?, [6, 10]);
    index[1] = (&rows).into();
    assert_eq!(a.get(index)?, [[4, 6], [8, 10]]);
    Ok(())
}

#[test]
fn indices_in_the_notation_of_python() -> np::Result<()> {
    fn last(x: usize) -> usize {
        x - 1
    }
    let a = numbers();
    let (n, i, step) = (3usize, 1isize, 2);
    let (mask, rows) = (a.greater(5), np::array([0, 2]));
    assert_eq!(a.get(s![:, 0])?, [0, 4, 8]);
    assert_eq!(a.get(s![.., 0])?, [0, 4, 8]);
    assert_eq!(a.get(s![1:, ::2])?, [[4, 6], [8, 10]]);
    assert_eq!(a.get(s![1.., ..;2])?, [[4, 6], [8, 10]]);
    assert_eq!(a.get(s![0, ::-1])?, [3, 2, 1, 0]);
    assert_eq!(a.get(s![0, ..;-1])?, [3, 2, 1, 0]);
    assert_eq!(a.get(s![0, 3:0:-1])?, [3, 2, 1]);
    assert_eq!(a.get(s![0, 3..0;-1])?, [3, 2, 1]);
    assert_eq!(a.get(s![0, 1:-1])?, [1, 2]);
    assert_eq!(a.get(s![0, 1..-1])?, [1, 2]);
    assert_eq!(a.get(s![0, 1..=-1])?, [1, 2, 3]);
    assert_eq!(a.get(s![0, n - 2:n])?, [1, 2]);
    assert_eq!(a.get(s![0, last(n):])?, [2, 3]);
    assert_eq!(a.get(s![0, :last(n)])?, [0, 1]);
    assert_eq!(a.get(s![0, ::step])?, [0, 2]);
    assert_eq!(a.get(s![0, i: :step])?, [1, 3]);
    assert_eq!(a.get(s![0, i:n:step])?, [1]);
    assert_eq!(a.get(s![0, 0::2])?, [0, 2]);
    assert_eq!(a.get(s![0, a.shape()[0]:])?, [3]);
    assert_eq!(a.get(s![0, std::cmp::max(0, 1):])?, [1, 2, 3]);
    assert_eq!(a.get(s![0, std::cmp::max::<i32>(0, 1)..])?, [1, 2, 3]);
    assert_eq!(a.get(s![..., 0])?, [0, 4, 8]);
    assert_eq!(a.get(s![0, ...])?, [0, 1, 2, 3]);
    assert_eq!(a.get(s![:, None, 0])?.shape(), [3, 1]);
    assert_eq!(a.get(s![:, np::NewAxis, 0])?.shape(), [3, 1]);
    assert_eq!(a.get(s![&mask])?.shape(), [6]);
    assert_eq!(a.get(s![&rows, 1:])?.shape(), [2, 3]);
    assert_eq!(a.get(s![[0, 2], ::3])?, [[0, 3], [8, 11]]);
    assert_eq!(a.get(s![vec![0, 2], 1])?, [1, 9]);
    assert_eq!(a.get(s![if n > 2 { 0 } else { 1 }, 0])?, 0);
    assert_eq!(a.get(s![0, 1,])?, 1);
    assert_eq!(a.get(s![])?, a);
    let index = s![:, 1];
    assert_eq!(a.get(&index)?, a.get(index)?);
    let range = 0..2;
    assert_eq!(a.get(s![range, 0])?, [0, 4]);
    let range = 0..3;
    assert_eq!(a.get(s![range;2, 0])?, [0, 8]);
    let mut c = np::zeros((3, 4), ())?;
    c.slice_mut(s![::2, 0])?.fill(1)?;
    c.set(s![1, 1::2], &a.get(s![0, 1::2])?)?;
    assert_eq!(c, [[1, 0, 0, 0], [0, 1, 0, 3], [1, 0, 0, 0]]);
    Ok(())
}

#[test]
fn options() -> np::Result<()> {
    fn total(a: &ArrayView<'_>, axis: Option<isize>) -> np::Result<Array> {
        a.sum(axis)
    }
    fn kept(a: &ArrayView<'_>, options: impl Into<np::Reduce>) -> np::Result<Array> {
        a.sum(options.into().keepdims(true))
    }
    let (a, n) = (numbers(), 2usize);
    let mask = a.greater(5);
    assert_eq!(a.sum(())?, 66);
    assert_eq!(a.sum(None)?, 66);
    assert_eq!(a.sum(0)?, [12, 15, 18, 21]);
    assert_eq!(a.sum(-1)?, [6, 22, 38]);
    assert_eq!(a.sum(n - 1)?, [6, 22, 38]);
    assert_eq!(a.sum((0, 1))?, 66);
    assert_eq!(a.sum([0, -1])?, 66);
    assert_eq!(a.sum(vec![0usize])?.shape(), [4]);
    assert_eq!(a.sum(&[0][..])?.shape(), [4]);
    assert_eq!(a.sum(Some(1))?.shape(), [3]);
    assert_eq!(a.sum(np::axis(0))?.shape(), [4]);
    assert_eq!(a.sum(np::axis(0).keepdims(true))?.shape(), [1, 4]);
    assert_eq!(a.sum(np::Reduce::new().keepdims(true))?, [[66]]);
    assert_eq!(a.sum(np::axis(-1).dtype(np::float32))?.dtype(), np::float32);
    assert_eq!(a.sum(np::Reduce::new().dtype("f4"))?.dtype(), np::float32);
    assert_eq!(a.max(np::axis(0).where_(&mask).initial(0))?, [8, 9, 10, 11]);
    let error = a.max(np::axis(0).initial(f64::NEG_INFINITY)).unwrap_err();
    assert_eq!(error.message(), "cannot convert float infinity to integer");
    assert_eq!(total(&a, None)?, 66);
    assert_eq!(total(&a, Some(0))?.shape(), [4]);
    assert_eq!(kept(&a, 0)?.shape(), [1, 4]);
    assert_eq!(kept(&a, ())?.shape(), [1, 1]);
    assert_eq!(kept(&a, np::axis(1).where_(&mask))?, [[0], [13], [38]]);
    let options = np::axis(0).where_(&mask);
    assert_eq!(a.sum(options.clone())?, a.sum(options)?);
    // A dtype that does not exist is reported by the function, not by the option.
    let error = a.sum(np::axis(0).dtype("f5")).unwrap_err();
    assert_eq!(error.message(), "data type 'f5' not understood");
    let error = a.max(np::axis(0).dtype("f4")).unwrap_err();
    assert_eq!(
        error.message(),
        "max() got an unexpected keyword argument 'dtype'"
    );
    for k in 0..a.ndim() {
        assert_eq!(a.sum(k)?.shape(), [a.shape()[1 - k]]);
    }
    Ok(())
}

/// Quantiles, histograms and derivatives take many different things as their first option.
#[test]
fn first_options() -> np::Result<()> {
    let a = np::array([[1.0, 2.0, 4.0], [6.0, 7.0, 9.0]]);
    let x = np::array([0.0, 1.0, 3.0]);

    np::median(&a, ())?;
    np::median(&a, 0)?;
    np::median(&a, (0, 1))?;
    np::median(&a, None)?;
    np::nanmedian(&a, np::axis(0).keepdims(true))?;
    np::percentile(&a, 50, ())?;
    np::percentile(&a, [5, 50, 95], 0)?;
    np::percentile(&a, vec![5.0, 95.0], [0, 1])?;
    np::quantile(&a, 0.5, "hazen")?;
    np::quantile(&a, &x / 3.0, np::Quantile::new().axis(1).method("lower"))?;
    np::average(&a, np::Average::new().axis(1).weights(&x))?;
    np::cov(&a, ())?;
    np::cov(&x, [1, 2, 3])?;
    np::corrcoef(&x, &x * 2.0)?;

    np::histogram(&a, ())?;
    np::histogram(&a, 5)?;
    np::histogram(&a, "auto")?;
    np::histogram(&a, [0, 5, 10])?;
    np::histogram(&a, vec![0.0, 5.0, 10.0])?;
    np::histogram(&a, &x)?;
    np::histogram(&a, np::linspace(0, 10, 3)?)?;
    np::histogram(&a, np::Histogram::new().bins(5).range((0, 10)))?;
    np::histogram(&a, np::Histogram::new().bins(&x).range([0.0, 10.0]))?;
    np::histogram2d(&x, &x, (3, 4))?;
    np::histogram2d(&x, &x, [3, 4])?;
    np::histogram2d(&x, &x, (&x, &x))?;
    np::histogram2d(&x, &x, [&x, &x])?;
    np::histogram2d(&x, &x, (2, &x))?;
    np::histogramdd(&a, vec![2, 2, 2])?;
    np::histogramdd(&a, vec![&x; 3])?;

    np::gradient(&x, ())?;
    np::gradient(&x, 0.5)?;
    np::gradient(&x, &x)?;
    np::gradients(&a, (1, &x))?;
    np::gradients(&a, np::Gradient::new().spacing((0.5, 2.0)).axis((0, 1)))?;
    np::trapezoid(&a, &x)?;
    np::trapezoid(&a, np::Trapezoid::new().dx(0.5).axis(0))?;
    np::interp(1.5, &x, [1, 2, 3], ())?;
    np::interp(&a, &x, &x, np::Interp::new().left(-1).right(np::nan))?;
    np::digitize(&a, &x, true)?;
    np::bincount([1, 2], [0.5, 0.5])?;
    np::unwrap(&x, np::Unwrap::new().period(360))?;
    np::angle(np::complex128::new(1.0, 2.0), true)?;
    np::kaiser(5, 14)?;
    np::hanning(a.size())?;
    Ok(())
}

#[test]
fn ufuncs() -> np::Result<()> {
    use np::ufunc::{ADD, DIVMOD, MULTIPLY, POWER, SQRT};
    let (a, n) = (np::array([1, 2, 3]), 10usize);
    assert_eq!(np::add(&a, &a)?, [2, 4, 6]);
    assert_eq!(np::add(1, &a)?, [2, 3, 4]);
    assert_eq!(np::add(n, a.clone())?, [11, 12, 13]);
    assert_eq!(np::add(1, 2.5)?, 3.5);
    assert_eq!(np::add([1, 2], vec![0.5, 1.5])?, [1.5, 3.5]);
    assert_eq!(np::add(&&a, &&1)?, [2, 3, 4]);
    assert_eq!(
        ADD.call((&a, 1), np::Call::new().where_([true, false, true]))?,
        [2, 0, 4]
    );
    assert_eq!(SQRT.call(4.0, ())?, 2.0);
    assert_eq!(ADD.reduce(&a, 0)?, 6);
    assert_eq!(MULTIPLY.outer([1, 2], [3, 4])?, [[3, 4], [6, 8]]);
    let (q, r) = np::divmod(&a, 2)?;
    assert_eq!((q, r), (np::array([0, 1, 1]), np::array([1, 0, 1])));
    let (q, _) = DIVMOD.call((&a, 2), ())?;
    assert_eq!(q, [0, 1, 1]);
    let sines = [&a, &a]
        .into_iter()
        .map(np::sin)
        .collect::<np::Result<Vec<_>>>()?;
    assert_eq!(sines[0], sines[1]);
    let table: Vec<(&str, fn(&Array) -> np::Result<Array>)> =
        vec![("sin", |x| np::sin(x)), ("cos", |x| np::cos(x))];
    assert_eq!((table[1].1)(&np::array(0))?, 1);
    let chained = ADD.call((&a, &a), ())?.sum(0)?.item::<f64>()?;
    assert_eq!(chained, 12.0);

    let mut c = np::zeros((2, 3), ())?;
    ADD.call_into((&a, 1), &mut c, ())?;
    assert_eq!(c, [[2, 3, 4], [2, 3, 4]]);
    ADD.call_into(
        (&a, 1),
        c.slice_mut(0)?,
        np::Call::new().where_([false, false, true]),
    )?;
    POWER.update(&mut c.slice_mut((.., 0))?, 2, ())?;
    SQRT.update(&mut c.slice_mut(1)?, ())?;
    assert_eq!(c.get((.., 0))?, [4, 2]);
    ADD.at(&mut c, (0, [1, 1, 2]), 10)?;
    assert_eq!(c.get(0)?, [4, 23, 14]);
    ADD.at(&mut c, s![[0, 1], ::2], 0.5)?;
    let (mut q, mut r) = (c.clone(), c.clone());
    DIVMOD.call_into((&c, 3), (&mut q, &mut r), ())?;
    let mut memory = vec![0.0; 3];
    SQRT.call_into([1, 4, 9], ArrayViewMut::new(&mut memory, 3)?, ())?;
    assert_eq!(memory, [1.0, 2.0, 3.0]);
    let (x, y) = (&mut np::zeros(2, ())?, &mut np::zeros((2, 2), ())?);
    DIVMOD.call_into(([7, 8], 3), (&mut *x, y.slice_mut(1)?), ())?;
    assert_eq!(
        (&*x, &*y),
        (&np::array([2, 2]), &np::array([[0, 0], [1, 2]]))
    );
    assert_eq!(SQRT.call(([4, 9],), ())?, [2, 3]);
    Ok(())
}

/// An output keeps its elements if the function fails, also one that shares its memory.
/// The type of a result depends on the size and the parameters, and nobody has to write it down.
#[test]
fn random_numbers() -> np::Result<()> {
    use np::random::{Choice, Draw};
    let mut rng = np::random::default_rng(42)?;
    let (n, words) = (4usize, ["a", "b", "c"]);
    let (means, sigma) = (np::array([0.0, 10.0]), 0.5);

    // One number.
    assert!(rng.random(())? < 1.0);
    assert!(rng.normal(0.0, 1.0, ())?.abs() < 100.0);
    assert!(rng.normal(0, 1, ())?.is_finite());
    assert!((rng.uniform(0.0, 1.0, ())? * 2.0).sqrt() < 1.5);
    assert!(words.contains(&words[rng.integers(0..words.len(), ())? as usize]));
    let dice = rng.integers(1..=6, ())? + rng.integers(1..=6, ())?;
    assert!((2..=12).contains(&dice));
    let hits = (0..1000).filter(|_| rng.random(()).unwrap() < 0.5).count();
    assert!(hits > 300 && hits < 700);
    let x: f64 = rng.exponential(sigma, ())?;
    assert!(x > 0.0);
    let largest = [1.0, 2.0]
        .iter()
        .map(|scale| rng.normal(0.0, scale, ()).unwrap());
    assert!(largest.fold(0.0, f64::max) < 100.0);

    // Arrays, because of the size.
    assert_eq!(rng.random(5)?.shape(), [5]);
    assert_eq!(rng.random((n, 2 * n))?.shape(), [4, 8]);
    assert_eq!(rng.random([2, 3])?.sum(0)?.shape(), [3]);
    assert_eq!(rng.random(means.shape())?.shape(), [2]);
    assert_eq!(rng.random(vec![n; 3])?.ndim(), 3);
    assert_eq!((rng.normal(0.0, sigma, n)? * 2.0 + 1.0).shape(), [4]);
    assert_eq!(rng.integers(0..n, 10)?.dtype(), np::int64);
    assert_eq!(rng.integers(100, (2, 2))?.shape(), [2, 2]);
    let single = Draw::new().size(3).dtype(np::float32);
    assert_eq!(rng.standard_normal(single)?.dtype(), np::float32);

    // Arrays, because of the parameters.
    assert_eq!(rng.normal(&means, 1.0, ())?.shape(), [2]);
    assert_eq!(rng.normal(&means, [1.0, 2.0], (5, 2))?.shape(), [5, 2]);
    assert_eq!(rng.normal(&means + 1.0, vec![1.0, 2.0], ())?.shape(), [2]);
    assert_eq!(rng.poisson(np::exp(&means)?, ())?.dtype(), np::int64);
    assert_eq!(rng.integers((0, [10, 100, 1000]), ())?.shape(), [3]);

    let chosen: String = rng.choice(words, ())?.item()?;
    assert!(words.contains(&chosen.as_str()));
    assert_eq!(rng.choice(&means, 5)?.shape(), [5]);
    let sample = rng.choice(100, Choice::new().size(10).replace(false))?;
    assert_eq!(sample.shape(), [10]);
    let mut deck: Vec<(char, u8)> = vec![('a', 1), ('b', 2), ('c', 3)];
    rng.shuffle(&mut deck, ())?;
    rng.shuffle(&mut deck[1..], ())?;
    assert_eq!(rng.permutation(n, ())?.sum(())?, 6);

    let handles = rng
        .spawn(3)?
        .into_iter()
        .map(|mut rng| std::thread::spawn(move || rng.random(10).and_then(|x| x.sum(()))));
    for handle in handles {
        assert!(handle.join().unwrap()?.item::<f64>()? < 10.0);
    }
    Ok(())
}

#[test]
fn outputs_after_errors() -> np::Result<()> {
    let original = np::array([1, 2, 3]);
    let mut a = original.clone();
    assert!(np::ufunc::SQRT.call_into([1, 4, 9], &mut a, ()).is_err());
    assert!(np::ufunc::ADD.call_into(([1, 2], 1), &mut a, ()).is_err());
    assert!(
        np::ufunc::ADD
            .reduce_into([[0.5; 2]; 2], &mut a, ())
            .is_err()
    );
    let mut b = original.clone();
    let (q, r) = (&mut a, &mut b);
    assert!(np::ufunc::DIVMOD.call_into((7.5, 2), (q, r), ()).is_err());
    assert_eq!((&a, &b), (&original, &original));
    assert!(np::shares_memory(&a, &original)?);
    np::ufunc::ADD.reduce_into([[1; 3]; 2], &mut a, ())?;
    assert_eq!((a, original), (np::array([2, 2, 2]), np::array([1, 2, 3])));
    Ok(())
}

#[test]
fn dtypes_of_new_arrays() -> np::Result<()> {
    // Lists of integers are what they are in Python, wherever they are written down.
    assert_eq!(np::array([1, 2, 3]).dtype(), np::int64);
    assert_eq!(np::array([[1, 2], [3, 4]]).dtype(), np::int64);
    assert_eq!(np::array([[1i32, 2], [3, 4]]).dtype(), np::int64);
    assert_eq!(np::asarray([1, 2]).dtype(), np::int64);
    assert_eq!(np::array(5).dtype(), np::int64);
    assert_eq!(Array::from([1, 2]).dtype(), np::int64);
    let small = np::zeros(2, np::int8)?;
    assert_eq!((&small + [1, 2]).dtype(), np::int64);
    assert_eq!(np::add(&small, [1, 2])?.dtype(), np::int64);
    // Data that has a type keeps it.
    assert_eq!(np::array(vec![1i32, 2]).dtype(), np::int32);
    assert_eq!(np::array(&[1i32, 2][..]).dtype(), np::int32);
    assert_eq!(ArrayView::new(&[1i32, 2], 2)?.dtype(), np::int32);
    assert_eq!((0i32..3).collect::<Array>().dtype(), np::int32);
    assert_eq!(np::array([1i16, 2]).dtype(), np::int16);
    assert_eq!(np::array([1u8, 2]).dtype(), np::uint8);
    assert_eq!(np::array([1.0, 2.0]).dtype(), np::float64);
    assert_eq!(np::array([1.0f32, 2.0]).dtype(), np::float32);
    assert_eq!(np::array([true, false]).dtype(), np::bool_);
    assert_eq!(np::array(true).dtype(), np::bool_);
    // Sizes are signed, so that differences of them are what they should be.
    let sizes = [1usize, 2];
    assert_eq!(np::array(sizes).dtype(), np::int64);
    assert_eq!(np::array(&sizes[..]).dtype(), np::int64);
    assert_eq!(np::array(sizes.to_vec()).dtype(), np::int64);
    assert_eq!(np::array(7usize).dtype(), np::int64);
    assert_eq!(np::array(sizes) - 2, [-1, 0]);
    assert_eq!(np::array([usize::MAX]).dtype(), np::uint64);
    assert_eq!(np::array(usize::MAX).dtype(), np::uint64);

    assert_eq!(np::array(["a", "bcd"]).dtype().to_string(), "<U3");
    assert_eq!(np::array("text").shape(), []);
    assert_eq!(np::array(vec!["a".to_string()]), ["a"]);
    assert_eq!(
        np::array("a b c".split(' ').collect::<Vec<_>>()),
        ["a", "b", "c"]
    );
    assert_eq!(np::array([[[1.0, 2.0]], [[3.0, 4.0]]]).shape(), [2, 1, 2]);
    assert_eq!(np::array(vec![[0.0; 3]; 5]).shape(), [5, 3]);
    assert_eq!(
        np::array(std::array::from_fn::<f64, 4, _>(|k| k as f64)),
        [0, 1, 2, 3]
    );
    assert_eq!(np::full(3, 7, ())?.dtype(), np::int64);
    assert_eq!(np::full(3, f64::NAN, ())?.dtype(), np::float64);
    assert_eq!(np::full(3, true, ())?.dtype(), np::bool_);
    assert_eq!(np::full((), numbers().get((1, 1))?, np::float32)?, 5);
    for dtype in ["f4", "<f4", "float32", "single"] {
        assert_eq!(np::zeros(1, dtype)?.dtype(), np::float32);
    }
    assert_eq!(np::zeros(1, small.dtype())?.dtype(), np::int8);
    Ok(())
}

#[test]
fn numbers_adapt_to_the_array() -> np::Result<()> {
    let (a, n) = (np::ones(3, np::float32)?, 2usize);
    for product in [
        &a * 2,
        &a * 2.0,
        &a * 2.0f64,
        2 * &a,
        2.0 * &a,
        &a * n,
        &a * 2u8,
        &a * n,
    ] {
        assert_eq!(product.dtype(), np::float32);
        assert_eq!(product, [2, 2, 2]);
    }
    assert_eq!((np::zeros(1, np::uint8)? + 1).dtype(), np::uint8);
    assert_eq!((np::zeros(1, np::int64)? * 0.5).dtype(), np::float64);
    assert_eq!(
        (np::zeros(1, np::int8)? + n as f64 / 2.0).dtype(),
        np::float64
    );
    assert_eq!((&a + vec![1.0; 3]).dtype(), np::float64);
    assert_eq!((&a + np::array(1.0)).dtype(), np::float64);
    Ok(())
}

#[test]
fn operators() -> np::Result<()> {
    let (a, b) = (numbers(), np::ones((3, 4), ())?);
    let (n, dt, v) = (2usize, 0.5, vec![1.0, 2.0, 3.0, 4.0]);
    let mask = a.greater(5);
    let view = a.get(1)?;
    assert_eq!(&a + &b, a.clone() + b.clone());
    assert_eq!(&a + 1 + &b * 2.0, &a + 3);
    assert_eq!(-(&a + &b), -1 - &a);
    assert_eq!(!&mask, a.less_equal(5));
    assert_eq!((!&mask & a.greater(2)).sum(1)?, [1, 2, 0]);
    assert_eq!((&a << 1 >> 2u8).get(0)?, [0, 0, 1, 1]);
    assert_eq!((&a + [1, 2, 3, 4]).get(0)?, [1, 3, 5, 7]);
    assert_eq!(&a + &v, &a + &v[..]);
    assert_eq!(&view + &a, &a + &view);
    assert_eq!(&view * n as f64, &view * n);
    assert_eq!(1.0 / (1.0 + np::exp(-np::array(0.0))?), 0.5);
    assert_eq!((dt * &a + (1.0 - dt) * &b).sum(())?.item::<f64>()?, 39.0);
    let next = &a + dt * &b + 0.5 * dt * dt * &b;
    assert_eq!(next.get(0)?, [0.625, 1.625, 2.625, 3.625]);
    let total = [&a, &a]
        .into_iter()
        .fold(np::zeros(4, ())?, |total, x| total + x);
    assert_eq!(total, &a * 2);
    let scaled: Vec<Array> = v.iter().map(|k| &a * k).collect();
    assert_eq!(scaled[1], &a * 2);
    let z = (&a - a.min(())?) / (a.max(())? - a.min(())?);
    assert_eq!(z.get((2, 3))?, 1.0);
    let e = &a + 1;
    let e = 2 * e;
    let e = if n > 1 { e - 1 } else { 1 - e };
    assert_eq!(e.get(0)?, [1, 3, 5, 7]);
    let f = |x: &Array| 1.0 - x * 2;
    assert_eq!(f(&a).get((0, 1))?, -1.0);
    assert_eq!(
        np::complex128::new(0.0, 1.0) * np::array(np::complex128::new(0.0, 1.0)),
        -1
    );
    assert_eq!(7 % np::array([4, 5]), [3, 2]);
    assert_eq!(np::array([7, -7]).floor_divide(2), [3, -4]);
    assert_eq!(np::array([1, 2]).pow([3, 4]), [1, 16]);
    assert_eq!(np::array([[1, 2], [3, 4]]).matmul([1, 1]), [3, 7]);
    assert_eq!(np::array([1, -2]).abs(), [1, 2]);
    Ok(())
}

#[test]
fn operators_that_assign() -> np::Result<()> {
    let a = numbers();
    let mut c = np::zeros((3, 4), ())?;
    c += 1;
    c += &a;
    c *= 2.0;
    c -= [1, 2, 3, 4];
    assert_eq!(c.get(0)?, [1, 2, 3, 4]);
    c /= c.get(0)?;
    c += &a * 2;
    *c.slice_mut((.., 0))? += &a.get((.., 0))?;
    *c.slice_mut(s![::2])? *= 0.5;
    *c.slice_mut(1..)? -= 1;
    assert_eq!(c.get(0)?, [0.5, 1.5, 2.5, 3.5]);
    let mut bits = np::array([6, 7]);
    bits <<= 1;
    bits |= 1;
    bits &= np::array([4, 15]);
    bits ^= 1;
    bits >>= 1;
    bits %= 5;
    assert_eq!(bits, [2, 2]);

    let mut part = c.slice_mut(0)?;
    part += 1;
    part.fill(2)?;
    part *= [4, 3, 2, 1];
    *part.slice_mut(0)? += 1;
    part.sort(())?;
    assert_eq!((&part + 1).get(-1)?, 10);
    assert_eq!(2 * &part, part.view() * 2);
    assert_eq!(part, [2, 4, 6, 9]);
    part.set(0, 7)?;
    assert_eq!(c.get(0)?, [7, 4, 6, 9]);

    let mut data = vec![0.0; 6];
    let mut view = ArrayViewMut::new(&mut data, (2, 3))?;
    view += 1;
    *view.slice_mut((0, 1))? += 5;
    data[0] = -1.0;
    assert_eq!(data, [-1.0, 6.0, 1.0, 1.0, 1.0, 1.0]);

    let mut c = numbers();
    c.set((.., 0), 0)?;
    c.set((.., 1), &a.get((.., 2))?)?;
    c.set(a.greater(9), -1)?;
    c.set([0, 1], [1, 2, 3, 4])?;
    c.set(1, c.get(0)? * 2)?;
    c.update((.., 3), |x| x * 10)?;
    assert_eq!(c, [[1, 2, 3, 40], [2, 4, 6, 80], [0, 10, -1, -10]]);
    for k in 0..3 {
        let next = c.get(k)? * 2;
        c.set((k + 1) % 3, next)?;
    }
    assert_eq!(c.get(0)?, [8, 16, 24, 320]);
    Ok(())
}

#[test]
fn elements() -> np::Result<()> {
    let (a, v) = (numbers(), vec![1.0, 2.0]);
    let sum: f64 = a.sum(())?.item()?;
    assert_eq!(sum, a.sum(())?.item::<f64>()?);
    let x: f64 = a.at((0, 1))?;
    assert_eq!(x + a.at::<f64>((0, -1))?, 4.0);
    assert_eq!(a.get((0, 1))?.item::<i64>()?, 1);
    if a.greater(100).sum(())?.truth()? || a.sum(())?.item::<f64>()? > 1e6 {
        unreachable!("these are small numbers");
    }
    assert_eq!(a.to_vec::<f64>()?.len(), 12);
    let numbers: Vec<u8> = a.get(0)?.to_vec()?;
    assert_eq!(numbers, [0, 1, 2, 3]);
    let [x, y, z] = a.get((.., 0))?.unpack::<f64, 3>()?;
    assert_eq!((x, y, z), (0.0, 4.0, 8.0));
    let [first, second, third] = a.unpack::<Array, 3>()?;
    assert_eq!(first + second + third, a.sum(0)?);
    assert_eq!(a.iter::<f64>()?.sum::<f64>(), 66.0);
    assert_eq!(a.iter::<f64>()?.fold(f64::INFINITY, f64::min), 0.0);
    assert_eq!(a.iter()?.filter(|x: &i64| *x > 5).count(), 6);
    assert_eq!(
        a.iter()?.map(|x: f64| x.sqrt()).collect::<Vec<_>>().len(),
        12
    );
    let mut total = 0.0f64;
    for x in a.iter::<f64>()? {
        total += x;
    }
    for (x, y) in np::array(&v).iter::<f64>()?.zip(&v) {
        assert_eq!(x, *y);
    }
    assert_eq!(total, sum);
    let names = np::array(["a", "bc"]);
    assert_eq!(names.to_vec::<String>()?, ["a", "bc"]);
    assert_eq!(names.get(0)?.item::<String>()?, "a");
    for name in names.iter::<String>()? {
        assert!(!name.is_empty());
    }

    let typed = a.typed::<i64>()?;
    assert_eq!(typed[(0, 1)] + typed[(1, 0)], 5);
    assert_eq!(typed.iter().sum::<i64>(), 66);
    assert_eq!(typed.as_slice().unwrap()[11], 11);
    let column = a.get((.., 1))?;
    assert_eq!(column.typed::<i64>()?[2], 9);
    let order = np::argsort(&a.get(0)?, ())?;
    for k in order.to_vec::<usize>()? {
        assert_eq!(a.at::<usize>((0, k))?, k);
    }
    Ok(())
}

#[test]
fn rows() -> np::Result<()> {
    let a = numbers();
    for (i, row) in a.rows()?.enumerate() {
        assert_eq!(row.sum(())?, a.get(i)?.sum(())?);
    }
    for row in &a {
        assert_eq!(row.shape(), [4]);
    }
    let mut c = np::zeros((3, 4), ())?;
    for (i, row) in (&a).into_iter().enumerate() {
        c.set(i, &row * 2)?;
    }
    assert_eq!(c, &a * 2);
    for mut row in &mut c {
        row /= 2;
        row.set(0, -1)?;
    }
    assert_eq!(c.get((.., 0))?, [-1, -1, -1]);
    let halves: Vec<Array> = (&a).into_iter().map(|row| row / 2).collect();
    assert_eq!(np::stack(&halves, 0)?, &a / 2);
    let sum = a
        .into_iter()
        .fold(np::zeros(4, ())?, |total, row| total + row);
    assert_eq!(sum, [12, 15, 18, 21]);
    Ok(())
}

#[test]
fn lists_of_arrays() -> np::Result<()> {
    fn join(arrays: &[ArrayView<'_>]) -> np::Result<Array> {
        np::concatenate(arrays, 0)
    }
    let (a, data) = (numbers(), [1.0, 2.0, 3.0, 4.0]);
    let (row, view) = (a.get(0)?, ArrayView::from(&data));
    assert_eq!(np::concatenate([&a, &a], 0)?.shape(), [6, 4]);
    assert_eq!(
        np::concatenate(vec![a.clone(), a.clone()], 1)?.shape(),
        [3, 8]
    );
    assert_eq!(
        np::concatenate((&row, &view, [1, 2], vec![0.5]), 0)?.shape(),
        [11]
    );
    assert_eq!(np::concatenate(&a, 0)?.shape(), [12]);
    assert_eq!(join(&[a.view(), a.get(1..)?])?.shape(), [5, 4]);
    let parts: Vec<ArrayView<'_>> = (0..3).map(|k| a.get(k)).collect::<np::Result<_>>()?;
    assert_eq!(np::stack(&parts, 0)?, a);
    assert_eq!(np::concatenate(&parts[1..], 0)?.shape(), [8]);
    assert_eq!(
        np::stack(vec![vec![1.0, 2.0], vec![3.0, 4.0]], 1)?,
        [[1.0, 3.0], [2.0, 4.0]]
    );
    let different: Vec<&dyn ArrayLike> = vec![&row, &[1, 2], &view];
    assert_eq!(np::concatenate(&different, 0)?.shape(), [10]);
    let boxed: [Box<dyn ArrayLike>; 2] = [Box::new(row), Box::new(1.0)];
    assert_eq!(np::sum(&*boxed[0], ())?, 6);
    let mut all = Vec::new();
    for k in 0..3 {
        all.push(a.get(k)? * k);
    }
    assert_eq!(np::stack(&all, 0)?.get(1)?, [4, 5, 6, 7]);
    let [rows, columns] = np::nonzero(a.greater(9))?.unpack()?;
    assert_eq!((rows, columns), (np::array([2, 2]), np::array([2, 3])));
    let mut c = a.clone();
    let at = np::nonzero(a.greater(9))?;
    c.set(&at, a.get(&at)? * 2)?;
    assert_eq!(c.get(2)?, [8, 9, 20, 22]);
    Ok(())
}

#[test]
fn algebra() -> np::Result<()> {
    use np::linalg::{self, norm};
    let a = np::array([[4.0, 1.0], [1.0, 3.0]]);
    let (x, tuple) = (np::array([1.0, 2.0]), ([1, 2], [3, 4]));
    let list = vec![a.view(), x.view()];
    assert_eq!(np::einsum("ii", &a, ())?, 7);
    assert_eq!(np::einsum("ii", a.view(), ())?, 7);
    assert_eq!(np::einsum("ij,j", [&a, &x], ())?, [6, 7]);
    assert_eq!(np::einsum("ij,j", (&a, [1, 2]), ())?, [6, 7]);
    assert_eq!(np::einsum("ij,j", &list, true)?, [6, 7]);
    assert_eq!(np::einsum("ij,j", &list[..], "optimal")?, [6, 7]);
    assert_eq!(np::einsum("ij,j,", (&a, &x, 2), ("greedy", 1e6))?, [12, 14]);
    assert_eq!(
        np::einsum("i,i", tuple, np::Einsum::new().optimize(true))?,
        11
    );
    let (path, _) = np::einsum_path("ij,j", &list, "greedy")?;
    assert_eq!(np::einsum("ij,j", &list, &path)?, [6, 7]);
    assert_eq!(np::einsum("ij,j", &list, path)?, [6, 7]);

    assert_eq!(norm([3, 4], ())?.item::<f64>()?, 5.0);
    assert_eq!(norm(&a, 1)? + norm(&a, 1.0)?, 10);
    assert_eq!(norm(&a, np::inf)?, norm(&a, -1)? + 1);
    assert_eq!(norm(&a, "fro")?, norm(&a, ())?);
    assert_eq!(norm(&a - &a, np::axis(0))?, [0, 0]);
    assert_eq!(norm(&a, np::axis(-1).keepdims(true).ord(1))?, [[5], [4]]);
    assert_eq!(
        linalg::vector_norm(&a, linalg::Norm::new().ord(1).axis(1))?,
        [5, 4]
    );
    assert!(
        linalg::cond(&a, ())?
            .less(linalg::cond(&a, "fro")?)
            .truth()?
    );

    let linalg::LstsqResult {
        x: solution, rank, ..
    } = linalg::lstsq(&a, &x, ())?;
    assert!(rank == 2 && np::allclose(a.matmul(&solution), &x, ())?);
    linalg::lstsq(&a, &x, -1)?;
    linalg::lstsq(&a, &x, 1e-10)?;
    assert_eq!(linalg::svd(&a, false)?.s.shape(), [2]);
    let (w, v) = linalg::eigh(&a, linalg::Triangle::Upper)?;
    assert!(np::allclose(a.matmul(&v), v * w, ())?);

    assert_eq!(np::tensordot(&a, &x, 1)?, [6, 7]);
    assert_eq!(np::tensordot(&a, &x, (0, 0))?, [6, 7]);
    assert_eq!(np::tensordot(&a, &x, ([-1], [0]))?, [6, 7]);
    assert_eq!(np::tensordot(&a, &a, ([0, 1], [0, 1]))?, 27);
    assert_eq!(np::tensordot(&a, &a, [[0, 1], [0, 1]])?, 27);

    let n = x.size();
    assert_eq!(np::fft::irfft(np::fft::rfft(&x, ())?, n)?, x);
    assert_eq!(np::fft::fft2(&a, (4, 4))?.shape(), [4, 4]);
    assert_eq!(np::fft::fft2(&a, [n, 3])?.shape(), [2, 3]);
    assert_eq!(np::fft::fft2(&a, a.shape())?.shape(), [2, 2]);
    assert_eq!(
        np::fft::fftfreq(n, 1.0 / 8.0)?,
        np::fft::fftfreq(2, 0.125f32)?
    );
    Ok(())
}

#[test]
fn blocks_and_parts() -> np::Result<()> {
    let (a, n, starts) = (numbers(), 2usize, vec![1usize, 2]);
    let square = a.get((..2, ..2))?;
    let whole = square.to_owned();
    // References to arrays and to views can be mixed in one list. Numbers need a tuple.
    assert_eq!(np::block([[&whole, &whole]])?.shape(), [2, 4]);
    assert_eq!(np::block([[&square, &square.t()]])?.shape(), [2, 4]);
    assert_eq!(np::block([[whole.view(), square.t()]])?.shape(), [2, 4]);
    let zeros = np::zeros([n, n], ())?;
    let system = np::block([[&whole, &whole.t()], [&whole.t(), &zeros]])?;
    assert_eq!(system.shape(), [4, 4]);
    assert_eq!(
        np::block(((&square, a.get((..2, ..1))?), (1, np::array([2, 3]))))?.shape(),
        [3, 3]
    );
    let rows: Vec<Vec<&Array>> = vec![vec![&whole; 3]; 2];
    assert_eq!(np::block(&rows)?.shape(), [4, 6]);
    assert_eq!(np::block(rows)?.shape(), [4, 6]);

    let [left, right] = np::split(&a, [n], 1)?.unpack()?;
    assert_eq!((left.shape(), right.shape()), (&[3, 2][..], &[3, 2][..]));
    assert_eq!(np::split(&a, a.shape()[0], ())?.len(), 3);
    assert_eq!(np::split(&a, &starts, ())?.len(), 3);
    assert_eq!(np::split(&a, &starts[1..], ())?.len(), 2);
    assert_eq!(np::split(&a, np::flatnonzero(a.get(0)?)?, ())?.len(), 4);
    // The parts keep the memory of an array that is gone.
    let parts = np::array_split(np::arange(5)?, 2, ())?;
    let sums: np::Result<Vec<i64>> = parts.iter().map(|part| part.sum(())?.item()).collect();
    assert_eq!(sums?, [3, 7]);

    assert_eq!(np::insert(&a, n, 0, 0)?.shape(), [4, 4]);
    assert_eq!(np::insert(&a, &starts, left, 1)?.shape(), [3, 6]);
    assert_eq!(
        np::delete(&a, a.greater(5), ()).unwrap_err().kind(),
        np::ErrorKind::Value
    );
    assert_eq!(
        np::delete(a.ravel()?, a.ravel()?.greater(5), ())?,
        np::arange(6)?
    );
    assert_eq!(np::delete(&a, 1.., 0)?, [[0, 1, 2, 3]]);
    let large = np::nonzero(a.get(1)?.greater(5))?;
    assert_eq!(np::delete(a.get(1)?, large, ())?, [4, 5]);
    assert_eq!(np::delete(a.get(0)?, a.argmax(1)?, ())?, [0, 1, 2]);
    assert_eq!(np::delete(&a, s![..;2], 1)?.shape(), [3, 2]);
    assert_eq!(np::broadcast_shapes((a.shape(), 4, (n, 1, 1)))?, [2, 3, 4]);
    assert_eq!(np::rot90(&a, n)?.shape(), [3, 4]);
    Ok(())
}

#[test]
fn padding() -> np::Result<()> {
    use np::Pad;
    let (a, h, w) = (numbers(), 1usize, 2usize);
    assert_eq!(np::pad(&a, h, ())?.shape(), [5, 6]);
    assert_eq!(np::pad(&a, (h, w), "edge")?.shape(), [6, 7]);
    assert_eq!(np::pad(&a, [[h, h], [w, w]], "reflect")?.shape(), [5, 8]);
    assert_eq!(
        np::pad(&a, ((0, h), (w, 0)), Pad::constant(-1.0))?.shape(),
        [4, 6]
    );
    assert_eq!(
        np::pad(&a, [(0, h), (w, 0)], Pad::constant(f64::NAN))?.shape(),
        [4, 6]
    );
    assert_eq!(np::pad(&a, vec![(0, h); a.ndim()], ())?.shape(), [4, 5]);
    assert_eq!(
        np::pad(&a, HashMap::from([(-1, (h, w))]), ())?.shape(),
        [3, 7]
    );
    assert_eq!(np::pad([1, 2], 1, Pad::linear_ramp((0, 3)))?, [0, 1, 2, 3]);
    Ok(())
}

#[test]
fn writing_through_functions() -> np::Result<()> {
    let mut a = numbers();
    let missing = a.greater(9);
    np::copyto(&mut a, 0, np::CopyTo::new().where_(&missing))?;
    np::copyto(a.slice_mut(0)?, [9, 9, 9, 9], ())?;
    np::copyto(&mut a.slice_mut((.., 0))?, 7, ())?;
    np::put(&mut a, 1, 5, ())?;
    np::place(&mut a, &missing, [1, 2])?;
    np::putmask(&mut a, &missing, 3)?;
    assert_eq!(a, [[7, 5, 9, 9], [7, 5, 6, 7], [7, 9, 3, 3]]);
    // The values may come from the array itself.
    let copy = a.clone();
    np::put_along_axis(&mut a, np::argsort(&copy, 1)?, copy, 1)?;
    assert_eq!(a.get(0)?, [5, 7, 9, 9]);
    for (i, j) in np::ndindex(a.shape())? {
        a.set((i, j), i * j)?;
    }
    for ((i, j), x) in np::ndenumerate(&a)? {
        let x: usize = x;
        assert_eq!(x, i * j);
    }
    for place in np::ndindex::<(usize, usize)>(a.shape())? {
        assert_eq!(a.at::<usize>(place)?, place.0 * place.1);
    }
    Ok(())
}

#[test]
fn choices_and_functions() -> np::Result<()> {
    let x = np::linspace(-2, 2, 5)?;
    let scale = 10.0;
    let y = np::select([x.less(0), x.greater(1)], (0, &x * scale), &x)?;
    assert_eq!(y, [0.0, 0.0, 0.0, 1.0, 20.0]);
    assert_eq!(
        np::select(vec![x.less(0)], vec![&x], -1)?.at::<f64>(4)?,
        -1.0
    );
    let y = np::piecewise(
        &x,
        [x.less(0)],
        (|x: Array| -x, |x: Array| np::sqrt(x * scale)),
    )?;
    assert_eq!(y.get(..3)?, [2.0, 1.0, 0.0]);
    let y = np::piecewise(
        &x,
        (x.less(0), x.greater(0)),
        [|x: Array| -x, |x: Array| x * 2],
    )?;
    assert_eq!(y, [2.0, 1.0, 0.0, 2.0, 4.0]);
    let y = np::piecewise(&x, x.less(0), (np::abs, 0.5))?;
    assert_eq!(y, [2.0, 1.0, 0.5, 0.5, 0.5]);
    assert_eq!(
        np::choose(x.greater(0).astype(np::int64)?, (&x, 0), ())?.sum(())?,
        -3.0
    );
    assert_eq!(np::extract(x.greater(0), &x)?, [1.0, 2.0]);

    let a = numbers();
    let mut calls = 0;
    let ranges = np::apply_along_axis(
        |row| {
            calls += 1;
            Ok(row.max(())? - row.min(())?)
        },
        1,
        &a,
    )?;
    assert_eq!(ranges, [3, 3, 3]);
    assert_eq!(calls, 3);
    let firsts = np::apply_along_axis(|column| column.at::<f64>(0), 0, &a)?;
    assert_eq!(firsts, [0.0, 1.0, 2.0, 3.0]);
    let halves = np::apply_along_axis(|row| row.get(..2), 1, &a)?;
    assert_eq!(halves, a.get((.., ..2))?);
    assert_eq!(np::apply_over_axes(np::max, &a, (0, 1))?, [[11]]);
    Ok(())
}

/// Functions of the user's own, with all kinds of parameters and results.
#[test]
fn functions_and_lifetimes() -> np::Result<()> {
    fn norm(x: impl ArrayLike) -> np::Result<f64> {
        let x = x.asarray();
        np::sqrt((&x * &x).sum(())?)?.item()
    }
    fn double(x: &dyn ArrayLike) -> np::Result<Array> {
        np::add(x, x)
    }
    fn center<'a>(x: impl np::IntoView<'a>) -> np::Result<Array> {
        let x = np::asarray(x);
        Ok(&x - x.mean(())?)
    }
    fn mean_of<T: Element>(x: &[T]) -> np::Result<Array> {
        np::mean(x, ())
    }
    fn times<T: Element + ArrayLike>(a: &ArrayView<'_>, x: T) -> Array {
        a * x
    }
    fn ndim(a: &ArrayView<'_>) -> usize {
        a.ndim()
    }
    fn first<'a>(x: &'a [f64], n: usize) -> np::Result<ArrayView<'a>> {
        ArrayView::from(x).reshape((n, -1))?.t().get(0)
    }
    fn part(a: &mut Array, i: usize) -> np::Result<ArrayViewMut<'_>> {
        a.slice_mut((.., i))
    }
    fn change(a: &mut Array) -> np::Result<()> {
        *a += 1;
        a.set(0, a.get(1)?)?;
        let n = a.ndim();
        *a.slice_mut(..)? += n;
        Ok(())
    }
    fn zero(mut a: ArrayViewMut<'_>) -> np::Result<()> {
        a += 1;
        a.fill(0)
    }
    fn longer<'a>(a: &ArrayView<'a>, b: &ArrayView<'a>) -> ArrayView<'a> {
        if a.size() > b.size() {
            a.clone()
        } else {
            b.clone()
        }
    }
    let (a, data) = (numbers(), vec![3.0, 4.0]);
    let view = ArrayView::from(&data);
    assert_eq!((norm(&a.get(0)?)?, norm([3, 4])?), (14f64.sqrt(), 5.0));
    assert_eq!((norm(&data)?, norm(&view)?, norm(-5)?), (5.0, 5.0, 5.0));
    assert_eq!(
        (double(&a)?, double(&1)?, double(&data)?),
        (&a * 2, np::array(2), np::array([6, 8]))
    );
    assert_eq!(
        (center([1, 3])?, center(&data)?),
        (np::array([-1, 1]), np::array([-0.5, 0.5]))
    );
    assert_eq!(
        (mean_of(&data)?, mean_of(&[1, 2])?),
        (np::array(3.5), np::array(1.5))
    );
    assert_eq!(times(&view, 2.0f32) + times(&view, 1), [9, 12]);
    assert_eq!((ndim(&a), ndim(&view), ndim(&a.t())), (2, 1, 2));
    assert_eq!(first(&data, 2)?, [3, 4]);
    assert_eq!(longer(&view, &a).ndim(), 2);
    let mut c = a.clone();
    part(&mut c, 0)?.fill(1)?;
    change(&mut c)?;
    assert_eq!(c.get((.., 0))?, [4, 4, 4]);
    zero(c.slice_mut(0)?)?;
    zero(c.view_mut()?)?;
    assert_eq!(c.greater(0).sum(())?, 0);

    // Views keep the memory alive. They are not affected by changes.
    let mut source = numbers();
    let turned = source.t();
    source.fill(0)?;
    drop(source);
    assert_eq!(turned.get(0)?, [0, 4, 8]);
    let row = {
        let borrowed = ArrayView::from(&data);
        borrowed.reshape((1, 2))?
    };
    assert_eq!(row, [[3, 4]]);
    Ok(())
}

#[test]
fn arrays_in_other_types() -> np::Result<()> {
    #[derive(Clone, Debug, PartialEq, Default)]
    struct Model {
        weights: Array,
        bias: Array,
    }
    impl Model {
        fn step(&mut self, gradient: &Array, rate: f64) -> np::Result<()> {
            self.weights -= gradient * rate;
            self.bias = &self.bias + 1;
            *self.weights.slice_mut(1)? *= 2;
            Ok(())
        }
    }
    struct Point {
        x: f64,
    }
    impl From<&Point> for Array {
        fn from(point: &Point) -> Array {
            np::array([point.x])
        }
    }
    let a = numbers();
    let mut model = Model {
        weights: np::ones(4, ())?,
        bias: np::array(0),
    };
    model.step(&a.get(1)?.into_owned(), 0.5)?;
    assert_eq!(model.weights, [-1.0, -3.0, -2.0, -2.5]);
    assert_eq!(model, model.clone());
    assert_ne!(model, Model::default());
    assert_eq!(np::sum(Array::from(&Point { x: 1.5 }), ())?, 1.5);

    let mut arrays = HashMap::from([("a", a.clone())]);
    *arrays.get_mut("a").unwrap() += 1;
    *arrays.entry("b").or_default() += 1;
    assert_eq!(arrays["a"], &a + 1);
    let shared = Rc::new(a.clone());
    assert_eq!(&*shared + 1, &a + 1);
    let locked = Mutex::new(a.clone());
    *locked.lock().unwrap() += 1;
    assert_eq!(*locked.lock().unwrap(), &a + 1);
    let mut pair = [a.clone(), a.clone()];
    let [x, y] = &mut pair;
    *x += &*y;
    assert_eq!(pair[0], &a * 2);

    let sums = std::thread::scope(|scope| {
        let threads = [0, 1].map(|axis| {
            let a = &a;
            scope.spawn(move || a.sum(axis))
        });
        threads.map(|thread| thread.join().unwrap())
    });
    let [columns, rows] = sums;
    assert_eq!(columns?.sum(())?, rows?.sum(())?);
    fn is_static<T: Send + Sync + Clone + 'static>() {}
    is_static::<Array>();
    let function: Box<dyn Fn(&Array) -> Array + Send + Sync> = Box::new(move |x| x * &a);
    assert_eq!(function(&np::array(0)).sum(())?, 0);
    Ok(())
}

#[test]
fn comparisons() -> np::Result<()> {
    let a = np::array([1.0, 2.0]);
    let data = vec![1.0, 2.0];
    assert!(a == [1, 2] && a == [1.0, 2.0] && a == data && a == data[..] && a == data);
    assert!(a != [1, 3] && a != [1, 2, 3] && a != 1 && a != ["1", "2"]);
    assert_eq!(np::array([true, false]), [true, false]);
    assert_eq!(np::array(["a"]), ["a"]);
    assert_eq!(a.equal(1), [true, false]);
    assert_eq!(a.not_equal(&data), [false, false]);
    assert_eq!(np::array(["a", "b"]).equal("a"), [true, false]);
    assert_eq!(np::array([true, false]).equal(true), [true, false]);
    // What cannot be compared is not equal. The ufunc is strict.
    assert_eq!(a.equal("x"), [false, false]);
    assert_eq!(a.not_equal("x"), [true, true]);
    assert!(
        np::ufunc::EQUAL
            .call((&a, "x"), ())
            .unwrap_err()
            .is(np::ErrorKind::Type)
    );
    assert_eq!(np::array([f64::NAN]).equal(f64::NAN), [false]);

    let mut points = np::zeros(3, [("x", "f8"), ("name", "U3")])?;
    points.field_mut("x")?.assign([1, 2, 3])?;
    points.field_mut("name")?.assign(["a", "b", "c"])?;
    let mut others = points.clone();
    others.field_mut("name")?.set(1, "z")?;
    assert_eq!(points.equal(&others), [true, false, true]);
    assert_eq!(points.not_equal(&others), [false, true, false]);
    assert_ne!(points, others);
    Ok(())
}

#[test]
fn strings_and_messages() -> np::Result<()> {
    fn strict() -> std::result::Result<f64, Box<dyn std::error::Error>> {
        let x: f64 = "1.5".parse()?;
        Ok(np::array([x, 2.0]).sum(())?.item()?)
    }
    let a = numbers();
    assert_eq!(strict().unwrap(), 3.5);
    assert_eq!(format!("{}", a.get(0)?), "[0 1 2 3]");
    assert_eq!(format!("{:?}", a.get(0)?), "array([0, 1, 2, 3])");
    assert_eq!(
        format!("{} {:?}", a.dtype(), a.dtype()),
        "int64 dtype('int64')"
    );
    let error = np::add(&a, [1, 2, 3]).unwrap_err();
    assert_eq!(
        error.message(),
        "operands could not be broadcast together with shapes (3,4) (3,) "
    );
    let location = error.location().unwrap();
    assert!(location.file().ends_with("usage.rs"), "{location}");
    Ok(())
}

#[test]
fn dates() -> np::Result<()> {
    let start = np::datetime64("2024-02-27", ())?;
    assert_eq!(start.dtype(), np::DType::datetime64("D")?);
    assert_eq!(start.shape(), []);
    let days = np::arange((&start, &start + 4))?;
    assert_eq!(
        format!("{days}"),
        "['2024-02-27' '2024-02-28' '2024-02-29' '2024-03-01']"
    );
    assert_eq!(&days - &start, np::array([0, 1, 2, 3]).astype("m8[D]")?);
    assert_eq!(days.get(-1)?.to_string(), "2024-03-01");
    assert_eq!(days.get(days.greater(&start))?.size(), 3);
    assert_eq!(days.max(())? - days.min(())?, np::timedelta64(3, "D")?);
    let hours = (np::datetime64("2024-01-01T12:30", ())? - np::datetime64("2024-01-01", "s")?)
        / np::timedelta64(1, "h")?;
    assert_eq!(hours, 12.5);
    assert_eq!(
        np::datetime64(19782, "D")?,
        np::datetime64("2024-02-29", ())?
    );
    assert_eq!(
        np::datetime64(&start, ("h", 2))?.dtype().datetime_data(),
        Some(("h", 2))
    );
    assert_eq!(np::timedelta64(90, "m")?.to_string(), "90 minutes");
    let steps = np::arange((&start, &start + 5, np::timedelta64(2, "D")?))?;
    assert_eq!(steps.get(s![:2])?, days.get(s![::2])?);
    assert_eq!(np::isnat(np::datetime64("NaT", ())?)?, np::array(true));
    let error = np::datetime64("2024-02-30", ()).unwrap_err();
    assert_eq!(
        error.message(),
        "Day out of range in datetime string \"2024-02-30\""
    );
    assert_eq!(
        np::datetime64("2024-02-29T12:30", "D")?.to_string(),
        "2024-02-29"
    );
    let error = np::timedelta64(1, "fortnight").unwrap_err();
    assert_eq!(
        error.message(),
        "Invalid datetime unit \"fortnight\" in metadata"
    );
    Ok(())
}

#[test]
fn ranges_from_arrays() -> np::Result<()> {
    let a = numbers();
    assert_eq!(np::arange(a.max(())?)?.size(), 11);
    assert_eq!(np::arange(a.max(())? + 1)?.size(), 12);
    assert_eq!(np::arange((1, a.get((0, 3))?))?, [1, 2]);
    assert_eq!(np::arange((0, a.max(())? / 2, 2))?, [0.0, 2.0, 4.0]);
    assert_eq!(np::arange(a.shape()[0])?, [0, 1, 2]);
    assert!(np::arange(&a).unwrap_err().is(np::ErrorKind::Type));
    Ok(())
}

/// The first example of the README, with what it prints.
#[test]
fn grids_and_joined_ranges() -> np::Result<()> {
    let (a, n, step) = (np::array([10, 20]), 3usize, 0.5);
    let (rows, columns) = (np::arange(2)?, vec![0, 1]);

    assert_eq!(np::r_((0, &a, 1..4))?, [0, 10, 20, 1, 2, 3]);
    assert_eq!(np::r_((&a, a.max(())?, n))?, [10, 20, 20, 3]);
    assert_eq!(np::r_((a.get(1..)?, 0..n))?, [20, 0, 1, 2]);
    assert_eq!(np::r_(((0, 2, step), true))?, [0.0, 0.5, 1.0, 1.5, 1.0]);
    assert_eq!(np::r_([&a, &a])?.size(), 4);
    assert_eq!(np::r_(vec![0..2, 5..7])?, [0, 1, 5, 6]);
    assert_eq!(np::c_((&a, 0..2, vec![7, 8]))?, [[10, 0, 7], [20, 1, 8]]);

    assert_eq!(np::mgrid((0..n, 0..2))?.shape(), [2, 3, 2]);
    assert_eq!(np::mgrid(((0, n), (0, 2, step), 5))?.shape(), [3, 3, 4, 5]);
    assert_eq!(np::ogrid([0..2, 0..n])?.len(), 2);
    let [y, x] = np::mgrid((0..2, np::points(0, 1, n)))?.unpack::<Array, 2>()?;
    assert_eq!((y + x).get((1, 1))?, 1.5);

    let [x, y] = np::meshgrid((&a, [0.5, 1.5]), "ij")?.unpack()?;
    assert_eq!((x * y).shape(), [2, 2]);
    let m = numbers();
    assert_eq!(m.get(np::ix_((&rows, &columns))?)?, [[0, 1], [4, 5]]);
    assert_eq!(m.get(np::ix_(([true, false, true], [0]))?)?, [[0], [8]]);

    let table = np::fromfunction(|[i, j]| 10 * i + j, (2, 3), ())?;
    assert_eq!(table.get((1, 2))?, 12.0);
    let fallible = np::fromfunction(|[i, j]| np::maximum(i, j), (n, n), np::int64)?;
    assert_eq!(fallible.get((2, 0))?, 2);
    assert_eq!(np::fromiter([1.5, 2.5], ())?, [1.5, 2.5]);
    assert_eq!(
        np::fromiter(columns.iter().copied(), "f4")?.dtype(),
        np::float32
    );

    let mut m = np::zeros((3, 3), ())?;
    np::fill_diagonal(&mut m, 1, ())?;
    np::fill_diagonal(m.slice_mut((..2, ..2))?, [5, 6], ())?;
    assert_eq!(np::diag(&m, ())?, [5.0, 6.0, 1.0]);
    assert_eq!(m.get(np::triu_indices(3, 1)?)?, [0.0; 3]);
    Ok(())
}

#[test]
fn questions_about_types() -> np::Result<()> {
    let a = np::array([1.5f32, 2.5]);
    assert!(np::issubdtype(a.dtype(), np::floating)?);
    assert!(np::issubdtype(a.dtype(), np::float32)? && np::issubdtype("i4", np::integer)?);
    assert!(np::isdtype(a.dtype(), ("integral", "real floating"))?);
    assert!(np::isdtype(a.dtype(), [np::float32, np::float64])?);
    assert_eq!(np::nan_to_num(&a, 0)?, a);
    assert_eq!(np::nan_to_num(np::nan, np::NanToNum::new().nan(-1))?, -1.0);
    assert_eq!(np::common_type([&a])?, np::float32);
    assert_eq!(np::logspace(0, 2, 3)?, np::geomspace(1, 100, 3)?);
    assert_eq!(np::frombuffer(&a.tobytes(())?, np::float32)?, a);
    assert_eq!(np::frombuffer(b"\x01\x02", "u1")?, [1, 2]);
    assert_eq!(
        (np::base_repr(10, 2)?, np::binary_repr(5u8, 8)?),
        ("1010".into(), "00000101".into())
    );
    assert_eq!(np::emath::sqrt(-4)?, np::complex128::new(0.0, 2.0));
    Ok(())
}

#[test]
fn introduction() -> np::Result<()> {
    let a = np::arange(12)?.reshape((3, 4))?;
    let b = np::array([0.5, 1.0, 1.5, 2.0]);
    let c = &a * &b + 1;
    assert_eq!(
        c.to_string(),
        "[[ 1.  2.  4.  7.]\n [ 3.  6. 10. 15.]\n [ 5. 10. 16. 23.]]"
    );
    let mean = c.mean(np::axis(0).keepdims(true))?;
    assert_eq!(format!("{mean:?}"), "array([[ 3.,  6., 10., 15.]])");
    Ok(())
}

/// The table "Coming from Python" of the README, line by line.
#[test]
fn coming_from_python() -> np::Result<()> {
    let (a, b) = (np::array([[1, 2], [3, 4]]), np::array([[1, 0], [3, 5]]));
    let (i, x, mask) = (0, 7, np::array([[true, false], [false, true]]));
    assert_eq!(np::zeros((2, 3), ())?.shape(), [2, 3]);
    assert_eq!(np::ones(5, np::float32)?.dtype(), np::float32);
    assert_eq!(np::arange((1, 10, 2))?, [1, 3, 5, 7, 9]);
    assert_eq!(a.get((1, 0))?, 3);
    assert_eq!(a.at::<f64>((1, 0))?, 3.0);
    let table = np::arange(12)?.reshape((3, 4))?;
    assert_eq!(table.get(s![1:-1, ::2])?, [[4, 6]]);
    assert_eq!(a.get(s![..., None])?.shape(), [2, 2, 1]);
    assert_eq!(a.get(a.greater(0))?, [1, 2, 3, 4]);
    assert_eq!(np::arange(3)?.get([0, 2, 2])?, [0, 2, 2]);
    let mut c = a.clone();
    c.set(i, x)?;
    assert_eq!(c, [[7, 7], [3, 4]]);
    *c.slice_mut(i)? += x;
    assert_eq!(c, [[14, 14], [3, 4]]);
    let mut c = c.astype(np::float64)?;
    c.update(&mask, |x| x * 0.5)?;
    assert_eq!(c, [[7, 14], [3, 2]]);
    c.assign(&b)?;
    assert_eq!(c, b);
    let points = np::zeros(3, [("x", "f8"), ("name", "U10")])?;
    assert_eq!(points.field("x")?, [0.0; 3]);
    assert_eq!(
        (&a + &b, &a / 2),
        (
            np::array([[2, 2], [6, 9]]),
            np::array([[0.5, 1.0], [1.5, 2.0]])
        )
    );
    assert_eq!(
        (-&a, !&a),
        (
            np::array([[-1, -2], [-3, -4]]),
            np::array([[-2, -3], [-4, -5]])
        )
    );
    assert_eq!(
        (a.pow(2), a.floor_divide(2)),
        (np::array([[1, 4], [9, 16]]), np::array([[0, 1], [1, 2]]))
    );
    assert_eq!(a.matmul(&b), [[7, 10], [15, 20]]);
    assert_eq!(a.equal(&b), np::array([[true, false], [true, false]]));
    assert_eq!(a.less(&b), np::array([[false, false], [false, true]]));
    assert!(a == a.clone() && a != b);
    assert_eq!((a.t().shape(), a.dtype()), (&[2, 2][..], np::int64));
    let [rows, columns] = table.dims()?;
    assert_eq!((rows, columns), (3, 4));
    let [x, y]: [f64; 2] = np::array([5, 6]).unpack()?;
    assert_eq!((x, y), (5.0, 6.0));
    let mut sums = Vec::new();
    for row in &a {
        sums.push(row.sum(())?.item::<f64>()?);
    }
    assert_eq!(sums, [3.0, 7.0]);
    assert_eq!(a.to_vec::<f64>()?, [1.0, 2.0, 3.0, 4.0]);
    assert!(a.any(())?.truth()?);
    assert_eq!((a.sum(())?, a.sum(0)?), (np::array(10), np::array([4, 6])));
    assert_eq!(a.sum(np::axis([0, 1]).keepdims(true))?, [[10]]);
    assert_eq!(np::array([1, 3]).std(np::Var::new().ddof(1))?, 2f64.sqrt());
    assert_eq!(np::concatenate([&a, &b], 1)?, [[1, 2, 1, 0], [3, 4, 3, 5]]);
    assert_eq!(np::nonzero(&mask)?.len(), 2);
    let sum = np::ufunc::ADD.call((&a, &b), np::Call::new().where_(&mask))?;
    assert_eq!(sum, [[2, 0], [0, 9]]);
    np::ufunc::ADD.call_into((&a, &b), &mut c, ())?;
    assert_eq!(c, [[2, 2], [6, 9]]);
    assert_eq!(np::ufunc::ADD.reduce(&a, ())?, [4, 6]);
    let mut counts = np::zeros(4, np::int64)?;
    np::ufunc::ADD.at(&mut counts, [1, 1, 3], 1)?;
    assert_eq!(counts, [0, 2, 0, 1]);
    // What is easy to miss.
    let mut mask = np::zeros(2, np::bool_)?;
    mask.set(0, true)?;
    assert_eq!(mask, np::array([true, false]));
    Ok(())
}

/// The table "Dtypes" of the README.
#[test]
fn table_of_dtypes() -> np::Result<()> {
    let slice: &[i32] = &[1, 2];
    for (array, dtype) in [
        (np::array([1, 2]), "i8"),
        (np::array(1), "i8"),
        (np::arange(5)?, "i8"),
        (np::array(vec![1, 2]), "i4"),
        (np::array(slice), "i4"),
        (np::array(vec![0usize]), "i8"),
        (np::array([0.5]), "f8"),
        (np::zeros(5, ())?, "f8"),
        (np::array([1.0f32]), "f4"),
        (np::array([true]), "?"),
        (np::array([1, 2]).equal([1, 3]), "?"),
        (np::array(["one", "two", "three"]), "U5"),
        (np::datetime64("2024-02-29", ())?, "M8[D]"),
    ] {
        assert_eq!(array.dtype(), np::dtype(dtype)?);
    }
    Ok(())
}

#[test]
fn files() -> np::Result<()> {
    use np::{GenFromTxt, LoadTxt, NpzFile, SaveTxt};
    let folder = std::env::temp_dir().join(format!("rustynumpy-usage-{}", std::process::id()));
    std::fs::create_dir_all(&folder)?;
    let (a, path) = (numbers(), folder.join("a.npy"));
    np::save(&path, &a)?;
    np::save(path.to_str().expect("UTF-8"), a.get((.., 0))?)?;
    np::save(path.clone(), [1.0, 2.0])?;
    np::save(std::fs::File::create(&path)?, 1)?;
    assert_eq!(np::load(&path)?, 1);
    assert_eq!(np::load(std::fs::File::open(&path)?)?, 1);
    assert_eq!(np::load(std::fs::read(&path)?)?, 1);
    let mut reader = std::io::BufReader::new(std::fs::File::open(&path)?);
    assert_eq!(np::load(&mut reader)?, 1);
    // Windows does not delete a file that is open.
    drop(reader);

    let archive = folder.join("b.npz");
    np::savez(&archive, ("a", &a))?;
    np::savez(&archive, [("a", &a), ("b", &a)])?;
    np::savez(&archive, vec![("a".to_owned(), a.clone())])?;
    np::savez_compressed(
        &archive,
        (("a", &a), ("epoch", 7), ("lr", 0.1), ("name", "x")),
    )?;
    let npz = NpzFile::open(&archive)?;
    assert_eq!(npz.files(), ["a", "epoch", "lr", "name"]);
    let epoch: i64 = npz.get("epoch")?.item()?;
    assert_eq!(epoch, 7);
    drop(npz);

    let mut text = Vec::new();
    np::savetxt(&mut text, &a, ())?;
    text.clear();
    np::savetxt(&mut text, &a, "%d")?;
    assert_eq!(np::loadtxt(&text, np::int64)?, a);
    text.clear();
    np::savetxt(
        &mut text,
        &a,
        SaveTxt::new()
            .fmt(["%d", "%.1f", "%g", "%s"])
            .delimiter(","),
    )?;
    let columns = LoadTxt::new().delimiter(",").usecols([0, 2]).skiprows(1);
    assert_eq!(np::loadtxt(&text, columns)?, [[4.0, 6.0], [8.0, 10.0]]);
    let columns = LoadTxt::new()
        .delimiter(',')
        .usecols(-1)
        .converter(-1, |s| s.len());
    assert_eq!(np::loadtxt(&text, columns)?, [1.0, 1.0, 2.0]);
    assert_eq!(np::loadtxt("1 2".as_bytes(), ())?, [1.0, 2.0]);
    let table = b"a,b\n1,x\n2,y";
    let named = GenFromTxt::new()
        .auto_dtype(true)
        .delimiter(",")
        .names(true);
    let table = np::genfromtxt(table, named.usecols("b"))?;
    assert_eq!(table.dtype().names().unwrap_or_default().len(), 1);

    np::testing::assert_allclose(&a, &a * (1.0 + 1e-9), 1e-7);
    np::testing::assert_allclose(a.flatten()?, a.to_vec::<f64>()?, ());
    np::testing::assert_equal(a.get((0, 1))?, 1, ());
    np::testing::assert_array_equal(&a, &a, format!("epoch {epoch}"));
    std::fs::remove_dir_all(&folder)?;
    Ok(())
}

#[test]
fn polynomials() -> np::Result<()> {
    use np::polynomial::{Chebyshev, Domain, Fit, Integ, Polynomial, polynomial::polyval};
    let x = np::linspace(0, 1, 5)?;
    let c = vec![1.0, 2.0, 3.0];
    assert_eq!(polyval(2, [1, 2, 3], ())?, 17);
    assert_eq!(polyval(&x, &c, ())?.shape(), [5]);
    assert_eq!(polyval([0.5], c.as_slice(), false)?.shape(), [1]);
    let p = Polynomial::new(&c, ())?;
    let q = Polynomial::new([0, 1], [-1, 1])?;
    assert_eq!(p.eval(2)?, 17);
    assert_eq!(p.eval(&x)?.shape(), [5]);
    assert_eq!(p.eval(&q)?, p);
    assert_eq!(p.eval(q.clone())?.degree(), 2);
    assert_eq!((2 * &p + 1 - &q * &q).coef(), [3, 4, 5]);
    assert_eq!((1.5 * p.clone() / 2 - [0.0, 1.0]).coef().shape(), [3]);
    assert_eq!((&p % &q + p.pow(2) * &x).degree(), 8);
    let mut sum = p.clone();
    sum += &q;
    sum -= 1;
    sum *= [1, 1];
    sum /= 2.0;
    assert_eq!(sum.eval(1)?, 6);
    assert_eq!(p.integ(Integ::new().k([1]).lbnd(0.0))?.deriv(())?, p);
    let options = Domain::new().domain([0, 10]).symbol("t");
    assert_eq!(Chebyshev::cast(&p, ())?.convert([0, 3])?.eval(2)?.ndim(), 0);
    assert_eq!(Chebyshev::basis(3, options)?.symbol(), "t");
    let shifted: Vec<Polynomial> = (0..3).map(|i| &p + i).collect();
    assert_eq!(shifted[2].coef().get(0)?, 3);

    let p = np::poly1d([1, 2, 3])?;
    assert_eq!(p.eval(2)?, 11);
    assert_eq!(p.eval(&p)?.order(), 4);
    let (quotient, rest) = &p / np::poly1d([1, 1])?;
    assert_eq!((quotient.order(), rest.order()), (1, 0));
    assert_eq!((2 * (&p / 2.0) - [1, 2, 3]).coeffs(), [0]);
    assert_eq!(np::polyval(p.coeffs(), &x)?.shape(), [5]);

    let y = vec![1.0, 3.0, 5.0, 7.0, 9.0];
    assert_eq!(np::polyfit(&x, &y, 1, ())?.shape(), [2]);
    assert_eq!(np::polyfit([0, 1, 2], [1, 3, 5], 1, 1e-9)?.shape(), [2]);
    let (_, cov) = np::polyfit_cov(&x, &y, 1, np::Polyfit::new().w([1, 1, 2, 1, 1]))?;
    assert_eq!(cov.shape(), [2, 2]);
    let line = Polynomial::fit(&x, y.as_slice(), 1, ())?;
    assert_eq!(line.roots()?.shape(), [1]);
    let (_, status) = Polynomial::fit_full(&x, &y, [0, 2], Fit::new().rcond(1e-9))?;
    assert_eq!(status.rank, 2);
    Ok(())
}

/// Options that can be given as a number, a range, a slice, a list, or a tuple.
#[test]
fn strings_as_people_write_them() -> np::Result<()> {
    use np::strings::{self, Justify};
    let a = np::array(["key=1", "k=22"]);
    let names = vec!["x".to_owned(), "yy".to_owned()];
    let (n, i) = (1usize, -2i32);
    assert_eq!(strings::find(&a, "=", ())?, [3, 1]);
    assert_eq!(strings::find(&a, "=", 2)?, [3, -1]);
    assert_eq!(strings::find(&a, "=", n..)?, [3, 1]);
    assert_eq!(strings::find(&a, "=", ..i)?, [-1, 1]);
    assert_eq!(strings::find(&a, "=", 0..2)?, [-1, 1]);
    assert_eq!(strings::find(&a, "=", (0, [4, 1]))?, [3, -1]);
    assert_eq!(strings::find("a=b", ["=", "b"], ())?, [1, 2]);
    assert_eq!(strings::str_len(&names)?, [1, 2]);
    assert_eq!(strings::str_len(names[0].as_str())?, 1);
    assert_eq!(strings::slice(&a, 1)?, ["k", "k"]);
    assert_eq!(strings::slice(&a, n)?, ["k", "k"]);
    assert_eq!(strings::slice(&a, ..1)?, ["k", "k"]);
    assert_eq!(strings::slice(&a, 1..)?, ["ey=1", "=22"]);
    assert_eq!(strings::slice(&a, ..)?, a);
    assert_eq!(strings::slice(&a, (1, 3))?, ["ey", "=2"]);
    assert_eq!(strings::slice(&a, (0, 5, 2))?, ["ky1", "k2"]);
    assert_eq!(strings::slice(&a, s![1:3])?, ["ey", "=2"]);
    assert_eq!(strings::slice(&a, s![::-1])?, ["1=yek", "22=k"]);
    assert_eq!(strings::strip(&a, "k")?, ["ey=1", "=22"]);
    assert_eq!(strings::ljust(&names, 3, ())?, ["x  ", "yy "]);
    assert_eq!(strings::ljust(&names, 3, ".")?, ["x..", "yy."]);
    assert_eq!(
        strings::ljust(&names, [1, 3], Justify::new().fillchar("."))?,
        ["x", "yy."]
    );
    assert_eq!(strings::replace(&a, "=", ": ", 1)?, ["key: 1", "k: 22"]);
    assert_eq!(strings::mod_("%d%%", 5)?, "5%");
    assert_eq!(strings::mod_("%d%%", [5, 6])?, ["5%", "6%"]);
    assert_eq!(strings::mod_("%s=%d", (&names, [5, 6]))?, ["x=5", "yy=6"]);
    assert_eq!(strings::mod_("%s %.1f %s", ("a", 0.5, true))?, "a 0.5 True");
    assert_eq!(strings::add(strings::multiply("ab", 2)?, "!")?, "abab!");
    let values = strings::partition(&a, "=")?.after.astype(np::int64)?;
    assert_eq!(values, [1, 22]);
    assert_eq!(
        a.get(strings::endswith(&a, "2", ())? & strings::startswith(&a, "k", ())?)?,
        ["k=22"]
    );
    Ok(())
}

#[test]
fn sets_and_dates_as_people_write_them() -> np::Result<()> {
    use np::{BusDay, IsIn, Roll, Unique};
    let a = np::array([[3, 1], [3, 1], [2, 1]]);
    assert_eq!(np::unique(&a, ())?, [1, 2, 3]);
    assert_eq!(np::unique(&a, 0)?, [[2, 1], [3, 1]]);
    assert_eq!(
        np::unique(&a, Unique::new().axis(0).equal_nan(false))?,
        [[2, 1], [3, 1]]
    );
    assert_eq!(np::unique_all(&a, ())?.counts, [3, 1, 2]);
    let (values, counts) = np::unique_counts(&a, 0)?;
    assert_eq!(
        (values.shape(), counts),
        (&[2usize, 2][..], np::array([1, 2]))
    );
    assert_eq!(a.get(np::isin(&a, [2, 3], ())?)?, [3, 3, 2]);
    assert_eq!(np::isin(&a, 1, IsIn::new().invert(true))?.sum(())?, 3);
    assert_eq!(np::intersect1d([4, 1], vec![1i64, 5], true)?, [1]);
    assert_eq!(np::setdiff1d(&a, [1], ())?, [2, 3]);

    assert_eq!(np::busday_count("2024-01-01", "2024-01-08", ())?, 5);
    assert_eq!(
        np::busday_offset("2024-01-06", 0, Roll::Forward)?.to_string(),
        "2024-01-08"
    );
    let work = BusDay::new().weekmask([true, true, true, true, false, false, false]);
    assert_eq!(np::is_busday(["2024-01-05"], work.clone())?, [false]);
    let calendar = np::busdaycalendar(work.holidays(&["2024-01-01"]))?;
    assert_eq!(np::is_busday(["2024-01-01"], &calendar)?, [false]);
    assert_eq!(
        np::is_busday("2024-01-02", calendar)?,
        np::array([true]).get(0)?
    );
    Ok(())
}

#[test]
fn printing_as_people_write_it() -> np::Result<()> {
    use np::{Array2String, FormatFloat, Formatter, PrintOptions};
    let a = np::array([1.0, 0.123456]);
    let digits = 2;
    assert_eq!(np::array_str(&a, 9)?.lines().count(), 2);
    assert_eq!(
        np::array2string(&a, Array2String::new().precision(digits).separator(","))?,
        "[1.  ,0.12]"
    );
    let options = Array2String::new().formatter(Formatter::new().float(|x| format!("{x:.1}")));
    assert_eq!(np::array2string(&a, options)?, "[1.0 0.1]");
    let text = np::printoptions(PrintOptions::new().precision(1), || a.to_string());
    assert_eq!(text, "[1.  0.1]");
    assert_eq!(np::printoptions(3, || a.to_string()), "[1.    0.123]");
    assert_eq!(np::format_float_positional(a.get(1)?, 2)?, "0.12");
    assert_eq!(np::format_float_positional(&a.max(())?, ())?, "1.");
    assert_eq!(
        np::format_float_scientific(1500, FormatFloat::new().exp_digits(1))?,
        "1.5e+3"
    );
    Ok(())
}

#[test]
fn masked_arrays() -> np::Result<()> {
    use np::ma::{self, masked};
    let data = np::array([[1.0, 2.0, -9.0], [4.0, -9.0, 6.0]]);
    let mut m = ma::masked_equal(&data, -9)?;
    assert_eq!(
        m,
        [[Some(1.0), Some(2.0), None], [Some(4.0), None, Some(6.0)]]
    );
    assert_eq!(m.sum(())?.item::<f64>()?, 13.0);
    let mean: f64 = m.mean(())?.item()?;
    assert_eq!(mean, 3.25);
    assert_eq!(m.get((0, 2))?, masked);
    assert_ne!(m.get((0, 1))?, masked);
    assert_eq!((&m - m.mean(0)?).get((0, 0))?, -1.5);
    assert_eq!(1.0 / &m * 2.0 + [1.0, 1.0, 1.0], 2.0 / &m + 1);
    assert_eq!(&data * &m, &m * data.view());
    assert_eq!((-&m).data().get(0)?.at::<f64>(0)?, -1.0);
    m += 1;
    m *= &data;
    m.set((0, 0), masked)?;
    m.set((1, ..), [Some(1), None, Some(2)])?;
    m.set((0, 1), 5)?;
    assert_eq!(m, [[None, Some(5.0), None], [Some(1.0), None, Some(2.0)]]);
    assert_eq!(m.get(m.greater(1))?.compressed()?, [5.0, 2.0]);
    assert_eq!(ma::sqrt(&m)?.filled(-1)?.get(1)?, [1.0, -1.0, 2f64.sqrt()]);
    assert_eq!(ma::where_(m.greater(1), &m, 0)?.sum(())?, 7.0);
    let values: Vec<Option<f64>> = m.get(0)?.to_vec()?;
    assert_eq!(values, [None, Some(5.0), None]);
    let from_iter: ma::MaskedArray = [Some(1), None].into_iter().collect();
    assert_eq!(from_iter, [Some(1), None]);
    assert_eq!(ma::concatenate((&m, [[1.0; 3]]), ())?.shape(), [3, 3]);
    assert_eq!(ma::median(&m, np::axis(1).keepdims(true))?, [[5.0], [1.5]]);
    let total: f64 = m
        .rows()?
        .filter_map(|row| row.sum(()).ok()?.item::<f64>().ok())
        .sum();
    assert_eq!(total, 8.0);
    let copy = m.clone();
    m.set(.., 0)?;
    assert_ne!(m, copy);
    Ok(())
}
