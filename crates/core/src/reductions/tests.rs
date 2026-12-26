//! Small calls that reach all unsafe code of this directory, to be run under Miri. The values
//! of NumPy are in `tests/reductions`.

use super::*;
use crate::index::Slice;
use crate::{NdArray, Result};

/// A single number of any dtype.
fn number(a: &NdArray) -> Result<f64> {
    a.astype(crate::DType::F64)?.item::<f64>()
}

/// 0, 1, 2 ... in this shape.
fn counted<T: crate::element::Element>(shape: &[usize], as_: fn(usize) -> T) -> Result<NdArray> {
    let n = shape.iter().product();
    NdArray::from_vec((0..n).map(as_).collect()).reshape(shape)
}

#[test]
fn moments() -> Result<()> {
    for a in [counted(&[300], |i| i as f64)?, counted(&[300], |i| i as f32)?] {
        // Contiguous, reversed, and with gaps.
        let back = Slice { step: Some(-1), ..Slice::default() };
        let gaps = Slice { step: Some(3), ..Slice::default() };
        for (view, n) in [(a.clone(), 300.0), (a.i(back)?, 300.0), (a.i(gaps)?, 100.0)] {
            let step = 300.0 / n;
            let wanted = (n * n - 1.0) / 12.0 * step * step;
            assert_eq!(number(&view.mean(None)?)?, (n - 1.0) / 2.0 * step);
            assert!((number(&view.var(None)?)? / wanted - 1.0).abs() < 1e-6);
            assert!((number(&view.std(None)?)? / wanted.sqrt() - 1.0).abs() < 1e-6);
        }
        let square = a.reshape([20, 15])?;
        assert_eq!(square.mean(1)?.astype(crate::DType::F64)?.to_vec::<f64>()?[..2], [7.0, 22.0]);
        assert_eq!(square.var(0)?.astype(crate::DType::F64)?.to_vec::<f64>()?[0], 7481.25);
    }
    Ok(())
}

#[test]
fn positions() -> Result<()> {
    macro_rules! check {
        ($($t:ty)*) => {$(
            // Lanes that are copied to a buffer, in both directions, and short ones.
            for shape in [[40, 3], [3, 40], [5, 4]] {
                let a = counted(&shape, |i| (i % 23) as $t)?;
                for a in [a.clone(), a.t()] {
                    for axis in [0, 1] {
                        let at = a.argmax(axis)?;
                        assert_eq!(at.size(), a.size() / a.shape()[axis as usize]);
                        let lane = if axis == 0 { a.i(crate::s![.., 1])? } else { a.i(1)? };
                        let lane = lane.to_vec::<$t>()?;
                        let max = lane.iter().copied().fold(0 as $t, |a, b| if b > a { b } else { a });
                        let first = lane.iter().position(|x| *x == max).unwrap();
                        assert_eq!(at.to_vec::<i64>()?[1], first as i64);
                    }
                }
            }
        )*};
    }
    check!(u8 i16 f32 i64);
    let a = counted(&[4, 5], |i| i as f64)?;
    let out = NdArray::from_vec(vec![0i64; 8]);
    let gaps = Slice { step: Some(2), ..Slice::default() };
    let opts = ArgmaxOpts { out: Some(out.i(gaps)?), ..<_>::default() };
    a.argmin_with(1, &opts)?;
    a.argmax_with(1, &opts)?;
    assert_eq!(out.to_vec::<i64>()?, [4, 0, 4, 0, 4, 0, 4, 0]);
    Ok(())
}

/// Lanes that are too long for a buffer.
#[test]
#[cfg_attr(miri, ignore = "Miri ends when an allocation fails")]
fn long_lanes() -> Result<()> {
    let a = crate::array::broadcast_to(&NdArray::from_elem(1.0), [2, 1 << 45])?;
    let e = a.argmax(1).unwrap_err();
    assert_eq!(e.kind(), crate::error::ErrorKind::Memory);
    assert!(e.message().ends_with("shape (2, 35184372088832) and data type float64"));
    Ok(())
}

#[test]
fn elements_without_bytes() -> Result<()> {
    let fields = NdArray::zeros([3, 40], "S0,i4".parse::<crate::DType>()?)?;
    assert_eq!(fields.i("f0")?.argmax(0)?.to_vec::<i64>()?, [0; 40]);
    Ok(())
}

/// Objects are counted right if a comparison fails or the result is converted.
#[test]
#[ignore = "late: needs F-object"]
fn objects() -> Result<()> {
    use crate::object::{ObjectRef, value::Value};
    let list = |items: Vec<Value>| -> Result<NdArray> {
        crate::create::array(items.into_iter().map(ObjectRef::from).collect::<Vec<_>>())
    };
    let a = list(vec![Value::Float(1.5), Value::Bool(true), Value::Float(3.0)])?;
    assert_eq!(a.argmax(None)?.item::<i64>()?, 2);
    assert_eq!(number(&a.ptp(None)?)?, 2.0);
    assert_eq!(number(&a.std(None)?)?, 0.8498365855987975);
    // This crashes NumPy.
    let out = NdArray::zeros((), crate::DType::OBJECT)?;
    let opts = MeanOpts { dtype: Some(crate::DType::F64.into()), out: Some(out), ..<_>::default() };
    assert_eq!(number(&a.mean_with(None, &opts)?)?, 5.5 / 3.0);

    let a = list(vec![Value::Bytes(b"a".to_vec()), Value::Bytes(b"c".to_vec())])?;
    assert_eq!(a.reshape([1, 2])?.argmax(1)?.to_vec::<i64>()?, [1]);
    assert!(a.ptp(None).is_err());
    let a = list(vec![Value::Float(1.0), Value::Bytes(b"a".to_vec())])?;
    assert!(a.argmax(None).is_err() && a.reshape([1, 2])?.argmin(1).is_err());
    Ok(())
}

#[test]
fn others() -> Result<()> {
    let a = counted(&[3, 4], |i| i as f64)?;
    assert_eq!(a.trace()?.item::<f64>()?, 15.0);
    assert_eq!(a.ptp(0)?.to_vec::<f64>()?, [8.0; 4]);
    assert_eq!(counted(&[3], |i| i as i64)?.round(1)?.to_vec::<i64>()?, [0, 1, 2]);
    assert_eq!(
        crate::umath::ufuncs::DIVIDE.call([(&a).into(), 8.0.into()])?.round(1)?.to_vec::<f64>()?
            [..3],
        [0.0, 0.1, 0.2]
    );
    let opts = CumulativeSumOpts { axis: 1.into(), include_initial: true, ..<_>::default() };
    let sums = cumulative_sum_with(&a, &opts)?;
    assert_eq!(sums.to_vec::<f64>()?[..6], [0.0, 0.0, 1.0, 3.0, 6.0, 0.0]);
    assert!(allclose(&a, &a)? && array_equal(&a, &a)? && array_equiv(&a, a.i(..)?)?);
    Ok(())
}
