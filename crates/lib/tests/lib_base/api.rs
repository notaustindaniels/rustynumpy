//! Things that recorded calls do not show.

use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::{DType, ErrorKind, NdArray, Operand, Result, c128, s};
use rustynumpy_lib::apply::*;
use rustynumpy_lib::setops::*;

#[test]
fn results_of_unique_share_nothing_with_the_input() -> Result<()> {
    let a = NdArray::from([1i64, 2, 3]);
    let u = unique(&a)?;
    u.fill(0)?;
    assert_eq!(a.to_vec::<i64>()?, [1, 2, 3]);
    Ok(())
}

#[test]
fn vectorize_reports_wrong_calls() -> Result<()> {
    let two = Vectorize::new(|_| Ok((1i64, 2.5)));
    assert!(two.call(&[1.into()]).unwrap_err().to_string().contains("use call_with"));
    assert_eq!(two.call_with(&[1.into()], &[])?.len(), 2);
    let error = two.call_with(&[1.into()], &[("x".into(), 1.into())]).unwrap_err();
    assert!(error.is_type_error() && error.to_string().contains("keyword argument 'x'"));

    // NumPy silently leaves the outputs unset.
    let opts = VectorizeOpts { otypes: Some("dd".into()), ..Default::default() };
    let one = Vectorize::with_opts(|_| Ok(Nested::Tuple(vec![1i64.into_nested()])), &opts)?;
    let error = one.call_with(&[1.into()], &[]).unwrap_err();
    assert!(error.to_string().contains("wrong number of outputs from pyfunc: expected 2, got 1"));
    Ok(())
}

#[test]
fn vectorize_keeps_the_description() -> Result<()> {
    let opts = VectorizeOpts { doc: Some("Some doc".into()), ..Default::default() };
    assert_eq!(Vectorize::with_opts(|_| Ok(0i64), &opts)?.doc.as_deref(), Some("Some doc"));
    assert_eq!(Vectorize::new(|_| Ok(0i64)).doc, None);
    Ok(())
}
/// More results than fit into memory are an error, not the end of the process.
#[test]
fn vectorize_runs_out_of_memory() -> Result<()> {
    let side = NdArray::zeros(1 << 20, DType::U8)?;
    let args = [side.reshape([-1, 1, 1])?, side.reshape([-1, 1])?, side].map(Operand::from);
    for code in [None, Some(Otypes::from("b"))] {
        let one = Vectorize::with_opts(
            |_| Ok(1i64),
            &VectorizeOpts { otypes: code, ..Default::default() },
        )?;
        let error = one.call(&args).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Memory);
    }
    Ok(())
}

/// Every NaN is a value of its own, but all have one place in the hash table. Comparing each
/// with all others would take minutes.
#[test]
fn unique_of_many_nans() -> Result<()> {
    let n = if cfg!(miri) { 100 } else { 1 << 18 };
    let x = NdArray::from_elem(f64::NAN).astype(DType::C128)?.broadcast_to(n)?;
    assert_eq!(unique_values(&x)?.size(), n);
    Ok(())
}

/// Each row is an element with a field for every column. Looking at all fields for each of them
/// would take minutes.
#[test]
fn unique_of_long_rows() -> Result<()> {
    let columns = if cfg!(miri) { 10 } else { 100_000 };
    let rows = NdArray::from([1u8, 0, 1]).reshape([3, 1])?.broadcast_to([3, columns])?;
    let u = unique_with(&rows, &UniqueOpts { axis: 0.into(), ..Default::default() })?;
    assert_eq!(u.values.shape(), [2, columns]);
    assert_eq!(u.values.i(s![.., 0])?.to_vec::<u8>()?, [0, 1]);
    Ok(())
}

/// NumPy looks for equal numbers with the swapped bytes, and finds the wrong ones.
#[test]
fn unique_of_swapped_complex_numbers() -> Result<()> {
    let numbers = [(3.0, 0.0), (1.0, 2.0), (-0.0, 1.0), (0.0, 1.0), (1.0, 2.0), (f64::NAN, 0.0)];
    let x = NdArray::from(numbers.map(|(re, im)| c128::new(re, im)));
    let swapped = x.astype(DType::from_text(">c16", false)?)?;
    let y = unique(&swapped)?;
    assert_eq!(y.dtype(), swapped.dtype());
    let bits = |a: NdArray| -> Result<Vec<_>> {
        Ok(a.to_vec::<c128>()?.iter().map(|v| (v.re.to_bits(), v.im.to_bits())).collect())
    };
    assert_eq!(bits(y.astype(DType::C128)?)?, bits(unique(&x)?)?);
    assert_eq!(intersect1d(&swapped, &swapped)?.size(), 3);
    assert_eq!(setdiff1d(&swapped, &swapped)?.size(), 1);
    Ok(())
}

/// Small calls of everything with unsafe code, for Miri.
#[test]
fn unsafe_kernels() -> Result<()> {
    let numbers = NdArray::from([5i64, 1, 5, -3, 7, 1, 1, 0]);
    let part = numbers.i(s![..;-2])?;
    let options = UniqueOpts { sorted: false, ..Default::default() };
    for code in ["?", "b", "H", "i", "L", "f4", ">f8", "c8", "G", "S2", "U2", ">i4"] {
        let x = part.astype(DType::from_text(code, false)?)?;
        let distinct = if code == "?" { 2 } else { 3 };
        // Hashing does without loops for strings, but sorting needs them to find equal ones.
        if !["S2", "U2"].contains(&code) {
            assert_eq!(unique(&x)?.size(), distinct, "{code}");
        }
        assert_eq!(unique_with(&x, &options)?.values.size(), distinct, "{code}");
        let last: NdArray = Vectorize::new(|a| Ok(a[0].clone())).call(&[(&x).into()])?;
        assert_eq!(last.shape(), [4]);
    }
    let words = rustynumpy_core::create::array(["a", "bcd", "a", ""])?;
    let texts = words.astype(DType::from_text("T", false)?);
    if let Ok(texts) = texts {
        assert_eq!(unique_with(&texts, &options)?.values.size(), 3);
    }
    for invert in [false, true] {
        for other in [NdArray::from([1u8, 7]), NdArray::from([-3i16, 0, 5])] {
            let opts = IsinOpts { invert, kind: Some(IsinKind::Table), ..Default::default() };
            let found = isin_with(&part, &other, &opts)?;
            let sort = IsinOpts { kind: Some(IsinKind::Sort), ..opts };
            assert_eq!(found.to_vec::<bool>()?, isin_with(&part, &other, &sort)?.to_vec::<bool>()?);
        }
    }
    let grid = numbers.reshape([4, 2])?.t();
    let opts = VectorizeOpts { otypes: Some("dl".into()), ..Default::default() };
    let both = Vectorize::with_opts(|a| Ok((a[0].clone(), 1i64)), &opts)?;
    let out = both.call_with(&[(&grid).into()], &[])?;
    assert_eq!(out[0].strides(), [8, 16]);
    assert_eq!(out[1].to_vec::<i64>()?, [1; 8]);
    Ok(())
}
