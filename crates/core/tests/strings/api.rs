//! What only calls from Rust can show: conversions of arguments, and outputs that NumPy would
//! write past the end of or read again.

use rustynumpy_core::cast::{CastInfo, CastLoop, CastOpts};
use rustynumpy_core::dtype::{DTypeClass, UserClass, UserDType};
use rustynumpy_core::dtype_ops::{DTypeOps, dtype_ops};
use rustynumpy_core::operand::Operand;
use rustynumpy_core::strings::chararray::{self, CharArray};
use rustynumpy_core::strings::fixed::{self, CodecOpts, StrSlice, StringArg, Translation};
use rustynumpy_core::ufunc::{UFuncOpts, table};
use rustynumpy_core::{DType, NdArray, Result, Scalar, bail, s};

/// An array of the given dtype.
fn array(texts: &[&str], dtype: &str) -> NdArray {
    let dtype: DType = dtype.parse().unwrap();
    let out = NdArray::zeros([texts.len()], dtype).unwrap();
    for (i, text) in texts.iter().enumerate() {
        out.set_i(i as i64, NdArray::from_scalar(&(*text).into())).unwrap();
    }
    out
}

fn texts(a: &NdArray) -> Vec<String> {
    let text = |i| match a.item_at(&[i as isize]).unwrap() {
        Scalar::Bytes(b) => String::from_utf8(b).unwrap(),
        text => text.as_text().unwrap().to_string(),
    };
    (0..a.size()).map(text).collect()
}

fn one(a: Result<NdArray>) -> String {
    a.unwrap().to_scalar().unwrap().as_text().unwrap().to_string()
}

#[test]
fn arguments() {
    let a = array(&["abcdef", "gh"], "U6");
    assert_eq!(texts(&fixed::slice(&a, 1..3).unwrap()), ["bc", "h"]);
    assert_eq!(texts(&fixed::slice(&a, 1i64..).unwrap()), ["bcdef", "h"]);
    assert_eq!(texts(&fixed::slice(&a, ..-1isize).unwrap()), ["abcde", "g"]);
    assert_eq!(texts(&fixed::slice(&a, ..).unwrap()), ["abcdef", "gh"]);
    let back = StrSlice { step: Some((-1).into()), ..Default::default() };
    assert_eq!(texts(&fixed::slice(&a, &back).unwrap()), ["fedcba", "hg"]);

    let word = String::from("word");
    assert_eq!(one(fixed::upper(&word)), "WORD");
    assert_eq!(one(fixed::upper(word)), "WORD");
    assert_eq!(fixed::str_len(b"abc").unwrap().item::<i64>().unwrap(), 3);
    assert_eq!(fixed::str_len(&b""[..]).unwrap().item::<i64>().unwrap(), 0);
    let arg = StringArg::from("a-b");
    assert_eq!(one(fixed::replace(&arg, "-", "+")), "a+b");
    assert_eq!(fixed::find(Operand::from("abc"), "c").unwrap().item::<i64>().unwrap(), 2);

    let shift = Translation::map(|c| {
        Ok(rustynumpy_core::strings::fixed::Replacement::Char(char::from_u32(c + 1).unwrap()))
    });
    assert_eq!(texts(&fixed::translate(&a, shift).unwrap()), ["bcdefg", "hi"]);
    let table: String = (0..128u8).map(|c| c.to_ascii_uppercase() as char).collect();
    assert_eq!(texts(&fixed::translate(&a, &table[..]).unwrap()), ["ABCDEF", "GH"]);
    let latin = CodecOpts { encoding: Some("cp1252".into()), ..Default::default() };
    assert_eq!(one(fixed::decode_with(b"\x80", &latin)), "€");

    let a = CharArray::from_array(array(&["ab", "c "], "U2")).unwrap();
    assert_eq!(texts(&(&a * 2).unwrap()), ["abab", "c c "]);
    assert_eq!(
        texts(&(a % "").unwrap_err().is_type_error().then(|| array(&["x"], "U1")).unwrap()),
        ["x"]
    );
}

/// One small call of the loops that the other tests do not reach, on memory in every order.
#[test]
fn all_loops() {
    for dtype in ["U4", ">U4", "S4"] {
        let forward = array(&["b-a", "x", "", "a-c-"], dtype);
        let a = forward.i(s![..;-1]).unwrap();
        let kind = &dtype[dtype.len() - 2..dtype.len() - 1];
        let text = |s| array(&[s], &format!("{kind}2"));
        let numbers =
            |a: Result<NdArray>| a.unwrap().astype(DType::I64).unwrap().to_vec::<i64>().unwrap();
        assert_eq!(numbers(fixed::str_len(&a)), [4, 0, 1, 3]);
        assert_eq!(numbers(fixed::find(&a, text("-"))), [1, -1, -1, 1]);
        assert_eq!(numbers(fixed::rfind(&a, text("-"))), [3, -1, -1, 1]);
        assert_eq!(numbers(fixed::count(&a, text("-"))), [2, 0, 0, 1]);
        assert_eq!(numbers(fixed::startswith(&a, text("a-"))), [1, 0, 0, 0]);
        assert_eq!(numbers(fixed::isalpha(&a)), [0, 0, 1, 0]);
        assert_eq!(numbers(fixed::less(&a, text("b"))), [1, 1, 0, 0]);
        assert_eq!(numbers(chararray::equal(&a, text("x "))), [0, 0, 1, 0]);
        let parts = fixed::partition(&a, text("-")).unwrap();
        assert_eq!(
            parts.map(|part| texts(&part)),
            [["a", "", "x", "b"], ["-", "", "", "-"], ["c-", "", "", "a"]]
        );
        let parts = fixed::rpartition(&a, text("-")).unwrap();
        assert_eq!(
            parts.map(|part| texts(&part)),
            [["a-c", "", "", "b"], ["-", "", "", "-"], ["", "", "x", "a"]]
        );
        assert_eq!(
            texts(&fixed::replace(&a, text("-"), text("..")).unwrap()),
            ["a..c..", "", "x", "b..a"]
        );
        assert_eq!(texts(&fixed::slice(&a, 1..3).unwrap()), ["-c", "", "", "-a"]);
        assert_eq!(texts(&fixed::upper(&a).unwrap()), ["A-C-", "", "X", "B-A"]);
    }
}

/// Arrays of empty scalars have room for a character: `np.add(np.str_(""), a).dtype`.
#[test]
fn empty_scalars() {
    let sizes = |empty: Operand, a: NdArray| {
        let sum = table::ADD.call([empty.clone(), a.into()]).unwrap();
        (empty.to_array().unwrap().dtype().clone(), sum.dtype().clone())
    };
    let u = || array(&["a", "b"], "U1");
    assert_eq!(sizes(Scalar::Str(vec![]).into(), u()), (DType::str_(1), DType::str_(2)));
    assert_eq!(sizes("".into(), u()), (DType::str_(1), DType::str_(2)));
    let s = array(&["a", "b"], "S1");
    assert_eq!(sizes(Scalar::Bytes(vec![]).into(), s), (DType::bytes(1), DType::bytes(2)));
    assert_eq!(fixed::multiply(b"", 1).unwrap().dtype(), &DType::bytes(1));
}

/// A dtype that is not NumPy's.
struct Other(DTypeOps);

impl UserDType for Other {
    fn class_name(&self) -> &str {
        "Other"
    }
    fn name(&self, _: &DType) -> String {
        "other".to_owned()
    }
    fn kind(&self) -> char {
        'V'
    }
    fn char(&self) -> char {
        'o'
    }
    fn itemsize(&self) -> usize {
        8
    }
    fn alignment(&self) -> usize {
        8
    }
    fn cast_info(&self, _: &DType, _: DTypeClass, _: Option<&DType>) -> Result<Option<CastInfo>> {
        Ok(None)
    }
    fn cast_loop(&self, _: &DType, _: &DType, _: CastOpts) -> Result<CastLoop> {
        bail!(Type, "no casts")
    }
    fn promote(&self, _: &DType, _: &DType) -> Result<Option<DType>> {
        Ok(None)
    }
    fn ops(&self) -> &DTypeOps {
        &self.0
    }
}

/// The message for such dtypes is that of `_is_user_defined_string_array`.
#[test]
fn arrays_of_other_dtypes() {
    let class = Box::leak(Box::new(Other(dtype_ops(&DType::VOID0))));
    let dtype = UserClass::register(class).unwrap().dtype(None);
    let message =
        |dtype: DType| fixed::upper(NdArray::zeros([1], dtype).unwrap()).unwrap_err().to_string();
    assert!(message(DType::I64).contains("string operation on non-string array"));
    assert!(
        message(dtype).contains("string comparisons are only allowed for dtypes with a scalar")
    );
}

/// Results that do not fit into `out=` are errors. NumPy writes past the end of the array.
#[test]
fn outputs_that_are_too_small() {
    for dtype in ["U", "S"] {
        let a = array(&["a\tb"], &format!("{dtype}3"));
        let text = |s| array(&[s], &format!("{dtype}1"));
        let calls: [(_, &[Operand]); 5] = [
            (&table::REPLACE, &[(&a).into(), text("a").into(), a.view().into(), 1.into()]),
            (&table::EXPANDTABS, &[(&a).into(), 8.into()]),
            (&table::CENTER, &[(&a).into(), 9.into(), text("*").into()]),
            (&table::LJUST, &[(&a).into(), 9.into(), text("*").into()]),
            (&table::ZFILL, &[(&a).into(), 9.into()]),
        ];
        for (ufunc, args) in calls {
            let around = NdArray::zeros([3], a.dtype()).unwrap();
            let middle = around.i(1..2).unwrap();
            let opts = UFuncOpts { out: vec![Some(middle)].into(), ..Default::default() };
            let e = ufunc.call_with(args, &opts).unwrap_err();
            assert!(e.to_string().contains("output string is too small"), "{}: {e}", ufunc.name());
            assert_eq!(texts(&around)[0], "");
            assert_eq!(texts(&around)[2], "");
        }
    }
}

/// Nothing remains of what was in a wider `out=`. NumPy may leave the characters behind the
/// result: `np.add(["a", "b"], "c", out=np.array(["wxyz"] * 2))` has the elements `"acyz"`.
#[test]
fn outputs_that_are_wider() {
    for dtype in ["U", "S"] {
        let a = array(&["a ", " b"], &format!("{dtype}2"));
        let calls: [(_, &[Operand], _); 6] = [
            (&table::ADD, &[(&a).into(), (&a).into()], ["a a ", " b b"]),
            (&table::MULTIPLY, &[(&a).into(), 1.into()], ["a ", " b"]),
            (&table::STRIP_WHITESPACE, &[(&a).into()], ["a", "b"]),
            (&table::STRIP_CHARS, &[(&a).into(), a.i(..1).unwrap().into()], ["", "b"]),
            (&table::ZFILL, &[(&a).into(), 3.into()], ["0a ", "0 b"]),
            (&table::EXPANDTABS, &[(&a).into(), 3.into()], ["a ", " b"]),
        ];
        for (ufunc, args, expected) in calls {
            let out = array(&["qrstuvwx"; 2], &format!("{dtype}8"));
            let opts = UFuncOpts { out: vec![Some(out.clone())].into(), ..Default::default() };
            ufunc.call_with(args, &opts).unwrap();
            assert_eq!(texts(&out), expected, "{}", ufunc.name());
        }
    }
}

/// The result is that of a call with a new output, whatever the output shares with the inputs.
#[test]
fn outputs_that_are_inputs() {
    let run = |ufunc: &rustynumpy_core::ufunc::UFunc, args: &[Operand], out: &NdArray| {
        let opts = UFuncOpts { out: vec![Some(out.clone())].into(), ..Default::default() };
        ufunc.call_with(args, &opts).unwrap();
        texts(out)
    };
    for dtype in ["U6", "S6", ">U6"] {
        let a = array(&["ab", "xyz"], dtype);
        let b = array(&["1", "23"], dtype);
        assert_eq!(run(&table::ADD, &[(&b).into(), (&a).into()], &a), ["1ab", "23xyz"]);
        let a = array(&["ab", "xyz"], dtype);
        assert_eq!(run(&table::ADD, &[(&a).into(), (&a).into()], &a), ["abab", "xyzxyz"]);
        let a = array(&["ab", "xyz"], dtype);
        assert_eq!(run(&table::MULTIPLY, &[(&a).into(), 2.into()], &a), ["abab", "xyzxyz"]);
        let a = array(&["ab", "b"], dtype);
        let args = [(&a).into(), (&b).into(), (&a).into(), 1.into()];
        let b = array(&["a", "b"], dtype);
        assert_eq!(run(&table::REPLACE, &args, &a), ["ab", "b"]);
        let args = [(&a).into(), (&b).into(), (&a).into(), 1.into()];
        assert_eq!(run(&table::REPLACE, &args, &a), ["abb", "b"]);
        let a = array(&["ab", "\tb"], dtype);
        assert_eq!(run(&table::EXPANDTABS, &[(&a).into(), 3.into()], &a), ["ab", "   b"]);
        let fill = array(&["*"], &dtype.replace('6', "1"));
        let a = array(&["ab", "x"], dtype);
        let args = [(&a).into(), 5.into(), fill.into()];
        assert_eq!(run(&table::CENTER, &args, &a), ["**ab*", "**x**"]);
        let a = array(&["-1", "x"], dtype);
        // NumPy: "0000" for both, because the zeros overwrite the text before it is moved.
        assert_eq!(run(&table::ZFILL, &[(&a).into(), 4.into()], &a), ["-001", "000x"]);
        // Parts of the same memory that are shifted.
        let a = array(&["a", "b", "c"], dtype);
        let (from, to) = (a.i(..2).unwrap(), a.i(1..).unwrap());
        assert_eq!(run(&table::ADD, &[(&from).into(), (&from).into()], &to), ["aa", "bb"]);
    }
}
