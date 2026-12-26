//! Headers, right and wrong, and the descriptions of dtypes in them.

use std::io::Cursor;

use num_bigint::BigInt;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::io::npy::{
    ArrayHeader, Literal, MAX_HEADER_SIZE, descr_to_dtype, dtype_to_descr, magic,
    read_array_header, read_array_header_1_0, read_array_header_2_0, read_magic,
};
use rustynumpy_core::{ErrorKind, Result};
use rustynumpy_testkit::{Case, Value, golden, unknown};

fn read(case: &Case) -> Result<ArrayHeader> {
    let version = case.arg(0).shape();
    let text = case.arg(1).bytes();
    let limit = case.opt_arg(2).map_or(MAX_HEADER_SIZE, |a| a.usize());
    let mut data = Vec::new();
    if version[0] == 1 {
        data.extend(u16::try_from(text.len()).unwrap().to_le_bytes());
    } else {
        data.extend(u32::try_from(text.len()).unwrap().to_le_bytes());
    }
    data.extend(text);
    let mut stream = Cursor::new(data);
    match version[0] {
        1 => read_array_header_1_0(&mut stream, limit),
        2 => read_array_header_2_0(&mut stream, limit),
        _ => read_array_header(&mut stream, (3, 0), limit),
    }
}

fn parts(header: &ArrayHeader) -> (Value, Value) {
    let Literal::Tuple(shape) = header.shape_literal() else { panic!() };
    let shape = shape.iter().zip(&header.shape).map(|(literal, n)| match literal {
        Literal::Bool(b) => Value::Bool(*b),
        _ => Value::Int(n.to_string().parse::<BigInt>().unwrap()),
    });
    (Value::Tuple(shape.collect()), Value::Bool(header.fortran_order))
}

fn round_trip(dtype: &DType) -> Result<DType> {
    descr_to_dtype(&Literal::try_from(&dtype_to_descr(dtype)?)?)
}

/// Replay a case of `gen_npy_headers.py`.
pub fn call(case: &Case) -> Result<Value> {
    match case.op() {
        "header" => {
            let header = read(case)?;
            let (shape, order) = parts(&header);
            Ok(Value::Tuple(vec![shape, order, Value::DType(header.dtype)]))
        }
        "header_repr" => {
            let header = read(case)?;
            let (shape, order) = parts(&header);
            let dtype = Value::str(&format!("{:?}", header.dtype));
            Ok(Value::Tuple(vec![shape, order, dtype]))
        }
        "rejected" => {
            assert_eq!(read(case).unwrap_err().kind(), ErrorKind::Value);
            Ok(Value::Bool(true))
        }
        "raw_header" => {
            let mut stream = Cursor::new(case.arg(1).bytes());
            let header = match case.arg(0).usize() {
                1 => read_array_header_1_0(&mut stream, MAX_HEADER_SIZE)?,
                _ => read_array_header_2_0(&mut stream, MAX_HEADER_SIZE)?,
            };
            let (shape, order) = parts(&header);
            Ok(Value::Tuple(vec![shape, order, Value::DType(header.dtype)]))
        }
        "magic" => {
            let magic = magic(case.arg(0).i64(), case.arg(1).i64())?;
            Ok(Value::bytes(magic.to_vec()))
        }
        "read_magic" => {
            let (major, minor) = read_magic(&mut Cursor::new(case.arg(0).bytes()))?;
            Ok(Value::Tuple(vec![Value::int(major), Value::int(minor)]))
        }
        "descr" => {
            let descr = dtype_to_descr(&case.arg(0).dtype())?;
            Ok(Value::str(&Literal::try_from(&descr)?.repr()?))
        }
        "round_trip" => Ok(Value::DType(round_trip(&case.arg(0).dtype())?)),
        other => unknown(other),
    }
}

#[test]
fn headers() {
    golden!("npy_headers").run(call);
}

/// Literals can be parsed from any text, with errors for what is not one.
#[test]
fn literals_from_text() -> Result<()> {
    let parse = |text: &str| text.parse::<Literal>().and_then(|v| v.repr());
    assert_eq!(
        parse(" (1, 'a', [True, None], -2.5, 1+2j)")?,
        "(1, 'a', [True, None], -2.5, (1+2j))"
    );
    let e = parse("name").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Value);
    assert_eq!(e.message(), "malformed node or string on line 1: <ast.Name object>");
    for text in ["", "1 2", "(1", "$"] {
        let e = parse(text).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Syntax);
        assert_eq!(e.message(), "invalid syntax (<unknown>, line 1)");
    }
    Ok(())
}
