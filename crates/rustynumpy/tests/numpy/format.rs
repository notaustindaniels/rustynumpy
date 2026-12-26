//! `np.lib.format`: the format `.npy`.

use np::lib::format::{self, ArrayHeader};
use rustynumpy as np;

/// The header that a function writes.
fn written(write: impl FnOnce(&mut Vec<u8>) -> np::Result<()>) -> np::Result<Vec<u8>> {
    let mut file = Vec::new();
    write(&mut file)?;
    Ok(file)
}

#[test]
fn descr() {
    let t = test!(descr);
    let descr = |dtype: &str| format::dtype_to_descr(dtype);
    t.check(
        "repr(np.lib.format.dtype_to_descr(np.dtype('i4')))",
        descr("i4"),
    );
    t.check(
        "repr(np.lib.format.dtype_to_descr(np.dtype('>M8[25us]')))",
        descr(">M8[25us]"),
    );
    t.check(
        "repr(np.lib.format.dtype_to_descr(np.dtype('i4,(2,3)f8')))",
        descr("i4,(2,3)f8"),
    );
    let inner = np::dtype([("c", "U3"), ("d'\"", "?")]).unwrap();
    let nested = np::dtype([("ä", np::int32), ("b", inner)]).unwrap();
    t.check(
        "repr(np.lib.format.dtype_to_descr(np.dtype([('ä', 'i4'), ('b', [('c', 'U3'), ('d\\'\"', '?')])])))",
        format::dtype_to_descr(&nested),
    );
    // Gaps between the fields.
    let some = np::zeros(1, "i1,i8,f4").unwrap();
    let some = some.fields(["f0", "f2"]).unwrap().dtype();
    t.check(
        "repr(np.lib.format.dtype_to_descr(np.zeros(1, 'i1,i8,f4')[['f0', 'f2']].dtype))",
        format::dtype_to_descr(&some),
    );
    for dtype in [&nested, &np::dtype(">i2,(2,)U3").unwrap()] {
        let text = format::dtype_to_descr(dtype).unwrap();
        assert_eq!(format::descr_to_dtype(&text).unwrap(), *dtype);
    }

    let dtype = |descr: &str| format::descr_to_dtype(descr);
    t.check("np.lib.format.descr_to_dtype('<i4')", dtype("'<i4'"));
    t.check(
        "np.lib.format.descr_to_dtype([('a', '<i4'), ('b', '<f8', (2,))])",
        { dtype("[('a', '<i4'), ('b', '<f8', (2,))]") },
    );
    t.check(
        "str(np.lib.format.descr_to_dtype([(('title', 'a'), '<i4')]))",
        dtype("[(('title', 'a'), '<i4')]").unwrap().to_string(),
    );
    t.check(
        "str(np.lib.format.descr_to_dtype(('<i4', (2, 3))))",
        dtype("('<i4', (2, 3))").unwrap().to_string(),
    );
    for wrong in [
        "",
        "<i4",
        "[('a',)]",
        "'|O'",
        "{'names': ['a']}",
        "[('a', '<i4'), ('a', '<i4')]",
        "3",
        "'<U99999999999'",
        "[('a', '<i4', -1)]",
    ] {
        assert!(dtype(wrong).is_err(), "{wrong}");
    }
}

#[test]
fn versions() {
    let t = test!(versions);
    let a = t.given("a = np.arange(6.).reshape(2, 3)");
    t.check("written(np.lib.format.write_array, a, version=(1, 0))", {
        written(|file| format::write_array(file, &a, (1, 0)))
    });
    t.check("written(np.lib.format.write_array, a, version=(2, 0))", {
        written(|file| format::write_array(file, &a, (2, 0)))
    });
    t.check("written(np.lib.format.write_array, a, version=(3, 0))", {
        written(|file| format::write_array(file, &a, (3, 0)))
    });
    t.fails("written(np.lib.format.write_array, a, version=(4, 0))", {
        written(|file| format::write_array(file, &a, (4, 0)))
    });
    t.check("np.lib.format.magic(1, 0)", format::magic(1, 0).to_vec());
    for version in [(1, 0), (2, 0), (3, 0)] {
        let file = written(|file| format::write_array(file, &a, version)).unwrap();
        let mut reader = &file[..];
        assert_eq!(format::read_magic(&mut reader).unwrap(), version);
        assert_eq!(format::read_array(&file, ()).unwrap(), a);
    }
    t.fails(
        "np.lib.format.read_magic(io.BytesIO(b'\\x93NUMPX\\x01\\x00'))",
        format::read_magic(b"\x93NUMPX\x01\x00"),
    );
    t.fails(
        "np.lib.format.read_magic(io.BytesIO(b'\\x93NUM'))",
        format::read_magic(b"\x93NUM"),
    );
}

#[test]
fn headers() {
    let t = test!(headers);
    let a = np::zeros((2, 3), "f4").unwrap();
    let header = format::header_data_from_array_1_0(a.t());
    assert_eq!(
        (&header.shape[..], header.fortran_order),
        (&[3, 2][..], true)
    );
    let header = ArrayHeader::new([3, 5], false, np::int64).unwrap();
    t.check(
        "written(np.lib.format.write_array_header_1_0, {'shape': (3, 5), 'fortran_order': False, 'descr': '<i8'})",
        written(|file| format::write_array_header_1_0(file, &header)),
    );
    t.check(
        "written(np.lib.format.write_array_header_2_0, {'shape': (3, 5), 'fortran_order': False, 'descr': '<i8'})",
        written(|file| format::write_array_header_2_0(file, &header)),
    );
    let file = written(|file| format::write_array_header_1_0(file, &header)).unwrap();
    let mut reader = &file[format::MAGIC_LEN..];
    let found = format::read_array_header_1_0(&mut reader, ()).unwrap();
    assert_eq!(
        (found.shape, found.fortran_order, found.dtype),
        (vec![3, 5], false, np::int64)
    );
    assert!(reader.is_empty());
}

/// Headers that somebody else wrote.
#[test]
fn unusual_headers() {
    let t = test!(unusual_headers);
    let read = |header: &[u8], data: &[u8]| {
        let mut file = b"\x93NUMPY\x01\x00".to_vec();
        file.extend((header.len() as u16).to_le_bytes());
        file.extend([header, data].concat());
        np::load(&file)
    };
    // Python 2 wrote long integers.
    t.check(
        "np.load(io.BytesIO(b'\\x93NUMPY\\x01\\x00\\x3a\\x00' + b\"{'descr': '|u1', 'fortran_order': False, 'shape': (2L,), }\" + b'ab'))",
        read(b"{'descr': '|u1', 'fortran_order': False, 'shape': (2L,), }", b"ab"),
    );
    let of = |header: &[u8]| read(header, b"ab").unwrap_err();
    for header in [
        &b"{'descr': '|u1', 'fortran_order': False, 'shape': (2,)"[..],
        b"{'descr': '|u1', 'fortran_order': 0, 'shape': (2,)}",
        b"{'descr': '|u1', 'fortran_order': False, 'shape': 2}",
        b"{'descr': '|u1', 'fortran_order': False, 'shape': (-2,)}",
        b"{'descr': '|u1', 'fortran_order': False, 'shape': (3,)}",
        b"{'descr': '|u1', 'fortran_order': False, 'shape': (9223372036854775807, 9)}",
        b"{'descr': '|u1', 'fortran_order': False}",
        b"{'descr': '|u1', 'fortran_order': False, 'shape': (2,), 'x': 1}",
        b"{'descr': '|O', 'fortran_order': False, 'shape': (2,)}",
        b"{'descr': '|x1', 'fortran_order': False, 'shape': (2,)}",
        b"__import__('os')",
        b"\xff",
        b"",
    ] {
        assert_eq!(of(header).kind(), np::ErrorKind::Value, "{:?}", of(header));
    }
    let long = [
        &b"{'descr': '|u1', 'fortran_order': False, 'shape': (2,)}"[..],
        &[b' '; 10_000],
    ]
    .concat();
    assert!(of(&long).message().contains("max_header_size"));
    let deep = [&b"["[..]; 3000].concat();
    assert_eq!(of(&deep).kind(), np::ErrorKind::Value);
}
