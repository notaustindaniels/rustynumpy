//! `np.rec`: arrays of records.

use np::rec::{self, FormatParser, FromFile, FromRecords};
use rustynumpy as np;

#[test]
fn formats() {
    let t = test!(formats);
    let parser = FormatParser::new;
    t.check(
        "np.rec.format_parser(['f8', 'i4', 'S5'], ['a', 'b', 'c'], []).dtype",
        { rec::format_parser(["f8", "i4", "S5"], ["a", "b", "c"], ()) },
    );
    t.check(
        "np.rec.format_parser('f8, i4, (2,)f4', 'a, b', []).dtype",
        { rec::format_parser("f8, i4, (2,)f4", "a, b", ()) },
    );
    t.check(
        "np.rec.format_parser('u1,i8', 'a,b', ['A', 'B'], aligned=True).dtype",
        { rec::format_parser("u1,i8", "a,b", parser().titles(["A", "B"]).aligned(true)) },
    );
    t.check(
        "np.rec.format_parser('u1,i8', 'a,b', [], byteorder='>').dtype",
        { rec::format_parser("u1,i8", "a,b", parser().byteorder(np::Endian::Big)) },
    );
    t.check(
        "np.rec.format_parser('i4', [], []).dtype",
        rec::format_parser("i4", (), ()),
    );
    t.fails(
        "np.rec.format_parser('i4,i4', 'a,a', [])",
        rec::format_parser("i4,i4", "a,a", ()),
    );
    t.fails(
        "np.rec.format_parser('i4,x9', 'a,b', [])",
        rec::format_parser("i4,x9", "a,b", ()),
    );
    t.check("np.rec.find_duplicate(['a', 'b', 'a', 'c', 'b', 'a'])", {
        rec::find_duplicate(&["a", "b", "a", "c", "b", "a"])
    });
}

#[test]
fn records() {
    let t = test!(records);
    let options = FromRecords::new;
    let x = t.given("x = np.array([1.5, 2.5, 3.5])");
    t.check("np.rec.fromarrays([x, [1, 2, 3], ['a', 'b', 'cd']])", {
        rec::fromarrays((&x, [1, 2, 3], ["a", "b", "cd"]), ())
    });
    t.check("np.rec.fromarrays([x, [1, 2, 3]], names='x,n')", {
        rec::fromarrays((&x, [1, 2, 3]), options().names("x,n"))
    });
    t.check(
        "np.rec.fromarrays([x, [1, 2, 3]], [('a', 'f4'), ('b', 'u1')])",
        { rec::fromarrays((&x, [1, 2, 3]), [("a", "f4"), ("b", "u1")]) },
    );
    t.check("np.rec.fromarrays([x, np.ones((3, 2))], 'f8,(2,)i4')", {
        rec::fromarrays((&x, np::ones((3, 2), ()).unwrap()), "f8,(2,)i4")
    });
    t.check(
        "np.rec.fromarrays([x, x], formats='f4,i4', names='a,b', byteorder='>')",
        {
            rec::fromarrays(
                [&x, &x],
                options()
                    .formats("f4,i4")
                    .names("a,b")
                    .byteorder(np::Endian::Big),
            )
        },
    );
    t.check("np.rec.fromarrays([np.eye(2), np.ones((2, 2))])", {
        rec::fromarrays([np::eye(2, ()).unwrap(), np::ones((2, 2), ()).unwrap()], ())
    });
    t.fails(
        "np.rec.fromarrays([x, [1, 2]])",
        rec::fromarrays((&x, [1, 2]), ()),
    );
    t.fails(
        "np.rec.fromarrays([x, x], 'i4')",
        rec::fromarrays([&x, &x], "i4"),
    );
    t.fails(
        "np.rec.fromarrays([x, x], 'i4,i4,i4')",
        rec::fromarrays([&x, &x], "i4,i4,i4"),
    );

    t.check("np.rec.fromrecords([(456, 'dbe', 1.2), (2, 'de', 1.3)])", {
        rec::fromrecords([(456, "dbe", 1.2), (2, "de", 1.3)], ())
    });
    t.check(
        "np.rec.fromrecords([(456, 'dbe', 1.2), (2, 'de', 1.3)], names='col1,col2,col3')",
        {
            rec::fromrecords(
                [(456, "dbe", 1.2), (2, "de", 1.3)],
                options().names("col1,col2,col3"),
            )
        },
    );
    t.check(
        "np.rec.fromrecords([(456, 'dbe', 1.2), (2, 'de', 1.3)], 'u2,U2,f4')",
        { rec::fromrecords(vec![(456, "dbe", 1.2), (2, "de", 1.3)], "u2,U2,f4") },
    );
    t.check(
        "np.rec.array([(1, 2.), (3, 4.)], [('a', 'i4'), ('b', 'f8')])",
        { rec::array([(1, 2.0), (3, 4.0)], [("a", "i4"), ("b", "f8")]) },
    );
    t.check(
        "np.rec.array([(1, 2.), (3, 4.)], formats='i4,f8', names='a,b')",
        {
            rec::array(
                [(1, 2.0), (3, 4.0)],
                options().formats("i4,f8").names("a,b"),
            )
        },
    );
    let empty: [(i32, f64); 0] = [];
    assert_eq!(rec::array(empty, "i4,f8").unwrap().shape(), [0]);
}

#[test]
fn files() {
    let t = test!(files);
    let a = t.given("a = np.array([(1, 2.5, 'ab'), (3, 4.5, 'c'), (5, 6.5, '')], '>i2,<f8,U2')");
    let mut bytes = Vec::new();
    a.tofile(&mut bytes, ()).unwrap();
    t.check(
        "np.rec.fromstring(a.tobytes(), a.dtype)",
        rec::fromstring(&bytes, &a.dtype()),
    );
    t.check(
        "np.rec.fromstring(a.tobytes(), a.dtype, shape=2, offset=a.itemsize)",
        {
            rec::fromstring(
                &bytes,
                FromFile::from(&a.dtype()).shape(2).offset(a.itemsize()),
            )
        },
    );
    t.check(
        "np.rec.fromfile(io.BytesIO(a.tobytes()), a.dtype)",
        rec::fromfile(&bytes, &a.dtype()),
    );
    t.check(
        "np.rec.fromfile(io.BytesIO(a.tobytes()), a.dtype, shape=2)",
        { rec::fromfile(&bytes, FromFile::from(&a.dtype()).shape(2)) },
    );
    t.check(
        "np.rec.fromfile(io.BytesIO(a.tobytes()), a.dtype, shape=(-1, 1))",
        { rec::fromfile(&bytes, FromFile::from(&a.dtype()).shape((-1, 1))) },
    );
    t.fails(
        "np.rec.fromfile(io.BytesIO(a.tobytes()), a.dtype, shape=9)",
        { rec::fromfile(&bytes, FromFile::from(&a.dtype()).shape(9)) },
    );
    t.fails(
        "np.rec.fromstring(a.tobytes())",
        rec::fromstring(&bytes, ()),
    );
    t.fails("np.rec.fromstring(a.tobytes(), a.dtype, shape=9)", {
        rec::fromstring(&bytes, FromFile::from(&a.dtype()).shape(9))
    });
}
