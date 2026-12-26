//! Reading and writing files.

use np::{FromFile, FromString, GenFromTxt, LoadTxt, NpzFile, SaveTxt, ToFile};
use rustynumpy as np;
use std::path::PathBuf;

/// What a function writes to its first argument.
fn written(write: impl FnOnce(&mut Vec<u8>) -> np::Result<()>) -> np::Result<Vec<u8>> {
    let mut file = Vec::new();
    write(&mut file)?;
    Ok(file)
}

/// A folder for the files of one test.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let folder = std::env::temp_dir().join(format!("rustynumpy-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        Folder(folder)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const DTYPES: &[&str] = &[
    "?", "i1", "u2", "<i4", ">i4", "i8", "f2", "f4", ">f8", "c8", "c16", "U3", ">U3", "S4", "V3",
    "M8[D]", "m8[25us]",
];

#[test]
fn save() {
    let t = test!(save);
    let save = |a: &np::ArrayView<'_>| written(|file| np::save(file, a));
    t.check(
        "written(np.save, np.arange(6).reshape(2, 3))",
        save(&np::arange(6).unwrap().reshape((2, 3)).unwrap()),
    );
    t.check("written(np.save, np.array(1.5))", save(&np::array(1.5)));
    t.check(
        "written(np.save, np.zeros((0, 3), '>f4'))",
        save(&np::zeros((0, 3), ">f4").unwrap()),
    );
    t.check(
        "written(np.save, np.array(['a', 'bcd', 'Ä']))",
        save(&np::array(["a", "bcd", "Ä"])),
    );
    let records = [
        ("x", np::dtype("2f8").unwrap()),
        ("ä", np::dtype(">i2").unwrap()),
    ];
    t.check(
        "written(np.save, np.ones(2, [('x', 'f8', 2), ('ä', '>i2')]))",
        save(&np::ones(2, records).unwrap()),
    );
    // Arrays in Fortran order, and with other steps.
    t.given("f = np.arange(6).reshape(2, 3).T");
    let a = np::arange(6).unwrap();
    let a = a.reshape((2, 3)).unwrap().t();
    t.check("written(np.save, f)", save(&a));
    let steps = a.get(np::s![.., ..;-1]).unwrap();
    t.check("written(np.save, f[:, ::-1])", save(&steps));
}

#[test]
fn every_dtype() {
    for dtype in DTYPES {
        let dtype = np::dtype(*dtype).unwrap();
        for shape in [vec![], vec![5], vec![2, 3], vec![0], vec![0, 4]] {
            let a = np::ones(shape, &dtype).unwrap();
            let file = written(|file| np::save(file, &a)).unwrap();
            let b = np::load(&file).unwrap();
            assert_eq!((b.dtype(), b.shape()), (a.dtype(), a.shape()));
            np::testing::assert_array_equal(&a, &b, ());
        }
    }
}

#[test]
fn paths() -> np::Result<()> {
    let folder = Folder::new("paths");
    let path = folder.0.join("a");
    np::save(&path, [1, 2])?;
    // The extension comes in addition.
    let path = folder.0.join("a.npy");
    assert_eq!(np::load(&path)?, [1, 2]);
    assert_eq!(np::load(path.to_str().unwrap())?, [1, 2]);
    assert_eq!(np::load(std::fs::File::open(&path)?)?, [1, 2]);
    np::savez(folder.0.join("b.npz"), ("x", [1, 2]))?;
    assert_eq!(NpzFile::open(folder.0.join("b.npz"))?.files(), ["x"]);
    np::savetxt(folder.0.join("c.txt"), [1, 2], "%d")?;
    assert_eq!(std::fs::read_to_string(folder.0.join("c.txt"))?, "1\n2\n");
    assert_eq!(np::loadtxt(folder.0.join("c.txt"), ())?, [1.0, 2.0]);

    let missing = folder.0.join("none");
    let error = np::load(&missing).unwrap_err();
    // Python shows the path as it would have to be written in a program.
    let shown = missing.display().to_string().replace('\\', r"\\");
    let expected = format!("[Errno 2] No such file or directory: '{shown}'");
    assert_eq!(
        (error.kind().name(), error.message()),
        ("OSError", &expected[..])
    );
    assert!(np::save(folder.0.join("no/folder"), [1]).is_err());

    // A file that is open is read from where it is.
    let mut file = std::fs::File::create(folder.0.join("two.npy"))?;
    np::save(&file, [1])?;
    np::save(&mut file, [2.5])?;
    drop(file);
    let file = std::fs::File::open(folder.0.join("two.npy"))?;
    assert_eq!(np::load(&file)?, [1]);
    assert_eq!(np::load(&file)?, [2.5]);
    assert_eq!(
        np::load(&file).unwrap_err().message(),
        "No data left in file"
    );
    Ok(())
}

#[test]
fn load() {
    let t = test!(load);
    t.fails("np.load(io.BytesIO(b''))", np::load(b""));
    t.fails(
        "np.load(io.BytesIO(b'hello world'))",
        np::load(b"hello world"),
    );
    t.fails(
        "np.load(io.BytesIO(b'\\x80\\x04N.'))",
        np::load(b"\x80\x04N."),
    );
    let npz = written(|file| np::savez(file, ("x", 1))).unwrap();
    assert!(np::load(&npz).unwrap_err().message().contains("NpzFile"));
    let mut short = written(|file| np::save(file, [1, 2, 3])).unwrap();
    short.truncate(short.len() - 1);
    assert_eq!(np::load(&short).unwrap_err().kind().name(), "ValueError");
}

#[test]
fn savez() {
    let t = test!(savez);
    let a = t.given("a = np.arange(3)");
    let file = written(|file| np::savez(file, (("a", &a), ("b", 1.5)))).unwrap();
    let npz = NpzFile::open(&file).unwrap();
    assert_eq!(npz.files(), ["a", "b"]);
    assert_eq!(npz.get("a").unwrap(), a);
    assert_eq!(npz.get("a.npy").unwrap(), a);
    assert_eq!(npz.get("b").unwrap(), 1.5);
    t.fails(
        "np.load(io.BytesIO(written(np.savez, a=a)))['c']",
        npz.get("c"),
    );
    // A file that NumPy wrote.
    let stored = t.given("s = np.frombuffer(written(np.savez, a, b='text'), 'u1')");
    let packed = t.given("p = np.frombuffer(written(np.savez_compressed, a=a, b='text'), 'u1')");
    let stored = stored.to_vec::<u8>().unwrap();
    let npz = NpzFile::open(&stored).unwrap();
    // The names are sorted by NumPy's order: those of the keywords come first.
    assert_eq!(npz.get("arr_0").unwrap(), a);
    assert_eq!(npz.get("b").unwrap(), "text");
    let npz = NpzFile::open(&packed.to_vec::<u8>().unwrap()).unwrap();
    assert_eq!(npz.get("a").unwrap(), a);
    assert_eq!(npz.get("b").unwrap(), "text");

    let zeros = np::zeros(10_000, ()).unwrap();
    let packed = written(|file| np::savez_compressed(file, [("z", &zeros)])).unwrap();
    assert!(packed.len() < 1000);
    assert_eq!(NpzFile::open(&packed).unwrap().get("z").unwrap(), zeros);
    assert!(NpzFile::open(b"PK\x03\x04").is_err());
    assert!(written(|file| np::savez(file, [("a", 1), ("a", 2)])).is_err());
}

/// Damaged files are errors. They cause no panic, and no allocation that is much larger than
/// the file.
#[test]
fn damaged_files() {
    let table = np::ones(9, [("name", "U5"), ("values", "f4")]).unwrap();
    let grid = np::arange(60).unwrap();
    let grid = grid.reshape((3, 4, 5)).unwrap();
    let files = [
        written(|file| np::save(file, &table)).unwrap(),
        written(|file| np::save(file, &grid)).unwrap(),
        written(|file| np::savez(file, (("a", &table), ("b", &grid)))).unwrap(),
        written(|file| np::savez_compressed(file, (("a", &table), ("b", &grid)))).unwrap(),
    ];
    let rng = std::cell::Cell::new(12345u64);
    let random = |n: usize| {
        let mut state = rng.get();
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        rng.set(state);
        (state % n as u64) as usize
    };
    for round in 0..20_000 {
        let mut file = files[round % files.len()].clone();
        for _ in 0..1 + random(3) {
            let at = random(file.len());
            match random(6) {
                0 => file.truncate(at.max(1)),
                1 => drop(file.remove(at)),
                2 => file.insert(at, random(256) as u8),
                // Digits, which stand for sizes in the header.
                3 => file[at] = b'0' + random(10) as u8,
                4 => {
                    // Large sizes in the directory of an archive.
                    let end = file.len().min(at + 8);
                    file[at..end].fill(0xff);
                }
                _ => file[at] ^= 1 << random(8),
            }
            if file.is_empty() {
                file.push(0);
            }
        }
        let _ = np::load(&file);
        let mut reader = &file[..];
        let _ = np::load(&mut reader);
        if let Ok(npz) = NpzFile::open(&file) {
            for name in npz.files() {
                let _ = npz.get(name);
            }
        }
    }
}

#[test]
fn fromfile() {
    let t = test!(fromfile);
    let a = t.given("a = np.arange(5, dtype='>i4')");
    let bytes = written(|file| a.tofile(file, ())).unwrap();
    t.check("a.tobytes()", bytes.clone());
    assert_eq!(np::fromfile(&bytes, ">i4").unwrap(), a);
    let some = FromFile::new().dtype(">i4").count(2).offset(4);
    assert_eq!(np::fromfile(&bytes, some.clone()).unwrap(), [1, 2]);
    let mut reader = &bytes[..];
    assert_eq!(np::fromfile(&mut reader, some).unwrap(), [1, 2]);
    assert_eq!(np::fromfile(&mut reader, ">i4").unwrap(), [3, 4]);
    assert_eq!(np::fromfile(&bytes[..7], ">i4").unwrap(), [0]);
    let text = FromFile::new().sep(" ").dtype("i8");
    assert_eq!(np::fromfile(b"1 2\n3", text.clone()).unwrap(), [1, 2, 3]);
    assert_eq!(
        np::fromfile(b"1 2\n3", text.clone().count(2)).unwrap(),
        [1, 2]
    );
    assert!(np::fromfile(b"1 2\n3", text.offset(1)).is_err());

    t.check(
        "written(lambda f: f.write(' '.join(map(str, a)).encode()))",
        written(|file| a.tofile(file, " ")),
    );
    let b = np::array([1.5, 0.25]);
    let file = written(|file| b.tofile(file, ToFile::new().sep(", ").format("%.3f")));
    assert_eq!(file.unwrap(), b"1.500, 0.250");
}

#[test]
fn fromstring() {
    let t = test!(fromstring);
    t.check(
        "np.fromstring('1 2 3', sep=' ')",
        np::fromstring("1 2 3", " ", ()),
    );
    t.check(
        "np.fromstring('1, 2, 3', 'i4', sep=',')",
        np::fromstring("1, 2, 3", ",", "i4"),
    );
    let two = FromString::new().count(2);
    t.check(
        "np.fromstring('1, 2, 3', count=2, sep=',')",
        np::fromstring("1, 2, 3", ",", two),
    );
    t.fails(
        "np.fromstring('1 x', sep=' ')",
        np::fromstring("1 x", " ", ()),
    );
    t.fails("np.fromstring('1 2')", np::fromstring("1 2", "", ()));
    // NumPy returns uninitialized memory here.
    let ten = FromString::new().count(10);
    let error = np::fromstring("1 2", " ", ten).unwrap_err();
    assert_eq!(error.message(), "string is smaller than requested size");
}

#[test]
fn loadtxt() {
    let t = test!(loadtxt);
    let options = LoadTxt::new;
    t.check("np.loadtxt(['1 2', '3 4'])", np::loadtxt(b"1 2\n3 4", ()));
    t.check(
        "np.loadtxt(['1 2', '3 4'], int)",
        np::loadtxt(b"1 2\n3 4", "i8"),
    );
    t.check(
        "np.loadtxt(['# a', '1 2 # b', '', '3 4'])",
        np::loadtxt(b"# a\n1 2 # b\r\n\r\n3 4\r\n", ()),
    );
    t.check("np.loadtxt(['7'])", np::loadtxt(b"7", ()));
    t.check(
        "np.loadtxt(['7'], ndmin=1)",
        np::loadtxt(b"7", options().ndmin(1)),
    );
    t.check(
        "np.loadtxt(['7'], ndmin=2)",
        np::loadtxt(b"7", options().ndmin(2)),
    );
    t.check(
        "np.loadtxt(['7', '8'], ndmin=2)",
        np::loadtxt(b"7\n8", options().ndmin(2)),
    );
    t.check(
        "np.loadtxt(['7 8'], ndmin=2)",
        np::loadtxt(b"7 8", options().ndmin(2)),
    );
    t.check("np.loadtxt(['7 8'])", np::loadtxt(b"7 8", ()));
    t.fails(
        "np.loadtxt(['7'], ndmin=3)",
        np::loadtxt(b"7", options().ndmin(3)),
    );
    t.check(
        "np.loadtxt(['1+2j,nan', '-inf,3j'], complex, delimiter=',')",
        { np::loadtxt(b"1+2j,nan\n-inf,3j", options().dtype("c16").delimiter(",")) },
    );
    t.check("np.loadtxt(['1 2 3', '4 5 6'], usecols=(-1, 0))", {
        np::loadtxt(b"1 2 3\n4 5 6", options().usecols([-1, 0]))
    });
    t.check("np.loadtxt(['1 2 3', '4 5 6'], usecols=1)", {
        np::loadtxt(b"1 2 3\n4 5 6", options().usecols(1))
    });
    t.check(
        "np.loadtxt(['x', '1 2', '3 4', '5 6'], skiprows=1, max_rows=2)",
        { np::loadtxt(b"x\n1 2\n3 4\n5 6", options().skiprows(1).max_rows(2)) },
    );
    t.check(
        "np.loadtxt(['a,\"b,c\"', 'd,\"e\"\"f\"'], 'U4', delimiter=',', quotechar='\"')",
        {
            let options = options().dtype("U4").delimiter(",").quotechar('"');
            np::loadtxt("a,\"b,c\"\nd,\"e\"\"f\"".as_bytes(), options)
        },
    );
    t.check(
        "np.loadtxt(['1 2 // x', '3 4 % y'], comments=['//', '%'])",
        { np::loadtxt(b"1 2 // x\n3 4 % y", options().comments(["//", "%"])) },
    );
    t.check("np.loadtxt(['1 2 // x', '3 4'], comments='//')", {
        np::loadtxt(b"1 2 // x\n3 4", options().comments("//"))
    });
    t.check("np.loadtxt(['#1 #2'], 'U2', comments=None)", {
        np::loadtxt(b"#1 #2", options().dtype("U2").comments(()))
    });
    // Dtypes whose size or unit comes from the data, and others that the parser does not know.
    t.check(
        "np.loadtxt(['a bcd', 'ef g'], 'U')",
        np::loadtxt(b"a bcd\nef g", "U"),
    );
    t.check(
        "np.loadtxt(['a bcd', 'ef g'], 'S')",
        np::loadtxt(b"a bcd\nef g", "S"),
    );
    t.check(
        "np.loadtxt(['2024-01-01 2024-02', '2023 NaT'], 'M8')",
        np::loadtxt(b"2024-01-01 2024-02\n2023 NaT", "M8"),
    );
    t.check(
        "np.loadtxt(['2024-01-01 2024-02', '2023 NaT'], 'M8[s]')",
        np::loadtxt(b"2024-01-01 2024-02\n2023 NaT", "M8[s]"),
    );
    t.check(
        "np.loadtxt(['1.5 2', '3 4'], 'f2')",
        np::loadtxt(b"1.5 2\n3 4", "f2"),
    );
    t.check(
        "np.loadtxt(['1.5 2', '3 4'], 'f4')",
        np::loadtxt(b"1.5 2\n3 4", "f4"),
    );
    t.check(
        "np.loadtxt(['1 2', '3 255'], 'u1')",
        np::loadtxt(b"1 2\n3 255", "u1"),
    );
    t.check(
        "np.loadtxt(['1 2', '3 -255'], '>i2')",
        np::loadtxt(b"1 2\n3 -255", ">i2"),
    );
    t.check(
        "np.loadtxt(['1 0', '0 2'], '?')",
        np::loadtxt(b"1 0\n0 2", "?"),
    );
    t.check(
        "np.loadtxt(['a bcd', 'ef g'], 'T')",
        np::loadtxt(b"a bcd\nef g", "T"),
    );
    t.check(
        "np.loadtxt(['a 1 2.5', 'bc 2 3'], [('s', 'U4'), ('n', 'i4'), ('x', 'f8')])",
        { np::loadtxt(b"a 1 2.5\nbc 2 3", [("s", "U4"), ("n", "i4"), ("x", "f8")]) },
    );
    t.check(
        "np.loadtxt(['1 2 3', '4 5 6'], [('a', 'i4'), ('b', 'f8', 2)])",
        {
            let dtype = [
                ("a", np::dtype("i4").unwrap()),
                ("b", np::dtype("2f8").unwrap()),
            ];
            np::loadtxt(b"1 2 3\n4 5 6", dtype)
        },
    );
    t.check("np.loadtxt([])", np::loadtxt(b"", ()));
    t.check("np.loadtxt(['# x'], 'i4,f8')", np::loadtxt(b"# x", "i4,f8"));

    let percent = |text: &str| text.trim_end_matches('%').parse::<f64>();
    t.check(
        "np.loadtxt(['1 50%', '2 25%'], converters={1: lambda s: float(s[:-1])})",
        { np::loadtxt(b"1 50%\n2 25%", options().converter(1, percent)) },
    );
    t.check(
        "np.loadtxt(['1 50%', '2 25%'], converters={-1: lambda s: float(s[:-1])})",
        { np::loadtxt(b"1 50%\n2 25%", options().converter(-1, percent)) },
    );
    t.check(
        "np.loadtxt(['ab c'], 'U4', converters=lambda s: s + '!')",
        {
            np::loadtxt(
                b"ab c",
                options().dtype("U4").converters(|s| format!("{s}!")),
            )
        },
    );

    t.fails("np.loadtxt(['1 2', '3'])", np::loadtxt(b"1 2\n3", ()));
    t.fails("np.loadtxt(['1 2', '3 x'])", np::loadtxt(b"1 2\n3 x", ()));
    t.fails(
        "np.loadtxt(['1 2', '3 1.5'], 'i4')",
        np::loadtxt(b"1 2\n3 1.5", "i4"),
    );
    t.fails(
        "np.loadtxt(['1 2'], usecols=2)",
        np::loadtxt(b"1 2", options().usecols(2)),
    );
    t.fails(
        "np.loadtxt(['1 2'], delimiter=', ')",
        np::loadtxt(b"1 2", options().delimiter(", ")),
    );
    t.fails(
        "np.loadtxt(['1 2'], delimiter='\\n')",
        np::loadtxt(b"1 2", options().delimiter("\n")),
    );
    t.fails(
        "np.loadtxt(['1 2'], delimiter='#')",
        np::loadtxt(b"1 2", options().delimiter("#")),
    );
    t.fails(
        "np.loadtxt(['1 2'], delimiter='a', comments=['a', 'bc'])",
        { np::loadtxt(b"1 2", options().delimiter("a").comments(["a", "bc"])) },
    );
    t.fails(
        "np.loadtxt(['1 2'], comments='')",
        np::loadtxt(b"1 2", options().comments("")),
    );
    t.fails("np.loadtxt(['1 2'], comments='//', quotechar='\"')", {
        np::loadtxt(b"1 2", options().comments("//").quotechar('"'))
    });
    t.fails(
        "np.loadtxt(['1 2'], skiprows=-1)",
        np::loadtxt(b"1 2", options().skiprows(-1)),
    );
    t.fails(
        "np.loadtxt(['1 2'], max_rows=-1)",
        np::loadtxt(b"1 2", options().max_rows(-1)),
    );
}

#[test]
fn encodings() {
    // Longer than the pieces that are read.
    let text = "ä€😀 1\n".repeat(20_000);
    let a = np::loadtxt(text.as_bytes(), "U3,i4").unwrap();
    assert_eq!(a.shape(), [20_000]);
    assert!(
        a.field("f0")
            .unwrap()
            .equal("ä€😀")
            .to_vec::<bool>()
            .unwrap()
            .iter()
            .all(|&x| x)
    );

    let latin = LoadTxt::new().dtype("U3").encoding("latin-1");
    assert_eq!(np::loadtxt(b"\xe4 b", latin).unwrap(), ["ä", "b"]);
    let error = np::loadtxt(b"1 2\n\xe4 4", "U3").unwrap_err();
    assert_eq!(
        (error.kind().name(), error.message()),
        (
            "UnicodeDecodeError",
            "'utf-8' codec can't decode byte 0xe4 in position 4: invalid continuation byte"
        )
    );
    let error = np::loadtxt(b"1 \xff", "U3").unwrap_err();
    assert!(
        error
            .message()
            .ends_with("byte 0xff in position 2: invalid start byte")
    );
    let error = np::loadtxt("1 ä".as_bytes().split_last().unwrap().1, "U3").unwrap_err();
    assert!(
        error
            .message()
            .ends_with("in position 2: unexpected end of data")
    );
    let unknown = LoadTxt::new().encoding("klingon");
    assert_eq!(
        np::loadtxt(b"1", unknown).unwrap_err().message(),
        "unknown encoding: klingon"
    );
}

#[test]
fn savetxt() {
    let t = test!(savetxt);
    let a = t.given("a = rng.normal(size=(4, 3)) * 100");
    let b = t.given("b = np.arange(6).reshape(2, 3)");
    let c = t.given("c = np.array([[1+2j, -3.5j], [0.25, np.nan]])");
    let save = |a: &np::Array, options: SaveTxt| written(|file| np::savetxt(file, a, options));
    let options = SaveTxt::new;
    t.check("written(np.savetxt, a)", save(&a, options()));
    t.check("written(np.savetxt, a, '%.3f')", save(&a, "%.3f".into()));
    t.check(
        "written(np.savetxt, a, '%10.5g', delimiter=',')",
        save(&a, options().fmt("%10.5g").delimiter(",")),
    );
    t.check(
        "written(np.savetxt, a, ['%d', '%+.2e', '%-8.1f'])",
        save(&a, ["%d", "%+.2e", "%-8.1f"].into()),
    );
    t.check(
        "written(np.savetxt, a, '%d: %.1f (%s)')",
        save(&a, "%d: %.1f (%s)".into()),
    );
    t.check("written(np.savetxt, a[:, 0], '%s')", {
        written(|file| np::savetxt(file, a.get((.., 0))?, "%s"))
    });
    t.check("written(np.savetxt, b)", save(&b, ().into()));
    t.check("written(np.savetxt, b, '%d')", save(&b, "%d".into()));
    t.check("written(np.savetxt, b, '%05d')", save(&b, "%05d".into()));
    t.check("written(np.savetxt, b, '%x')", save(&b, "%x".into()));
    t.check("written(np.savetxt, b, '%s')", save(&b, "%s".into()));
    t.check("written(np.savetxt, b, '%5s|')", save(&b, "%5s|".into()));
    let around = options()
        .header("x y\nz")
        .footer("end")
        .newline("\r\n")
        .fmt("%d");
    t.check(
        "written(np.savetxt, b, '%d', header='x y\\nz', footer='end', newline='\\r\\n')",
        save(&b, around),
    );
    t.check("written(np.savetxt, b, '%d', header='x', comments='')", {
        save(&b, options().header("x").fmt("%d").comments(""))
    });
    t.check("written(np.savetxt, c)", save(&c, ().into()));
    t.check("written(np.savetxt, c, '%.2f')", save(&c, "%.2f".into()));
    t.check(
        "written(np.savetxt, c, '%.1f %.1f / %.1f %.1f')",
        save(&c, "%.1f %.1f / %.1f %.1f".into()),
    );
    let records = t.given("d = np.array([(1, 2.5, 'ab'), (3, 4.5, 'c')], 'i4,f8,U2')");
    t.check(
        "written(np.savetxt, d, '%d %.2f %s')",
        save(&records, "%d %.2f %s".into()),
    );
    t.check(
        "written(np.savetxt, d, ['%d', '%.2f', '%3s'], delimiter=';')",
        {
            save(
                &records,
                options().fmt(["%d", "%.2f", "%3s"]).delimiter(";"),
            )
        },
    );
    let empty = t.given("e = np.zeros((0, 3))");
    t.check(
        "written(np.savetxt, e, header='x')",
        save(&empty, options().header("x")),
    );
    t.check("written(np.savetxt, np.array(['a', 'b']), '%s')", {
        written(|file| np::savetxt(file, ["a", "b"], "%s"))
    });

    t.fails(
        "written(np.savetxt, np.array(1))",
        written(|file| np::savetxt(file, 1, ())),
    );
    t.fails("written(np.savetxt, np.zeros((1, 1, 1)))", {
        written(|file| np::savetxt(file, np::zeros((1, 1, 1), ())?, ()))
    });
    t.fails("written(np.savetxt, b, ['%d'])", save(&b, ["%d"].into()));
    t.fails("written(np.savetxt, b, '%d %d')", save(&b, "%d %d".into()));
    t.fails(
        "written(np.savetxt, np.array(['a']), '%d')",
        written(|file| np::savetxt(file, ["a"], "%d")),
    );
    t.fails(
        "written(np.savetxt, np.array(['a']))",
        written(|file| np::savetxt(file, ["a"], ())),
    );
}

#[test]
fn genfromtxt() {
    let t = test!(genfromtxt);
    let options = GenFromTxt::new;
    t.check(
        "np.genfromtxt(['1 2', '3 4'])",
        np::genfromtxt(b"1 2\n3 4", ()),
    );
    t.check(
        "np.genfromtxt(['1,2', '3,'], delimiter=',')",
        np::genfromtxt(b"1,2\n3,", options().delimiter(",")),
    );
    let comma = || options().delimiter(",");
    t.check(
        "np.genfromtxt(['1,2', '3,x'], int, delimiter=',')",
        np::genfromtxt(b"1,2\n3,x", comma().dtype("i8")),
    );
    t.check(
        "np.genfromtxt(['1,2.7', '3,x'], 'i4', delimiter=',')",
        np::genfromtxt(b"1,2.7\n3,x", comma().dtype("i4")),
    );
    t.check(
        "np.genfromtxt(['1,2.7', '3,x'], 'i8', delimiter=',')",
        np::genfromtxt(b"1,2.7\n3,x", comma().dtype("i8")),
    );
    t.check(
        "np.genfromtxt(['1,2', '3,'], 'f4', delimiter=',', filling_values=-9)",
        { np::genfromtxt(b"1,2\n3,", comma().dtype("f4").filling_values(-9)) },
    );
    t.check(
        "np.genfromtxt(['1,', ',4'], delimiter=',', filling_values=[-1, -2])",
        { np::genfromtxt(b"1,\n,4", comma().filling_values([-1, -2])) },
    );
    t.check(
        "np.genfromtxt(['1,', ',4'], delimiter=',', filling_values={1: 7})",
        { np::genfromtxt(b"1,\n,4", comma().filling_value(1, 7)) },
    );
    t.check(
        "np.genfromtxt(['True,1+2j,no', 'false,3,1'], delimiter=',', dtype=None)",
        { np::genfromtxt(b"True,1+2j,no\nfalse,3,1", comma().auto_dtype(true)) },
    );
    let auto = || comma().auto_dtype(true);
    t.check(
        "np.genfromtxt(['1,2.5,abc', '2,3,de'], delimiter=',', dtype=None)",
        np::genfromtxt(b"1,2.5,abc\n2,3,de", auto()),
    );
    t.check(
        "np.genfromtxt(['1,2', '3,4'], delimiter=',', dtype=None)",
        np::genfromtxt(b"1,2\n3,4", auto()),
    );
    t.check(
        "np.genfromtxt(['1,2', '3,4.5'], delimiter=',', dtype=None)",
        np::genfromtxt(b"1,2\n3,4.5", auto()),
    );
    t.check(
        "np.genfromtxt(['1,', '2,'], delimiter=',', dtype=None)",
        np::genfromtxt(b"1,\n2,", auto()),
    );
    t.check(
        "np.genfromtxt(['1.5,', '2,'], delimiter=',', dtype=None)",
        np::genfromtxt(b"1.5,\n2,", auto()),
    );
    t.check(
        "np.genfromtxt(['a,bcd', 'ef,g'], delimiter=',', dtype=None)",
        np::genfromtxt(b"a,bcd\nef,g", auto()),
    );
    t.check(
        "np.genfromtxt(['1,99999999999999999999', '2,3'], delimiter=',', dtype=None)",
        np::genfromtxt(b"1,99999999999999999999\n2,3", auto()),
    );
    t.check(
        "np.genfromtxt(['true,1', 'false,'], delimiter=',', dtype=None)",
        np::genfromtxt(b"true,1\nfalse,", auto()),
    );
    t.check(
        "np.genfromtxt([',', ','], delimiter=',', dtype=None)",
        np::genfromtxt(b",\n,", auto()),
    );
    t.check(
        "np.genfromtxt(['nan,inf', '1,-1'], delimiter=',', dtype=None)",
        np::genfromtxt(b"nan,inf\n1,-1", auto()),
    );
    t.check(
        "np.genfromtxt(['7'], delimiter=',', dtype=None)",
        np::genfromtxt(b"7", auto()),
    );
    t.check(
        "np.genfromtxt(['1 ,2', ' 3,4'], delimiter=',', dtype=None)",
        np::genfromtxt(b"1 ,2\n 3,4", auto()),
    );
    let table = b"# id, the name,x\n1,Ada,1.5\n2,Grace,\n";
    t.check("np.genfromtxt(['# id, the name,x', '1,Ada,1.5', '2,Grace,'], delimiter=',', dtype=None, names=True)", {
        np::genfromtxt(table, auto().names(true))
    });
    t.check("np.genfromtxt(['# id, the name,x', '1,Ada,1.5', '2,Grace,'], delimiter=',', names='a, b, a')", {
        np::genfromtxt(table, comma().names("a, b, a"))
    });
    t.check("np.genfromtxt(['# id, the name,x', '1,Ada,1.5', '2,Grace,'], delimiter=',', names=True, usecols=('x', 'id'))", {
        np::genfromtxt(table, comma().names(true).usecols(["x", "id"]))
    });
    t.check("np.genfromtxt(['# id, the name,x', '1,Ada,1.5', '2,Grace,'], delimiter=',', names=True, usecols=(0, -1), filling_values={'x': 0})", {
        np::genfromtxt(table, comma().names(true).usecols([0, -1]).filling_value("x", 0))
    });
    t.check(
        "np.genfromtxt(['# id, the name,x', '1,Ada,1.5', '2,Grace,'], 'i4,U5,f8', delimiter=',')",
        { np::genfromtxt(table, comma().dtype("i4,U5,f8")) },
    );
    t.check("np.genfromtxt(['# id, the name,x', '1,Ada,1.5', '2,Grace,'], 'i4,U5,f8', delimiter=',', usecols=(0, 2), names=['a', 'b', 'c'])", {
        np::genfromtxt(table, comma().dtype("i4,U5,f8").usecols([0, 2]).names(["a", "b", "c"]))
    });
    t.check("np.genfromtxt(['A B-,return,a', '1,2,3'], delimiter=',', names=True, case_sensitive='lower', excludelist=['a'])", {
        let options = comma().names(true).case_sensitive(np::NameCase::Lower).excludelist(["a"]);
        np::genfromtxt(b"A B-,return,a\n1,2,3", options)
    });
    t.check("np.genfromtxt(['a b,,c', '1,2,3'], delimiter=',', names=True, case_sensitive=False, replace_space='', defaultfmt='x%02i')", {
        let options = comma().names(true).case_sensitive(false).replace_space("").defaultfmt("x%02i");
        np::genfromtxt(b"a b,,c\n1,2,3", options)
    });
    t.check(
        "np.genfromtxt(['1,a', '2,b'], delimiter=',', dtype=None, defaultfmt='v%i')",
        { np::genfromtxt(b"1,a\n2,b", auto().defaultfmt("v%i")) },
    );
    t.check("np.genfromtxt(['123456', '7890 1'], 'i8', delimiter=3)", {
        np::genfromtxt(b"123456\n7890 1", options().dtype("i8").delimiter(3))
    });
    t.check(
        "np.genfromtxt(['1234567\\n', '\\n', '7890 1\\n'], delimiter=(1, 2, 4))",
        { np::genfromtxt(b"1234567\n\n7890 1\n", options().delimiter([1, 2, 4])) },
    );
    t.check(
        "np.genfromtxt(['1, a ,3', '2,b, 4'], 'i4,U3,i4', delimiter=',', autostrip=True)",
        {
            np::genfromtxt(
                b"1, a ,3\n2,b, 4",
                comma().dtype("i4,U3,i4").autostrip(true),
            )
        },
    );
    t.check(
        "np.genfromtxt(['1, a ,3', '2,b, 4'], 'i4,U3,i4', delimiter=',')",
        { np::genfromtxt(b"1, a ,3\n2,b, 4", comma().dtype("i4,U3,i4")) },
    );
    t.check(
        "np.genfromtxt(['x', '1 2', '3 4', 'y z'], skip_header=1, skip_footer=1)",
        { np::genfromtxt(b"x\n1 2\n3 4\ny z", options().skip_header(1).skip_footer(1)) },
    );
    t.check("np.genfromtxt(['1 2', '3 4', 'end'], skip_footer=1)", {
        np::genfromtxt(b"1 2\n3 4\nend", options().skip_footer(1))
    });
    t.check("np.genfromtxt(['1 2', '3 4', '5 6'], max_rows=2)", {
        np::genfromtxt(b"1 2\n3 4\n5 6", options().max_rows(2))
    });
    t.check(
        "np.genfromtxt(['1 2 3', '4 5 6'], [('a', 'i4'), ('b', [('c', 'f8'), ('d', 'i2')])])",
        {
            let inner = np::dtype([("c", "f8"), ("d", "i2")]).unwrap();
            np::genfromtxt(b"1 2 3\n4 5 6", [("a", np::int32), ("b", inner)])
        },
    );
    t.check("np.genfromtxt(['1 2', '3 4'], [('a', 'i4', 2)])", {
        np::genfromtxt(b"1 2\n3 4", [("a", "i4", 2)])
    });
    t.check(
        "np.genfromtxt(['2024-01-01 a', '2024-02-01 bc'], 'M8[D],S3')",
        { np::genfromtxt(b"2024-01-01 a\n2024-02-01 bc", "M8[D],S3") },
    );
    t.check(
        "np.genfromtxt(['a bc', 'def g'], 'U')",
        np::genfromtxt(b"a bc\ndef g", "U"),
    );
    t.check(
        "np.genfromtxt(['a bc', 'def g'], 'S')",
        np::genfromtxt(b"a bc\ndef g", "S"),
    );
    t.check(
        "np.genfromtxt(['1 2'], ndmin=2)",
        np::genfromtxt(b"1 2", options().ndmin(2)),
    );
    t.check(
        "np.genfromtxt(['1', '2'], ndmin=2)",
        np::genfromtxt(b"1\n2", options().ndmin(2)),
    );
    t.check("np.genfromtxt([])", np::genfromtxt(b"", ()));
    t.check(
        "np.genfromtxt(['1,N/A', '?,2'], delimiter=',', missing_values='N/A,?', loose=False)",
        { np::genfromtxt(b"1,N/A\n?,2", comma().missing_values("N/A,?").loose(false)) },
    );
    t.check(
        "np.genfromtxt(['1,N/A', '2,3'], delimiter=',', missing_values={1: 'N/A'}, dtype=None)",
        { np::genfromtxt(b"1,N/A\n2,3", auto().missing_value(1, "N/A")) },
    );
    t.check("np.genfromtxt(['1,N/A', '2,3'], delimiter=',', missing_values=['x', 'N/A'], dtype=None, filling_values=0)", {
        np::genfromtxt(b"1,N/A\n2,3", auto().missing_values(["x", "N/A"]).filling_values(0))
    });

    let percent = |text: &str| text.trim_end_matches('%').parse::<f64>();
    t.check(
        "np.genfromtxt(['1,50%', '2,25%'], delimiter=',', converters={1: lambda s: float(s[:-1])})",
        { np::genfromtxt(b"1,50%\n2,25%", comma().converter(1, percent)) },
    );
    t.check(
        "np.genfromtxt(['1,50%', '2,25%'], delimiter=',', converters={1: lambda s: s[:-1]})",
        {
            np::genfromtxt(
                b"1,50%\n2,25%",
                comma().converter(1, |s| s[..s.len() - 1].to_owned()),
            )
        },
    );
    t.check("np.genfromtxt(['1,50%', '2,25%'], 'i4,f4', delimiter=',', names='a,b', converters={'b': lambda s: float(s[:-1])})", {
        np::genfromtxt(b"1,50%\n2,25%", comma().dtype("i4,f4").names("a,b").converter("b", percent))
    });
    t.check("np.genfromtxt(['1,50%', '2,25%'], delimiter=',', dtype=None, converters={1: lambda s: float(s[:-1])})", {
        np::genfromtxt(b"1,50%\n2,25%", auto().converter(1, percent))
    });

    t.fails(
        "np.genfromtxt(['1 2', '3', '4 5', '6 7 8'])",
        np::genfromtxt(b"1 2\n3\n4 5\n6 7 8", ()),
    );
    t.check(
        "np.genfromtxt(['1 2', '3', '4 5', '6 7 8'], invalid_raise=False)",
        { np::genfromtxt(b"1 2\n3\n4 5\n6 7 8", options().invalid_raise(false)) },
    );
    t.fails(
        "np.genfromtxt(['1 x'], loose=False)",
        np::genfromtxt(b"1 x", options().loose(false)),
    );
    t.fails(
        "np.genfromtxt(['1 2'], max_rows=0)",
        np::genfromtxt(b"1 2", options().max_rows(0)),
    );
    t.fails("np.genfromtxt(['1 2'], max_rows=1, skip_footer=1)", {
        np::genfromtxt(b"1 2", options().max_rows(1).skip_footer(1))
    });
    t.fails(
        "np.genfromtxt(['1 2'], 'i4,i4,i4')",
        np::genfromtxt(b"1 2", "i4,i4,i4"),
    );
    t.fails(
        "np.genfromtxt(['1 300'], 'u1')",
        np::genfromtxt(b"1 300", "u1"),
    );
    t.fails("np.genfromtxt(['1 x'], 'u8')", np::genfromtxt(b"1 x", "u8"));
}

#[test]
fn warnings() {
    let (result, warnings) = np::warnings::catch(|| np::loadtxt(b"", ()));
    assert_eq!(result.unwrap().shape(), [0]);
    assert_eq!(
        warnings[0].message,
        "loadtxt: input contained no data: \"<bytes>\""
    );
    let (_, warnings) = np::warnings::catch(|| np::genfromtxt(b"\n", ()));
    assert_eq!(
        warnings[0].message,
        "genfromtxt: Empty input file: \"<bytes>\""
    );
    let options = GenFromTxt::new().invalid_raise(false);
    let (_, warnings) = np::warnings::catch(|| np::genfromtxt(b"1 2\n3", options));
    assert!(
        warnings[0]
            .message
            .ends_with("Line #2 (got 1 columns instead of 2)")
    );
}

#[cfg(feature = "regex")]
#[test]
fn fromregex() {
    let t = test!(fromregex);
    let text = "1312 foo\n1534  bar\n444   ä".as_bytes();
    t.check(
        "np.fromregex(io.StringIO('1312 foo\\n1534  bar\\n444   ä'), r'(\\d+)\\s+(\\w+)', [('num', 'i8'), ('key', 'U3')])",
        { np::fromregex(text, r"(\d+)\s+(\w+)", [("num", "i8"), ("key", "U3")]) },
    );
    t.check(
        "np.fromregex(io.StringIO('1312 foo\\n1534  bar\\n444   ä'), r'(\\d+)', [('num', 'f8')])",
        { np::fromregex(text, r"(\d+)", [("num", "f8")]) },
    );
    t.check(
        "np.fromregex(io.StringIO('1312 foo\\n1534  bar\\n444   ä'), r'\\d+', [('num', 'f8')])",
        { np::fromregex(text, r"\d+", [("num", "f8")]) },
    );
    t.check(
        "np.fromregex(io.StringIO('1312 foo\\n1534  bar\\n444   ä'), 'x(y)', [('num', 'f8')])",
        { np::fromregex(text, "x(y)", [("num", "f8")]) },
    );
    t.fails_with(
        "np.fromregex(io.StringIO('1312 foo\\n1534  bar\\n444   ä'), r'(\\d+)\\s+(\\w+)', 'i4,i4')",
        { np::fromregex(text, r"(\d+)\s+(\w+)", "i4,i4") },
        "ValueError: invalid literal for int() with base 10: np.str_('foo')",
    );
    t.fails(
        "np.fromregex(io.StringIO('1312 foo\\n1534  bar\\n444   ä'), r'(\\d+)\\s+(\\w+)', 'i4,U3,i4')",
        { np::fromregex(text, r"(\d+)\s+(\w+)", "i4,U3,i4") },
    );
    t.fails(
        "np.fromregex(io.StringIO('1312 foo\\n1534  bar\\n444   ä'), r'(\\d+)', 'i4')",
        np::fromregex(text, r"(\d+)", "i4"),
    );
}
