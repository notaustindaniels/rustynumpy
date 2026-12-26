//! Calls that no golden file can hold. The messages are those of NumPy.

use std::io::{self, Write};

use rustynumpy_core::create::array;
use rustynumpy_core::io::text::*;
use rustynumpy_core::{DType, Error, ErrorKind, NdArray, Result, pytext};
use rustynumpy_testkit::adapt::{begin_warnings, end_warnings, install_warnings_handler};

use super::common::Work;

fn values(a: &NdArray) -> Vec<f64> {
    a.to_vec().unwrap()
}

fn dtype(text: &str) -> DType {
    text.parse().unwrap()
}

fn shown(e: Error) -> (ErrorKind, String) {
    (e.kind(), e.message().into_owned())
}

/// The messages of the warnings of a call.
fn warnings_of<T>(call: impl FnOnce() -> Result<T>) -> (T, Vec<String>) {
    install_warnings_handler();
    begin_warnings();
    let result = call();
    let warnings = end_warnings();
    (result.unwrap(), warnings.into_iter().map(|(_, message)| message).collect())
}

#[test]
fn files_that_cannot_be_opened() {
    let work = Work::new();
    let missing = work.path("nothing.txt");
    let not_found = (ErrorKind::FileNotFound, format!("{} not found.", missing.display()));
    assert_eq!(shown(loadtxt(&missing).unwrap_err()), not_found);
    assert_eq!(shown(genfromtxt(&missing).unwrap_err()), not_found);
    let regex = |_: FieldText| -> Result<Matches> { unreachable!() };
    let error = fromregex(&missing, &regex, &dtype("i4,i4"), None).unwrap_err();
    assert_eq!(shown(error), not_found);
    assert_eq!(loadtxt("").unwrap_err().message(), " not found.");

    let directory = work.path("");
    let error = loadtxt(&directory).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Os);
    assert!(error.message().starts_with("[Errno 21] Is a directory: "));
    let error = savetxt(&directory, 1).unwrap_err();
    assert!(error.message().starts_with("[Errno 21] Is a directory: "));
    let error = savetxt(work.path("no/file.txt"), vec![1]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::FileNotFound);
    assert!(error.message().starts_with("[Errno 2] No such file or directory: "));
}

#[test]
fn files_round_trip() {
    let work = Work::new();
    let a = array(vec![vec![1.5, -2.0], vec![1e300, 0.1]]).unwrap();
    for name in ["a.txt", "a.txt.gz"] {
        let path = work.path(name);
        savetxt(&path, &a).unwrap();
        let is_gz = std::fs::read(&path).unwrap().starts_with(&[0x1f, 0x8b]);
        assert_eq!(is_gz, name.ends_with(".gz"));
        assert_eq!(values(&loadtxt(&path).unwrap()), values(&a));
        assert_eq!(values(&genfromtxt(&path).unwrap()), values(&a));
    }
    // A compressed file is also found without its extension.
    std::fs::remove_file(work.path("a.txt")).unwrap();
    assert_eq!(values(&loadtxt(work.path("a.txt")).unwrap()), values(&a));
}

#[test]
fn names_of_files_without_data() {
    let work = Work::new();
    let path = work.file("empty.txt", b"");
    let comments = |texts: &[&str]| Some(texts.iter().map(|&s| s.to_owned()).collect());
    for comments in [comments(&["#"]), comments(&["#", "//"]), None] {
        let opts = LoadtxtOpts { comments, ..Default::default() };
        let (_, warnings) = warnings_of(|| loadtxt_with(&path, &opts));
        let message = format!("loadtxt: input contained no data: \"{}\"", path.display());
        assert_eq!(warnings, [message]);
    }
    let (_, warnings) = warnings_of(|| genfromtxt(&path));
    assert_eq!(warnings, [format!("genfromtxt: Empty input file: \"{}\"", path.display())]);
    let mut lines = Lines::new([""; 2]).named("two lines");
    let (_, warnings) = warnings_of(|| loadtxt_source(&mut lines, &Default::default()));
    assert_eq!(warnings, ["loadtxt: input contained no data: \"two lines\""]);
}

#[test]
fn reading_goes_on_after_max_rows() {
    let text = "1 2\n3 4\n\n5 6\n7 8\n9 10";
    let expected: [&[f64]; 4] = [&[1., 2., 3., 4.], &[5., 6., 7., 8.], &[9., 10.], &[]];
    let load = LoadtxtOpts { max_rows: Some(2), ..Default::default() };
    let gen_ = GenfromtxtOpts { max_rows: Some(2), ..Default::default() };
    let sources: [fn(&'static str) -> Box<dyn TextSource>; 3] = [
        |text| Box::new(Text::new(text)),
        |text| Box::new(ByteLines::new(text.as_bytes())),
        |text| Box::new(Lines::new(text.split_inclusive('\n'))),
    ];
    install_warnings_handler();
    for source in sources {
        let mut file = source(text);
        for expected in expected {
            let a = loadtxt_source(&mut file, &load).unwrap().into_array().unwrap();
            assert_eq!(values(&a), expected);
        }
        let mut file = source(text);
        for expected in expected {
            let a = genfromtxt_source(&mut file, &gen_).unwrap().into_array().unwrap();
            assert_eq!(values(&a), expected);
        }
    }
}

#[test]
fn length_of_strings_in_many_rows() {
    let mut lines = vec!["a"; 50000];
    lines.push("longer");
    let load = |lines: &[&str], dtype: DType, max_rows| {
        let opts = LoadtxtOpts { dtype, max_rows, ..Default::default() };
        loadtxt_source(&mut Lines::list(lines), &opts).unwrap().into_array().unwrap()
    };
    let a = load(&lines, dtype("U"), None);
    assert_eq!((a.shape(), a.dtype()), (&[50001][..], &dtype("U6")));
    assert_eq!(load(&lines[1..], dtype("S"), None).dtype(), &dtype("S6"));
    assert_eq!(load(&lines, dtype("U"), Some(50000)).dtype(), &dtype("U1"));
    assert_eq!(load(&lines, dtype("U"), Some(50001)).dtype(), &dtype("U6"));
}

#[test]
fn too_many_rows() {
    for (max_rows, kind) in [(1 << 62, ErrorKind::Value), (isize::MAX, ErrorKind::Value)] {
        let opts = LoadtxtOpts { max_rows: Some(max_rows), ..Default::default() };
        let error = loadtxt_from(&b"1 2\n3 4"[..], &opts).unwrap_err();
        assert_eq!(error.kind(), kind, "{error}");
        assert!(error.message().starts_with("array is too big; "), "{error}");
        // Lengths of strings are found with less memory.
        let opts = LoadtxtOpts { dtype: dtype("U"), ..opts };
        let a = loadtxt_from(&b"1 2\n3 4"[..], &opts).unwrap().into_array().unwrap();
        assert_eq!(a.shape(), [2, 2]);
    }
}

#[test]
fn columns() {
    let opts = |dtype| LoadtxtOpts { unpack: true, dtype, ..Default::default() };
    let text = &b"1 2\n3 4\n5 6"[..];
    for dtype in [DType::F64, dtype("f8, f8")] {
        let columns = loadtxt_from(text, &opts(dtype)).unwrap().into_columns().unwrap();
        let columns: Vec<_> = columns.iter().map(values).collect();
        assert_eq!(columns, [[1., 3., 5.], [2., 4., 6.]]);
    }
    let error = loadtxt_from(text, &opts(dtype("f8, f8"))).unwrap().into_array().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Value);
    let error = loadtxt_from(&b"1"[..], &opts(DType::F64)).unwrap().into_columns().unwrap_err();
    assert_eq!(shown(error), (ErrorKind::Type, "iteration over a 0-d array".to_owned()));
}

/// A stream that fails after a while.
struct Failing(usize);

impl io::Read for Failing {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.0 == 0 {
            return Err(io::Error::other("the disk is gone"));
        }
        self.0 -= 1;
        out[..4].copy_from_slice(b"1 2\n");
        Ok(4)
    }
}

impl Write for Failing {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.0 == 0 {
            return Err(io::Error::other("the disk is full"));
        }
        self.0 -= 1;
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn streams_that_fail() {
    let load = loadtxt_from(Failing(5), &LoadtxtOpts::default()).map(drop);
    let strings = LoadtxtOpts { dtype: dtype("U"), ..Default::default() };
    let load_strings = loadtxt_from(Failing(5), &strings).map(drop);
    let genfromtxt = genfromtxt_from(Failing(5), &GenfromtxtOpts::default()).map(drop);
    let regex = |_: FieldText| -> Result<Matches> { unreachable!() };
    let regex = fromregex_from(Failing(5), &regex, &dtype("i4,i4")).map(drop);
    for result in [load, load_strings, genfromtxt, regex] {
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Os);
        assert!(error.message().contains("the disk is gone"), "{error}");
    }
    let error = savetxt_to(Failing(2), vec![1.0, 2.0, 3.0], &SavetxtOpts::default()).unwrap_err();
    assert!(error.message().contains("the disk is full"), "{error}");
}

#[test]
fn what_was_written_before_an_error_stays() {
    let work = Work::new();
    let path = work.path("part.txt");
    let opts = SavetxtOpts {
        fmt: "%s".into(),
        encoding: Some("ascii".into()),
        header: "h".into(),
        ..Default::default()
    };
    let error = savetxt_with(&path, vec!["a", "é", "b"], &opts).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnicodeEncode);
    assert_eq!(std::fs::read(&path).unwrap(), b"# h\na\n");
}

#[test]
fn strings_have_no_surrogates() {
    let opts = SavetxtOpts { fmt: "%s".into(), ..Default::default() };
    let a = array(rustynumpy_core::Scalar::Str(vec![0xd800])).unwrap().reshape([1]).unwrap();
    let error = savetxt_to_string(&a, &opts).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnicodeEncode);
}

/// Whatever is in a file, there is a result or an error.
#[test]
fn any_bytes() {
    install_warnings_handler();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut random = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as usize % n
    };
    let common = b"0123456789+-.eEjnaif ,;\t\n\r\"'#()\\_\0\xff\xe2\x82\xac";
    let encodings = ["utf-8", "latin1", "ascii", "utf-16", "utf-32", "utf-8-sig", "bytes"];
    let dtypes =
        ["f8", "f4", "i8", "u1", "?", "c16", "c8", "g", "U3", "S2", "U", "S", "i4,(2,)f8", "e"];
    let rounds = if cfg!(miri) { 20 } else { 4000 };
    for _ in 0..rounds {
        let is_wild = random(4) == 0;
        let byte = |random: &mut dyn FnMut(usize) -> usize| {
            if is_wild { random(256) as u8 } else { common[random(common.len())] }
        };
        let data: Vec<u8> = (0..random(60)).map(|_| byte(&mut random)).collect();
        let dtype = dtype(dtypes[random(dtypes.len())]);
        let encoding = Some(encodings[random(encodings.len())].to_owned());
        let delimiter = [None, Some(",".to_owned()), Some(" ".to_owned())][random(3)].clone();
        let quotechar = [None, Some("\"".to_owned())][random(2)].clone();
        let opts = LoadtxtOpts {
            dtype: dtype.clone(),
            encoding: encoding.clone(),
            delimiter: delimiter.clone(),
            quotechar,
            ..Default::default()
        };
        let _ = loadtxt_from(&data[..], &opts);
        let _ = loadtxt_source(&mut Lines::list(&[&data[..], &data[..]]), &opts);
        if let Ok(mut file) =
            TextFile::new(&data[..], encoding.as_deref().filter(|&e| e != "bytes"))
        {
            let _ = loadtxt_source(&mut file, &opts);
        }
        let opts = GenfromtxtOpts {
            dtype: [None, Some(dtype.into())][random(2)].clone(),
            encoding,
            delimiter: delimiter.map_or(Delimiter::Whitespace, Delimiter::Text),
            names: (random(2) == 0).into(),
            usemask: random(2) == 0,
            invalid_raise: random(2) == 0,
            ..Default::default()
        };
        let _ = genfromtxt_from(&data[..], &opts);
    }
}

#[test]
fn mapper_of_another_thread() {
    std::thread::spawn(|| {
        let entry = MapperEntry::from_default(Converter::new(|_| Ok("abc")), "").unwrap();
        let before = StringConverter::mapper().len();
        StringConverter::upgrade_mapper([entry]);
        assert_eq!(StringConverter::mapper().len(), before + 1);
    })
    .join()
    .unwrap();
    let mut converter = StringConverter::detect();
    converter.upgrade("text").unwrap();
    assert_eq!(converter.dtype().unwrap(), dtype("U"));
}

#[test]
fn options_from_simple_values() {
    let opts = GenfromtxtOpts {
        dtype: None,
        delimiter: ",".into(),
        names: ["a", "b", "c"].into(),
        usecols: Some(["a", "c"].into()),
        missing_values: "x".into(),
        filling_values: FillingValues::all(7_i64),
        converters: vec![("c".into(), Converter::INT)],
        ..Default::default()
    };
    let a = genfromtxt_from(&b"1,2,3\nx,5,6"[..], &opts).unwrap().into_array().unwrap();
    assert_eq!(a.dtype().to_string(), "[('a', '<i8'), ('c', '<i8')]");
    assert_eq!(a.field_view("a").unwrap().get::<i64>(&[1]).unwrap(), 7);
    let opts = LoadtxtOpts {
        converters: [(0, Converter::new(|s| Ok(s.len() as f64)))].into(),
        ..Default::default()
    };
    let a = loadtxt_from(&b"abc 1\nabcde 2"[..], &opts).unwrap().into_array().unwrap();
    assert_eq!(values(&a), [3., 1., 5., 2.]);
}

/// There is a faster way for numbers with few digits, which must round in the same way.
#[test]
fn numbers_round_once() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) % n
    };
    for _ in 0..if cfg!(miri) { 50 } else { 100_000 } {
        let digits = random(12) as u32;
        let whole = random(10_u64.pow(digits));
        let mut text = format!("{}{whole}", ["", "-", "+", "000"][random(4) as usize]);
        if random(3) > 0 {
            let width = random(12) as usize;
            text += &format!(".{:0width$}", random(10_u64.pow(width as u32)));
        }
        if random(2) > 0 {
            let sign = ["", "-", "+", "-", "+"][random(5) as usize];
            let width = random(4) as usize;
            text += &format!("e{sign}{:0width$}", random(40));
        }
        let expected: f64 = text.parse().unwrap();
        assert_eq!(
            pytext::float_from_bytes(text.as_bytes()).unwrap().to_bits(),
            expected.to_bits(),
            "{text}"
        );
    }
}
