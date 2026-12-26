//! What golden files cannot show: options, callbacks for pickles, streams of all kinds. Mined
//! from `test_format.py` and `test_io.py` of NumPy.

use std::cell::{Cell, RefCell};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use rustynumpy_core::args::{Dims, Order};
use rustynumpy_core::dtype::{DType, Descr, DescrField};
use rustynumpy_core::io::npy::{
    ARRAY_ALIGN, BUFFER_SIZE, GROWTH_AXIS_MAX_DIGITS, HeaderData, LoadOpts, Loaded,
    MAX_HEADER_SIZE, MemmapMode, NpzFile, NpzItem, OpenMemmapOpts, PickleArgs, PickleEncoding,
    PickleHooks, ReadArrayOpts, SaveOpts, SavezOpts, Unpickled, WriteArrayOpts, drop_metadata,
    dtype_to_descr, header_data_from_array_1_0, isfileobj, load, load_from, load_mmap, load_npz,
    load_with, open_memmap_with, read_array, read_array_header_1_0, read_array_header_2_0,
    read_array_with, read_magic, save, save_to, save_with, savez, savez_compressed,
    savez_compressed_with, savez_to, savez_with, write_array, write_array_header_1_0,
    write_array_with,
};
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::{Error, ErrorKind, NdArray, Result, s};
use rustynumpy_testkit::adapt::{begin_warnings, end_warnings, install_warnings_handler};
use rustynumpy_testkit::golden;

use crate::common::Work;

fn dtype(text: &str) -> DType {
    DType::from_str(text).unwrap()
}

fn range(n: i64) -> NdArray {
    NdArray::from_vec((0..n).collect())
}

fn same(a: &NdArray, b: &NdArray) -> Result<bool> {
    Ok(a.dtype() == b.dtype()
        && a.shape() == b.shape()
        && a.tobytes(Order::C)? == b.tobytes(Order::C)?)
}

fn file_of(a: &NdArray) -> Vec<u8> {
    let mut out = Vec::new();
    write_array(&mut out, a).unwrap();
    out
}

/// All files that `np.save` wrote for the golden tests.
fn saved_files() -> Vec<Vec<u8>> {
    let mut files = Vec::new();
    let _ = golden!("npy_arrays").filter("save").report(|case| {
        if case.op() == "save" {
            let mut out = Vec::new();
            if save_to(&mut out, &case.arg(0).array(), &SaveOpts::default()).is_ok() {
                files.push(out);
            }
        }
        Ok(rustynumpy_testkit::Value::None)
    });
    assert!(files.len() > 1000);
    files
}

fn numbered_fields(n: usize) -> DType {
    let fields: Vec<String> = (0..n).map(|_| "i4".to_owned()).collect();
    dtype(&fields.join(","))
}

// ----------------------------------------------------------------------- //
// Streams
// ----------------------------------------------------------------------- //

/// Gives at most `limit` bytes at once, and sometimes an `Interrupted` error.
struct Slow<R>(R, usize, bool);

impl<R: Read> Read for Slow<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        self.2 = !self.2;
        if self.2 {
            return Err(std::io::ErrorKind::Interrupted.into());
        }
        let n = buffer.len().min(self.1);
        self.0.read(&mut buffer[..n])
    }
}

/// `test_roundtrip_randsize`, `test_roundtrip_truncated`, `test_file_truncated`
#[test]
fn slow_and_short_streams() {
    let work = Work::new();
    let opts = ReadArrayOpts { is_file: true, ..ReadArrayOpts::default() };
    for (i, data) in saved_files().iter().enumerate() {
        let a = read_array(&mut Cursor::new(data)).unwrap();
        let b = read_array(&mut Slow(&data[..], 1 + i % 7, false)).unwrap();
        assert!(file_of(&a) == file_of(&b) && file_of(&b) == *data);

        let short = &data[..data.len() - 1];
        let error = read_array(&mut Cursor::new(short)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Value);
        let path = work.file("short.npy", short);
        let error = read_array_with(&mut File::open(&path).unwrap(), &opts).unwrap_err();
        let text = error.to_string();
        if a.nbytes() == 0 {
            assert!(text.starts_with("EOF: reading array header, expected "), "{text}");
        } else {
            assert!(text.starts_with("Failed to read all data for array. Expected ("), "{text}");
            assert!(text.ends_with("(file seems not fully written?)"), "{text}");
            // `np.load` finds out itself that a file is one, whether by its path or opened.
            let opts = LoadOpts { is_file: true, ..LoadOpts::default() };
            let error = load_from(File::open(&path).unwrap(), &opts).unwrap_err();
            assert_eq!(error.to_string(), text);
            assert_eq!(load(&path).unwrap_err().to_string(), text);
        }
    }
}

/// `test_long_str`, and arrays of several pieces
#[test]
fn larger_than_the_buffer() -> Result<()> {
    let long = "1".repeat(BUFFER_SIZE + 1);
    let a = NdArray::zeros([1], dtype(&format!("U{}", BUFFER_SIZE + 1)))?;
    a.fill(&*long)?;
    let b = read_array(&mut Cursor::new(file_of(&a)))?;
    assert!(same(&b, &a)?);
    let a = range(100_000).reshape([1000, 100])?;
    for a in [a.t(), a.copy_order(Order::F)?, a.clone()] {
        let data = file_of(&a);
        let b = read_array(&mut Slow(&data[..], 100_000, false))?;
        assert!(same(&b, &a)?);
        assert_eq!(b.is_f_contiguous(), a.is_f_contiguous());
    }
    Ok(())
}

/// Whatever a file contains, reading it gives an error or an array, and no panic.
#[test]
fn damaged_files() {
    install_warnings_handler();
    begin_warnings();
    let work = Work::new();
    let mut state = 1u64;
    let mut random = |n: usize| {
        // xorshift64
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    const PIECES: [&[u8]; 14] = [
        b"-",
        b"9999999999",
        b"(",
        b")",
        b",",
        b"'",
        b"[",
        b"|V0",
        b"|O",
        b"L",
        b"True",
        b"\0",
        b"\xff",
        b"{",
    ];
    let mut arrays = 0;
    for data in saved_files().iter().step_by(if cfg!(miri) { 97 } else { 3 }) {
        for _ in 0..4 {
            let mut data = data.clone();
            for _ in 0..1 + random(3) {
                let at = 6 + random(data.len().min(120) - 6);
                let piece = PIECES[random(PIECES.len())];
                if random(2) == 0 {
                    data.splice(at..at + 1, piece.iter().copied());
                } else {
                    let end = (at + piece.len()).min(data.len());
                    data[at..end].copy_from_slice(&piece[..end - at]);
                }
            }
            let a = load_from(Cursor::new(&data), &LoadOpts::default());
            arrays += usize::from(matches!(a, Ok(Loaded::Array(a)) if a.copy().is_ok()));
            if cfg!(miri) {
                continue;
            }
            let path = work.file("x.npy", &data);
            let _ = load(&path);
            // SAFETY: nothing else uses the file, and the map is gone before it changes.
            let map = unsafe { load_mmap(&path, MemmapMode::R, &LoadOpts::default()) };
            if let Ok(Loaded::Memmap(map)) = map {
                // More than the file has only if the elements have no bytes.
                assert!(map.nbytes() <= data.len());
                map.tobytes(Order::C).unwrap();
            }
        }
    }
    end_warnings();
    assert!(arrays > 0);
}

/// Views with steps in both directions, which are written element by element. Small enough for
/// Miri.
#[test]
fn views() -> Result<()> {
    let a = range(120).reshape([4, 5, 6])?;
    for view in [
        a.i(s![..;-1, 1..;2])?,
        a.i(s![..;3, 2, ..;-2])?,
        a.t().i(s![.., ..;-1])?,
        a.i(s![.., 1..4])?.t(),
        a.i(s![.., .., 1..5])?,
    ] {
        let file = file_of(&view);
        assert_eq!(file[file.len() - view.nbytes()..], view.tobytes(Order::C)?);
        assert!(same(&read_array(&mut Slow(&file[..], 7, false))?, &view)?);
    }
    // Every way to copy an element, by its size
    for size in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        let text = NdArray::zeros([3, 4], dtype(&format!("S{size}")))?;
        for (i, row) in ["abcdefghijklmnopqrstuvwxyz0123456789", "x", "yz"].iter().enumerate() {
            text.i(i)?.fill(&row[..size.min(row.len())])?;
        }
        let view = text.i(s![..;-1, ..;-3])?;
        let file = file_of(&view);
        assert_eq!(file[file.len() - view.nbytes()..], view.tobytes(Order::C)?);
    }
    Ok(())
}

/// Several arrays in one stream, as the documentation of `np.save` shows, and archives that keep
/// what is in front of them.
#[test]
fn one_after_the_other() -> Result<()> {
    let mut stream = Cursor::new(Vec::new());
    for n in [3, 0, 5] {
        save_to(&mut stream, &range(n), &SaveOpts::default())?;
    }
    stream.set_position(0);
    for n in [3, 0, 5] {
        let Loaded::Array(a) = load_from(&mut stream, &LoadOpts::default())? else { panic!() };
        assert_eq!(a.size(), n);
    }
    let error = load_from(&mut stream, &LoadOpts::default()).unwrap_err();
    assert_eq!((error.kind(), &*error.to_string()), (ErrorKind::Eof, "No data left in file"));
    Ok(())
}

/// Errors of this crate go through streams unchanged.
#[test]
fn errors_of_streams() {
    struct Failing;
    impl Read for Failing {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other(Error::new(ErrorKind::ZeroDivision, "from the stream")))
        }
    }
    impl Write for Failing {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other(Error::new(ErrorKind::ZeroDivision, "from the stream")))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let opts = SavezOpts { compress: true, ..SavezOpts::default() };
    for error in [
        read_array(&mut Failing).unwrap_err(),
        write_array(&mut Failing, &range(3)).unwrap_err(),
        savez_to(&mut Failing, &[&range(3)], &[], &SavezOpts::default()).unwrap_err(),
        savez_to(&mut Failing, &[&range(3)], &[], &opts).unwrap_err(),
    ] {
        let found = (error.kind(), error.to_string());
        assert_eq!(found, (ErrorKind::ZeroDivision, "from the stream".to_owned()));
    }
}

/// `test_large_file_support`: positions beyond 4 GiB
#[test]
#[cfg(unix)]
fn far_into_a_file() -> Result<()> {
    let work = Work::new();
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(work.path("sparse"))
        .unwrap();
    const FAR: u64 = 5 << 30;
    file.seek(SeekFrom::Start(FAR)).unwrap();
    save_to(&mut file, &range(5), &SaveOpts::default())?;
    let archive = file.stream_position().unwrap();
    savez_with(work.path("x.npz"), &[&range(7)], &[], &SavezOpts::default())?;
    file.write_all(&std::fs::read(work.path("x.npz")).unwrap()).unwrap();
    file.seek(SeekFrom::Start(FAR)).unwrap();
    let Loaded::Array(a) = load_from(&file, &LoadOpts::default())? else { panic!() };
    assert_eq!(a.to_vec::<i64>()?, [0, 1, 2, 3, 4]);
    file.seek(SeekFrom::Start(archive)).unwrap();
    let Loaded::Npz(npz) = load_from(&file, &LoadOpts::default())? else { panic!() };
    assert_eq!(npz.array("arr_0")?.size(), 7);
    Ok(())
}

// ----------------------------------------------------------------------- //
// Headers
// ----------------------------------------------------------------------- //

/// `test_read_magic`, `test_read_array_header_1_0`, `test_read_array_header_2_0`
#[test]
fn positions_after_headers() -> Result<()> {
    let a = NdArray::zeros([3, 6], "f8")?;
    for version in [(1, 0), (2, 0)] {
        let mut stream = Cursor::new(Vec::new());
        let opts = WriteArrayOpts { version: Some(version), ..WriteArrayOpts::default() };
        write_array_with(&mut stream, &a, &opts)?;
        stream.set_position(0);
        assert_eq!(read_magic(&mut stream)?, version);
        assert_eq!(stream.position(), 8);
        let header = match version {
            (1, 0) => read_array_header_1_0(&mut stream, MAX_HEADER_SIZE)?,
            _ => read_array_header_2_0(&mut stream, MAX_HEADER_SIZE)?,
        };
        assert_eq!(stream.position() % ARRAY_ALIGN as u64, 0);
        assert_eq!(header.dtype, a.dtype().clone());
        assert!(!header.fortran_order);
    }
    Ok(())
}

/// `test_header_growth_axis`. NumPy's test puts a dtype into the header, whose `repr` is seven
/// characters longer.
#[test]
fn growth_axis() -> Result<()> {
    for (fortran_order, space, length) in
        [(false, 22, 128), (false, 23, 192), (true, 23, 128), (true, 24, 192)]
    {
        for digits in 0..GROWTH_AXIS_MAX_DIGITS - 2 {
            let size = 10usize.pow(digits as u32);
            let shape = if fortran_order { [2, size] } else { [size, 2] };
            let field = DescrField::new(" ".repeat(space + 7), Descr::Type("<i8".to_owned(), None));
            let d = HeaderData {
                descr: Descr::Fields(vec![field]),
                fortran_order,
                shape: Dims::from_slice(&shape),
            };
            let mut out = Vec::new();
            write_array_header_1_0(&mut out, &d)?;
            assert_eq!(out.len(), length);
        }
    }
    Ok(())
}

/// `test_large_header`, `test_version_2_0`, `test_version_2_0_memmap`
#[test]
fn headers_of_version_2() -> Result<()> {
    install_warnings_handler();
    let work = Work::new();
    let float = || Descr::Type("<f8".to_owned(), None);
    let fields =
        (0..500).map(|i: i32| DescrField::new(i.to_string().repeat(100), float())).collect();
    let d = HeaderData {
        descr: Descr::Fields(fields),
        fortran_order: false,
        shape: Dims::from_slice(&[10]),
    };
    let error = write_array_header_1_0(&mut Vec::new(), &d).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Value);
    let dtype = rustynumpy_core::io::npy::descr_to_dtype(&(&d.descr).try_into()?)?;
    let a = NdArray::zeros([10], &dtype)?;
    begin_warnings();
    let data = file_of(&a);
    let warnings = end_warnings();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].0, "UserWarning");
    let opts = ReadArrayOpts { max_header_size: 200_000, ..ReadArrayOpts::default() };
    let Unpickled::Array(b) = read_array_with(&mut Cursor::new(&data), &opts)? else { panic!() };
    assert_eq!(b.dtype(), &dtype);

    let path = work.path("a.npy");
    let map = |mode, version| {
        let opts = OpenMemmapOpts {
            dtype: dtype.clone(),
            shape: Some(Dims::from_slice(&[10])),
            version,
            max_header_size: 200_000,
            ..OpenMemmapOpts::default()
        };
        // SAFETY: nothing else uses the file.
        unsafe { open_memmap_with(&path, mode, &opts) }
    };
    assert_eq!(map(MemmapMode::WPlus, Some((1, 0))).unwrap_err().kind(), ErrorKind::Value);
    map(MemmapMode::WPlus, Some((2, 0)))?.fill(1.0)?;
    assert_eq!(map(MemmapMode::R, None)?.dtype(), &dtype);
    Ok(())
}

/// `test_huge_header`, `test_huge_header_npz`
#[test]
fn limits_for_headers() -> Result<()> {
    install_warnings_handler();
    begin_warnings();
    let work = Work::new();
    let a = NdArray::zeros((), numbered_fields(10_001))?;
    let (npy, npz) = (work.path("large_header.npy"), work.path("large_header.npz"));
    save(&npy, &a)?;
    savez(&npz, &[], &[("arr", &a)])?;
    assert_eq!(end_warnings().len(), 2);
    let trust = LoadOpts { allow_pickle: true, ..LoadOpts::default() };
    let limit = |max_header_size| LoadOpts { max_header_size, ..LoadOpts::default() };
    let map = |opts: &LoadOpts| {
        // SAFETY: nothing else uses the file.
        unsafe { load_mmap(&npy, MemmapMode::R, opts) }
    };
    for opts in [limit(MAX_HEADER_SIZE), limit(20_000)] {
        for error in [
            load_with(&npy, &opts).unwrap_err(),
            map(&opts).unwrap_err(),
            NpzFile::open(&npz, &opts)?.getitem("arr").unwrap_err(),
        ] {
            assert!(error.to_string().starts_with("Header info length ("), "{error}");
        }
    }
    for opts in [trust, limit(180_000)] {
        let Loaded::Array(b) = load_with(&npy, &opts)? else { panic!() };
        assert_eq!(b.dtype(), a.dtype());
        let Loaded::Memmap(b) = map(&opts)? else { panic!() };
        assert_eq!(b.dtype(), a.dtype());
        assert_eq!(NpzFile::open(&npz, &opts)?.array("arr")?.dtype(), a.dtype());
    }
    Ok(())
}

/// `test_metadata_dtype`
#[test]
fn metadata_is_dropped() -> Result<()> {
    install_warnings_handler();
    let some = |d: DType| d.with_metadata(Some(Arc::new("stuff")));
    let field = |name: &str, d: DType| rustynumpy_core::dtype::FieldSpec::new(name, d);
    let int = dtype("i8");
    for d in [
        DType::from_list(&[field("a", dtype("f8")), field("b", some(dtype("S3")))], false)?,
        some(int.clone()),
        some(DType::from_list(&[field("subarray", int.clone()).shaped(&[2])], false)?),
        DType::from_list(&[field("s", some(int.clone())).shaped(&[2])], false)?,
        DType::from_list(
            &[
                field("a", dtype("f8")),
                field("b", DType::from_list(&[field("c", some(int.clone()))], false)?),
            ],
            false,
        )?,
    ] {
        begin_warnings();
        let data = file_of(&NdArray::zeros([10], &d)?);
        let warnings = end_warnings();
        assert_eq!(warnings.len(), 1, "{d:?}");
        assert!(warnings[0].1.starts_with("metadata on a dtype is not saved to an npy/npz."));
        let plain = read_array(&mut Cursor::new(&data))?.dtype().clone();
        begin_warnings();
        assert!(file_of(&NdArray::zeros([10], &drop_metadata(&d)?)?) == data);
        assert_eq!(drop_metadata(&d)?, plain);
        assert_eq!(drop_metadata(&plain)?, plain);
        assert_eq!(end_warnings(), []);
    }
    Ok(())
}

#[test]
fn header_data() -> Result<()> {
    let a = NdArray::zeros([2, 3], "f4")?;
    let d = header_data_from_array_1_0(&a.t())?;
    assert!(d.fortran_order);
    assert_eq!(d.shape[..], [3, 2]);
    // An array that has both orders is not marked, one without any is written in C order.
    assert!(!header_data_from_array_1_0(&range(3))?.fortran_order);
    assert_eq!(dtype_to_descr(&dtype(">i4"))?.to_string(), "'>i4'");
    Ok(())
}

#[test]
fn file_objects() {
    let file = File::open(env!("CARGO_MANIFEST_PATH")).unwrap();
    assert!(isfileobj(&file));
    assert!(isfileobj(&BufReader::new(file)));
    assert!(!isfileobj(&Cursor::new(Vec::<u8>::new())));
}

// ----------------------------------------------------------------------- //
// Pickles
// ----------------------------------------------------------------------- //

/// Stores the length of the array only. A pickle that begins with "O" is another object, "E" an
/// error in a string, and "X" any other error.
#[derive(Debug, Default)]
struct Hooks {
    calls: Mutex<Vec<String>>,
}

impl PickleHooks for Hooks {
    fn dumps(&self, a: &NdArray) -> Result<Vec<u8>> {
        self.calls.lock().unwrap().push(format!("dumps {:?}", a.shape()));
        if a.size() == 99 {
            return Err(Error::new(ErrorKind::Type, "cannot pickle this"));
        }
        Ok(vec![b'A', a.size() as u8])
    }
    fn loads(&self, stream: &mut dyn Read, args: &PickleArgs) -> Result<Unpickled> {
        let mut data = [0; 2];
        stream.read_exact(&mut data).map_err(|e| Error::new(ErrorKind::Eof, e.to_string()))?;
        let text =
            format!("loads {:?} {} {}", data[0] as char, args.encoding.as_str(), args.fix_imports);
        self.calls.lock().unwrap().push(text);
        match data[0] {
            b'A' => Ok(Unpickled::Array(NdArray::zeros([data[1] as usize], "O")?)),
            b'O' => Ok(Unpickled::Object(ObjectRef::NONE)),
            b'E' => Err(Error::unicode_decode("ascii", b"\xe4", 0, 1, "ordinal not in range(128)")),
            _ => Err(Error::new(ErrorKind::NotImplemented, "no module named x")),
        }
    }
}

fn hooks() -> (Arc<Hooks>, SaveOpts, LoadOpts) {
    let hooks = Arc::new(Hooks::default());
    let save = SaveOpts { pickle: Some(hooks.clone()), ..SaveOpts::default() };
    let load = LoadOpts { pickle: Some(hooks.clone()), allow_pickle: true, ..LoadOpts::default() };
    (hooks, save, load)
}

/// `test_pickle_disallow`, `test_array_object`
#[test]
fn object_arrays() -> Result<()> {
    install_warnings_handler();
    let work = Work::new();
    let path = work.path("objects.npy");
    let (hooks, save_opts, load_opts) = hooks();
    let a = NdArray::zeros([4], "O")?;
    save_with(&path, &a, &save_opts)?;
    let data = std::fs::read(&path).unwrap();
    assert_eq!(&data[128..], b"A\x04");
    let Loaded::Array(b) = load_with(&path, &load_opts)? else { panic!() };
    assert_eq!((b.shape(), b.dtype().has_object()), (&[4][..], true));
    assert_eq!(*hooks.calls.lock().unwrap(), ["dumps [4]", "loads 'A' ASCII true"]);

    let forbidden = LoadOpts { allow_pickle: false, ..load_opts.clone() };
    let error = load_with(&path, &forbidden).unwrap_err();
    let text = "Object arrays cannot be loaded when allow_pickle=False";
    assert_eq!((error.kind(), &*error.to_string()), (ErrorKind::Value, text));
    let forbidden = SaveOpts { allow_pickle: false, ..save_opts.clone() };
    let error = save_with(work.path("b"), &a, &forbidden).unwrap_err();
    let text = "Object arrays cannot be saved when allow_pickle=False";
    assert_eq!((error.kind(), &*error.to_string()), (ErrorKind::Value, text));
    // Without hooks it is clear what is missing.
    for error in [
        save(work.path("c"), &a).unwrap_err(),
        load_with(&path, &LoadOpts { allow_pickle: true, ..LoadOpts::default() }).unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::NotImplemented);
        assert!(error.to_string().contains("`pickle` option"), "{error}");
    }

    begin_warnings();
    let strings = NdArray::zeros([3], dtype("T"))?;
    let mut out = Vec::new();
    save_to(&mut out, &strings, &save_opts)?;
    let warnings = end_warnings();
    assert!(out.ends_with(b"A\x03"));
    assert!(warnings[0].1.starts_with("Custom dtypes are saved as python objects"));
    Ok(())
}

/// `test_pickle_python2_python3`: where errors and arguments go
#[test]
fn pickles() -> Result<()> {
    let work = Work::new();
    let (hooks, save_opts, load_opts) = hooks();
    let load_opts =
        LoadOpts { encoding: PickleEncoding::from_str("latin1")?, fix_imports: false, ..load_opts };
    let path = work.file("object.pkl", b"O.more");
    let Loaded::Object(_) = load_with(&path, &load_opts)? else { panic!() };
    assert_eq!(*hooks.calls.lock().unwrap(), ["loads 'O' latin1 false"]);
    let mut stream = Cursor::new(b"A\x03rest");
    let Loaded::Array(a) = load_from(&mut stream, &load_opts)? else { panic!() };
    assert_eq!((a.size(), stream.position()), (3, 2));

    let path = work.file("bad.pkl", b"X.");
    let error = load_with(&path, &load_opts).unwrap_err();
    let text = format!("Failed to interpret file '{}' as a pickle", path.display());
    assert_eq!((error.kind(), error.to_string()), (ErrorKind::Unpickling, text));
    let error = load(&path).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Value);
    assert!(error.to_string().starts_with("This file contains pickled (object) data."));

    // In a `.npy` file, only errors about encodings get another text.
    let mut data = Vec::new();
    save_to(&mut data, &NdArray::zeros([1], "O")?, &save_opts)?;
    data[128] = b'E';
    let error = load_from(Cursor::new(&data), &load_opts).unwrap_err();
    let text = "Unpickling a python object failed: UnicodeDecodeError('ascii', b'\\xe4', 0, 1, \
                'ordinal not in range(128)')\nYou may need to pass the encoding= option to \
                numpy.load";
    assert_eq!((error.kind(), &*error.to_string()), (ErrorKind::Unicode, text));
    data[128] = b'X';
    let error = load_from(Cursor::new(&data), &load_opts).unwrap_err();
    assert_eq!(
        (error.kind(), &*error.to_string()),
        (ErrorKind::NotImplemented, "no module named x")
    );

    let error = PickleEncoding::from_str("utf-8").unwrap_err();
    assert_eq!(error.to_string(), "encoding must be 'ASCII', 'latin1', or 'bytes'");
    Ok(())
}

#[test]
fn objects_in_archives() -> Result<()> {
    let work = Work::new();
    let path = work.path("objects.npz");
    let (_, save_opts, load_opts) = hooks();
    let (objects, numbers) = (NdArray::zeros([4], "O")?, range(3));
    let opts = SavezOpts { pickle: save_opts.pickle, ..SavezOpts::default() };
    let args: [&NdArray; 3] = [&numbers, &objects, &numbers];
    savez_compressed_with(&path, &args, &[], &opts)?;
    let npz = NpzFile::open(&path, &load_opts)?;
    assert!(npz.array("arr_1")?.dtype().has_object());
    let npz = load_npz(&path)?;
    let error = npz.getitem("arr_1").unwrap_err();
    assert_eq!(error.to_string(), "Object arrays cannot be loaded when allow_pickle=False");
    assert_eq!(npz.array("arr_2")?.size(), 3);

    // An error in between leaves a valid archive with what came before.
    let bad = NdArray::zeros([99], "O")?;
    for (opts, array, kind) in [
        (opts.clone(), &bad, ErrorKind::Type),
        (SavezOpts { allow_pickle: false, ..opts }, &objects, ErrorKind::Value),
    ] {
        let error = savez_with(&path, &[&numbers, array, &numbers], &[], &opts).unwrap_err();
        assert_eq!(error.kind(), kind);
        assert_eq!(load_npz(&path)?.files(), ["arr_0", "arr_1"]);
        assert_eq!(load_npz(&path)?.array("arr_0")?.size(), 3);
    }
    Ok(())
}

// ----------------------------------------------------------------------- //
// Archives and paths
// ----------------------------------------------------------------------- //

/// `TestSavezLoad`
#[test]
fn archives_as_maps() -> Result<()> {
    let work = Work::new();
    let (a, b) = (range(4).reshape([2, 2])?, range(3));
    let path = work.path("x.npz");
    for compressed in [false, true] {
        let write = if compressed { savez_compressed } else { savez };
        write(&path, &[&a, &b], &[("file_a", &a), ("other.npy", &b)])?;
        let npz = load_npz(&path)?;
        // Named arrays come first.
        assert_eq!(npz.files(), ["file_a", "other.npy", "arr_0", "arr_1"]);
        assert_eq!(npz.keys().collect::<Vec<_>>(), npz.files());
        assert_eq!((npz.len(), npz.is_empty()), (4, false));
        for key in ["file_a", "file_a.npy", "arr_0"] {
            assert!(npz.contains(key) && same(&npz.array(key)?, &a)?);
        }
        assert!(same(&npz.array("other.npy")?, &b)?);
        let error = npz.getitem("x").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Key);
        assert_eq!(error.message(), "x is not a file in the archive");
        assert!(npz.get("x")?.is_none() && npz.get("arr_1")?.is_some());
        let NpzItem::Array(f) = npz.f("file_a")? else { panic!() };
        assert!(same(&f, &a)?);
        let error = npz.f("x").unwrap_err();
        assert_eq!((error.kind(), &*error.to_string()), (ErrorKind::Attribute, "x"));
        let items = npz.items().collect::<Result<Vec<_>>>()?;
        assert_eq!(items.iter().map(|(key, _)| *key).collect::<Vec<_>>(), npz.files());
        assert_eq!(npz.values().filter(Result::is_ok).count(), 4);
        let text =
            format!("NpzFile '{}' with keys: file_a, other.npy, arr_0, arr_1", path.display());
        assert_eq!(npz.to_string(), text);

        npz.close();
        npz.close();
        let error = npz.getitem("arr_0").unwrap_err();
        let text = "'NoneType' object has no attribute 'open'";
        assert_eq!((error.kind(), &*error.to_string()), (ErrorKind::Attribute, text));
        assert_eq!(npz.getitem("x").unwrap_err().kind(), ErrorKind::Key);
        assert_eq!(npz.to_string(), "NpzFile 'object' with keys: file_a, other.npy, arr_0, arr_1");
    }
    Ok(())
}

/// `test_repr_lists_keys`, `test_empty_npz`
#[test]
fn text_of_archives() -> Result<()> {
    let a = range(1);
    for (n, keys) in [
        (0, ""),
        (1, "arr_0"),
        (5, "arr_0, arr_1, arr_2, arr_3, arr_4"),
        (6, "arr_0, arr_1, arr_2, arr_3, arr_4..."),
    ] {
        let mut out = Vec::new();
        savez_to(&mut out, &vec![&a; n], &[], &SavezOpts::default())?;
        let npz = NpzFile::new(Cursor::new(out), &LoadOpts::default())?;
        assert_eq!(npz.to_string(), format!("NpzFile 'object' with keys: {keys}"));
        assert_eq!(npz.is_empty(), n == 0);
    }
    Ok(())
}

/// A stream that is used by something else while an archive reads from it is an error.
#[test]
fn archives_that_read_themselves() -> Result<()> {
    thread_local!(static OPEN: RefCell<Option<NpzFile<'static>>> = const { RefCell::new(None) });
    thread_local!(static CLOSED: Cell<bool> = const { Cell::new(false) });
    struct Inner(Cursor<Vec<u8>>);
    impl Read for Inner {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            OPEN.with_borrow(|npz| {
                if let Some(npz) = npz {
                    let error = npz.getitem("arr_0").unwrap_err();
                    let closed = CLOSED.replace(true);
                    let kind = if closed { ErrorKind::Attribute } else { ErrorKind::Runtime };
                    assert_eq!(error.kind(), kind);
                    // Closing it does not stop the read that is going on.
                    npz.close();
                }
            });
            self.0.read(buffer)
        }
    }
    impl Seek for Inner {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }
    let mut out = Vec::new();
    savez_to(&mut out, &[&range(9)], &[], &SavezOpts::default())?;
    let npz = NpzFile::new(Inner(Cursor::new(out)), &LoadOpts::default())?;
    OPEN.with_borrow_mut(|open| *open = Some(npz));
    OPEN.with_borrow(|npz| {
        let a = npz.as_ref().unwrap().array("arr_0").unwrap();
        assert_eq!(a.size(), 9);
        assert!(npz.as_ref().unwrap().getitem("arr_0").is_err());
    });
    Ok(())
}

/// A ZIP64 archive is needed for more than 65535 members.
#[test]
fn many_members() -> Result<()> {
    let empty = NdArray::zeros([0], "i1")?;
    let names: Vec<String> = (0..66_000).map(|i| i.to_string()).collect();
    let named: Vec<(&str, &NdArray)> = names.iter().map(|name| (&**name, &empty)).collect();
    let mut out = Vec::new();
    savez_to(&mut out, &[], &named, &SavezOpts::default())?;
    assert!(out.windows(4).any(|w| w == b"PK\x06\x06"));
    let npz = NpzFile::new(Cursor::new(out), &LoadOpts::default())?;
    assert_eq!(npz.files(), names);
    assert_eq!(npz.array("65999")?.size(), 0);
    Ok(())
}

#[test]
fn paths() -> Result<()> {
    let work = Work::new();
    let a = range(2);
    let files = || {
        let mut names: Vec<PathBuf> =
            std::fs::read_dir(work.dir()).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        names
    };
    save(work.path("a"), &a)?;
    save(work.path("a.npy"), &a)?;
    save(work.path("b.dat"), &a)?;
    savez(work.path("a"), &[&a], &[])?;
    savez_compressed(work.path("c.npz"), &[&a], &[])?;
    let names = ["a.npy", "a.npz", "b.dat.npy", "c.npz"].map(|name| work.path(name));
    assert_eq!(files(), names);
    assert_eq!(load(work.path("a.npy"))?.to_vec::<i64>()?, [0, 1]);
    assert_eq!(load(work.path("a.npz")).unwrap_err().kind(), ErrorKind::Type);
    assert_eq!(load_npz(work.path("a.npy")).unwrap_err().kind(), ErrorKind::Type);

    let missing = work.path("nodir/x");
    let text =
        |suffix| format!("[Errno 2] No such file or directory: '{}{suffix}'", missing.display());
    let kind = ErrorKind::FileNotFound;
    let error = save(&missing, &a).unwrap_err();
    assert_eq!((error.kind(), error.to_string()), (kind, text(".npy")));
    let error = savez(&missing, &[&a], &[]).unwrap_err();
    assert_eq!((error.kind(), error.to_string()), (kind, text(".npz")));
    let error = load(&missing).unwrap_err();
    assert_eq!((error.kind(), error.to_string()), (kind, text("")));
    let error = load(work.dir()).unwrap_err();
    let text = format!("[Errno 21] Is a directory: '{}'", work.dir().display());
    assert_eq!((error.kind(), error.to_string()), (ErrorKind::Os, text));
    // Arguments are checked before the file is opened.
    assert!(savez(work.path("a"), &[&a], &[("arr_0", &a)]).is_err());
    assert_eq!(load_npz(work.path("a.npz"))?.len(), 1);
    Ok(())
}
