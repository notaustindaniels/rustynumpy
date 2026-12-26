//! What the golden cases do not reach: files on disk, failing files, memory of others, and
//! elements that cannot be recorded. The messages and texts are those of NumPy.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustynumpy_core::create::array;
use rustynumpy_core::dtype::IntoDType;
use rustynumpy_core::element::c128;
use rustynumpy_core::raw::*;
use rustynumpy_core::storage::Storage;
use rustynumpy_core::{DType, ErrorKind, NdArray, Order, Result, s};

/// A file that is deleted in the end.
struct Temp(PathBuf);

impl Temp {
    fn new() -> Temp {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let name = format!("rustynumpy-raw-{}-{n}", std::process::id());
        Temp(std::env::temp_dir().join(name))
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn message<T>(r: Result<T>) -> (ErrorKind, String) {
    match r {
        Ok(_) => panic!("this should have failed"),
        Err(e) => (e.kind(), e.message().into_owned()),
    }
}

fn os(message: &str) -> (ErrorKind, String) {
    (ErrorKind::Os, message.to_owned())
}

fn text(sep: &str) -> TofileOpts {
    TofileOpts { sep: sep.into(), ..Default::default() }
}

#[test]
#[cfg_attr(miri, ignore)]
fn files() -> Result<()> {
    let file = Temp::new();
    let a = array([[0.5, 1e300, f64::NAN], [-0.0, f64::INFINITY, 1.0 / 3.0]])?;
    let bits = |a: &NdArray| -> Vec<u64> {
        a.to_vec::<f64>().unwrap().iter().map(|v| v.to_bits()).collect()
    };
    a.tofile(&file.0)?;
    assert_eq!(fs::read(&file.0).unwrap(), a.tobytes(Order::C)?);
    assert_eq!(bits(&fromfile(&file.0, DType::F64)?), bits(&a));
    // A file that exists is replaced.
    a.t().tofile(&file.0)?;
    assert_eq!(bits(&fromfile(&file.0, DType::F64)?), bits(&a.t()));
    a.tofile_with(&file.0, &text(", "))?;
    assert_eq!(
        fs::read_to_string(&file.0).unwrap(),
        "0.5, 1e+300, nan, -0.0, inf, 0.3333333333333333"
    );
    let opts = FromfileOpts { sep: ",".into(), ..Default::default() };
    assert_eq!(bits(&fromfile_with(&file.0, &opts)?), bits(&a));
    // From the third number to the last but one.
    a.tofile(&file.0)?;
    let opts = FromfileOpts { offset: 16, count: 3, ..Default::default() };
    assert_eq!(bits(&fromfile_with(&file.0, &opts)?), bits(&a)[2..5]);
    // Empty files.
    File::create(&file.0).unwrap();
    assert_eq!(fromfile(&file.0, DType::F64)?.shape(), [0]);
    let opts = FromfileOpts { sep: " ".into(), ..Default::default() };
    assert_eq!(fromfile_with(&file.0, &opts)?.shape(), [0]);
    Ok(())
}

/// For arrays from 16 MiB on, the space is reserved first.
#[test]
#[cfg_attr(miri, ignore)]
fn large_files() -> Result<()> {
    let file = Temp::new();
    let a = array((0..4i64 << 20).collect::<Vec<_>>())?;
    a.tofile(&file.0)?;
    let b = fromfile(&file.0, DType::I64)?;
    assert_eq!(b.nbytes(), 32 << 20);
    assert!(a.to_vec::<i64>()? == b.to_vec::<i64>()?);
    // Append to it.
    let end = OpenOptions::new().append(true).open(&file.0).unwrap();
    a.tofile_to(&end, &TofileOpts::default())?;
    assert_eq!(fs::metadata(&file.0).unwrap().len(), 64 << 20);
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn files_that_cannot_be_used() -> Result<()> {
    let a = array([0i64, 1, 2])?;
    let missing = "[Errno 2] No such file or directory: '/nonexistent/x'";
    let missing = (ErrorKind::FileNotFound, missing.to_owned());
    assert_eq!(message(fromfile("/nonexistent/x", DType::F64)), missing);
    assert_eq!(message(a.tofile("/nonexistent/x")), missing);
    let directory = os("[Errno 21] Is a directory: '/tmp'");
    assert_eq!(message(fromfile("/tmp", DType::F64)), directory);
    assert_eq!(message(a.tofile("/tmp")), directory);
    let null = (ErrorKind::Value, "embedded null byte".to_owned());
    assert_eq!(message(fromfile("a\0b", DType::F64)), null);
    assert_eq!(message(a.tofile("a\0b")), null);
    let null = (ErrorKind::Value, "embedded null character".to_owned());
    let opts = FromfileOpts { sep: "\0".into(), offset: 3, ..Default::default() };
    assert_eq!(message(fromfile_with("/nonexistent/x", &opts)), null);
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let name = std::ffi::OsStr::from_bytes(b"/nonexistent/\xff\xc3\xa9'");
        let expected = "[Errno 2] No such file or directory: \"/nonexistent/\\udcff\u{e9}'\"";
        assert_eq!(message(fromfile(name, DType::F64)).1, expected);
    }
    Ok(())
}

/// The position is behind what was used, however much was read ahead.
#[test]
#[cfg_attr(miri, ignore)]
fn position_in_the_file() -> Result<()> {
    let temp = Temp::new();
    let mut all = vec![0u8; 20_000];
    all.extend(b"1 2  3 4");
    fs::write(&temp.0, &all).unwrap();
    let mut file = OpenOptions::new().read(true).write(true).open(&temp.0).unwrap();
    file.seek(SeekFrom::Start(9)).unwrap();
    let opts = FromfileOpts { count: 1, ..Default::default() };
    fromfile_from(&mut file, &opts)?;
    assert_eq!(file.stream_position().unwrap(), 17);
    file.seek(SeekFrom::Start(20_000)).unwrap();
    let opts = FromfileOpts { count: 2, sep: " ".into(), ..Default::default() };
    assert_eq!(fromfile_from(&mut file, &opts)?.to_vec::<f64>()?, [1.0, 2.0]);
    assert_eq!(file.stream_position().unwrap(), 20_005);
    file.seek(SeekFrom::Start(9)).unwrap();
    array([5.0])?.tofile_to(&file, &TofileOpts::default())?;
    assert_eq!(file.stream_position().unwrap(), 17);
    Ok(())
}

/// Accepts some bytes, then nothing; every call takes at most 100.
struct Full(usize);

impl Write for Full {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = bytes.len().min(self.0).min(100);
        self.0 -= n;
        if n == 0 && !bytes.is_empty() { Err(io::ErrorKind::StorageFull.into()) } else { Ok(n) }
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn files_without_space() -> Result<()> {
    let binary = TofileOpts::default();
    let a = NdArray::zeros(20_000, DType::F64)?;
    assert_eq!(message(a.tofile_to(Full(0), &binary)), os("20000 requested and 0 written"));
    assert_eq!(message(a.tofile_to(Full(1007), &binary)), os("20000 requested and 125 written"));
    a.tofile_to(Full(160_000), &binary)?;
    let strided = a.i(s![..;2])?;
    assert_eq!(
        message(strided.tofile_to(Full(0), &binary)),
        os("problem writing element 512 to file")
    );
    let ones = array(vec![1f32; 5000])?;
    assert_eq!(
        message(ones.tofile_to(Full(0), &text(","))),
        os("problem writing element 1024 to file")
    );
    // NumPy does not notice this.
    assert_eq!(message(array([1.0, 2.0])?.tofile_to(Full(3), &text(" "))).0, ErrorKind::Os);
    Ok(())
}

/// Clears the array that is being written before it looks at the bytes.
struct Meddler {
    array: NdArray,
    out: Vec<u8>,
}

impl Write for &mut Meddler {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.array.fill(0u8).unwrap();
        self.out.extend(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn files_that_change_the_array() -> Result<()> {
    let a = array(vec![7u8; 5000])?;
    let mut file = Meddler { array: a.clone(), out: Vec::new() };
    a.tofile_to(&mut file, &TofileOpts::default())?;
    assert_eq!(file.out, [7; 5000]);
    // Elements that are larger than the buffer, with gaps between them.
    let a = array(vec![7u8; 15_000])?;
    let large = frombuffer(&a, "V5000")?.i(s![..;2])?;
    let mut file = Meddler { array: a, out: Vec::new() };
    large.tofile_to(&mut file, &TofileOpts::default())?;
    assert!(file.out[..5000] == [7; 5000] && file.out[5000..] == [0; 5000]);
    Ok(())
}

/// Gives one byte at a time and interrupts itself.
struct Slow(Cursor<Vec<u8>>, bool);

impl Read for Slow {
    fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
        self.1 = !self.1;
        if self.1 {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let n = to.len().min(1);
        self.0.read(&mut to[..n])
    }
}

impl Seek for Slow {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.0.seek(to)
    }
}

#[test]
fn files_in_small_pieces() -> Result<()> {
    let mut file = Slow(Cursor::new(b"\x01\x02\x03\x04\x05".to_vec()), false);
    let opts = FromfileOpts { dtype: Some(DType::U16), ..Default::default() };
    assert_eq!(fromfile_from(&mut file, &opts)?.to_vec::<u16>()?, [0x0201, 0x0403]);
    let mut file = Slow(Cursor::new(b"12.5 , -3e2,nan".to_vec()), false);
    let opts = FromfileOpts { sep: ",".into(), count: 2, ..Default::default() };
    assert_eq!(fromfile_from(&mut file, &opts)?.to_vec::<f64>()?, [12.5, -300.0]);
    assert_eq!(file.0.position(), 12);
    Ok(())
}

/// A file that breaks after some bytes, or that has no position, like a pipe.
struct Broken(usize, bool);

impl Read for Broken {
    fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
        if self.0 == 0 {
            return Err(io::Error::from_raw_os_error(5));
        }
        let n = to.len().min(self.0);
        self.0 -= n;
        to[..n].fill(b'1');
        Ok(n)
    }
}

impl Seek for Broken {
    fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
        if self.1 { Ok(0) } else { Err(io::Error::from_raw_os_error(29)) }
    }
}

#[test]
#[cfg_attr(miri, ignore)] // It has other texts for errors of the system.
fn files_that_break() {
    let numbers = |sep: &str| FromfileOpts { sep: sep.into(), count: 2, ..Default::default() };
    for sep in ["", " "] {
        let r = fromfile_from(&mut Broken(10, true), &numbers(sep));
        assert_eq!(message(r), os("[Errno 5] Input/output error"));
        let r = fromfile_from(&mut Broken(10, false), &numbers(sep));
        assert_eq!(message(r), os("obtaining file position failed"));
    }
}

#[test]
fn memory_of_others() -> Result<()> {
    // Vectors and storages are written to in place.
    let a = frombuffer(vec![1u32, 2, 3], DType::U16)?;
    assert_eq!(a.to_vec::<u16>()?, [1, 0, 2, 0, 3, 0]);
    assert!(a.is_writeable());
    let storage = Storage::from_vec(vec![0u8; 8]);
    let a = frombuffer(storage.clone(), DType::I32)?;
    a.fill(-1i32)?;
    assert_eq!(frombuffer(storage, DType::U8)?.to_vec::<u8>()?, [255; 8]);
    // Shared memory is read-only and lives as long as the array.
    let bytes: Arc<[u8]> = vec![7u8; 5].into();
    let a = frombuffer(bytes.clone(), DType::U8)?;
    assert_eq!(Arc::strong_count(&bytes), 2);
    assert!(!a.is_writeable() && a.fill(1u8).is_err());
    let view = a.i(s![1..3])?;
    drop(a);
    assert_eq!((view.to_vec::<u8>()?, Arc::strong_count(&bytes)), (vec![7, 7], 2));
    drop(view);
    assert_eq!(Arc::strong_count(&bytes), 1);
    static BYTES: &[u8] = b"\0\0\x80\x3f\0\0\0\x40";
    let a = frombuffer(BYTES, DType::F32)?;
    assert_eq!((a.to_vec::<f32>()?, a.is_writeable()), (vec![1.0, 2.0], false));
    Ok(())
}

#[test]
fn memory_of_arrays() -> Result<()> {
    let a = array([0i32, 1, 2, 3, 4, 5])?;
    let opts =
        |offset| FrombufferOpts { dtype: Some(DType::I64), count: 2, offset, ..Default::default() };
    let b = frombuffer_with(&a, &opts(8))?;
    assert_eq!(b.to_vec::<i64>()?, [12884901890, 21474836484]);
    a.fill(0i32)?;
    assert_eq!(b.to_vec::<i64>()?, [0, 0]);
    let refused = (ErrorKind::Value, "ndarray is not C-contiguous".to_owned());
    assert_eq!(message(frombuffer(a.i(s![..;2])?, DType::I64)), refused);
    assert_eq!(message(frombuffer(a.reshape([2, 3])?.t(), DType::I64)), refused);
    // NumPy reads the addresses of objects as numbers.
    let texts = NdArray::zeros(3, DType::VSTRING)?;
    assert_eq!(message(frombuffer(texts, DType::I64)).0, ErrorKind::Type);
    Ok(())
}

/// Golden files have no way to store these.
#[test]
fn long_doubles_in_structures() -> Result<()> {
    let dtype = "g,G".into_dtype()?;
    let a = NdArray::zeros(2, dtype)?;
    a.field_view("f0")?.assign(&array([1.5, f64::NAN])?)?;
    let b = [rustynumpy_core::c128::new(2.0, -1.0), rustynumpy_core::c128::new(f64::INFINITY, 0.0)];
    a.field_view("f1")?.assign(&array(b)?)?;
    let mut out = Vec::new();
    a.tofile_to(&mut out, &text(";"))?;
    let expected = "(np.longdouble('1.5'), np.clongdouble('2-1j'));\
                    (np.longdouble('nan'), np.clongdouble('inf+0j'))";
    assert_eq!(String::from_utf8(out).unwrap(), expected);
    Ok(())
}

#[test]
fn bit_orders() {
    assert_eq!("big".parse::<BitOrder>().unwrap(), BitOrder::Big);
    assert_eq!("little".parse::<BitOrder>().unwrap(), BitOrder::Little);
    assert_eq!(BitOrder::default(), BitOrder::Big);
    assert!("b".parse::<BitOrder>().is_err());
    assert_eq!(BitOrder::parse_for_unpackbits("b").unwrap(), BitOrder::Big);
}

/// Every length around the blocks of the vector loops, and memory that ends right behind the
/// last element. Slow loops of the test say what is right.
#[test]
fn bits_of_every_length() -> Result<()> {
    let lengths = if cfg!(miri) { vec![0, 1, 7, 9, 63, 64, 67, 130] } else { (0..300).collect() };
    for n in lengths {
        let values: Vec<u8> = (0..n).map(|i| [0, 1, 128, 0, 255][(i * i + i / 7) % 5]).collect();
        for order in [BitOrder::Big, BitOrder::Little] {
            let shift = |i: usize| if order == BitOrder::Big { 7 - i % 8 } else { i % 8 };
            let mut packed = vec![0u8; n.div_ceil(8)];
            for (i, &v) in values.iter().enumerate() {
                packed[i / 8] |= u8::from(v != 0) << shift(i);
            }
            let opts = PackbitsOpts { bitorder: order, ..Default::default() };
            let got = packbits_with(values.as_slice(), &opts)?;
            assert_eq!(got.to_vec::<u8>()?, packed, "{n} {order:?}");
            let bits: Vec<u8> = values.iter().map(|&v| u8::from(v != 0)).collect();
            let count = Some(n as isize);
            let opts = UnpackbitsOpts { bitorder: order, count, ..Default::default() };
            assert_eq!(unpackbits_with(&got, &opts)?.to_vec::<u8>()?, bits, "{n} {order:?}");
        }
    }
    Ok(())
}

/// The kernels that the golden cases cover, small enough for Miri.
#[test]
fn numbers() -> Result<()> {
    let x = array([1i64, 0, 3, 1])?;
    let weights = Some(array([0.5, 1.0, 2.0, 0.25])?);
    assert_eq!(bincount(&x)?.to_vec::<i64>()?, [1, 2, 0, 1]);
    let opts = BincountOpts { weights, minlength: 6, ..Default::default() };
    assert_eq!(bincount_with(&x, &opts)?.to_vec::<f64>()?, [1.0, 0.75, 0.0, 2.0, 0.0, 0.0]);
    assert_eq!(digitize([0.5, 1.0, 9.0], [1.0, 2.0], false)?.to_vec::<i64>()?, [0, 1, 2]);
    assert_eq!(digitize([0.5, 1.0, 9.0], [2.0, 1.0], true)?.to_vec::<i64>()?, [2, 2, 0]);
    let y = interp([0.0, 1.5, 2.72, 9.0], [1.0, 2.0, 3.0], [3.0, 2.0, 0.0])?;
    assert_eq!(y.to_vec::<f64>()?, [3.0, 2.5, 0.5599999999999996, 0.0]);
    let last = i64::MAX;
    assert!(bincount([last]).is_err());
    assert_eq!(fromstring("1,2 , 3", "i2", ",")?.to_vec::<i16>()?, [1, 2, 3]);
    // Bits from nothing are zeros; NumPy returns memory it has not written.
    let opts = UnpackbitsOpts { count: Some(20), ..Default::default() };
    assert_eq!(unpackbits_with(NdArray::zeros(0, DType::U8)?, &opts)?.to_vec::<u8>()?, [0; 20]);
    let opts = UnpackbitsOpts { axis: Some(0), count: Some(9), ..Default::default() };
    let bits = unpackbits_with(NdArray::zeros([0, 3], DType::U8)?, &opts)?;
    assert_eq!((bits.shape(), bits.to_vec::<u8>()?), (&[9, 3][..], vec![0; 27]));
    // Shorter than asked for: zeros.
    let opts = FromstringOpts { sep: " ".into(), count: 4, ..Default::default() };
    assert_eq!(fromstring_with("1 2", &opts)?.to_vec::<f64>()?, [1.0, 2.0, 0.0, 0.0]);
    // The numbers of swapped dtypes are right, unlike in NumPy.
    assert_eq!(fromstring("1 258", ">i2", " ")?.tobytes(Order::C)?, [0, 1, 1, 2]);
    Ok(())
}

/// Memory in other orders, small enough for Miri.
#[test]
fn numbers_in_other_layouts() -> Result<()> {
    let a = array([[1i32, 9, 0], [0, 9, 0], [-8, 9, 256], [0, 9, 0]])?;
    let a = a.i(s![..;-1, ..;2])?;
    let along = |axis| PackbitsOpts { axis: Some(axis), ..Default::default() };
    assert_eq!(packbits_with(&a, &along(0))?.to_vec::<u8>()?, [0x50, 0x40]);
    assert_eq!(packbits_with(&a, &along(1))?.to_vec::<u8>()?, [0, 0xc0, 0, 0x80]);
    let a = array([[1u8, 0, 0x81], [2, 0, 0x40]])?.i(s![.., ..;-2])?;
    let opts = UnpackbitsOpts { axis: Some(0), count: Some(18), ..Default::default() };
    let bits = unpackbits_with(&a, &opts)?;
    assert_eq!(bits.shape(), [18, 2]);
    for (column, set) in [(0, vec![0, 7, 9]), (1, vec![7, 14])] {
        let bits = bits.i(s![.., column])?.to_vec::<u8>()?;
        assert!((0..18).all(|i| bits[i] == u8::from(set.contains(&i))));
    }

    // Numbers that are not aligned.
    let shifted = |v: &[u8]| -> Result<NdArray> {
        let opts = FrombufferOpts { offset: 1, dtype: Some(DType::I64), ..Default::default() };
        frombuffer_with([&[0], v].concat(), &opts)
    };
    let x = shifted(&array([2i64, 0, 2])?.tobytes(Order::C)?)?;
    assert_eq!(bincount(&x)?.to_vec::<i64>()?, [1, 0, 2]);
    let opts = BincountOpts { weights: Some(x.clone()), ..Default::default() };
    assert_eq!(bincount_with(&x, &opts)?.to_vec::<f64>()?, [0.0, 0.0, 4.0]);
    let opts = InterpOpts { period: Some(3.0), ..Default::default() };
    let y = interp_with([-1.0, 0.5, 4.0], [2.0, 0.0], [1.0, 3.0], &opts)?;
    assert_eq!(y.to_vec::<f64>()?, [1.0, 2.5, 2.0]);

    // The place of the `x` is taken by an `a`, which is a separator here.
    let mut file = Cursor::new("1+2x3");
    let dtype = Some(DType::C128);
    let opts = FromfileOpts { dtype, sep: "a".into(), ..Default::default() };
    let numbers = fromfile_from(&mut file, &opts)?;
    assert_eq!(numbers.real()?.to_vec::<f64>()?, [1.0, 3.0]);
    Ok(())
}

/// Each kind of element has a comparison of its own.
#[test]
fn unique_elements_of_all_kinds() -> Result<()> {
    let unique = |a: &NdArray, equal_nan| {
        Ok::<_, rustynumpy_core::Error>(unique_hash(a, equal_nan)?.unwrap())
    };
    let a = NdArray::from_vec(vec![3i16, 1, 3, 2, 1, -1]);
    assert_eq!(unique(&a, true)?.to_vec::<i16>()?, [2, -1, 1, 3]);
    let every_third = NdArray::from_vec(vec![1i64, 9, 3, 9, 0, 9, 2]).i(s![..;-2])?;
    assert_eq!(unique(&every_third, true)?.to_vec::<i64>()?, [1, 3, 0, 2]);

    let nan = f64::NAN;
    let parts = [(0.0, 0.0), (-0.0, 0.0), (nan, 1.0), (2.0, nan), (1.0, 2.0), (1.0, 2.0)];
    let a = NdArray::from_vec(parts.map(|(re, im)| c128::new(re, im)).to_vec());
    let expected = "[ 1. +2.j  2.+nanj nan +1.j  0. +0.j]";
    assert_eq!(unique(&a, false)?.to_string(), expected);
    for dtype in [DType::C64, DType::C128] {
        assert_eq!(unique(&a.astype(dtype)?, true)?.to_string(), "[ 1.+2.j nan+1.j  0.+0.j]");
    }

    let a = array(["ab", "", "c", "ab", "c"])?;
    assert_eq!(unique(&a, true)?.to_string(), "['c' '' 'ab']");
    let long = "c".repeat(20);
    let a = array(["ab", "", &long, "ab", &long])?.astype("T")?;
    assert_eq!(unique(&a, true)?.to_string(), format!("['{long}' '' 'ab']"));
    assert!(unique_hash(&NdArray::from_vec(vec![true]), true)?.is_none());
    Ok(())
}
