//! Memory maps against NumPy, and what tests of `test_memmap.py` say about them.

use std::cell::Cell;
use std::fs::{File, OpenOptions};
use std::path::Path;
use std::str::FromStr;

use rustynumpy_core::args::{Dims, Order};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::io::npy::{
    LoadOpts, Loaded, Memmap, MemmapMode, MemmapOpts, OpenMemmapOpts, load_mmap, memmap,
    memmap_file, memmap_with, open_memmap, open_memmap_with, save,
};
use rustynumpy_core::{Error, NdArray, Result};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use crate::common::Work;

/// `after` of the generator.
fn after(m: Memmap, write: Option<i64>, path: &Path) -> Result<Value> {
    if let Some(byte) = write {
        let bytes = NdArray::from_vec(vec![byte as u8; m.dtype().itemsize()]);
        m.assign(&bytes.view_dtype(m.dtype())?)?;
    }
    m.flush()?;
    let data = std::fs::read(path).unwrap();
    let strides = m.strides().iter().map(|&s| Value::from(s)).collect();
    Ok(Value::List(vec![
        m.copy_order(Order::K)?.into(),
        Value::List(strides),
        Value::Bool(m.is_writeable()),
        Value::int(m.offset()),
        Value::str(m.mode().as_str()),
        Value::int(data.len()),
        Value::Bytes(data[data.len().saturating_sub(1000)..].to_vec()),
    ]))
}

fn dims(shape: Arg) -> Dims {
    shape.shape().into_iter().collect()
}

/// `np.memmap(path, ..)` with the arguments of a case.
pub fn call_memmap(case: &Case, path: &Path) -> Result<Value> {
    let shape = case.arg(4).opt(dims);
    let order = case.arg(5).order();
    let dtype = case.arg(1).dtype();
    let (offset, write) = (case.arg(3).u64(), case.arg(6).opt(Arg::i64));
    let mode = MemmapMode::from_str(&case.arg(2).str())?;
    let opts = MemmapOpts { dtype, mode, offset, shape, order, ..MemmapOpts::default() };
    // SAFETY: nothing else uses the file.
    after(unsafe { memmap_with(path, &opts) }?, write, path)
}

pub fn without_path(e: Error, path: &Path) -> Error {
    Error::new(e.kind(), e.message().replace(path.to_str().unwrap(), "FILE"))
}

#[test]
fn maps() {
    let work = Work::new();
    let number = Cell::new(0);
    golden!("npy_memmap").run(|case| {
        // Maps of earlier cases may still exist, so every case has its own file.
        let path = work.path(&number.replace(number.get() + 1).to_string());
        if let Some(content) = case.arg(0).opt(Arg::bytes) {
            std::fs::write(&path, content).unwrap();
        }
        let map = match case.op() {
            "memmap" => call_memmap(case, &path),
            "open_memmap" => {
                let mut opts = OpenMemmapOpts {
                    shape: case.arg(3).opt(dims),
                    fortran_order: case.arg(4).bool(),
                    version: case.arg(5).opt(|v| {
                        let v = v.shape();
                        (v[0] as u8, v[1] as u8)
                    }),
                    ..OpenMemmapOpts::default()
                };
                if let Some(dtype) = case.arg(2).opt_dtype() {
                    opts.dtype = dtype;
                }
                let write = case.arg(6).opt(Arg::i64);
                MemmapMode::from_str(&case.arg(1).str()).and_then(|mode| {
                    // SAFETY: nothing else uses the file.
                    after(unsafe { open_memmap_with(&path, mode, &opts) }?, write, &path)
                })
            }
            "load" => MemmapMode::from_str(&case.arg(1).str()).and_then(|mode| {
                // SAFETY: nothing else uses the file.
                let loaded = unsafe { load_mmap(&path, mode, &LoadOpts::default()) }?;
                let Loaded::Memmap(map) = loaded else { panic!("not a map: {loaded:?}") };
                after(map, None, &path)
            }),
            other => return unknown(other),
        };
        let _ = std::fs::remove_file(&path);
        map.map_err(|e| without_path(e, &path))
    });
}

fn options(shape: &[usize], mode: MemmapMode) -> MemmapOpts {
    let dtype = DType::from_str("f4").unwrap();
    MemmapOpts { dtype, mode, shape: Some(Dims::from_slice(shape)), ..MemmapOpts::default() }
}

/// `test_roundtrip`, `test_filename`, `test_del`, `test_slicing_keeps_references`
#[test]
fn views_keep_the_map() -> Result<()> {
    let work = Work::new();
    let path = work.path("a/../mmap");
    std::fs::create_dir(work.path("a")).unwrap();
    let data = NdArray::from_vec((0..12).map(|v| v as f32).collect()).reshape([3, 4])?;
    // SAFETY: nothing else uses the file.
    let map = unsafe { memmap_with(&path, &options(&[3, 4], MemmapMode::WPlus)) }?;
    assert_eq!(map.filename(), Some(&*work.path("mmap")));
    let view = map.array().t();
    map.assign(&data)?;
    let mapping = map.clone();
    drop(map);
    assert_eq!(view.to_vec::<f32>()?[..3], [0.0, 4.0, 8.0]);
    view.fill(5.0f32)?;
    drop((view, mapping));
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes, 5f32.to_le_bytes().repeat(12));

    // SAFETY: as above.
    let map = unsafe { memmap_with(&path, &options(&[12], MemmapMode::R)) }?;
    let array = map.into_array();
    assert_eq!(array.to_vec::<f32>()?, [5.0; 12]);
    assert!(array.fill(1.0f32).is_err());
    // SAFETY: as above.
    let all = unsafe { memmap(&path) }?;
    assert_eq!((all.shape(), all.is_writeable()), (&[48][..], true));
    Ok(())
}

/// Files that are open already: `test_unnamed_file`, `test_empty_array`,
/// `test_empty_array_with_offset_multiple_of_allocation_granularity`
#[test]
fn open_files() -> Result<()> {
    let work = Work::new();
    let path = work.path("mmap");
    let file = OpenOptions::new().read(true).write(true).create_new(true).open(&path).unwrap();
    // SAFETY: nothing else uses the file.
    let map = |opts: &MemmapOpts| unsafe { memmap_file(&file, opts) };
    let error = map(&options(&[0, 4], MemmapMode::R)).unwrap_err();
    assert_eq!(error.to_string(), "cannot mmap an empty file");
    assert_eq!(map(&options(&[0, 4], MemmapMode::WPlus))?.shape(), [0, 4]);
    assert_eq!(map(&options(&[0, 4], MemmapMode::WPlus))?.filename(), None);
    std::fs::write(&path, vec![b'a'; 4096]).unwrap();
    let opts = MemmapOpts { offset: 4096, ..options(&[0], MemmapMode::WPlus) };
    assert_eq!(map(&opts)?.offset(), 4096);
    let shared = map(&options(&[2], MemmapMode::RPlus))?;
    shared.fill(1.5f32)?;
    // Changes are visible in other maps of the file at once.
    assert_eq!(map(&options(&[2], MemmapMode::R))?.to_vec::<f32>()?, [1.5, 1.5]);
    let private = map(&options(&[2], MemmapMode::C))?;
    private.fill(2.5f32)?;
    private.flush()?;
    assert_eq!(shared.to_vec::<f32>()?, [1.5, 1.5]);

    let read_only = File::open(&path).unwrap();
    // SAFETY: as above.
    let error = unsafe { memmap_file(&read_only, &options(&[2], MemmapMode::RPlus)) }.unwrap_err();
    assert_eq!(error.to_string(), "[Errno 13] Permission denied");
    let opts = options(&[1 << 20], MemmapMode::RPlus);
    // SAFETY: as above.
    assert!(unsafe { memmap_file(&read_only, &opts) }.is_err());
    Ok(())
}

#[test]
fn paths_that_cannot_be_mapped() {
    let work = Work::new();
    let dir = work.dir().to_owned();
    // SAFETY: nothing is mapped.
    let error = unsafe { memmap(&dir) }.unwrap_err();
    assert_eq!(error.to_string(), format!("[Errno 21] Is a directory: '{}'", dir.display()));
    let mode = MemmapMode::R;
    // SAFETY: nothing is mapped.
    let error = unsafe { open_memmap(work.path("nofile.npy"), mode) }.unwrap_err();
    let path = work.path("nofile.npy");
    let expected = format!("[Errno 2] No such file or directory: '{}'", path.display());
    assert_eq!(error.to_string(), expected);
}

/// Neither the header nor the shape of a file may lead to a map that is larger than the file.
#[test]
fn maps_end_with_the_file() -> Result<()> {
    let work = Work::new();
    let path = work.path("a.npy");
    save(&path, &NdArray::from_vec((0..5000i64).collect()))?;
    let length = std::fs::metadata(&path).unwrap().len();
    // SAFETY: nothing else uses the file while maps of it exist.
    let map = unsafe { open_memmap(&path, MemmapMode::R) }?;
    assert_eq!(map.to_vec::<i64>()?, (0..5000).collect::<Vec<_>>());
    drop(map);
    OpenOptions::new().write(true).open(&path).unwrap().set_len(length - 1).unwrap();
    // SAFETY: as above.
    let error = unsafe { open_memmap(&path, MemmapMode::R) }.unwrap_err();
    assert_eq!(error.to_string(), "mmap length is greater than file size");
    Ok(())
}
