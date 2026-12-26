//! Arrays in mapped files: `numpy.memmap` (`_core/memmap.py`), `open_memmap`
//! (`lib/_format_impl.py`), and what they use of Python's `mmap` module.

use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use rustynumpy_math::fpe::FpFlags;

use super::descr::dtype_to_descr;
use super::format::{
    HeaderData, MAX_HEADER_SIZE, Version, check_version, header_bytes, read_array_header,
    read_magic,
};
use super::{datasource, from_io, os_error, refuse_directory};
use crate::args::{Dims, MAXDIMS, Order, c_strides, checked_nbytes, f_strides};
use crate::array::NdArray;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::storage::Storage;
use crate::{bail, errstate};

use sys::Mapping;

/// How a file is mapped into memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemmapMode {
    /// `"r"`: an existing file, read only.
    R,
    /// `"c"`: writes change the array but not the file.
    C,
    /// `"r+"`: an existing file; writes change it.
    #[default]
    RPlus,
    /// `"w+"`: a new file, or an existing one whose contents are lost.
    WPlus,
}

impl MemmapMode {
    pub fn as_str(self) -> &'static str {
        match self {
            MemmapMode::R => "r",
            MemmapMode::C => "c",
            MemmapMode::RPlus => "r+",
            MemmapMode::WPlus => "w+",
        }
    }

    /// Do writes to the array reach the file?
    fn is_shared(self) -> bool {
        matches!(self, MemmapMode::RPlus | MemmapMode::WPlus)
    }
}

impl FromStr for MemmapMode {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "r" | "readonly" => MemmapMode::R,
            "c" | "copyonwrite" => MemmapMode::C,
            "r+" | "readwrite" => MemmapMode::RPlus,
            "w+" | "write" => MemmapMode::WPlus,
            _ => {
                let s: Vec<u32> = s.chars().map(u32::from).collect();
                bail!(
                    Value,
                    "mode must be one of ['r', 'c', 'r+', 'w+', 'readonly', 'copyonwrite', \
                     'readwrite', 'write'] (got {})",
                    crate::pytext::repr_str(&s)
                )
            }
        })
    }
}

/// Options of [`memmap_with`].
#[derive(Clone, Debug)]
pub struct MemmapOpts {
    pub dtype: DType,
    pub mode: MemmapMode,
    /// Where in the file the array begins, in bytes.
    pub offset: u64,
    /// `None` is one axis with everything from `offset` to the end of the file.
    pub shape: Option<Dims>,
    pub order: Order,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MemmapOpts {
    fn default() -> Self {
        MemmapOpts {
            dtype: DType::builtin(TypeNum::UByte),
            mode: MemmapMode::RPlus,
            offset: 0,
            shape: None,
            order: Order::C,
            __more: (),
        }
    }
}

/// An array whose elements are in a file.
///
/// It derefs to [`NdArray`]; clones of the array and views of it keep the map. Changes reach the
/// file at the latest when all of them are dropped; [`Memmap::flush`] writes them at once.
#[derive(Clone, Debug)]
pub struct Memmap {
    array: NdArray,
    offset: u64,
    mode: MemmapMode,
    filename: Option<PathBuf>,
    mapping: Arc<Mapping>,
}

impl Deref for Memmap {
    type Target = NdArray;
    fn deref(&self) -> &NdArray {
        &self.array
    }
}

impl Memmap {
    pub fn array(&self) -> &NdArray {
        &self.array
    }
    /// The array alone. It still keeps the map.
    pub fn into_array(self) -> NdArray {
        self.array
    }
    /// Where in the file the array begins, in bytes.
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn mode(&self) -> MemmapMode {
        self.mode
    }
    /// The absolute path of the file, if it was opened by its path.
    pub fn filename(&self) -> Option<&Path> {
        self.filename.as_deref()
    }

    /// Write all changes to the file. Does nothing for modes that do not change it.
    pub fn flush(&self) -> Result<()> {
        if self.mode.is_shared() { self.mapping.sync() } else { Ok(()) }
    }
}

/// `np.memmap(path)`: the bytes of a file, readable and writable.
///
/// # Safety
/// The file belongs to the array while the map exists. Nothing else may write to it, in this
/// process or another one, except through maps, and it must not get shorter: elements would
/// change while Rust code relies on them, and accessing pages beyond the end of the file kills
/// the process.
pub unsafe fn memmap(path: impl AsRef<Path>) -> Result<Memmap> {
    // SAFETY: the caller promises it.
    unsafe { memmap_with(path, &MemmapOpts::default()) }
}

/// [`memmap()`] with all options.
///
/// # Safety
/// See [`memmap()`].
pub unsafe fn memmap_with(path: impl AsRef<Path>, opts: &MemmapOpts) -> Result<Memmap> {
    let path = path.as_ref();
    check_shape_given(opts)?;
    let shared = opts.mode.is_shared();
    let file = OpenOptions::new()
        .read(true)
        .write(shared)
        .create(opts.mode == MemmapMode::WPlus)
        .truncate(opts.mode == MemmapMode::WPlus)
        .open(path)
        .map_err(|e| os_error(&e, Some(path)))?;
    refuse_directory(&file, path)?;
    // SAFETY: the caller promises it.
    let mut map = unsafe { memmap_file(&file, opts) }?;
    map.filename = Some(absolute_path(path));
    Ok(map)
}

fn absolute_path(path: &Path) -> PathBuf {
    let Ok(absolute) = std::path::absolute(path) else { return path.to_owned() };
    match absolute.to_str() {
        Some(text) if cfg!(unix) => datasource::normpath(text).into(),
        _ => absolute,
    }
}

fn check_shape_given(opts: &MemmapOpts) -> Result<()> {
    if opts.mode == MemmapMode::WPlus && opts.shape.is_none() {
        bail!(Value, "shape must be given if mode == 'w+'");
    }
    Ok(())
}

/// `np.memmap(file, ..)` for an open file, which must allow what the mode needs. The file can be
/// closed afterwards. `w+` keeps the contents here.
///
/// # Safety
/// See [`memmap()`].
pub unsafe fn memmap_file(mut file: &File, opts: &MemmapOpts) -> Result<Memmap> {
    check_shape_given(opts)?;
    let MemmapOpts { dtype, mode, offset, .. } = opts;
    let (mode, offset) = (*mode, *offset);
    let length = file.seek(SeekFrom::End(0)).map_err(from_io)?;
    let size = dtype.itemsize();
    let shape = match &opts.shape {
        Some(shape) => shape.clone(),
        None if size == 0 => bail!(ZeroDivision, "integer modulo by zero"),
        None => {
            let available = i128::from(length) - i128::from(offset);
            if available % size as i128 != 0 {
                bail!(Value, "Size of available data is not a multiple of the data-type size.");
            }
            let Ok(count) = usize::try_from(available / size as i128) else {
                return Err(offset_after_end(length, offset, mode));
            };
            Dims::from_slice(&[count])
        }
    };
    if dtype.num() == TypeNum::VString {
        bail!(Type, "cannot create a {dtype:?} array from a buffer");
    }
    if dtype.has_object() || dtype.is_refcounted() {
        // NumPy takes the bytes of the file for addresses.
        bail!(Value, "Array can't be memory-mapped: Python objects in dtype.");
    }
    if shape.len() > MAXDIMS {
        bail!(
            Value,
            "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
            shape.len()
        );
    }
    // All of this comes before the file is changed.
    report_overflow(&shape, size, offset)?;
    let nbytes = checked_nbytes(&shape, size)?;
    let (full, base) = match dtype.subarray_parts() {
        Some((base, inner)) => (shape.iter().chain(inner).copied().collect(), base.clone()),
        None => (shape, dtype.clone()),
    };
    if full.len() > MAXDIMS {
        bail!(Value, "number of dimensions must be within [0, {MAXDIMS}]");
    }
    let Some(mut end) = offset.checked_add(nbytes as u64).filter(|&end| i64::try_from(end).is_ok())
    else {
        bail!(Overflow, "Python int too large to convert to C long");
    };
    if mode.is_shared() {
        // Empty files cannot be mapped, so there is always one byte.
        end = end.max(1);
        if length < end {
            file.seek(SeekFrom::Start(end - 1)).map_err(from_io)?;
            file.write_all(&[0]).map_err(from_io)?;
        }
    }
    let page = sys::granularity();
    let mut start = offset - offset % page;
    if end == start && start > 0 {
        // A length of zero would map the whole rest of the file.
        start -= page;
    }
    let mapping = Arc::new(Mapping::new(file, start, (end - start) as usize, mode)?);
    let writeable = mode != MemmapMode::R;
    // `offset - start` is at most one page and inside of the map, even for empty arrays.
    let data = mapping.as_ptr().wrapping_add((offset - start) as usize);
    let strides = match opts.order {
        Order::F => f_strides(&full, base.itemsize()),
        _ => c_strides(&full, base.itemsize()),
    };
    // SAFETY: the map holds the `nbytes` bytes from `data` on, which stay valid as long as
    // `mapping` lives. The caller keeps the file as it is. All bytes are valid elements, as there
    // are no references. The layout is contiguous and has the size `nbytes`.
    let array = unsafe {
        let storage = Storage::foreign(data, nbytes, writeable, Box::new(mapping.clone()));
        NdArray::from_raw_parts(storage, data, base, full, strides, writeable)
    };
    Ok(Memmap { array, offset, mode, filename: None, mapping })
}

/// The error for an `offset` after the end of the file without a shape.
fn offset_after_end(length: u64, offset: u64, mode: MemmapMode) -> Error {
    let page = sys::granularity();
    if !mode.is_shared() && length == 0 && offset < page {
        crate::err!(Value, "cannot mmap an empty file")
    } else if offset - offset % page > length.max(u64::from(mode.is_shared())) {
        crate::err!(Overflow, "memory mapped length must be positive")
    } else {
        crate::err!(Value, "negative dimensions are not allowed")
    }
}

/// Warn like NumPy, which computes the size of the map with `np.intp`.
fn report_overflow(shape: &[usize], itemsize: usize, offset: u64) -> Result<()> {
    let mut size = 1i64;
    for &n in shape.iter().chain([&itemsize]) {
        let (product, overflow) = size.overflowing_mul(n as i64);
        size = product;
        if overflow {
            errstate::report("scalar multiply", FpFlags::OVERFLOW)?;
        }
    }
    if size.checked_add_unsigned(offset).is_none() {
        errstate::report("scalar add", FpFlags::OVERFLOW)?;
    }
    Ok(())
}

/// Options of [`open_memmap_with`]. All but the last one are for new files only.
#[derive(Clone, Debug)]
pub struct OpenMemmapOpts {
    pub dtype: DType,
    pub shape: Option<Dims>,
    pub fortran_order: bool,
    /// Version of the format; `None` is the oldest one that can store the data.
    pub version: Option<Version>,
    /// Headers of more characters are an error.
    pub max_header_size: usize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for OpenMemmapOpts {
    fn default() -> Self {
        OpenMemmapOpts {
            dtype: DType::builtin(TypeNum::Double),
            shape: None,
            fortran_order: false,
            version: None,
            max_header_size: MAX_HEADER_SIZE,
            __more: (),
        }
    }
}

/// `np.lib.format.open_memmap(path, mode)`: map the array of an existing `.npy` file.
///
/// # Safety
/// See [`memmap()`].
pub unsafe fn open_memmap(path: impl AsRef<Path>, mode: MemmapMode) -> Result<Memmap> {
    // SAFETY: the caller promises it.
    unsafe { open_memmap_with(path, mode, &OpenMemmapOpts::default()) }
}

/// [`open_memmap`] with all options. Mode `w+` creates a new file.
///
/// # Safety
/// See [`memmap()`].
pub unsafe fn open_memmap_with(
    path: impl AsRef<Path>,
    mode: MemmapMode,
    opts: &OpenMemmapOpts,
) -> Result<Memmap> {
    let path = path.as_ref();
    let no_objects = |dtype: &DType| {
        if dtype.has_object() || dtype.is_refcounted() {
            bail!(Value, "Array can't be memory-mapped: Python objects in dtype.");
        }
        Ok(())
    };
    let (dtype, shape, fortran_order, offset);
    if mode == MemmapMode::WPlus {
        if let Some(version) = opts.version {
            check_version(version)?;
        }
        no_objects(&opts.dtype)?;
        let descr = dtype_to_descr(&opts.dtype)?;
        // NumPy finds this out only after it has emptied the file.
        let Some(dims) = &opts.shape else {
            bail!(Type, "object of type 'NoneType' has no len()");
        };
        let d = HeaderData { descr, fortran_order: opts.fortran_order, shape: dims.clone() };
        let mut file = super::create_file(path)?;
        let header = header_bytes(&d, opts.version)?;
        file.write_all(&header).map_err(from_io)?;
        (dtype, shape) = (opts.dtype.clone(), dims.clone());
        (fortran_order, offset) = (opts.fortran_order, header.len() as u64);
    } else {
        let mut file = super::open_to_read(path)?;
        let version = read_magic(&mut file)?;
        check_version(version)?;
        let header = read_array_header(&mut file, version, opts.max_header_size)?;
        no_objects(&header.dtype)?;
        offset = file.stream_position().map_err(from_io)?;
        shape = header.dims()?;
        (dtype, fortran_order) = (header.dtype, header.fortran_order);
    }
    let opts = MemmapOpts {
        dtype,
        mode: if mode == MemmapMode::WPlus { MemmapMode::RPlus } else { mode },
        offset,
        shape: Some(shape),
        order: if fortran_order { Order::F } else { Order::C },
        ..MemmapOpts::default()
    };
    // SAFETY: the caller promises it.
    unsafe { memmap_with(path, &opts) }
}

#[cfg(unix)]
mod sys {
    //! Maps of the operating system.

    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::os::fd::AsRawFd;

    use super::{MemmapMode, bail, from_io};
    use crate::error::Result;

    unsafe extern "C" {
        // With 64 bit positions everywhere.
        #[cfg_attr(all(target_os = "linux", target_pointer_width = "32"), link_name = "mmap64")]
        fn mmap(
            address: *mut c_void,
            length: usize,
            protection: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, length: usize) -> c_int;
        fn msync(address: *mut c_void, length: usize, flags: c_int) -> c_int;
        fn getpagesize() -> c_int;
    }

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;
    const MAP_PRIVATE: c_int = 2;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MS_SYNC: c_int = 4;
    #[cfg(target_os = "freebsd")]
    const MS_SYNC: c_int = 0;
    #[cfg(target_os = "netbsd")]
    const MS_SYNC: c_int = 4;
    #[cfg(target_os = "openbsd")]
    const MS_SYNC: c_int = 2;
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    )))]
    const MS_SYNC: c_int = 0x10;

    /// Positions in the file must be multiples of this.
    pub fn granularity() -> u64 {
        // SAFETY: no arguments, no side effects.
        u64::try_from(unsafe { getpagesize() }).ok().filter(|&n| n > 0).unwrap_or(4096)
    }

    /// A mapped part of a file.
    #[derive(Debug)]
    pub struct Mapping {
        address: usize,
        length: usize,
    }

    impl Mapping {
        /// Map `length` bytes from `start` on, or if that is zero everything from there to the
        /// end.
        pub fn new(file: &File, start: u64, length: usize, mode: MemmapMode) -> Result<Mapping> {
            let size = file.metadata().map_err(from_io)?.len();
            let length = if length > 0 {
                if start > size || size - start < length as u64 {
                    bail!(Value, "mmap length is greater than file size");
                }
                length
            } else {
                if size == 0 {
                    bail!(Value, "cannot mmap an empty file");
                }
                if start >= size {
                    bail!(Value, "mmap offset is greater than file size");
                }
                let Ok(length) = usize::try_from(size - start) else {
                    bail!(Value, "mmap length is too large");
                };
                length
            };
            let (protection, flags) = match mode {
                MemmapMode::R => (PROT_READ, MAP_SHARED),
                MemmapMode::C => (PROT_READ | PROT_WRITE, MAP_PRIVATE),
                MemmapMode::RPlus | MemmapMode::WPlus => (PROT_READ | PROT_WRITE, MAP_SHARED),
            };
            // SAFETY: a new map at an address of the system's choice touches no memory that is
            // in use. The descriptor is open.
            let address = unsafe {
                let fd = file.as_raw_fd();
                mmap(std::ptr::null_mut(), length, protection, flags, fd, start as i64)
            };
            if address as isize == -1 {
                return Err(from_io(std::io::Error::last_os_error()));
            }
            Ok(Mapping { address: address as usize, length })
        }

        pub fn as_ptr(&self) -> *mut u8 {
            self.address as *mut u8
        }

        /// Write changes to the file and wait until they are there.
        pub fn sync(&self) -> Result<()> {
            // SAFETY: exactly the range that `mmap` returned.
            if unsafe { msync(self.address as *mut c_void, self.length, MS_SYNC) } != 0 {
                return Err(from_io(std::io::Error::last_os_error()));
            }
            Ok(())
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: exactly the range that `mmap` returned. Every storage in it holds a
            // reference to this value, so nothing uses the memory any more. An error could only
            // mean that the range is wrong.
            unsafe { munmap(self.address as *mut c_void, self.length) };
        }
    }
}

#[cfg(not(unix))]
mod sys {
    //! Maps are for unix systems only. Elsewhere the modes that do not change the file work on a
    //! copy of it.

    use std::fs::File;
    use std::io::{Seek, SeekFrom};

    use super::super::{from_io, read_full};
    use super::{MemmapMode, bail};
    use crate::error::Result;

    pub fn granularity() -> u64 {
        1 << 16
    }

    /// A copy of a part of a file.
    #[derive(Debug)]
    pub struct Mapping {
        address: usize,
        // Keeps the memory.
        _blocks: Vec<u128>,
    }

    impl Mapping {
        pub fn new(
            mut file: &File,
            start: u64,
            length: usize,
            mode: MemmapMode,
        ) -> Result<Mapping> {
            if mode.is_shared() {
                bail!(
                    NotImplemented,
                    "memory maps that change the file (modes 'r+' and 'w+') are not supported on \
                     this system"
                );
            }
            let size = file.metadata().map_err(from_io)?.len();
            if size == 0 {
                bail!(Value, "cannot mmap an empty file");
            }
            if start > size || size - start < length as u64 {
                bail!(Value, "mmap length is greater than file size");
            }
            file.seek(SeekFrom::Start(start)).map_err(from_io)?;
            let mut blocks = vec![0u128; length.div_ceil(16)];
            let address = blocks.as_mut_ptr() as usize;
            // SAFETY: the blocks have at least `length` bytes, all of them initialised.
            let bytes = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, length) };
            if read_full(&mut file, bytes)? < length {
                bail!(Value, "mmap length is greater than file size");
            }
            Ok(Mapping { address, _blocks: blocks })
        }

        pub fn as_ptr(&self) -> *mut u8 {
            self.address as *mut u8
        }

        pub fn sync(&self) -> Result<()> {
            Ok(())
        }
    }
}
