//! `ndarray.tofile` (`PyArray_ToFile` of `multiarray/convert.c`).

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use super::file::{check_separator, os_error};
use super::item::{code_points, write_item};
use crate::array::NdArray;
use crate::error::Result;
use crate::strided::{LoopNest, NestOrder};
use crate::{bail, err};

/// Options of [`NdArray::tofile_with`] and [`NdArray::tofile_to`].
#[derive(Clone, Debug, Default)]
pub struct TofileOpts {
    /// Text between the elements of a text file, or empty for a binary file.
    pub sep: String,
    /// Python format string for the elements of a text file: they become
    /// `format % element`. If it is empty, `str(element)`.
    pub format: String,
    #[doc(hidden)]
    pub __more: (),
}

/// As large as the buffer of C streams, so that errors appear at the same element.
const BUFFER: usize = 4096;

/// How many bytes of a contiguous array are copied at a time.
const PIECE: usize = 1 << 16;

impl NdArray {
    /// Write the bytes of all elements in C order to a new file: `a.tofile(file)`.
    pub fn tofile(&self, file: impl AsRef<Path>) -> Result<()> {
        self.tofile_with(file, &TofileOpts::default())
    }

    /// `a.tofile(file, sep, format)`
    pub fn tofile_with(&self, file: impl AsRef<Path>, opts: &TofileOpts) -> Result<()> {
        check_options(opts)?;
        let path = file.as_ref();
        let mut file = File::create(path).map_err(|e| os_error(&e, Some(path)))?;
        if opts.sep.is_empty() && !self.dtype().is_refcounted() && self.nbytes() > 0 {
            reserve(&mut file, self.nbytes())?;
            if self.is_c_contiguous() {
                // SAFETY: the elements lie side by side, are initialised and have no
                // references. Nobody writes to them while the system reads them.
                let bytes = unsafe { std::slice::from_raw_parts(self.data_ptr(), self.nbytes()) };
                return self.write_bytes(&mut file, bytes, 0);
            }
        }
        self.tofile_to(file, opts)
    }

    /// Like [`NdArray::tofile_with`], but write to an open file or anything else.
    ///
    /// ```
    /// use rustynumpy_core::{create::array, raw::TofileOpts};
    /// let mut text = Vec::new();
    /// let opts = TofileOpts { sep: ", ".into(), format: "%.2f".into(), ..Default::default() };
    /// array([0.5, 1.0, 2.25])?.tofile_to(&mut text, &opts)?;
    /// assert_eq!(text, b"0.50, 1.00, 2.25");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn tofile_to(&self, file: impl Write, opts: &TofileOpts) -> Result<()> {
        check_options(opts)?;
        if !opts.sep.is_empty() {
            return self.write_text(file, &opts.sep, &code_points(&opts.format));
        }
        if self.dtype().is_refcounted() {
            bail!(Os, "cannot write object arrays to a file in binary mode");
        }
        if self.nbytes() == 0 {
            return Ok(());
        }
        if self.is_c_contiguous() { self.write_block(file) } else { self.write_elements(file) }
    }

    /// Write contiguous elements. `file` gets copies, because it could be code that writes to
    /// this array, whose memory therefore must not be lent to it.
    fn write_block(&self, mut file: impl Write) -> Result<()> {
        let nbytes = self.nbytes();
        let mut piece = Vec::with_capacity(PIECE.min(nbytes));
        for start in (0..nbytes).step_by(PIECE) {
            let len = PIECE.min(nbytes - start);
            piece.clear();
            // SAFETY: the elements lie side by side, are initialised and have no references, and
            // there is room for `len` bytes.
            unsafe {
                let from = self.data_ptr().add(start);
                std::ptr::copy_nonoverlapping(from, piece.as_mut_ptr(), len);
                piece.set_len(len);
            }
            self.write_bytes(&mut file, &piece, start)?;
        }
        flush(file)
    }

    /// Write `bytes`, which come after the first `done` bytes of this array.
    fn write_bytes(&self, file: &mut impl Write, bytes: &[u8], done: usize) -> Result<()> {
        let mut rest = bytes;
        while !rest.is_empty() {
            match file.write(rest) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Ok(0) | Err(_) => {
                    let written = (done + bytes.len() - rest.len()) / self.itemsize();
                    bail!(Os, "{} requested and {written} written", self.size())
                }
                Ok(n) => rest = &rest[n..],
            }
        }
        Ok(())
    }

    fn write_elements(&self, file: impl Write) -> Result<()> {
        let mut file = BufWriter::with_capacity(BUFFER, file);
        // A copy, as in `write_block`.
        let mut element = vec![0; self.itemsize()];
        let mut index = 0usize;
        self.for_each_element(|p| {
            // SAFETY: the bytes of an element, which are initialised.
            unsafe { std::ptr::copy_nonoverlapping(p, element.as_mut_ptr(), element.len()) };
            file.write_all(&element).map_err(|_| failed(index))?;
            index += 1;
            Ok(())
        })?;
        flush(file)
    }

    fn write_text(&self, file: impl Write, sep: &str, format: &[u32]) -> Result<()> {
        let mut file = BufWriter::with_capacity(BUFFER, file);
        let mut text = Vec::new();
        let (mut index, last) = (0usize, self.size().wrapping_sub(1));
        self.for_each_element(|p| {
            // SAFETY: the address of an element.
            let value = unsafe { self.scalar_at(p)? };
            text.clear();
            write_item(&mut text, &value, self.dtype(), format)?;
            file.write_all(&text).map_err(|_| failed(index))?;
            if index != last {
                file.write_all(sep.as_bytes())
                    .map_err(|_| err!(Os, "problem writing separator to file"))?;
            }
            index += 1;
            Ok(())
        })?;
        flush(file)
    }

    /// Call `f` with the addresses of all elements in C order.
    fn for_each_element(&self, mut f: impl FnMut(*mut u8) -> Result<()>) -> Result<()> {
        let operands = [(self.data_ptr(), self.strides())];
        let nest = LoopNest::new(self.shape(), &operands, NestOrder::C);
        // SAFETY: nothing is read here.
        unsafe {
            nest.run(|p, s, n| (0..n as isize).try_for_each(|i| f(p[0].wrapping_offset(i * s[0]))))
        }
    }
}

fn check_options(opts: &TofileOpts) -> Result<()> {
    check_separator(&opts.sep)?;
    check_separator(&opts.format)
}

fn failed(index: usize) -> crate::Error {
    err!(Os, "problem writing element {index} to file")
}

/// Write what is left. NumPy does not notice if that fails.
fn flush(mut file: impl Write) -> Result<()> {
    file.flush().map_err(|e| os_error(&e, None))
}

/// Fail early if a large array does not fit on the disk (`npy_fallocate`).
#[cfg(all(target_os = "linux", not(miri)))]
fn reserve(file: &mut File, nbytes: usize) -> Result<()> {
    use std::ffi::c_int;
    use std::io::Seek;
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn fallocate(fd: c_int, mode: c_int, offset: i64, length: i64) -> c_int;
    }
    const KEEP_SIZE: c_int = 1;
    // It is not worth a system call for small files.
    if nbytes < 16 * 1024 * 1024 {
        return Ok(());
    }
    let Ok(offset) = file.stream_position() else { return Ok(()) };
    // SAFETY: the descriptor is open.
    let status = unsafe { fallocate(file.as_raw_fd(), KEEP_SIZE, offset as i64, nbytes as i64) };
    // Other errors show up when writing.
    if status == -1 && io::Error::last_os_error().kind() == io::ErrorKind::StorageFull {
        bail!(Os, "Not enough free space to write {nbytes} bytes after offset {offset}");
    }
    Ok(())
}

#[cfg(not(all(target_os = "linux", not(miri))))]
fn reserve(_: &mut File, _: usize) -> Result<()> {
    Ok(())
}
