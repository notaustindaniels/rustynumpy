//! The parts of the zip format that `.npz` files need: entries that are stored or compressed with
//! "deflate", and the 64-bit extensions for large ones. The rest of the format, such as
//! encryption, is refused.
//!
//! Whatever is read may be damaged or made up. Offsets and sizes are only used after they were
//! compared with the length of the file, and no memory is allocated because of a number in it.

use crate::args::{Archive, Input, io_error};
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};
use rustynumpy_core::{Error, ErrorKind, Result};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::{Mutex, PoisonError};

const LOCAL_HEADER: [u8; 4] = *b"PK\x03\x04";
const DIRECTORY_ENTRY: [u8; 4] = *b"PK\x01\x02";
const DIRECTORY_END: [u8; 4] = *b"PK\x05\x06";
const DIRECTORY_END_64: [u8; 4] = *b"PK\x06\x06";
const DIRECTORY_LOCATOR_64: [u8; 4] = *b"PK\x06\x07";

/// The number of the extra field with sizes that need 64 bits.
const EXTRA_64: u16 = 1;
/// The version of the format that has the 64-bit extensions, and the first one with "deflate".
const VERSION_64: u16 = 45;
const VERSION_DEFLATE: u16 = 20;

const STORED: u16 = 0;
const DEFLATED: u16 = 8;

/// The entry is encrypted.
const FLAG_ENCRYPTED: u16 = 1;
/// The name is in UTF-8.
const FLAG_UTF8: u16 = 1 << 11;

/// The first day that can be written down, instead of the time. The same arrays always give the
/// same file.
const DATE: u16 = 1 << 5 | 1;

/// Whether a file that starts like this is a zip file.
pub fn is_archive(start: &[u8]) -> bool {
    start.starts_with(&LOCAL_HEADER) || start.starts_with(&DIRECTORY_END)
}

/// One of the files in an archive.
#[derive(Clone, Debug)]
struct Entry {
    name: String,
    flags: u16,
    method: u16,
    crc: u32,
    compressed_size: u64,
    size: u64,
    /// Where its header is.
    offset: u64,
}

/// Writes an archive, one entry after the other.
pub struct Writer<'a> {
    out: &'a mut dyn Write,
    position: u64,
    compress: bool,
    entries: Vec<Entry>,
}

impl<'a> Writer<'a> {
    pub fn new(out: &'a mut dyn Write, compress: bool) -> Writer<'a> {
        Writer {
            out,
            position: 0,
            compress,
            entries: Vec::new(),
        }
    }

    /// Adds an entry whose contents `write` writes. It is called twice, since the checksum and
    /// the size come first in the file, and has to write the same each time.
    pub fn add(
        &mut self,
        name: String,
        mut write: impl FnMut(&mut dyn Write) -> Result<()>,
    ) -> Result<()> {
        let mut sum = Checksum {
            crc: Crc::new(),
            size: 0,
            inner: io::sink(),
        };
        write(&mut sum)?;
        let mut entry = Entry {
            flags: if name.is_ascii() { 0 } else { FLAG_UTF8 },
            name,
            method: STORED,
            crc: sum.crc.sum(),
            compressed_size: sum.size,
            size: sum.size,
            offset: self.position,
        };
        if !self.compress {
            self.write(&entry.local_header()?)?;
            write(self.out)?;
        } else {
            let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
            write(&mut encoder)?;
            let compressed = encoder.finish().map_err(io_error)?;
            entry.method = DEFLATED;
            entry.compressed_size = compressed.len() as u64;
            self.write(&entry.local_header()?)?;
            self.out.write_all(&compressed).map_err(io_error)?;
        }
        self.position += entry.compressed_size;
        self.entries.push(entry);
        Ok(())
    }

    /// Writes the directory at the end of the file.
    pub fn finish(mut self) -> Result<()> {
        let start = self.position;
        for entry in std::mem::take(&mut self.entries) {
            self.write(&entry.directory_entry()?)?;
            self.entries.push(entry);
        }
        let (count, size) = (self.entries.len() as u64, self.position - start);
        let mut end = Vec::new();
        if count >= u16::MAX.into() || size >= u32::MAX.into() || start >= u32::MAX.into() {
            end.extend(DIRECTORY_END_64);
            // The size of what follows.
            end.extend(44u64.to_le_bytes());
            end.extend(VERSION_64.to_le_bytes());
            end.extend(VERSION_64.to_le_bytes());
            // The numbers of this disk, and of that with the directory.
            end.extend([0; 8]);
            for number in [count, count, size, start] {
                end.extend(number.to_le_bytes());
            }
            end.extend(DIRECTORY_LOCATOR_64);
            end.extend([0; 4]);
            end.extend(self.position.to_le_bytes());
            end.extend(1u32.to_le_bytes());
        }
        end.extend(DIRECTORY_END);
        end.extend([0; 4]);
        end.extend(saturated_16(count));
        end.extend(saturated_16(count));
        end.extend(saturated(size));
        end.extend(saturated(start));
        // There is no comment.
        end.extend([0; 2]);
        self.write(&end)
    }

    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.position += bytes.len() as u64;
        self.out.write_all(bytes).map_err(io_error)
    }
}

/// A number in 32 bits. The largest one means that it is found somewhere else.
fn saturated(number: u64) -> [u8; 4] {
    u32::try_from(number).unwrap_or(u32::MAX).to_le_bytes()
}

fn saturated_16(number: u64) -> [u8; 2] {
    u16::try_from(number).unwrap_or(u16::MAX).to_le_bytes()
}

impl Entry {
    fn name_len(&self) -> Result<[u8; 2]> {
        let len = u16::try_from(self.name.len());
        let len = len.map_err(|_| Error::value("Filename too long for a zip file"))?;
        Ok(len.to_le_bytes())
    }

    /// What both kinds of headers have in common, from the flags to the checksum.
    fn common(&self) -> Vec<u8> {
        let mut common = Vec::new();
        for number in [self.flags, self.method, 0, DATE] {
            common.extend(number.to_le_bytes());
        }
        common.extend(self.crc.to_le_bytes());
        common
    }

    /// The header in front of the contents. Like NumPy, this always uses 64 bits for the sizes.
    fn local_header(&self) -> Result<Vec<u8>> {
        let mut header = LOCAL_HEADER.to_vec();
        header.extend(VERSION_64.to_le_bytes());
        header.extend(self.common());
        header.extend([0xff; 8]);
        header.extend(self.name_len()?);
        header.extend(20u16.to_le_bytes());
        header.extend(self.name.as_bytes());
        header.extend(EXTRA_64.to_le_bytes());
        header.extend(16u16.to_le_bytes());
        header.extend(self.size.to_le_bytes());
        header.extend(self.compressed_size.to_le_bytes());
        Ok(header)
    }

    fn directory_entry(&self) -> Result<Vec<u8>> {
        // Only the numbers that are too large for their usual place, in this order.
        let numbers = [self.size, self.compressed_size, self.offset];
        let large = numbers
            .iter()
            .filter(|&&number| number >= u32::MAX.into())
            .flat_map(|number| number.to_le_bytes())
            .collect::<Vec<u8>>();
        let version = if large.is_empty() {
            VERSION_DEFLATE
        } else {
            VERSION_64
        };
        let mut extra = Vec::new();
        if !large.is_empty() {
            extra.extend(EXTRA_64.to_le_bytes());
            extra.extend((large.len() as u16).to_le_bytes());
            extra.extend(large);
        }

        let mut entry = DIRECTORY_ENTRY.to_vec();
        entry.extend(version.to_le_bytes());
        entry.extend(version.to_le_bytes());
        entry.extend(self.common());
        entry.extend(saturated(self.compressed_size));
        entry.extend(saturated(self.size));
        entry.extend(self.name_len()?);
        entry.extend((extra.len() as u16).to_le_bytes());
        // No comment, the first disk, and no attributes.
        entry.extend([0; 10]);
        entry.extend(saturated(self.offset));
        entry.extend(self.name.as_bytes());
        entry.extend(extra);
        Ok(entry)
    }
}

/// Computes the checksum of what is written or read.
struct Checksum<I> {
    crc: Crc,
    size: u64,
    inner: I,
}

impl<I: Write> Write for Checksum<I> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let len = self.inner.write(bytes)?;
        self.crc.update(&bytes[..len]);
        self.size += len as u64;
        Ok(len)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl<I: Read> Read for Checksum<I> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let len = self.inner.read(buffer)?;
        self.crc.update(&buffer[..len]);
        self.size += len as u64;
        Ok(len)
    }
}

/// An archive that is read.
#[derive(Debug)]
pub struct Reader {
    data: Data,
    len: u64,
    entries: Vec<Entry>,
}

#[derive(Debug)]
enum Data {
    /// The position of the file is shared by all who read it.
    File(Mutex<File>),
    Bytes(Vec<u8>),
}

impl Data {
    /// Fills the buffer from this position. The caller knows that it is inside of the file.
    fn read_at(&self, position: u64, buffer: &mut [u8]) -> io::Result<usize> {
        match self {
            Data::File(file) => {
                let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
                file.seek(SeekFrom::Start(position))?;
                file.read(buffer)
            }
            Data::Bytes(bytes) => bytes
                .get(position as usize..)
                .unwrap_or_default()
                .read(buffer),
        }
    }
}

/// A part of an archive.
struct Section<'a> {
    data: &'a Data,
    position: u64,
    end: u64,
}

impl Read for Section<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let rest = usize::try_from(self.end - self.position).unwrap_or(usize::MAX);
        let len = buffer.len().min(rest);
        let len = self.data.read_at(self.position, &mut buffer[..len])?;
        self.position += len as u64;
        Ok(len)
    }
}

/// The numbers of a header, one after the other. It is long enough for them.
struct Numbers<'a>(&'a [u8]);

impl Numbers<'_> {
    fn next<const N: usize>(&mut self) -> [u8; N] {
        let (number, rest) = self.0.split_first_chunk().expect("a part of the header");
        self.0 = rest;
        *number
    }

    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.next())
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.next())
    }

    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.next())
    }
}

fn not_an_archive() -> Error {
    Error::value("File is not a zip file")
}

fn damaged(what: &str) -> Error {
    Error::value(format!("Bad zip file: {what}"))
}

impl Reader {
    pub fn new(archive: Archive) -> Result<Reader> {
        let (data, len) = match archive {
            Archive::File(mut file) => {
                let len = file.seek(SeekFrom::End(0)).map_err(io_error)?;
                (Data::File(Mutex::new(file)), len)
            }
            Archive::Bytes(bytes) => {
                let len = bytes.len() as u64;
                (Data::Bytes(bytes), len)
            }
        };
        let mut reader = Reader {
            data,
            len,
            entries: Vec::new(),
        };
        reader.read_directory()?;
        Ok(reader)
    }

    /// The names of all files, in the order of the directory.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|entry| &entry.name[..])
    }

    /// `len` bytes from this position, if there are as many.
    fn section(&self, position: u64, len: u64) -> Option<Section<'_>> {
        let end = position.checked_add(len).filter(|&end| end <= self.len)?;
        Some(Section {
            data: &self.data,
            position,
            end,
        })
    }

    fn read<const N: usize>(&self, position: u64) -> Result<Option<[u8; N]>> {
        let Some(mut section) = self.section(position, N as u64) else {
            return Ok(None);
        };
        let mut bytes = [0; N];
        section.read_exact(&mut bytes).map_err(io_error)?;
        Ok(Some(bytes))
    }

    fn read_directory(&mut self) -> Result<()> {
        const END_LEN: usize = 22;
        const LOCATOR_LEN: u64 = 20;

        // A comment of up to 65535 bytes may follow.
        let start = self
            .len
            .saturating_sub(u64::from(u16::MAX) + END_LEN as u64);
        let mut tail = Vec::new();
        let mut section = self
            .section(start, self.len - start)
            .expect("up to the end of the file");
        section.read_to_end(&mut tail).map_err(io_error)?;
        let is_end = |i: &usize| {
            let header = &tail[*i..];
            let comment = u16::from_le_bytes([header[20], header[21]]);
            header.starts_with(&DIRECTORY_END) && header.len() - END_LEN >= comment.into()
        };
        let positions = 0..(tail.len() + 1).saturating_sub(END_LEN);
        let i = positions.rev().find(is_end).ok_or_else(not_an_archive)?;
        let mut end_position = start + i as u64;
        let mut end = Numbers(&tail[i + 10..]);
        let mut count = u64::from(end.u16());
        let mut size = u64::from(end.u32());
        let mut offset = u64::from(end.u32());

        let locator = end_position
            .checked_sub(LOCATOR_LEN)
            .map(|position| self.read::<{ LOCATOR_LEN as usize }>(position))
            .transpose()?
            .flatten();
        if let Some(locator) = locator
            && locator.starts_with(&DIRECTORY_LOCATOR_64)
        {
            let position = Numbers(&locator[8..]).u64();
            let end = self.read::<56>(position)?;
            let end = end.filter(|end| end.starts_with(&DIRECTORY_END_64));
            let end = end.ok_or_else(|| damaged("the zip64 end of the directory is missing"))?;
            let mut end = Numbers(&end[32..]);
            (count, size, offset) = (end.u64(), end.u64(), end.u64());
            end_position = position;
        }

        // There may be something else in front of the archive, which the offsets do not count.
        let shift = end_position
            .checked_sub(size)
            .and_then(|start| start.checked_sub(offset))
            .ok_or_else(|| damaged("the directory is too large, or in the wrong place"))?;
        let mut directory = Vec::new();
        self.section(shift + offset, size)
            .expect("ends before the end of the file")
            .read_to_end(&mut directory)
            .map_err(io_error)?;
        let mut rest = &directory[..];
        while !rest.is_empty() {
            let (mut entry, after) = Entry::parse(rest)?;
            entry.offset = entry
                .offset
                .checked_add(shift)
                .ok_or_else(|| damaged("an entry is outside of the file"))?;
            self.entries.push(entry);
            rest = after;
        }
        if self.entries.len() as u64 != count {
            return Err(damaged("the directory has not as many entries as it says"));
        }
        Ok(())
    }

    /// Calls a function with the contents of a file, and compares the checksum afterwards. `None`
    /// if there is no file with this name. Of several ones, this is the last.
    pub fn open<R>(
        &self,
        name: &str,
        read: impl FnOnce(Input<'_>) -> Result<R>,
    ) -> Result<Option<R>> {
        let Some(entry) = self.entries.iter().rev().find(|entry| entry.name == name) else {
            return Ok(None);
        };
        let contents = self.contents(entry)?;
        match entry.method {
            STORED if entry.compressed_size == entry.size => {
                entry.check(contents, |reader| read(Input::of_len(reader, entry.size)))
            }
            // The size need not be true.
            DEFLATED => entry.check(DeflateDecoder::new(contents), |reader| {
                read(Input::reader(reader))
            }),
            STORED => Err(damaged("the sizes of an entry differ")),
            _ => Err(Error::new(
                ErrorKind::NotImplemented,
                "That compression method is not supported",
            )),
        }
        .map(Some)
    }

    /// The bytes of an entry, as they are in the file.
    fn contents(&self, entry: &Entry) -> Result<Section<'_>> {
        const LEN: usize = 30;
        if entry.flags & FLAG_ENCRYPTED != 0 {
            return Err(Error::new(
                ErrorKind::Runtime,
                format!("File '{}' is encrypted", entry.name),
            ));
        }
        let header = self.read::<LEN>(entry.offset)?;
        let header = header.filter(|header| header.starts_with(&LOCAL_HEADER));
        let header = header.ok_or_else(|| damaged("the header of an entry is missing"))?;
        let mut lengths = Numbers(&header[26..]);
        let skipped = LEN as u64 + u64::from(lengths.u16()) + u64::from(lengths.u16());
        // The sum cannot overflow: there was a header at the offset.
        self.section(entry.offset + skipped, entry.compressed_size)
            .ok_or_else(|| damaged("an entry reaches beyond the end of the file"))
    }
}

impl Entry {
    /// The first entry of a directory, and what follows it.
    fn parse(directory: &[u8]) -> Result<(Entry, &[u8])> {
        const LEN: usize = 46;
        let is_cut = || damaged("the directory is cut off");
        let (header, rest) = directory.split_at_checked(LEN).ok_or_else(is_cut)?;
        if !header.starts_with(&DIRECTORY_ENTRY) {
            return Err(damaged("an entry of the directory does not start like one"));
        }
        let mut numbers = Numbers(&header[8..]);
        let (flags, method) = (numbers.u16(), numbers.u16());
        // The time.
        numbers.u32();
        let crc = numbers.u32();
        let mut compressed_size = u64::from(numbers.u32());
        let mut size = u64::from(numbers.u32());
        let [name_len, extra_len, comment_len] =
            std::array::from_fn(|_| usize::from(numbers.u16()));
        let mut offset = u64::from(Numbers(&header[42..]).u32());
        let (name, rest) = rest.split_at_checked(name_len).ok_or_else(is_cut)?;
        let (mut extra, rest) = rest.split_at_checked(extra_len).ok_or_else(is_cut)?;
        let (_, rest) = rest.split_at_checked(comment_len).ok_or_else(is_cut)?;

        while let Some((header, after)) = extra.split_first_chunk::<4>() {
            let mut header = Numbers(header);
            let (id, len) = (header.u16(), header.u16());
            let field = after.split_at_checked(len.into());
            let (field, after) = field.ok_or_else(|| damaged("an extra field is cut off"))?;
            extra = after;
            if id != EXTRA_64 {
                continue;
            }
            let mut numbers = field.as_chunks::<8>().0.iter();
            for number in [&mut size, &mut compressed_size, &mut offset] {
                if *number == u64::from(u32::MAX) {
                    let large = numbers.next();
                    let large = large.ok_or_else(|| damaged("a zip64 field is too short"))?;
                    *number = Numbers(large).u64();
                }
            }
        }
        let entry = Entry {
            name: String::from_utf8_lossy(name).into_owned(),
            flags,
            method,
            crc,
            compressed_size,
            size,
            offset,
        };
        Ok((entry, rest))
    }

    /// Calls the function, reads what it has left, and compares the size and the checksum.
    fn check<R>(
        &self,
        contents: impl Read,
        read: impl FnOnce(&mut dyn Read) -> Result<R>,
    ) -> Result<R> {
        let mut contents = Checksum {
            crc: Crc::new(),
            size: 0,
            // One byte more, to notice that there is too much.
            inner: contents.take(self.size.saturating_add(1)),
        };
        let result = read(&mut contents)?;
        io::copy(&mut contents, &mut io::sink()).map_err(io_error)?;
        if contents.size != self.size || contents.crc.sum() != self.crc {
            return Err(Error::value(format!("Bad CRC-32 for file '{}'", self.name)));
        }
        Ok(result)
    }
}
