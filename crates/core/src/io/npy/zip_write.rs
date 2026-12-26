//! Writing of ZIP archives, byte for byte like `zipfile.ZipFile` of Python does it for
//! `np.savez`: members of unknown size, always with ZIP64 headers.

use std::collections::HashSet;
use std::io::{Seek, SeekFrom, Write};

use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};

use super::from_io;
use super::zip::{DEFLATED, STORED, UTF8_NAME, sanitize_name};
use crate::error::Result;
use crate::pytext;
use crate::warnings::{Category, warn};

/// Sizes and positions above this go into ZIP64 records.
const ZIP64_LIMIT: u64 = (1 << 31) - 1;
/// Version 4.5 of the format, the first with ZIP64.
const ZIP64_VERSION: u8 = 45;
/// The sizes come after the contents.
const DATA_DESCRIPTOR: u16 = 0x08;
/// 1980-01-01, the first date of the format.
const DATE: u16 = 1 << 5 | 1;
const UNIX: u8 = 3;
/// `-rw-------`
const ATTRIBUTES: u32 = 0o600 << 16;

/// A stream that can also seek.
pub(super) trait WriteSeek: Write + Seek {}
impl<T: Write + Seek + ?Sized> WriteSeek for T {}

/// Where the archive goes. Only in seekable streams the sizes can be put into the headers.
pub(super) enum Sink<'w> {
    Stream(&'w mut dyn Write),
    Seekable(&'w mut dyn WriteSeek),
}

impl Sink<'_> {
    fn writer(&mut self) -> &mut dyn Write {
        match self {
            Sink::Stream(w) => w,
            Sink::Seekable(w) => w,
        }
    }
}

struct Member {
    name: Vec<u8>,
    flags: u16,
    method: u16,
    crc: u32,
    compressed_size: u64,
    size: u64,
    offset: u64,
}

impl Member {
    /// The header before the contents. The sizes are in a ZIP64 field.
    fn header(&self) -> Vec<u8> {
        let later = self.flags & DATA_DESCRIPTOR != 0;
        let crc = if later { 0 } else { self.crc };
        let sizes = if later { [0; 2] } else { [self.size, self.compressed_size] };
        let mut out = b"PK\x03\x04".to_vec();
        out.extend([ZIP64_VERSION, 0]);
        for v in [self.flags, self.method, 0, DATE] {
            out.extend(v.to_le_bytes());
        }
        for v in [crc, u32::MAX, u32::MAX] {
            out.extend(v.to_le_bytes());
        }
        for v in [self.name.len() as u16, 20] {
            out.extend(v.to_le_bytes());
        }
        out.extend(&self.name);
        for v in [1u16, 16] {
            out.extend(v.to_le_bytes());
        }
        for v in sizes {
            out.extend(v.to_le_bytes());
        }
        out
    }

    /// The entry in the directory.
    fn directory_entry(&self, out: &mut Vec<u8>) {
        let mut large = Vec::new();
        let mut sizes = [self.compressed_size as u32, self.size as u32];
        if self.size > ZIP64_LIMIT || self.compressed_size > ZIP64_LIMIT {
            large.extend([self.size, self.compressed_size]);
            sizes = [u32::MAX; 2];
        }
        let mut offset = self.offset as u32;
        if self.offset > ZIP64_LIMIT {
            large.push(self.offset);
            offset = u32::MAX;
        }
        let extra = if large.is_empty() { 0 } else { 4 + 8 * large.len() as u16 };
        out.extend(b"PK\x01\x02");
        out.extend([ZIP64_VERSION, UNIX, ZIP64_VERSION, 0]);
        for v in [self.flags, self.method, 0, DATE] {
            out.extend(v.to_le_bytes());
        }
        for v in [self.crc, sizes[0], sizes[1]] {
            out.extend(v.to_le_bytes());
        }
        // Lengths of name, extra field and comment, number of the disk, internal attributes.
        for v in [self.name.len() as u16, extra, 0, 0, 0] {
            out.extend(v.to_le_bytes());
        }
        for v in [ATTRIBUTES, offset] {
            out.extend(v.to_le_bytes());
        }
        out.extend(&self.name);
        if !large.is_empty() {
            for v in [1, extra - 4] {
                out.extend(v.to_le_bytes());
            }
            for v in large {
                out.extend(v.to_le_bytes());
            }
        }
    }
}

/// Counts bytes and computes their checksum on the way to another writer.
struct Counted<W> {
    inner: W,
    crc: Crc,
    size: u64,
}

impl<W: Write> Counted<W> {
    fn new(inner: W) -> Counted<W> {
        Counted { inner, crc: Crc::new(), size: 0 }
    }
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.inner.write_all(data)?;
        self.crc.update(data);
        self.size += data.len() as u64;
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// An archive being written.
pub(super) struct ZipWriter<'w> {
    sink: Sink<'w>,
    compress: bool,
    /// Bytes from the beginning of the stream to the end of the last member.
    position: u64,
    members: Vec<Member>,
    names: HashSet<Vec<u8>>,
}

impl<'w> ZipWriter<'w> {
    pub fn new(mut sink: Sink<'w>, compress: bool) -> Result<ZipWriter<'w>> {
        let position = match &mut sink {
            Sink::Stream(_) => 0,
            Sink::Seekable(w) => w.stream_position().map_err(from_io)?,
        };
        Ok(ZipWriter { sink, compress, position, members: Vec::new(), names: HashSet::new() })
    }

    /// Add a member whose contents `write` writes. If that fails, the member ends there and the
    /// archive stays valid.
    pub fn add(
        &mut self,
        name: &str,
        write: impl FnOnce(&mut dyn Write) -> Result<()>,
    ) -> Result<()> {
        let name = sanitize_name(name);
        if self.names.contains(name.as_bytes()) {
            let name: Vec<u32> = name.chars().map(u32::from).collect();
            warn(Category::User, &format!("Duplicate name: {}", pytext::repr_str(&name)))?;
        }
        let mut flags = if name.is_ascii() { 0 } else { UTF8_NAME };
        if matches!(self.sink, Sink::Stream(_)) {
            flags |= DATA_DESCRIPTOR;
        }
        if name.len() > usize::from(u16::MAX) {
            crate::bail!(Value, "names in an archive cannot be longer than 65535 bytes");
        }
        let mut member = Member {
            name: name.as_bytes().to_vec(),
            flags,
            method: if self.compress { DEFLATED } else { STORED },
            crc: 0,
            compressed_size: 0,
            size: 0,
            offset: self.position,
        };
        let header = member.header();
        self.sink.writer().write_all(&header).map_err(from_io)?;

        let mut out = Counted::new(self.sink.writer());
        let written = if self.compress {
            let encoder = DeflateEncoder::new(&mut out, Compression::default());
            let mut contents = Counted::new(encoder);
            let written = write(&mut contents);
            (member.crc, member.size) = (contents.crc.sum(), contents.size);
            let finished = contents.inner.finish().map_err(from_io).map(drop);
            written.and(finished)
        } else {
            let written = write(&mut out);
            (member.crc, member.size) = (out.crc.sum(), out.size);
            written
        };
        member.compressed_size = out.size;
        self.position += header.len() as u64 + member.compressed_size;
        let finished = self.finish_member(&member);
        self.names.insert(member.name.clone());
        self.members.push(member);
        written.and(finished)
    }

    fn finish_member(&mut self, member: &Member) -> Result<()> {
        match &mut self.sink {
            Sink::Stream(w) => {
                let mut descriptor = b"PK\x07\x08".to_vec();
                descriptor.extend(member.crc.to_le_bytes());
                descriptor.extend(member.compressed_size.to_le_bytes());
                descriptor.extend(member.size.to_le_bytes());
                w.write_all(&descriptor).map_err(from_io)?;
                self.position += descriptor.len() as u64;
            }
            Sink::Seekable(w) => {
                w.seek(SeekFrom::Start(member.offset)).map_err(from_io)?;
                w.write_all(&member.header()).map_err(from_io)?;
                w.seek(SeekFrom::Start(self.position)).map_err(from_io)?;
            }
        }
        Ok(())
    }

    /// Write the directory (`_write_end_record`).
    pub fn finish(mut self) -> Result<()> {
        let mut out = Vec::new();
        for member in &self.members {
            member.directory_entry(&mut out);
        }
        let (count, size, offset) = (self.members.len() as u64, out.len() as u64, self.position);
        if count > 0xffff || offset > ZIP64_LIMIT || size > ZIP64_LIMIT {
            let end = offset + size;
            out.extend(b"PK\x06\x06");
            out.extend(44u64.to_le_bytes());
            out.extend([ZIP64_VERSION, 0, ZIP64_VERSION, 0]);
            out.extend([0; 8]);
            for v in [count, count, size, offset] {
                out.extend(v.to_le_bytes());
            }
            out.extend(b"PK\x06\x07\0\0\0\0");
            out.extend(end.to_le_bytes());
            out.extend(1u32.to_le_bytes());
        }
        out.extend(b"PK\x05\x06\0\0\0\0");
        for _ in 0..2 {
            out.extend((count.min(0xffff) as u16).to_le_bytes());
        }
        for v in [size, offset] {
            out.extend((v.min(0xffff_ffff) as u32).to_le_bytes());
        }
        out.extend([0; 2]);
        let writer = self.sink.writer();
        writer.write_all(&out).map_err(from_io)?;
        writer.flush().map_err(from_io)
    }
}
