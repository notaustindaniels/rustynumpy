//! Reading of ZIP archives (`ZipFile` and `ZipExtFile` of Python's `zipfile`): stored and
//! deflated members, ZIP64.

use std::cell::{RefCell, RefMut};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

use flate2::{Crc, Decompress, FlushDecompress, Status};

use super::{ReadSeek, from_io, read_full, to_io};
use crate::cast::strings::decode_utf8;
use crate::error::{Error, ErrorKind, Result};
use crate::warnings::{Category, warn};
use crate::{bail, pytext};

const END_RECORD: usize = 22;
const LOCATOR: usize = 20;
const END_RECORD_64: usize = 56;
const DIRECTORY_ENTRY: usize = 46;
const LOCAL_HEADER: usize = 30;
const MAX_COMMENT: u64 = 0xffff;
/// Members are read in pieces of at least this many bytes.
const MIN_READ_SIZE: usize = 4096;
/// Highest version whose archives Python opens, times ten.
const MAX_VERSION: u8 = 63;

pub(super) const STORED: u16 = 0;
pub(super) const DEFLATED: u16 = 8;
/// Flag of members whose names are UTF-8 instead of code page 437.
pub(super) const UTF8_NAME: u16 = 0x800;

/// The characters 128 to 255 of code page 437.
const CP437: &str = "ÇüéâäàåçêëèïîìÄÅÉæÆôöòûùÿÖÜ¢£¥₧ƒáíóúñÑªº¿⌐¬½¼¡«»░▒▓│┤╡╢╖╕╣║╗╝╜╛┐└┴┬├─┼╞╟╚╔╩╦╠═╬╧╨╤╥╙╘╒╓╫╪┘┌█▄▌▐▀αßΓπΣσµτΦΘΩδ∞φε∩≡±≥≤⌠⌡÷≈°∙·√ⁿ²■\u{a0}";

fn decode_name(bytes: &[u8], flags: u16) -> Result<String> {
    if flags & UTF8_NAME != 0 {
        return Ok(decode_utf8(bytes)?.to_owned());
    }
    let table: Vec<char> = CP437.chars().collect();
    Ok(bytes
        .iter()
        .map(|&b| if b < 128 { b.into() } else { table[usize::from(b) - 128] })
        .collect())
}

/// The name up to the first null byte.
pub(super) fn sanitize_name(name: &str) -> &str {
    name.split('\0').next().unwrap_or("")
}

fn repr(name: &str) -> String {
    pytext::repr_str(&name.chars().map(u32::from).collect::<Vec<_>>())
}

fn bad<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::new(ErrorKind::BadZipFile, message))
}

/// `zlib.error` for deflated data that makes no sense. What Python says after the colon differs.
fn broken_data(details: &str) -> Error {
    Error::new(ErrorKind::Zlib, format!("Error -3 while decompressing data{details}"))
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from(u32_at(b, i)) | u64::from(u32_at(b, i + 4)) << 32
}

/// A member of an archive.
#[derive(Clone, Debug)]
struct Member {
    name: String,
    /// The name in the directory, which the header of the member must repeat.
    original_name: String,
    flags: u16,
    method: u16,
    crc: u32,
    compressed_size: u64,
    size: u64,
    /// Position of the header of the member. Wide enough for every sum in a broken archive.
    offset: i128,
    /// Where the next member or the directory begins.
    end: i128,
}

/// The directory of an archive with the stream it is in.
pub(super) struct ZipArchive<'a> {
    stream: RefCell<Box<dyn ReadSeek + 'a>>,
    members: Vec<Member>,
    index: HashMap<String, usize>,
}

/// Where the central directory is.
struct EndRecord {
    size: u64,
    offset: u64,
    /// Position of this record.
    location: u64,
}

fn read_at(stream: &mut dyn ReadSeek, at: u64, n: usize) -> Result<Vec<u8>> {
    stream.seek(SeekFrom::Start(at)).map_err(from_io)?;
    let mut out = vec![0; n];
    let got = read_full(stream, &mut out)?;
    out.truncate(got);
    Ok(out)
}

/// `_EndRecData`
fn end_record(stream: &mut dyn ReadSeek) -> Result<Option<EndRecord>> {
    let size = stream.seek(SeekFrom::End(0)).map_err(from_io)?;
    let Some(at) = size.checked_sub(END_RECORD as u64) else { return Ok(None) };
    let data = read_at(stream, at, END_RECORD)?;
    let mut found = None;
    if data.len() == END_RECORD && data.starts_with(b"PK\x05\x06") && data.ends_with(b"\0\0") {
        found = Some((at, data));
    } else {
        // There may be a comment after the record.
        let start = size.saturating_sub(MAX_COMMENT + END_RECORD as u64);
        let data = read_at(stream, start, MAX_COMMENT as usize + END_RECORD)?;
        if let Some(i) = data.windows(4).rposition(|w| w == b"PK\x05\x06")
            && let Some(record) = data.get(i..i + END_RECORD)
        {
            found = Some((start + i as u64, record.to_vec()));
        }
    }
    let Some((location, data)) = found else { return Ok(None) };
    let record =
        EndRecord { size: u32_at(&data, 12).into(), offset: u32_at(&data, 16).into(), location };
    Ok(Some(end_record_64(stream, &record)?.unwrap_or(record)))
}

/// `_EndRecData64`: the ZIP64 record, if there is one before the other.
fn end_record_64(stream: &mut dyn ReadSeek, record: &EndRecord) -> Result<Option<EndRecord>> {
    let exactly = |stream: &mut dyn ReadSeek, at, n| {
        let data = read_at(stream, at, n)?;
        if data.len() != n {
            bail!(Os, "Unknown I/O error");
        }
        Ok(data)
    };
    let Some(locator_at) = record.location.checked_sub(LOCATOR as u64) else { return Ok(None) };
    let data = exactly(stream, locator_at, LOCATOR)?;
    if !data.starts_with(b"PK\x06\x07") {
        return Ok(None);
    }
    let (disk, relative, disks) = (u32_at(&data, 4), u64_at(&data, 8), u32_at(&data, 16));
    if disk != 0 || disks > 1 {
        return bad("zipfiles that span multiple disks are not supported");
    }
    let Some(at) = locator_at.checked_sub(END_RECORD_64 as u64).filter(|&at| relative <= at) else {
        return bad("Corrupt zip64 end of central directory locator");
    };
    let mut extra = at - relative;
    let mut data = exactly(stream, relative, END_RECORD_64)?;
    if !data.starts_with(b"PK\x06\x06") && relative != at {
        // Something may have been put before the archive.
        extra = 0;
        data = exactly(stream, at, END_RECORD_64)?;
    }
    if !data.starts_with(b"PK\x06\x06") {
        return bad("Zip64 end of central directory record not found");
    }
    let (record_size, size, offset) = (u64_at(&data, 4), u64_at(&data, 40), u64_at(&data, 48));
    if u128::from(offset) + u128::from(size) != u128::from(relative)
        || u128::from(record_size) + 12 != END_RECORD_64 as u128 + u128::from(extra)
    {
        return bad("Corrupt zip64 end of central directory record");
    }
    Ok(Some(EndRecord { size, offset, location: at - extra }))
}

impl Member {
    /// `ZipInfo._decodeExtra`
    fn read_extra(&mut self, mut extra: &[u8], name_crc: u32) -> Result<()> {
        while extra.len() >= 4 {
            let (id, length) = (u16_at(extra, 0), usize::from(u16_at(extra, 2)));
            let Some(mut data) = extra.get(4..4 + length) else {
                return bad(format!("Corrupt extra field {id:04x} (size={length})"));
            };
            if id == 1 {
                let mut next = |field: &str| {
                    if data.len() < 8 {
                        return bad(format!("Corrupt zip64 extra field. {field} not found."));
                    }
                    let value = u64_at(data, 0);
                    data = &data[8..];
                    Ok(value)
                };
                if matches!(self.size, u64::MAX | 0xffff_ffff) {
                    self.size = next("File size")?;
                }
                if self.compressed_size == 0xffff_ffff {
                    self.compressed_size = next("Compress size")?;
                }
                if self.offset == 0xffff_ffff {
                    self.offset = next("Header offset")?.into();
                }
            } else if id == 0x7075 {
                if data.len() < 5 {
                    return bad("Corrupt unicode path extra field (0x7075)");
                }
                if data[0] == 1 && u32_at(data, 1) == name_crc {
                    let Ok(name) = std::str::from_utf8(&data[5..]) else {
                        return bad(
                            "Corrupt unicode path extra field (0x7075): invalid utf-8 bytes",
                        );
                    };
                    if name.is_empty() {
                        warn(Category::User, "Empty unicode path extra field (0x7075)")?;
                    } else {
                        self.name = sanitize_name(name).to_owned();
                    }
                }
            }
            extra = &extra[4 + length..];
        }
        Ok(())
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(data);
    crc.sum()
}

impl<'a> ZipArchive<'a> {
    /// Read the directory of an archive (`_RealGetContents`).
    pub fn new(mut stream: Box<dyn ReadSeek + 'a>) -> Result<ZipArchive<'a>> {
        let record = match end_record(&mut *stream) {
            Ok(Some(record)) => record,
            Ok(None) => return bad("File is not a zip file"),
            Err(e) if matches!(e.kind(), ErrorKind::Os | ErrorKind::Eof) => {
                return bad("File is not a zip file");
            }
            Err(e) => return Err(e),
        };
        // Zero, unless something was put before the archive.
        let shift =
            i128::from(record.location) - i128::from(record.size) - i128::from(record.offset);
        let Ok(start) = u64::try_from(shift + i128::from(record.offset)) else {
            return bad("Bad offset for central directory");
        };
        stream.seek(SeekFrom::Start(start)).map_err(from_io)?;
        let mut data = Vec::new();
        (&mut *stream).take(record.size).read_to_end(&mut data).map_err(from_io)?;
        let mut members = Vec::new();
        let mut rest = &data[..];
        let mut total = 0;
        while total < record.size {
            if rest.len() < DIRECTORY_ENTRY {
                return bad("Truncated central directory");
            }
            let (entry, after) = rest.split_at(DIRECTORY_ENTRY);
            if !entry.starts_with(b"PK\x01\x02") {
                return bad("Bad magic number for central directory");
            }
            let mut lengths = 0;
            rest = after;
            let mut next = |at| {
                let n = usize::from(u16_at(entry, at));
                lengths += n as u64;
                let (part, after) = rest.split_at(n.min(rest.len()));
                rest = after;
                part
            };
            let (name, extra) = (next(28), next(30));
            next(32);
            total += DIRECTORY_ENTRY as u64 + lengths;
            let flags = u16_at(entry, 8);
            let original_name = decode_name(name, flags)?;
            if entry[6] > MAX_VERSION {
                let version = f64::from(entry[6]) / 10.0;
                bail!(NotImplemented, "zip file version {version:.1}");
            }
            let mut member = Member {
                name: sanitize_name(&original_name).to_owned(),
                original_name,
                flags,
                method: u16_at(entry, 10),
                crc: u32_at(entry, 16),
                compressed_size: u32_at(entry, 20).into(),
                size: u32_at(entry, 24).into(),
                offset: u32_at(entry, 42).into(),
                end: 0,
            };
            member.read_extra(extra, crc32(name))?;
            member.offset += shift;
            members.push(member);
        }
        let mut order: Vec<usize> = (0..members.len()).collect();
        order.sort_by_key(|&i| members[i].offset);
        let mut end = i128::from(start);
        for i in order.into_iter().rev() {
            members[i].end = end;
            end = members[i].offset;
        }
        let index = members.iter().enumerate().map(|(i, m)| (m.name.clone(), i)).collect();
        Ok(ZipArchive { stream: RefCell::new(stream), members, index })
    }

    /// The names of all members in the order of the directory.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.members.iter().map(|m| &*m.name)
    }

    /// The stream for one operation. It is in use only while it runs, but it may be foreign code
    /// that comes back here.
    fn stream(&self) -> Result<RefMut<'_, Box<dyn ReadSeek + 'a>>> {
        match self.stream.try_borrow_mut() {
            Ok(stream) => Ok(stream),
            Err(_) => bail!(Runtime, "the stream of this archive is being read already"),
        }
    }

    /// Open the last member with this name (`ZipFile.open`).
    pub fn open(&self, name: &str) -> Result<MemberReader<'_, 'a>> {
        let Some(&i) = self.index.get(name) else {
            bail!(Key, "There is no item named {} in the archive", repr(name));
        };
        let member = &self.members[i];
        let Ok(at) = i64::try_from(member.offset) else {
            bail!(Value, "cannot fit 'int' into an offset-sized integer");
        };
        let Ok(at) = u64::try_from(at) else {
            bail!(Os, "[Errno 22] Invalid argument");
        };
        let mut stream = self.stream()?;
        let header = read_at(&mut **stream, at, LOCAL_HEADER)?;
        if header.len() != LOCAL_HEADER {
            return bad("Truncated file header");
        }
        if !header.starts_with(b"PK\x03\x04") {
            return bad("Bad magic number for file header");
        }
        let mut name_bytes = vec![0; u16_at(&header, 26).into()];
        let got = read_full(&mut **stream, &mut name_bytes)?;
        name_bytes.truncate(got);
        drop(stream);
        if member.flags & 0x20 != 0 {
            bail!(NotImplemented, "compressed patched data (flag bit 5)");
        }
        if member.flags & 0x40 != 0 {
            bail!(NotImplemented, "strong encryption (flag bit 6)");
        }
        if decode_name(&name_bytes, u16_at(&header, 6))? != member.original_name {
            return bad(format!(
                "File name in directory {} and header {} differ.",
                repr(&member.original_name),
                pytext::repr_bytes(&name_bytes)
            ));
        }
        let start = at + (LOCAL_HEADER + got) as u64 + u64::from(u16_at(&header, 28));
        if i128::from(start) + i128::from(member.compressed_size) > member.end {
            let message =
                format!("Overlapped entries: {} (possible zip bomb)", repr(&member.original_name));
            if member.end != member.offset {
                return bad(message);
            }
            warn(Category::User, &message)?;
        }
        if member.flags & 1 != 0 {
            bail!(Runtime, "File {} is encrypted, password required for extraction", repr(name));
        }
        let inflate = match member.method {
            STORED => None,
            DEFLATED => Some(Decompress::new(false)),
            12 => bail!(NotImplemented, "compression type 12 (bzip2)"),
            14 => bail!(NotImplemented, "compression type 14 (lzma)"),
            _ => bail!(NotImplemented, "That compression method is not supported"),
        };
        Ok(MemberReader {
            archive: self,
            member,
            position: start,
            compressed_left: member.compressed_size,
            left: member.size,
            inflate,
            input: Vec::new(),
            eof: false,
            buffer: Vec::new(),
            offset: 0,
            crc: Crc::new(),
        })
    }
}

/// The contents of a member (`ZipExtFile`).
pub(super) struct MemberReader<'z, 'a> {
    archive: &'z ZipArchive<'a>,
    member: &'z Member,
    /// Where the next compressed byte is.
    position: u64,
    compressed_left: u64,
    left: u64,
    inflate: Option<Decompress>,
    /// Compressed bytes that did not fit the last time.
    input: Vec<u8>,
    eof: bool,
    /// Contents that nobody asked for yet, from `offset` on.
    buffer: Vec<u8>,
    offset: usize,
    crc: Crc,
}

impl MemberReader<'_, '_> {
    /// `_read2`: about `n` bytes from the archive.
    fn read_compressed(&mut self, n: usize) -> Result<Vec<u8>> {
        if self.compressed_left == 0 {
            return Ok(Vec::new());
        }
        let left = usize::try_from(self.compressed_left).unwrap_or(usize::MAX);
        let mut data = vec![0; n.max(MIN_READ_SIZE).min(left)];
        let got = {
            let mut stream = self.archive.stream()?;
            stream.seek(SeekFrom::Start(self.position)).map_err(from_io)?;
            read_full(&mut **stream, &mut data)?
        };
        if got == 0 {
            bail!(Eof, "");
        }
        data.truncate(got);
        self.position += got as u64;
        self.compressed_left -= got as u64;
        Ok(data)
    }

    /// `_read1`: the next piece of the contents, from about `n` compressed bytes.
    fn next_piece(&mut self, n: usize) -> Result<Vec<u8>> {
        if self.eof || n == 0 {
            return Ok(Vec::new());
        }
        let mut data;
        if self.inflate.is_some() {
            if n > self.input.len() {
                let more = self.read_compressed(n - self.input.len())?;
                self.input.extend(more);
            }
            data = self.decompress(n.max(MIN_READ_SIZE))?;
        } else {
            data = self.read_compressed(n)?;
            self.eof = self.compressed_left == 0;
        }
        data.truncate(usize::try_from(self.left).unwrap_or(usize::MAX));
        self.left -= data.len() as u64;
        self.eof |= self.left == 0;
        self.crc.update(&data);
        if self.eof && self.crc.sum() != self.member.crc {
            return bad(format!("Bad CRC-32 for file {}", repr(&self.member.name)));
        }
        Ok(data)
    }

    /// At most `limit` bytes out of `self.input`.
    fn decompress(&mut self, limit: usize) -> Result<Vec<u8>> {
        let Some(inflate) = &mut self.inflate else { return Ok(Vec::new()) };
        let mut out = vec![0; limit];
        let (mut used, mut made) = (0, 0);
        loop {
            let (total_in, total_out) = (inflate.total_in(), inflate.total_out());
            let status = inflate
                .decompress(&self.input[used..], &mut out[made..], FlushDecompress::None)
                .map_err(|e| broken_data(&format!(": {e}")))?;
            let (more_in, more_out) =
                (inflate.total_in() - total_in, inflate.total_out() - total_out);
            used += more_in as usize;
            made += more_out as usize;
            if status == Status::StreamEnd {
                self.eof = true;
                break;
            }
            if made == limit || (more_in == 0 && more_out == 0) {
                break;
            }
        }
        out.truncate(made);
        self.input.drain(..used);
        if made == 0 && !self.eof && !self.input.is_empty() {
            return Err(broken_data(""));
        }
        // With a full buffer there may be more, even if all input was used.
        self.eof |= self.compressed_left == 0 && self.input.is_empty() && made < limit;
        Ok(out)
    }

    /// Everything up to the end.
    pub fn read_all(&mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.read_to_end(&mut out).map_err(from_io)?;
        Ok(out)
    }

    /// The first `n` bytes without moving on.
    pub fn peek(&mut self, n: usize) -> Result<&[u8]> {
        while self.buffer.len() < n && !self.eof {
            let data = self.next_piece(n - self.buffer.len())?;
            self.buffer.extend(data);
        }
        Ok(&self.buffer[..n.min(self.buffer.len())])
    }
}

impl Read for MemberReader<'_, '_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.offset == self.buffer.len() {
            if self.eof || out.is_empty() {
                return Ok(0);
            }
            self.buffer = self.next_piece(out.len().min(1 << 20)).map_err(to_io)?;
            self.offset = 0;
        }
        let n = out.len().min(self.buffer.len() - self.offset);
        out[..n].copy_from_slice(&self.buffer[self.offset..self.offset + n]);
        self.offset += n;
        Ok(n)
    }
}
