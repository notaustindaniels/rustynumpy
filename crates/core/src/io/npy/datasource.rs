//! `DataSource` and `Repository` (`lib/_datasource.py`): files by name, with or without
//! compression. Nothing is downloaded: URLs work only if their file is in the local directory
//! already. Paths follow the rules of `urllib.parse` and `posixpath`.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::Compression;
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;

use super::{from_io, os_error, refuse_directory};
use crate::cast::strings::decode_utf8;
use crate::error::{Error, Result};
use crate::{bail, pytext};

/// Extensions of compressed files, in the order in which they are tried.
const ZIP_EXTENSIONS: [&str; 4] = [".bz2", ".gz", ".xz", ".lzma"];

fn repr(s: &str) -> String {
    pytext::repr_str(&s.chars().map(u32::from).collect::<Vec<_>>())
}

// ----------------------------------------------------------------------- //
// Paths and URLs
// ----------------------------------------------------------------------- //

/// `posixpath.normpath`
pub(super) fn normpath(path: &str) -> String {
    let slashes = path.len() - path.trim_start_matches('/').len();
    // Two slashes have a meaning of their own, any other number is the same as one.
    let root = match slashes {
        0 => "",
        2 => "//",
        _ => "/",
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." if parts.last().is_some_and(|&p| p != "..") => {
                parts.pop();
            }
            ".." if !root.is_empty() => {}
            part => parts.push(part),
        }
    }
    let out = format!("{root}{}", parts.join("/"));
    if out.is_empty() { ".".to_owned() } else { out }
}

/// `posixpath.join`
fn join(base: &str, parts: &[&str]) -> String {
    let mut out = base.to_owned();
    for part in parts {
        if part.starts_with('/') {
            out.clear();
        } else if !out.is_empty() && !out.ends_with('/') {
            out.push('/');
        }
        out.push_str(part);
    }
    out
}

/// `posixpath.splitext(path)[1]`
fn extension(path: &str) -> &str {
    let name = path.rfind('/').map_or(path, |i| &path[i + 1..]);
    match name.rfind('.') {
        // Dots at the beginning belong to the name.
        Some(i) if !name[..i].trim_start_matches('.').is_empty() => &name[i..],
        _ => "",
    }
}

fn is_zip(path: &str) -> bool {
    ZIP_EXTENSIONS.contains(&extension(path))
}

/// The parts of a URL that matter here.
struct Url {
    scheme: String,
    netloc: String,
    path: String,
}

/// `urllib.parse.urlparse`
fn urlparse(url: &str) -> Result<Url> {
    const WITH_PARAMS: [&str; 16] = [
        "", "ftp", "hdl", "prospero", "http", "imap", "https", "shttp", "rtsp", "rtsps", "rtspu",
        "sip", "sips", "mms", "sftp", "tel",
    ];
    let url: String = url
        .trim_start_matches(|c| c <= ' ')
        .chars()
        .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
        .collect();
    let mut rest = &url[..];
    let mut scheme = String::new();
    if let Some((name, after)) = url.split_once(':')
        && name.starts_with(|c: char| c.is_ascii_alphabetic())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        (scheme, rest) = (name.to_ascii_lowercase(), after);
    }
    let mut netloc = "";
    if let Some(after) = rest.strip_prefix("//") {
        (netloc, rest) = after.split_at(after.find(['/', '?', '#']).unwrap_or(after.len()));
        check_brackets(netloc)?;
    }
    let mut path = rest.split('#').next().unwrap_or("");
    path = path.split('?').next().unwrap_or("");
    // Characters whose compatibility form contains a delimiter (NFKC).
    let hidden = |c| {
        matches!(
            c,
            '\u{2047}'
                ..='\u{2049}'
                    | '\u{2100}'
                    | '\u{2101}'
                    | '\u{2105}'
                    | '\u{2106}'
                    | '\u{2a74}'
                    | '\u{fe13}'
                    | '\u{fe16}'
                    | '\u{fe55}'
                    | '\u{fe56}'
                    | '\u{fe5f}'
                    | '\u{fe6b}'
                    | '\u{ff03}'
                    | '\u{ff0f}'
                    | '\u{ff1a}'
                    | '\u{ff1f}'
                    | '\u{ff20}'
        )
    };
    if netloc.contains(hidden) {
        bail!(Value, "netloc '{netloc}' contains invalid characters under NFKC normalization");
    }
    if WITH_PARAMS.contains(&&*scheme) {
        let last = path.rfind('/').unwrap_or(0);
        if let Some(i) = path[last..].find(';') {
            path = &path[..last + i];
        }
    }
    Ok(Url { netloc: netloc.to_owned(), path: path.to_owned(), scheme })
}

/// Brackets are for IPv6 addresses only.
fn check_brackets(netloc: &str) -> Result<()> {
    let invalid = || Error::value("Invalid IPv6 URL");
    match (netloc.contains('['), netloc.contains(']')) {
        (false, false) => return Ok(()),
        (true, true) => {}
        _ => return Err(invalid()),
    }
    let host = netloc.rsplit('@').next().unwrap_or("");
    let host = match host.split_once('[') {
        Some((before, inside)) => {
            let (host, port) = inside.split_once(']').unwrap_or((inside, ""));
            if !before.is_empty() || !(port.is_empty() || port.starts_with(':')) {
                return Err(invalid());
            }
            host
        }
        None => host.split(':').next().unwrap_or(""),
    };
    if let Some(future) = host.strip_prefix(['v', 'V']) {
        let valid = future.split_once('.').is_some_and(|(version, address)| {
            !version.is_empty()
                && version.chars().all(|c| c.is_ascii_hexdigit())
                && !address.is_empty()
        });
        if !valid {
            bail!(Value, "IPvFuture address is invalid");
        }
        return Ok(());
    }
    if host.parse::<std::net::Ipv4Addr>().is_ok() {
        bail!(Value, "An IPv4 address cannot be in brackets");
    }
    let (address, scope) = match host.split_once('%') {
        Some((address, scope)) => (address, Some(scope)),
        None => (host, None),
    };
    let bad_scope = scope.is_some_and(|s| s.is_empty() || s.contains('%'));
    if bad_scope || address.parse::<std::net::Ipv6Addr>().is_err() {
        bail!(Value, "{} does not appear to be an IPv4 or IPv6 address", repr(host));
    }
    Ok(())
}

/// `_sanitize_relative_path`: a path that cannot leave the directory it is put into.
fn sanitize_relative_path(path: &str) -> String {
    let path = normpath(path);
    let mut path = &path[..];
    loop {
        let shorter = path.trim_start_matches('/').trim_start_matches('.');
        if shorter == path {
            return path.to_owned();
        }
        path = shorter;
    }
}

fn is_url(path: &str) -> Result<bool> {
    let url = urlparse(path)?;
    Ok(!url.scheme.is_empty() && !url.netloc.is_empty())
}

fn path_exists(path: &str) -> bool {
    std::fs::metadata(path).is_ok()
}

// ----------------------------------------------------------------------- //
// Files
// ----------------------------------------------------------------------- //

/// A file that a [`DataSource`] opened. Reading and writing works on bytes; what a mode with `t`
/// means for reading is in [`DataFile::read_text`].
#[derive(Debug)]
pub struct DataFile {
    path: String,
    stream: Stream,
}

#[derive(Debug)]
enum Stream {
    Plain { file: File, readable: bool, writable: bool },
    GzipReader(Box<MultiGzDecoder<BufReader<File>>>),
    GzipWriter(GzEncoder<File>),
}

impl DataFile {
    /// The path of the file, which may be another one than was asked for.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The rest of the file as text, like a file that was opened with these arguments of `open`.
    ///
    /// Encodings are UTF-8 (the default), ASCII and Latin-1. With `newline=None` all line ends
    /// become `\n`; the other values, `""`, `"\n"`, `"\r"` and `"\r\n"`, keep them.
    pub fn read_text(&mut self, encoding: Option<&str>, newline: Option<&str>) -> Result<String> {
        if !matches!(newline, None | Some("" | "\n" | "\r" | "\r\n")) {
            bail!(Value, "illegal newline value: {}", newline.unwrap_or_default());
        }
        let name = encoding.unwrap_or("utf-8").to_ascii_lowercase().replace('_', "-");
        let mut bytes = Vec::new();
        let text = match name.as_str() {
            "utf-8" | "utf8" | "u8" => {
                self.read_to_end(&mut bytes).map_err(from_io)?;
                decode_utf8(&bytes)?.to_owned()
            }
            "ascii" | "us-ascii" | "646" => {
                self.read_to_end(&mut bytes).map_err(from_io)?;
                if let Some(i) = bytes.iter().position(|b| !b.is_ascii()) {
                    let reason = "ordinal not in range(128)";
                    return Err(Error::unicode_decode("ascii", &bytes, i, i + 1, reason));
                }
                bytes.iter().map(|&b| char::from(b)).collect()
            }
            "latin-1" | "latin1" | "iso-8859-1" | "iso8859-1" | "8859" | "cp819" | "l1" => {
                self.read_to_end(&mut bytes).map_err(from_io)?;
                bytes.iter().map(|&b| char::from(b)).collect()
            }
            _ => bail!(Lookup, "unknown encoding: {}", encoding.unwrap_or_default()),
        };
        Ok(match newline {
            None if text.contains('\r') => text.replace("\r\n", "\n").replace('\r', "\n"),
            _ => text,
        })
    }

    /// Write everything that is still in memory and close the file. Dropping the file does the
    /// same, but cannot report errors.
    pub fn close(self) -> Result<()> {
        match self.stream {
            Stream::GzipWriter(w) => w.finish().map(drop).map_err(from_io),
            Stream::Plain { .. } | Stream::GzipReader(_) => Ok(()),
        }
    }
}

fn unsupported(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Unsupported, what)
}

impl Read for DataFile {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        match &mut self.stream {
            Stream::Plain { file, readable: true, .. } => file.read(buffer),
            Stream::Plain { .. } => Err(unsupported("read")),
            Stream::GzipReader(r) => r.read(buffer),
            Stream::GzipWriter(_) => Err(unsupported("read() on write-only GzipFile object")),
        }
    }
}

impl Write for DataFile {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        match &mut self.stream {
            Stream::Plain { file, writable: true, .. } => file.write(data),
            Stream::Plain { .. } => Err(unsupported("write")),
            Stream::GzipWriter(w) => w.write(data),
            Stream::GzipReader(_) => Err(unsupported("write() on read-only GzipFile object")),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match &mut self.stream {
            Stream::Plain { file, .. } => file.flush(),
            Stream::GzipWriter(w) => w.flush(),
            Stream::GzipReader(_) => Ok(()),
        }
    }
}

/// `open(path, mode)`, always for bytes.
fn open_plain(path: &str, mode: &str) -> Result<File> {
    let has = |c: char| mode.contains(c);
    let valid = |(i, c): (usize, char)| "xrwa+tb".contains(c) && !mode[..i].contains(c);
    if !mode.char_indices().all(valid) {
        bail!(Value, "invalid mode: {}", repr(mode));
    }
    if has('t') && has('b') {
        bail!(Value, "can't have text and binary mode at once");
    }
    match mode.chars().filter(|&c| "xrwa".contains(c)).count() {
        1 => {}
        0 => bail!(
            Value,
            "Must have exactly one of create/read/write/append mode and at most one plus"
        ),
        _ => bail!(Value, "must have exactly one of create/read/write/append mode"),
    }
    let file = OpenOptions::new()
        .read(has('r') || has('+'))
        .write(has('w') || has('x') || has('+'))
        .append(has('a'))
        .create(has('w') || has('a'))
        .truncate(has('w'))
        .create_new(has('x'))
        .open(path)
        .map_err(|e| os_error(&e, Some(Path::new(path))))?;
    refuse_directory(&file, Path::new(path))?;
    Ok(file)
}

/// `gzip.open(path, mode)`
fn open_gzip(path: &str, mode: &str) -> Result<Stream> {
    let invalid = |mode: &str| crate::err!(Value, "Invalid mode: {}", repr(mode));
    if mode.contains('t') && mode.contains('b') {
        return Err(invalid(mode));
    }
    let mut mode = mode.replace('t', "");
    if mode.is_empty() || mode.contains('U') {
        return Err(invalid(&mode));
    }
    if !mode.contains('b') {
        mode.push('b');
    }
    let file = open_plain(path, &mode)?;
    match mode.as_bytes()[0] {
        b'r' => Ok(Stream::GzipReader(Box::new(MultiGzDecoder::new(BufReader::new(file))))),
        b'w' | b'a' | b'x' => Ok(Stream::GzipWriter(GzEncoder::new(file, Compression::best()))),
        _ => Err(invalid(&mode)),
    }
}

// ----------------------------------------------------------------------- //
// DataSource
// ----------------------------------------------------------------------- //

/// Create a directory that only its owner can look into, as `tempfile.mkdtemp` does.
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path)
}

/// A temporary directory that disappears with this value.
#[derive(Debug)]
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Result<TempDir> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let parent = std::env::temp_dir();
        loop {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!("rustynumpy-{}-{n}", std::process::id()));
            match create_private_dir(&path) {
                Ok(()) => return Ok(TempDir(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(os_error(&e, Some(&path))),
            }
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // What cannot be deleted stays, as in NumPy.
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `np.lib.npyio.DataSource`: opens files by name. A name finds files in the current directory
/// first, then in the directory of the source, each with the extensions of compressed files too.
///
/// Files with the extension `.gz` are unpacked on the way. `.bz2`, `.xz` and `.lzma` files and
/// URLs that would have to be downloaded are a `NotImplementedError`.
#[derive(Debug)]
pub struct DataSource {
    destpath: String,
    _temporary: Option<TempDir>,
}

impl DataSource {
    /// `DataSource(destpath)`: with a directory for downloaded files, `"."` by default. `None`
    /// makes a temporary one that is deleted when the source is dropped.
    pub fn new(destpath: Option<&str>) -> Result<DataSource> {
        let (path, temporary) = match destpath {
            Some(path) => (PathBuf::from(path), None),
            None => {
                let dir = TempDir::new()?;
                (dir.0.clone(), Some(dir))
            }
        };
        let path = std::path::absolute(&path).map_err(|e| os_error(&e, Some(&path)))?;
        let Some(path) = path.to_str() else {
            bail!(Value, "the directory of a DataSource must have a name in UTF-8");
        };
        Ok(DataSource { destpath: normpath(path), _temporary: temporary })
    }

    /// The directory for downloaded files.
    pub fn destpath(&self) -> &str {
        &self.destpath
    }

    /// Where in the directory of this source a file or URL is, or would be. Paths that lead out
    /// of the directory do not work.
    pub fn abspath(&self, path: &str) -> Result<String> {
        let path = path.split(&self.destpath).nth(1).unwrap_or(path);
        let url = urlparse(path)?;
        let netloc = sanitize_relative_path(&url.netloc);
        Ok(join(&self.destpath, &[&netloc, &sanitize_relative_path(&url.path)]))
    }

    /// Is there such a file, here or in the directory of this source? For a URL that is not in
    /// the directory, this would need the network, which is a `NotImplementedError`.
    pub fn exists(&self, path: &str) -> Result<bool> {
        if path_exists(path) || path_exists(&self.abspath(path)?) {
            return Ok(true);
        }
        if is_url(path)? {
            bail!(NotImplemented, "looking for {path} needs a download, which is not supported");
        }
        Ok(false)
    }

    /// The path with every extension that the file may have (`_possible_names`).
    fn possible_names(path: &str) -> Vec<String> {
        let mut names = vec![path.to_owned()];
        if !is_zip(path) {
            names.extend(ZIP_EXTENSIONS.iter().map(|extension| format!("{path}{extension}")));
        }
        names
    }

    /// The first of the possible paths of a file that exists (`_findfile`).
    fn find_file(&self, path: &str) -> Result<Option<String>> {
        let inside = Self::possible_names(&self.abspath(path)?);
        let remote = is_url(path)?;
        let names = if remote {
            inside
        } else {
            let mut names = Self::possible_names(path);
            names.extend(inside);
            names
        };
        for name in names {
            if self.exists(&name)? {
                return Ok(Some(name));
            }
        }
        if remote {
            bail!(
                NotImplemented,
                "{path} is not in the directory of this DataSource, and downloads are not \
                 supported"
            );
        }
        Ok(None)
    }

    /// Open a file (`DataSource.open`). Modes are those of Python's `open`. A file must exist
    /// already, even for writing.
    pub fn open(&self, path: &str, mode: &str) -> Result<DataFile> {
        if is_url(path)? && mode.contains(['w', '+']) {
            bail!(Value, "URLs are not writeable");
        }
        let Some(found) = self.find_file(path)?.filter(|found| !found.is_empty()) else {
            bail!(FileNotFound, "{path} not found.");
        };
        let stream = match extension(&found) {
            ".gz" => open_gzip(&found, mode)?,
            extension if ZIP_EXTENSIONS.contains(&extension) => bail!(
                NotImplemented,
                "cannot open {found}: {extension} files are not supported, only .gz files are"
            ),
            _ => Stream::Plain {
                file: open_plain(&found, mode)?,
                readable: mode.contains(['r', '+']),
                writable: !mode.contains('r') || mode.contains('+'),
            },
        };
        Ok(DataFile { path: found, stream })
    }
}

/// `np.lib._datasource.Repository`: a [`DataSource`] whose files are in one directory or below
/// one URL, which can be left out of their names.
#[derive(Debug)]
pub struct Repository {
    source: DataSource,
    baseurl: String,
}

impl Repository {
    /// `Repository(baseurl, destpath)`; see [`DataSource::new`] for the second argument.
    pub fn new(baseurl: &str, destpath: Option<&str>) -> Result<Repository> {
        Ok(Repository { source: DataSource::new(destpath)?, baseurl: baseurl.to_owned() })
    }

    /// The path including the base (`_fullpath`).
    fn fullpath(&self, path: &str) -> Result<String> {
        if self.baseurl.is_empty() {
            bail!(Value, "empty separator");
        }
        let has_base = path.contains(&self.baseurl);
        Ok(if has_base { path.to_owned() } else { join(&self.baseurl, &[path]) })
    }

    /// See [`DataSource::destpath`].
    pub fn destpath(&self) -> &str {
        self.source.destpath()
    }
    /// See [`DataSource::abspath`].
    pub fn abspath(&self, path: &str) -> Result<String> {
        self.source.abspath(&self.fullpath(path)?)
    }
    /// See [`DataSource::exists`].
    pub fn exists(&self, path: &str) -> Result<bool> {
        self.source.exists(&self.fullpath(path)?)
    }
    /// See [`DataSource::open`].
    pub fn open(&self, path: &str, mode: &str) -> Result<DataFile> {
        self.source.open(&self.fullpath(path)?, mode)
    }

    /// The names of the files in the directory, in no particular order. Names that are not UTF-8
    /// have replacement characters.
    pub fn listdir(&self) -> Result<Vec<String>> {
        if is_url(&self.baseurl)? {
            bail!(NotImplemented, "Directory listing of URLs, not supported yet.");
        }
        let path = Path::new(&self.baseurl);
        let fail = |e| os_error(&e, Some(path));
        let entries = std::fs::read_dir(path).map_err(fail)?;
        entries.map(|e| Ok(e.map_err(fail)?.file_name().to_string_lossy().into_owned())).collect()
    }
}
