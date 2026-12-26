//! `DataSource` and `Repository` against NumPy. The tests change the current directory, so they
//! have a process of their own.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use rustynumpy_core::io::npy::{DataFile, DataSource, Repository};
use rustynumpy_core::{Error, ErrorKind, Result};
use rustynumpy_testkit::{Arg, Value, golden, unknown};

const TEXT: &[u8] = "first line\nsecond \u{e9}\r\nthird\rend".as_bytes();
const LATIN: &[u8] = b"caf\xe9\n";

fn gzip(data: &[u8]) -> Vec<u8> {
    let mut w = GzEncoder::new(Vec::new(), Compression::default());
    w.write_all(data).unwrap();
    w.finish().unwrap()
}

/// A directory with files, which is the current one until it is dropped.
struct Files(PathBuf);

impl Files {
    fn new() -> Files {
        let name = format!("source-{}", std::process::id());
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::create_dir_all(root.join("dest/h.com")).unwrap();
        let cut = gzip(TEXT);
        for (name, data) in [
            ("a.txt", TEXT.to_vec()),
            ("latin", LATIN.to_vec()),
            ("z.gz", gzip(TEXT)),
            ("only.gz", gzip(LATIN)),
            ("both", b"plain".to_vec()),
            ("both.gz", gzip(b"packed")),
            ("dest/d.txt", TEXT.to_vec()),
            ("dest/h.com/u.txt", TEXT.to_vec()),
            ("dest/h.com/v.gz", gzip(b"v")),
            ("empty", Vec::new()),
            ("two.gz", [gzip(b"one "), gzip(b"two")].concat()),
            ("broken.gz", b"not packed".to_vec()),
            ("cut.gz", cut[..cut.len() - 12].to_vec()),
        ] {
            std::fs::write(root.join(name), data).unwrap();
        }
        std::env::set_current_dir(&root).unwrap();
        Files(root)
    }
    fn source(&self) -> DataSource {
        DataSource::new(self.0.join("dest").to_str()).unwrap()
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        std::env::set_current_dir(env!("CARGO_TARGET_TMPDIR")).unwrap();
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

/// What `file.read()` returns for a file in this mode.
fn read(mut file: DataFile, mode: &str) -> Result<Value> {
    // `gzip.open` is for bytes unless the mode has a "t", `open` for text unless it has a "b".
    let text = if file.path().ends_with(".gz") { mode.contains('t') } else { !mode.contains('b') };
    if text {
        return Ok(Value::str(&file.read_text(None, None)?));
    }
    let mut data = Vec::new();
    match file.read_to_end(&mut data) {
        Ok(_) => Ok(Value::Bytes(data)),
        Err(e) => Err(Error::new(ErrorKind::Os, e.to_string())),
    }
}

fn golden_cases() {
    golden!("npy_source").run(|case| {
        match case.op() {
            "abspath" => {
                let ds = DataSource::new(Some(&case.arg(0).str()))?;
                return Ok(Value::str(&ds.abspath(&case.arg(1).str())?));
            }
            "repository_abspath" => {
                let repository = Repository::new(&case.arg(0).str(), Some(&case.arg(1).str()))?;
                return Ok(Value::str(&repository.abspath(&case.arg(2).str())?));
            }
            _ => {}
        }
        let files = Files::new();
        let ds = files.source();
        match case.op() {
            "exists" => ds.exists(&case.arg(0).str()).map(Value::Bool),
            "read" => {
                let mode = case.arg(1).str();
                read(ds.open(&case.arg(0).str(), &mode)?, &mode)
            }
            "read_text" => {
                let (encoding, newline) = (case.arg(2).opt(Arg::str), case.arg(3).opt(Arg::str));
                let mut file = ds.open(&case.arg(0).str(), &case.arg(1).str())?;
                let text = file.read_text(encoding.as_deref(), newline.as_deref())?;
                Ok(Value::str(&text))
            }
            "write" => {
                let name = case.arg(2).str();
                let root = files.0.to_str().unwrap();
                let place = |e: Error| Error::new(e.kind(), e.message().replace(root, "ROOT"));
                let mut file = ds.open(&case.arg(0).str(), &case.arg(1).str()).map_err(place)?;
                file.write_all(b"new").unwrap();
                file.close()?;
                let mut data = std::fs::read(&name).unwrap();
                if name.ends_with(".gz") {
                    let packed = std::mem::take(&mut data);
                    MultiGzDecoder::new(&packed[..]).read_to_end(&mut data).unwrap();
                }
                Ok(Value::Bytes(data))
            }
            other => unknown(other),
        }
    });
}

fn unsupported_things() -> Result<()> {
    let files = Files::new();
    let ds = files.source();
    let error = |e: Error| (e.kind(), e.to_string());
    let missing = ErrorKind::NotImplemented;
    let (kind, text) = error(ds.open("http://h.com/w.txt", "r").unwrap_err());
    assert!(kind == missing && text.contains("http://h.com/w.txt"), "{text}");
    let (kind, text) = error(ds.exists("http://h.com/w.txt").unwrap_err());
    assert!(kind == missing && text.contains("download"), "{text}");
    for extension in ["bz2", "xz", "lzma"] {
        let name = format!("packed.{extension}");
        std::fs::write(&name, b"some").unwrap();
        // The extension can be left out, as for the others.
        let (kind, text) = error(ds.open("packed", "rb").unwrap_err());
        assert!(kind == missing && text.contains(&name) && text.contains(".gz"), "{text}");
        std::fs::remove_file(&name).unwrap();
    }

    let mut data = Vec::new();
    assert!(ds.open("broken.gz", "rb")?.read_to_end(&mut data).is_err());
    let (kind, _) = error(ds.open("cut.gz", "rt")?.read_text(None, None).unwrap_err());
    assert_eq!(kind, ErrorKind::Eof);
    let mut file = ds.open("a.txt", "rb")?;
    assert!(file.write(b"x").is_err());
    let mut file = ds.open("z.gz", "wb")?;
    assert!(file.read(&mut [0; 4]).is_err());
    Ok(())
}

/// Dropping the file finishes it.
fn dropped_files() -> Result<()> {
    let files = Files::new();
    let ds = files.source();
    write!(ds.open("z", "w")?, "dropped").unwrap();
    assert_eq!(ds.open("z.gz", "rt")?.read_text(None, None)?, "dropped");
    Ok(())
}

/// `TestRepositoryExists`, `TestOpenFunc`, `test_DataSourceDelete` and others
fn repositories_and_directories() -> Result<()> {
    let files = Files::new();
    let repository = Repository::new("dest", None)?;
    let mut names = repository.listdir()?;
    names.sort();
    assert_eq!(names, ["d.txt", "h.com"]);
    assert!(repository.exists("d.txt")? && repository.exists("dest/d.txt")?);
    assert!(!repository.exists("a.txt")?);
    assert_eq!(repository.open("d.txt", "r")?.path(), "dest/d.txt");
    let remote = Repository::new("http://h.com", files.0.join("dest").to_str())?;
    assert!(remote.exists("u.txt")?);
    assert_eq!(remote.open("u.txt", "r")?.path(), format!("{}/h.com/u.txt", remote.destpath()));
    let error = remote.listdir().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
    assert_eq!(error.to_string(), "Directory listing of URLs, not supported yet.");
    let error = Repository::new("nodir", None)?.listdir().unwrap_err();
    assert_eq!(error.to_string(), "[Errno 2] No such file or directory: 'nodir'");

    let ds = DataSource::new(None)?;
    let directory = PathBuf::from(ds.destpath());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&directory).unwrap().permissions().mode() & 0o777, 0o700);
    }
    std::fs::write(directory.join("x"), b"").unwrap();
    assert_ne!(DataSource::new(None)?.destpath(), ds.destpath());
    drop(ds);
    assert!(!directory.exists());
    assert_eq!(DataSource::new(Some("."))?.destpath(), files.0.to_str().unwrap());
    Ok(())
}

/// One test, because the current directory is for the whole process.
#[test]
fn data_sources() -> Result<()> {
    golden_cases();
    unsupported_things()?;
    dropped_files()?;
    repositories_and_directories()
}
