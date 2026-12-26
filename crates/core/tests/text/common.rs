//! What `tools/golden/textio.py` has for the recorded calls: sources, converters and results.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

use flate2::Compression;
use flate2::write::GzEncoder;
use num_bigint::BigInt;
use rustynumpy_core::create::{IntoArray, Nested, array};
use rustynumpy_core::io::text::{
    Converter, FieldText, Line, Lines, Text, TextChunk, TextData, TextSource,
};
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{Error, ErrorKind, NdArray, Result, Scalar, pytext};
use rustynumpy_testkit::{Arg, Value};

/// A directory for one test, deleted at its end.
pub struct Work(PathBuf);

impl Work {
    pub fn new() -> Work {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("text-{}-{n}", std::process::id());
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::create_dir_all(&path).unwrap();
        Work(path)
    }
    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    /// The path of a file with this content.
    pub fn file(&self, name: &str, data: &[u8]) -> PathBuf {
        let path = self.path(name);
        std::fs::write(&path, data).unwrap();
        path
    }
    /// The path of a compressed file.
    pub fn gz_file(&self, name: &str, data: &[u8]) -> PathBuf {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).unwrap();
        self.file(name, &encoder.finish().unwrap())
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An item of a list of lines.
pub enum Item {
    Str(Vec<u32>),
    Bytes(Vec<u8>),
}

impl Item {
    fn new(value: Value) -> Item {
        match value {
            Value::Str(s) => Item::Str(s),
            Value::Bytes(s) => Item::Bytes(s),
            other => panic!("not a line: {}", other.type_name()),
        }
    }
}

impl Line for Item {
    fn as_chunk(&self) -> TextChunk<'_> {
        match self {
            Item::Str(s) => TextChunk::Ucs4(s),
            Item::Bytes(s) => TextChunk::Bytes(s),
        }
    }
}

/// An object whose `read` returns these pieces.
pub struct Chunks(std::vec::IntoIter<Item>, Option<Item>);

impl TextSource for Chunks {
    fn next_line(&mut self) -> Result<Option<TextChunk<'_>>> {
        panic!("this source has no lines")
    }
    fn next_chunk(&mut self) -> Result<Option<TextChunk<'_>>> {
        self.1 = self.0.next();
        Ok(self.1.as_ref().map(Line::as_chunk).filter(|chunk| !chunk.is_empty()))
    }
}

/// The first argument of the recorded calls.
pub enum Source {
    Str(String),
    Bytes(Vec<u8>),
    Lines(Vec<Item>),
    Gen(Vec<Item>),
    Chunks(Vec<Item>),
    Path(LocalFile),
}

/// A file in the current directory, so that messages have the same name for it as NumPy's.
/// Only one at a time.
pub struct LocalFile {
    name: &'static str,
    _lock: MutexGuard<'static, Work>,
}

impl LocalFile {
    fn new(name: &'static str, write: impl FnOnce(&Work)) -> LocalFile {
        static DIRECTORY: LazyLock<Mutex<Work>> = LazyLock::new(|| {
            let work = Work::new();
            // Nothing else in these tests has a relative path.
            std::env::set_current_dir(&work.0).unwrap();
            Mutex::new(work)
        });
        let lock = DIRECTORY.lock().unwrap_or_else(PoisonError::into_inner);
        write(&lock);
        LocalFile { name, _lock: lock }
    }
}

impl Source {
    pub fn new(arg: Arg) -> Source {
        let [kind, content] = <[Arg; 2]>::try_from(arg.items()).ok().unwrap();
        let items = |arg: Arg| arg.items().into_iter().map(|x| Item::new(x.value())).collect();
        match kind.str().as_str() {
            "str" => Source::Str(content.str()),
            "bytes" => Source::Bytes(content.bytes()),
            "lines" => Source::Lines(items(content)),
            "gen" => Source::Gen(items(content)),
            "chunks" => Source::Chunks(items(content)),
            "path" => Source::Path(LocalFile::new("data.txt", |work| {
                work.file("data.txt", &content.bytes());
            })),
            "gz" => Source::Path(LocalFile::new("data.txt.gz", |work| {
                work.gz_file("data.txt.gz", &content.bytes());
            })),
            other => panic!("unknown source {other}"),
        }
    }

    /// Call one of three functions: for paths, for streams of bytes, and for sources.
    pub fn read<T>(
        self,
        with_path: impl FnOnce(&Path) -> Result<T>,
        from_bytes: impl FnOnce(&[u8]) -> Result<T>,
        source: impl FnOnce(&mut dyn TextSource) -> Result<T>,
    ) -> Result<T> {
        match self {
            Source::Path(file) => with_path(Path::new(file.name)),
            Source::Bytes(bytes) => from_bytes(&bytes),
            Source::Str(text) => source(&mut Text::new(&text)),
            Source::Lines(items) => source(&mut Lines::list(&items)),
            Source::Gen(items) => source(&mut Lines::new(items)),
            Source::Chunks(items) => source(&mut Chunks(items.into_iter(), None)),
        }
    }
}

/// Python's `bytes(s)`.
fn py_bytes(s: FieldText) -> Result<Nested> {
    match s {
        FieldText::Str(_) => Err(Error::type_("string argument without an encoding")),
        bytes => Converter::BYTES.call(bytes),
    }
}

/// Python's `str(s)`.
fn py_str(s: FieldText) -> Result<Nested> {
    match s {
        FieldText::Bytes(s) => Ok(pytext::repr_bytes(s).into_nested()),
        text => Converter::STR.call(text),
    }
}

fn int(v: i64) -> Nested {
    PyInt::from(v).into_nested()
}

fn hex(s: FieldText) -> Result<Nested> {
    let error =
        |text: String| Error::value(format!("invalid literal for int() with base 16: {text}"));
    let value = pytext::int_from_str(&s.code_points(), 16).map_err(|e| match s {
        FieldText::Str(_) => e,
        FieldText::Bytes(s) => error(pytext::repr_bytes(s)),
    })?;
    Ok(PyInt::from(value).into_nested())
}

/// `CONVERTERS[name]`
pub fn converter(name: &str) -> Converter {
    let text = |s: FieldText| match s {
        FieldText::Str(_) => s.to_text(),
        FieldText::Bytes(s) => s.iter().map(|&c| char::from(c)).collect(),
    };
    match name {
        "int" => Converter::INT,
        "float" => Converter::FLOAT,
        "complex" => Converter::COMPLEX,
        "str" => Converter::from_field(py_str),
        "bytes" => Converter::from_field(py_bytes),
        "upper" => Converter::from_field(|s| match s {
            FieldText::Str(_) => Ok(s.to_text().to_uppercase().into_nested()),
            FieldText::Bytes(s) => Converter::BYTES.call(FieldText::Bytes(&s.to_ascii_uppercase())),
        }),
        "len" => Converter::from_field(|s| Ok(int(s.code_points().len() as i64))),
        "minus1" => Converter::from_field(|_| Ok(int(-1))),
        "half" => Converter::new(|_| Ok(0.5)),
        "none" => Converter::new(|_| Ok(ObjectRef::NONE)),
        "true" => Converter::new(|_| Ok(true)),
        "abc" => Converter::new(|_| Ok("abc")),
        "bytes_abc" => Converter::new(|_| Ok(c"abc")),
        "empty" => Converter::new(|_| Ok("")),
        "list" => Converter::new(|_| Ok(Nested::List(vec![int(1), int(2)]))),
        "tuple" => Converter::new(|_| Ok(Nested::Tuple(vec![int(1), 2.5.into_nested()]))),
        "array" => Converter::new(|_| array(vec![1_i64, 2])),
        "array0" => Converter::new(|_| array(3_i64)),
        "hex" => Converter::from_field(hex),
        "or999" => Converter::from_field(|s| {
            if s.code_points().is_empty() { Ok(int(-999)) } else { Converter::INT.call(s) }
        }),
        "skip1" => Converter::from_field(|s| {
            Converter::FLOAT.call(match s {
                FieldText::Str(s) => FieldText::Str(s.get(1..).unwrap_or(&[])),
                FieldText::Bytes(s) => FieldText::Bytes(s.get(1..).unwrap_or(&[])),
            })
        }),
        "percent" => Converter::from_field(move |s| {
            let text = text(s);
            let number: Vec<u32> =
                text.trim().trim_end_matches('%').chars().map(u32::from).collect();
            Ok((pytext::float_from_str(&number)? / 100.0).into_nested())
        }),
        "is_bytes" => Converter::from_field(|s| Ok(matches!(s, FieldText::Bytes(_)).into_nested())),
        "value_error" => Converter::new(|_| Err::<f64, _>(Error::value("no value"))),
        "type_error" => Converter::new(|_| Err::<f64, _>(Error::type_("no type"))),
        "key_error" => Converter::new(|_| Err::<f64, _>(Error::new(ErrorKind::Key, "'no key'"))),
        "no_x" => Converter::from_field(move |s| {
            if text(s).contains('x') { Err(Error::value("there is an x")) } else { Ok(int(5)) }
        }),
        "big" => Converter::new(|_| Ok(PyInt::from(BigInt::from(1) << 70))),
        other => panic!("unknown converter {other}"),
    }
}

/// A Python value for functions that take any.
pub fn nested(value: Value) -> Nested {
    let list = |items: Vec<Value>| items.into_iter().map(nested).collect();
    let python = |v: Scalar| Nested::Values(NdArray::from_scalar(&v));
    match value {
        Value::None => ObjectRef::NONE.into_nested(),
        Value::Bool(v) => python(Scalar::Bool(v)),
        Value::Int(v) => PyInt::from(v).into_nested(),
        Value::Float(v) => python(Scalar::F64(v)),
        Value::Complex(v) => python(Scalar::C128(v)),
        Value::Str(v) => python(Scalar::Str(v)),
        Value::Bytes(v) => python(Scalar::Bytes(v)),
        Value::Array(a) => Nested::Array(a),
        Value::NpScalar(a) => Nested::Scalars(a),
        Value::List(items) => Nested::List(list(items)),
        Value::Tuple(items) => Nested::Tuple(list(items)),
        other => panic!("no value: {}", other.type_name()),
    }
}

/// The Python value that a converter returned.
pub fn python(value: Nested) -> Value {
    let list = |items: Vec<Nested>| items.into_iter().map(python).collect();
    match value {
        Nested::List(items) => Value::List(list(items)),
        Nested::Tuple(items) => Value::Tuple(list(items)),
        Nested::Array(a) => Value::Array(a),
        Nested::Int(v) => Value::Int(v.to_bigint()),
        Nested::Values(a) => match a.to_scalar().unwrap() {
            Scalar::Bool(v) => Value::Bool(v),
            Scalar::I64(v) => Value::from(v),
            Scalar::F64(v) => Value::Float(v),
            Scalar::C128(v) => Value::Complex(v),
            Scalar::Str(v) => Value::Str(v),
            Scalar::Bytes(v) => Value::Bytes(v),
            other => panic!("not a Python value: {other:?}"),
        },
        Nested::Scalars(a) => match a.to_scalar() {
            Ok(Scalar::Object(o)) if o.as_raw().is_null() => Value::None,
            _ => Value::NpScalar(a),
        },
    }
}

pub fn data(data: TextData) -> Value {
    match data {
        TextData::Array(a) => Value::Array(a),
        TextData::Fields(fields) => Value::List(fields.into_iter().map(Value::Array).collect()),
    }
}

/// The error and its causes as pairs of type and message.
pub fn causes(error: &Error) -> Value {
    let chain = std::iter::successors(Some(error), |e| e.cause());
    let pair = |e: &Error| {
        let name = rustynumpy_testkit::adapt::error_name(e);
        Value::Tuple(vec![Value::str(name), Value::str(&e.message())])
    };
    Value::List(chain.map(pair).collect())
}
