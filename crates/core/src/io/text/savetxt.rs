//! `np.savetxt` (`lib/_npyio_impl.py`).

use std::fs::File;
use std::io::Write;
use std::path::Path;

use super::encoding::{Encoder, Encoding};
use super::source::path_str;
use crate::array::{NdArray, atleast_2d};
use crate::create::{IntoArray, array};
use crate::error::{Error, Result};
use crate::io::npy::{DataFile, DataSource, from_io, os_error, refuse_directory};
use crate::scalar::Scalar;
use crate::strings::fixed::percent::format_values;
use crate::{bail, err, pytext};

/// The `fmt` of [`savetxt_with`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum SaveFormat {
    /// A format with one `%` for all columns, or with as many as there are columns (twice as many
    /// for complex numbers), which then is the whole line.
    Line(String),
    /// A format for each column.
    Columns(Vec<String>),
}

impl From<&str> for SaveFormat {
    fn from(fmt: &str) -> SaveFormat {
        SaveFormat::Line(fmt.to_owned())
    }
}
impl From<String> for SaveFormat {
    fn from(fmt: String) -> SaveFormat {
        SaveFormat::Line(fmt)
    }
}
impl From<&[&str]> for SaveFormat {
    fn from(fmt: &[&str]) -> SaveFormat {
        SaveFormat::Columns(fmt.iter().map(|&s| s.to_owned()).collect())
    }
}
impl<const N: usize> From<[&str; N]> for SaveFormat {
    fn from(fmt: [&str; N]) -> SaveFormat {
        fmt[..].into()
    }
}
impl From<Vec<String>> for SaveFormat {
    fn from(fmt: Vec<String>) -> SaveFormat {
        SaveFormat::Columns(fmt)
    }
}

/// Options of [`savetxt_with`]. The defaults are those of `np.savetxt`.
#[derive(Clone, Debug)]
pub struct SavetxtOpts {
    /// Formats of Python's `%` operator.
    pub fmt: SaveFormat,
    pub delimiter: String,
    pub newline: String,
    pub header: String,
    pub footer: String,
    /// Put in front of each line of the header and the footer.
    pub comments: String,
    /// By default UTF-8 for files and Latin-1 for streams.
    pub encoding: Option<String>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for SavetxtOpts {
    fn default() -> SavetxtOpts {
        SavetxtOpts {
            fmt: "%.18e".into(),
            delimiter: " ".to_owned(),
            newline: "\n".to_owned(),
            header: String::new(),
            footer: String::new(),
            comments: "# ".to_owned(),
            encoding: None,
            __more: (),
        }
    }
}

/// `np.savetxt(path, x)`: write an array with one or two dimensions to a text file, one line per
/// row. Files with the extension `.gz` are compressed.
pub fn savetxt(path: impl AsRef<Path>, x: impl IntoArray) -> Result<()> {
    savetxt_with(path, x, &SavetxtOpts::default())
}

/// [`savetxt`] with options.
pub fn savetxt_with(path: impl AsRef<Path>, x: impl IntoArray, opts: &SavetxtOpts) -> Result<()> {
    let path = path_str(path.as_ref())?;
    // A `DataSource` only finds files that exist.
    let create = |path: &Path| {
        let file = File::create(path).map_err(|e| os_error(&e, Some(path)))?;
        refuse_directory(&file, path)
    };
    create(Path::new(path))?;
    let file = DataSource::new(Some("."))?.open(path, "wt")?;
    let encoding = opts.encoding.as_deref().unwrap_or("utf-8").parse()?;
    let mut out = FileWriter { file, encoder: Encoder::new(encoding), bytes: Vec::new() };
    let result = write_table(&mut out, x, opts);
    // What was written before an error stays in the file.
    let closed = out.close();
    result.and(closed)
}

/// [`savetxt_with`] for a stream of bytes. Every line is encoded on its own.
///
/// ```
/// use rustynumpy_core::io::text::{SavetxtOpts, savetxt_to};
///
/// let opts = SavetxtOpts { fmt: "%d".into(), delimiter: ",".into(), ..Default::default() };
/// let mut out = Vec::new();
/// savetxt_to(&mut out, vec![vec![1, 2], vec![3, 4]], &opts)?;
/// assert_eq!(out, b"1,2\n3,4\n");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn savetxt_to(stream: impl Write, x: impl IntoArray, opts: &SavetxtOpts) -> Result<()> {
    let encoding = opts.encoding.as_deref().unwrap_or("latin1").to_owned();
    write_table(&mut StreamWriter { stream, encoding }, x, opts)
}

/// [`savetxt_with`] to a string, like NumPy with a `StringIO`.
pub fn savetxt_to_string(x: impl IntoArray, opts: &SavetxtOpts) -> Result<String> {
    let mut codes: Vec<u32> = Vec::new();
    write_table(&mut |text: &[u32]| write_codes(&mut codes, text), x, opts)?;
    into_string(&codes)
}

fn write_codes(out: &mut Vec<u32>, text: &[u32]) -> Result<()> {
    out.extend_from_slice(text);
    Ok(())
}

/// Code points as a string; surrogates are an error.
pub(super) fn into_string(codes: &[u32]) -> Result<String> {
    codes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            char::from_u32(c).ok_or_else(|| {
                Error::unicode_encode("utf-8", codes, i, i + 1, "surrogates not allowed")
            })
        })
        .collect()
}

trait Writer {
    fn write(&mut self, text: &[u32]) -> Result<()>;
}

impl<F: FnMut(&[u32]) -> Result<()>> Writer for F {
    fn write(&mut self, text: &[u32]) -> Result<()> {
        self(text)
    }
}

/// `WriteWrap` for binary files.
struct StreamWriter<W> {
    stream: W,
    encoding: String,
}

impl<W: Write> Writer for StreamWriter<W> {
    fn write(&mut self, text: &[u32]) -> Result<()> {
        let encoding: Encoding = self.encoding.parse()?;
        let mut bytes = Vec::with_capacity(text.len());
        // As in NumPy, there is a mark in front of every line of UTF-16.
        Encoder::new(encoding).encode(text, &mut bytes)?;
        self.stream.write_all(&bytes).map_err(from_io)
    }
}

/// A file that Python would open in text mode.
struct FileWriter {
    file: DataFile,
    encoder: Encoder,
    bytes: Vec<u8>,
}

impl FileWriter {
    fn flush(&mut self) -> Result<()> {
        let result = self.file.write_all(&self.bytes).map_err(from_io);
        self.bytes.clear();
        result
    }

    fn close(mut self) -> Result<()> {
        self.flush()?;
        self.file.close()
    }
}

impl Writer for FileWriter {
    fn write(&mut self, text: &[u32]) -> Result<()> {
        self.encoder.encode(text, &mut self.bytes)?;
        if self.bytes.len() >= 1 << 16 { self.flush() } else { Ok(()) }
    }
}

fn code_points(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).collect()
}

/// The values that go into a row.
enum Table {
    /// Of an array with two dimensions.
    Rows(NdArray),
    /// Real and imaginary parts.
    Complex(NdArray, NdArray),
    /// The fields of an array with one dimension.
    Fields(Vec<NdArray>),
}

fn write_table(out: &mut impl Writer, x: impl IntoArray, opts: &SavetxtOpts) -> Result<()> {
    let mut x = array(x)?;
    if x.ndim() == 0 || x.ndim() > 2 {
        bail!(Value, "Expected 1D or 2D array, got {}D array instead", x.ndim());
    }
    let is_complex = x.dtype().num().is_complex();
    let names: Option<Vec<String>> =
        x.dtype().names().map(|names| names.map(str::to_owned).collect());
    let num_rows = x.shape()[0];
    let (num_columns, table) = match names {
        Some(names) if x.ndim() == 1 => {
            let fields = names.iter().map(|name| x.field_view(name)).collect::<Result<Vec<_>>>()?;
            (fields.len(), Table::Fields(fields))
        }
        _ => {
            if x.ndim() == 1 {
                x = atleast_2d(&x).t();
            }
            let count = x.shape()[1];
            (
                count,
                if is_complex {
                    Table::Complex(x.real()?, x.imag()?)
                } else {
                    Table::Rows(x.clone())
                },
            )
        }
    };

    let format = line_format(opts, num_columns, is_complex)?;
    let codes = code_points(&format);
    let newline = code_points(&opts.newline);
    write_comment(out, &opts.header, opts)?;
    let mut values = Vec::with_capacity(num_columns);
    for row in 0..num_rows {
        values.clear();
        let cells = row * num_columns..(row + 1) * num_columns;
        let line = match &table {
            Table::Complex(re, im) => {
                for i in cells {
                    values.push(re.view_element(i).to_scalar()?);
                    values.push(im.view_element(i).to_scalar()?);
                }
                without_plus_minus(format_values(&codes, &values)?, &newline)
            }
            Table::Rows(_) | Table::Fields(_) => {
                match &table {
                    Table::Fields(fields) => {
                        for field in fields {
                            values.push(field_value(field, row)?);
                        }
                    }
                    Table::Rows(x) | Table::Complex(x, _) => {
                        for i in cells {
                            values.push(x.view_element(i).to_scalar()?);
                        }
                    }
                }
                let mut line = format_values(&codes, &values).map_err(|e| {
                    if !e.is_type_error() {
                        return e;
                    }
                    err!(
                        Type,
                        "Mismatch between array dtype ('{}') and format specifier ('{format}')",
                        x.dtype()
                    )
                    .with_cause(e)
                })?;
                line.extend_from_slice(&newline);
                line
            }
        };
        out.write(&line)?;
    }
    write_comment(out, &opts.footer, opts)
}

/// Field of a row, which may be an array.
fn field_value(field: &NdArray, row: usize) -> Result<Scalar> {
    if field.ndim() == 1 {
        return field.view_element(row).to_scalar();
    }
    // How `format_values` takes arrays.
    let item = field.view_layout(
        row as isize * field.strides()[0],
        field.shape()[1..].into(),
        field.strides()[1..].into(),
    )?;
    Ok(Scalar::Void(Box::new(item)))
}

/// `(line + newline).replace('+-', '-')`
fn without_plus_minus(mut line: Vec<u32>, newline: &[u32]) -> Vec<u32> {
    line.extend_from_slice(newline);
    let mut out = Vec::with_capacity(line.len());
    let mut rest = &line[..];
    while let [first, tail @ ..] = rest {
        rest = tail;
        if !(*first == '+' as u32 && tail.first() == Some(&('-' as u32))) {
            out.push(*first);
        } else {
            out.push('-' as u32);
            rest = &tail[1..];
        }
    }
    out
}

/// The header or the footer.
fn write_comment(out: &mut impl Writer, text: &str, opts: &SavetxtOpts) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    let comments = &opts.comments;
    let text = text.replace('\n', &format!("\n{comments}"));
    out.write(&code_points(&format!("{comments}{text}{}", opts.newline)))
}

/// The format of a whole line.
fn line_format(opts: &SavetxtOpts, num_columns: usize, is_complex: bool) -> Result<String> {
    let one = match &opts.fmt {
        SaveFormat::Columns(formats) => {
            if formats.len() != num_columns {
                let shown: Vec<String> =
                    formats.iter().map(|f| pytext::repr_str(&code_points(f))).collect();
                bail!(Attribute, "fmt has wrong shape.  [{}]", shown.join(", "));
            }
            return Ok(formats.join(&opts.delimiter));
        }
        SaveFormat::Line(fmt) => fmt,
    };
    let wanted = num_columns.saturating_mul(1 + is_complex as usize);
    match one.matches('%').count() {
        1 => {
            let column = if is_complex { format!(" ({one}+{one}j)") } else { one.clone() };
            Ok(vec![column; num_columns].join(&opts.delimiter))
        }
        n if n == wanted => Ok(one.clone()),
        _ => bail!(Value, "fmt has wrong number of % formats:  {one}"),
    }
}
