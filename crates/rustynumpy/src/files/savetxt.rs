//! `np.savetxt`

use super::encoding::Encoding;
use crate::args::options::options;
use crate::args::{Strings, StringsKind, io_error};
use crate::error::Result;
use crate::strings::format_rows;
use crate::{ArrayLike, ArrayView, Kind, Target};
use rustynumpy_core::format::pyrepr::repr_str;
use rustynumpy_core::{self as engine, Error, ErrorKind};
use std::io::Write;

options! {
    /// Options of [`np::savetxt`](crate::savetxt). The format can also be given directly.
    SaveTxt from value(fmt: &str) {
        /// `fmt=`: how the numbers are written. One format like `"%.3f"` for all columns, a list
        /// with one for each, or one string with all of them and the text between them.
        fmt: into(Strings) = Strings::from("%.18e");
        /// `delimiter=`: the text between the columns.
        delimiter: into(String) = " ".to_owned();
        /// `newline=`: the text at the end of each row.
        newline: into(String) = "\n".to_owned();
        /// `header=`: text for the start of the file, as a comment.
        header: into(String) = String::new();
        /// `footer=`: text for the end of the file, as a comment.
        footer: into(String) = String::new();
        /// `comments=`: what comes before each line of the header and the footer.
        comments: into(String) = "# ".to_owned();
        /// `encoding=`: `"utf-8"`, which is the default, or `"latin1"`.
        encoding: some_into(String);
    }
}

/// One format for each column.
impl<const N: usize> From<[&str; N]> for SaveTxt {
    fn from(fmt: [&str; N]) -> SaveTxt {
        SaveTxt::new().fmt(fmt)
    }
}

/// `np.savetxt(fname, X, fmt, delimiter, ...)`: writes an array with one or two dimensions as
/// text.
///
/// ```
/// # use rustynumpy as np;
/// use np::SaveTxt;
/// let table = np::array([[1.0, 0.5], [2.0, 0.25]]);
/// let mut text = Vec::new();
/// np::savetxt(&mut text, &table, "%.2f")?;
/// assert_eq!(text, b"1.00 0.50\n2.00 0.25\n");
///
/// let mut text = Vec::new();
/// let csv = SaveTxt::new().fmt(["%d", "%.2f"]).delimiter(",").header("id,share").comments("");
/// np::savetxt(&mut text, &table, csv)?;
/// assert_eq!(text, b"id,share\n1,0.50\n2,0.25\n");
/// # Ok::<(), np::Error>(())
/// ```
///
/// The first argument is the path of a file, or another [`Target`]. An array with one dimension
/// is written as a column, and a structured array with a column for each of its fields.
/// [`np::loadtxt`](crate::loadtxt) reads the file again; for that, the default format writes
/// enough digits for every number.
///
/// The formats are those of Python, with `d i u x x o e E f F g G s`.
///
/// # Errors
/// If the array has more dimensions, the format does not fit, or the file cannot be written.
#[track_caller]
pub fn savetxt(fname: impl Target, x: impl ArrayLike, options: impl Into<SaveTxt>) -> Result<()> {
    let options = options.into();
    let table = x.asarray();
    Ok(fname.write_with("", |out| write(out, &table, &options))?)
}

fn write(out: &mut dyn Write, table: &ArrayView<'_>, options: &SaveTxt) -> engine::Result<()> {
    let encoding = Encoding::new(options.encoding.as_deref())?;
    let dtype = table.dtype();
    let columns = match (table.ndim(), dtype.names()) {
        (1, Some(names)) => names
            .iter()
            .map(|name| table.field(name))
            .collect::<Result<Vec<_>>>()?,
        (1, None) => vec![table.clone()],
        // The columns of a structured array with two dimensions are written like tuples.
        (2, _) => table.t().rows()?.collect(),
        (ndim, _) => {
            return Err(Error::value(format!(
                "Expected 1D or 2D array, got {ndim}D array instead"
            )));
        }
    };
    let is_complex = dtype.kind() == Kind::Complex;
    let format = full_format(options, columns.len(), is_complex)?;
    let columns = match is_complex {
        true => {
            let mut parts = Vec::with_capacity(2 * columns.len());
            for column in &columns {
                parts.extend([column.real()?, column.imag()?]);
            }
            parts
        }
        false => columns,
    };
    let mismatch = || {
        Error::type_(format!(
            "Mismatch between array dtype ('{dtype}') and format specifier ('{format}')"
        ))
    };

    let comment = |text: &str| {
        let comments = &options.comments;
        let text = text.replace('\n', &format!("\n{comments}"));
        format!("{comments}{text}{}", options.newline)
    };
    let mut put = |text: &str| -> engine::Result<()> {
        out.write_all(&encoding.encode(text)?).map_err(io_error)
    };
    if !options.header.is_empty() {
        put(&comment(&options.header))?;
    }
    let rows = table.shape()[0];
    /// How many rows are held as text at the same time.
    const CHUNK: usize = 1 << 12;
    for start in (0..rows).step_by(CHUNK) {
        let end = rows.min(start + CHUNK);
        let part = columns.iter().map(|column| column.get(start..end));
        let lines = format_rows(&format, part.collect::<Result<_>>()?);
        let lines = lines.map_err(|error| match error.kind() {
            ErrorKind::Type => mismatch(),
            _ => error,
        })?;
        let mut text = String::new();
        for mut line in lines {
            line.push_str(&options.newline);
            if is_complex {
                line = line.replace("+-", "-");
            }
            text.push_str(&line);
        }
        put(&text)?;
    }
    if !options.footer.is_empty() {
        put(&comment(&options.footer))?;
    }
    Ok(())
}

/// The format of a whole row.
fn full_format(options: &SaveTxt, columns: usize, is_complex: bool) -> engine::Result<String> {
    let fmt = match &options.fmt.0 {
        StringsKind::One(fmt) => fmt,
        StringsKind::Many(formats) => {
            if formats.len() != columns {
                let list: Vec<String> = formats.iter().map(|text| repr_str(text)).collect();
                return Err(Error::new(
                    ErrorKind::Attribute,
                    format!("fmt has wrong shape.  [{}]", list.join(", ")),
                ));
            }
            return Ok(formats.join(&options.delimiter));
        }
    };
    let count = fmt.matches('%').count();
    if count == 1 {
        let fmt = match is_complex {
            true => format!(" ({fmt}+{fmt}j)"),
            false => fmt.clone(),
        };
        return Ok(vec![fmt; columns].join(&options.delimiter));
    }
    if count != columns * if is_complex { 2 } else { 1 } {
        return Err(Error::value(format!(
            "fmt has wrong number of % formats:  {fmt}"
        )));
    }
    Ok(fmt.clone())
}
