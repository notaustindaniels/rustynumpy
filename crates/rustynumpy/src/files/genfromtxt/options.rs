//! The options of `np.genfromtxt`.

use crate::args::options::options;
use crate::args::{Integer, IntoAxes, Strings};
use crate::files::loadtxt::{Converted, Converter};
use crate::files::names::{DELETED, NameCase};
use crate::{Array, Value};

options! {
    /// Options of [`np::genfromtxt`](crate::genfromtxt). The dtype can also be given directly.
    GenFromTxt from dtype {
        /// `dtype=`: what the numbers are, by default `np::float64`. With a dtype that has fields,
        /// each row becomes one element.
        dtype: dtype;
        /// `dtype=None`: whether to find out for each column what it contains: `bool`, integers,
        /// floats, complex numbers or strings.
        auto_dtype: flag;
        /// `comments=`: what starts a comment, which lasts until the end of the line. `()` if
        /// there are none.
        comments: into(Strings) = Strings::from("#");
        /// `delimiter=`: the text between the columns, or the width of all columns, or a list with
        /// the width of each. By default any number of spaces and tabs.
        delimiter: into(Delimiter) = Delimiter::Whitespace;
        /// `skip_header=`: how many lines to skip at the start.
        skip_header: integer = 0;
        /// `skip_footer=`: how many lines to skip at the end.
        skip_footer: integer = 0;
        /// `missing_values=`: texts that stand for missing values, like `"N/A"` or `"N/A,?"` for
        /// all columns, or a list with one for each column. An empty text always does.
        missing_values: into(Strings) = Strings::default();
        /// Texts for single columns.
        column_missing: hidden(Vec<(Column, String)>);
        /// `filling_values=`: what missing values become. One value for all columns, or an array
        /// with one for each.
        filling_values: hidden(Option<Array>);
        /// Values for single columns.
        column_filling: hidden(Vec<(Column, Array)>);
        /// The functions that convert columns.
        converters: hidden(Vec<(Column, Converter)>);
        /// `usecols=`: the columns to read, by their numbers or names. The first one is 0, and -1
        /// is the last one.
        usecols: into(UseCols) = UseCols(Vec::new());
        /// `names=`: the names of the fields, like `"x,y"` or `["x", "y"]`. `true` if they are in
        /// the first line after those that `skip_header` skips, which may be a comment.
        names: into(Names) = Names::None;
        /// `excludelist=`: names that get an underscore, in addition to `return`, `file` and
        /// `print`.
        excludelist: into(Strings) = Strings::default();
        /// `deletechars=`: characters to remove from names. The default is all that Python does not
        /// allow in names.
        deletechars: into(String) = DELETED.to_owned();
        /// `replace_space=`: what replaces spaces in names.
        replace_space: into(String) = "_".to_owned();
        /// `autostrip=`: whether to remove spaces around the values.
        autostrip: flag;
        /// `case_sensitive=`: whether names keep their capital letters. `false` stands for
        /// [`NameCase::Upper`].
        case_sensitive: into(NameCase) = NameCase::Keep;
        /// `defaultfmt=`: what fields without a name are called.
        defaultfmt: into(String) = "f%i".to_owned();
        /// `loose=`: whether a value that cannot be converted is a missing one. Otherwise it is an
        /// error.
        loose: value(bool) = true;
        /// `invalid_raise=`: whether a line with another number of columns is an error. Otherwise
        /// it is left out, with a warning.
        invalid_raise: value(bool) = true;
        /// `max_rows=`: how many rows to read at most.
        max_rows: some_integer;
        /// `encoding=`: `"utf-8"`, which is the default, or `"latin1"`.
        encoding: some_into(String);
        /// `ndmin=`: the smallest number of dimensions of the result, from 0 to 2.
        ndmin: integer = 0;
    }
}

impl GenFromTxt {
    /// `filling_values=`: what missing values become. One value for all columns, or an array with
    /// one for each.
    pub fn filling_values(self, values: impl Value) -> GenFromTxt {
        GenFromTxt {
            filling_values: Some(values.value().into_view().into_owned()),
            ..self
        }
    }

    /// `filling_values={column: value}`: what the missing values of a column become. Can be used
    /// for several columns, by their numbers or names.
    pub fn filling_value(mut self, column: impl Into<Column>, value: impl Value) -> GenFromTxt {
        let value = value.value().into_view().into_owned();
        self.column_filling.push((column.into(), value));
        self
    }

    /// `missing_values={column: text}`: a text that stands for a missing value in a column. Can be
    /// used several times.
    pub fn missing_value(
        mut self,
        column: impl Into<Column>,
        text: impl Into<String>,
    ) -> GenFromTxt {
        self.column_missing.push((column.into(), text.into()));
        self
    }

    /// `converters={column: f}`: converts the text of a column with a function, which returns a
    /// number, a string, or a `Result` with one of these. Can be used for several columns, by their
    /// numbers or names.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let percent = |text: &str| text.trim_end_matches('%').parse::<f64>().map(|x| x / 100.0);
    /// let options = np::GenFromTxt::new().converter(1, percent);
    /// assert_eq!(np::genfromtxt(b"1 50%\n2 25%", options)?, [[1.0, 0.5], [2.0, 0.25]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn converter<V: Converted>(
        mut self,
        column: impl Into<Column>,
        f: impl Fn(&str) -> V + Send + Sync + 'static,
    ) -> GenFromTxt {
        self.converters.push((column.into(), Converter::new(f)));
        self
    }
}

/// A column of a table: its number, or the name of the field.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Column {
    /// The first one is 0, and -1 is the last one.
    Number(isize),
    /// The name of a field.
    Name(String),
}

impl<I: Integer> From<I> for Column {
    fn from(number: I) -> Column {
        Column::Number(number.to_isize())
    }
}

impl From<&str> for Column {
    fn from(name: &str) -> Column {
        Column::Name(name.to_owned())
    }
}

/// The columns that [`np::genfromtxt`](crate::genfromtxt) reads: numbers like `[0, -1]`, or names
/// like `"x,y"` and `["x", "y"]`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UseCols(pub(super) Vec<Column>);

impl<A: IntoAxes> From<A> for UseCols {
    fn from(columns: A) -> UseCols {
        let columns = columns.into_axes();
        let numbers = columns.list().unwrap_or_default().iter();
        UseCols(numbers.copied().map(Column::Number).collect())
    }
}

impl From<&str> for UseCols {
    fn from(names: &str) -> UseCols {
        UseCols(names.split(',').map(|name| name.trim().into()).collect())
    }
}

impl From<&[&str]> for UseCols {
    fn from(names: &[&str]) -> UseCols {
        UseCols(names.iter().copied().map(Column::from).collect())
    }
}

impl<const N: usize> From<[&str; N]> for UseCols {
    fn from(names: [&str; N]) -> UseCols {
        UseCols::from(&names[..])
    }
}

/// Where the columns of a line end, for [`np::genfromtxt`](crate::genfromtxt): a text like `","`,
/// one width for all columns, or a list of widths.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Delimiter {
    /// Any number of spaces and tabs is between them.
    #[default]
    Whitespace,
    /// This text is between them.
    Text(String),
    /// Each has the same number of characters.
    Width(usize),
    /// Each has its own number of characters.
    Widths(Vec<usize>),
}

impl From<&str> for Delimiter {
    fn from(text: &str) -> Delimiter {
        match text {
            "" => Delimiter::Whitespace,
            _ => Delimiter::Text(text.to_owned()),
        }
    }
}

impl From<char> for Delimiter {
    fn from(char: char) -> Delimiter {
        Delimiter::Text(char.to_string())
    }
}

impl From<()> for Delimiter {
    fn from((): ()) -> Delimiter {
        Delimiter::Whitespace
    }
}

fn width(width: isize) -> usize {
    usize::try_from(width).unwrap_or(0)
}

impl<I: Integer> From<I> for Delimiter {
    fn from(size: I) -> Delimiter {
        match width(size.to_isize()) {
            0 => Delimiter::Whitespace,
            size => Delimiter::Width(size),
        }
    }
}

impl<I: Integer> From<&[I]> for Delimiter {
    fn from(sizes: &[I]) -> Delimiter {
        let sizes = sizes.iter().map(|size| width(size.to_isize()));
        Delimiter::Widths(sizes.collect())
    }
}

impl<I: Integer> From<&Vec<I>> for Delimiter {
    fn from(sizes: &Vec<I>) -> Delimiter {
        Delimiter::from(&sizes[..])
    }
}

impl<I: Integer, const N: usize> From<[I; N]> for Delimiter {
    fn from(sizes: [I; N]) -> Delimiter {
        Delimiter::from(&sizes[..])
    }
}

/// The names of the fields for [`np::genfromtxt`](crate::genfromtxt): `true` if they are in the
/// first line, or strings like `"x,y"` and `["x", "y"]`.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Names {
    /// Without names.
    #[default]
    None,
    /// They are in the first line.
    FirstLine,
    /// These.
    These(Strings),
}

impl From<bool> for Names {
    fn from(are_in_first_line: bool) -> Names {
        match are_in_first_line {
            true => Names::FirstLine,
            false => Names::None,
        }
    }
}

impl<S: Into<Strings>> From<S> for Names {
    fn from(names: S) -> Names {
        let names = names.into();
        match names.as_slice() {
            [] => Names::None,
            _ => Names::These(names),
        }
    }
}
