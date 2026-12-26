//! `np.genfromtxt` (`numpy/lib/_npyio_impl.py`, `numpy/lib/_iotools.py`)

mod columns;
mod options;

pub use options::*;

use crate::args::{Input, Operand, StringsKind};
use crate::dtype::dtype_of_fields;
use crate::error::Result;
use crate::files::encoding::Encoding;
use crate::files::loadtxt::{Converter, check_ndmin, with_ndmin};
use crate::files::names::Rules;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayView, DType, Field, Kind, Source, calls, float64};
use columns::*;
use rustynumpy_core::{self as engine, Error};

/// `np.genfromtxt(fname, dtype, comments, delimiter, ...)`: reads a table from text where values may
/// be missing.
///
/// ```
/// # use rustynumpy as np;
/// use np::GenFromTxt;
/// let csv = "id,height,name\n1,1.65,Ada\n2,,Grace\n";
///
/// // What is missing or no number becomes NaN.
/// let options = GenFromTxt::new().delimiter(",").skip_header(1).usecols([0, 1]);
/// let table = np::genfromtxt(csv.as_bytes(), options)?;
/// assert_eq!(table.get(0)?, [1.0, 1.65]);
/// assert!(table.get((1, 1))?.item::<f64>()?.is_nan());
///
/// // Names and dtypes from the file.
/// let options = GenFromTxt::new().delimiter(",").names(true).auto_dtype(true);
/// let people = np::genfromtxt(csv.as_bytes(), options.filling_value("height", -1.0))?;
/// assert_eq!(people.dtype(), np::dtype([("id", "i8"), ("height", "f8"), ("name", "U5")])?);
/// assert_eq!(people.field("height")?, [1.65, -1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The first argument is the path of a file, or another [`Source`]. A path can only be one of a file
/// that is not compressed. Text is UTF-8 if there is no `encoding`.
///
/// [`np::loadtxt`](crate::loadtxt) is faster, if nothing is missing.
///
/// # Errors
/// If the lines have different numbers of columns, or `loose` is `false` and something cannot be
/// converted.
#[track_caller]
pub fn genfromtxt(fname: impl Source, options: impl Into<GenFromTxt>) -> Result<Array> {
    let options = options.into();
    Ok(fname.read_with(|input| read(input, &options))?)
}

/// The lines with their ends, which are `\n`, `\r\n` or `\r`.
fn lines(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let end = match rest.find(['\n', '\r']) {
            None => rest.len(),
            Some(i) if rest[i..].starts_with("\r\n") => i + 2,
            Some(i) => i + 1,
        };
        let (line, after) = rest.split_at(end);
        rest = after;
        Some(line)
    })
}

impl GenFromTxt {
    /// `LineSplitter`
    fn split<'l>(&self, line: &'l str) -> Vec<&'l str> {
        const LINE_END: [char; 2] = ['\r', '\n'];
        let mut line = line;
        for comment in self.comments.as_slice() {
            line = line.split(&comment[..]).next().unwrap_or_default();
        }
        // The first `n` characters, and the rest.
        let cut = |text: &'l str, n: usize| {
            let end = text.char_indices().nth(n).map_or(text.len(), |(i, _)| i);
            text.split_at(end)
        };
        let mut values: Vec<&str> = match &self.delimiter {
            Delimiter::Whitespace => line.split_whitespace().collect(),
            Delimiter::Text(delimiter) => match line.trim_matches([' ', '\r', '\n']) {
                "" => Vec::new(),
                line => line.split(&delimiter[..]).collect(),
            },
            Delimiter::Width(width) => {
                let mut rest = line.trim_matches(LINE_END);
                let mut values = Vec::new();
                while !rest.is_empty() {
                    let (value, after) = cut(rest, *width);
                    values.push(value);
                    rest = after;
                }
                values
            }
            // Unlike the others, this does not ignore empty lines.
            Delimiter::Widths(_) if line.is_empty() => Vec::new(),
            Delimiter::Widths(widths) => {
                let mut rest = line.trim_matches(LINE_END);
                let values = widths.iter().map(|&width| {
                    let (value, after) = cut(rest, width);
                    rest = after;
                    value
                });
                values.collect()
            }
        };
        if self.autostrip {
            values.iter_mut().for_each(|value| *value = value.trim());
        }
        values
    }

    fn rules(&self) -> Rules<'_> {
        Rules {
            excluded: self.excludelist.as_slice(),
            deleted: &self.deletechars,
            case: self.case_sensitive,
            replace_space: &self.replace_space,
            default_format: &self.defaultfmt,
        }
    }
}

/// `easy_dtype`: gives the fields of a dtype other names.
fn with_names(dtype: &DType, names: Option<&[String]>, rules: &Rules<'_>) -> engine::Result<DType> {
    let mut fields = dtype.fields();
    match (names, dtype.names()) {
        (None, None) => return Ok(dtype.clone()),
        (Some(names), None) => {
            fields = rules
                .apply(names)?
                .into_iter()
                .map(|name| field(name, dtype.clone()))
                .collect();
            return dtype_of_fields(fields, false);
        }
        (Some(names), Some(_)) => {
            let mut names = names.to_vec();
            names.resize(fields.len(), String::new());
            set_names(&mut fields, rules.apply(&names)?);
        }
        (None, Some(names)) => {
            let are_numbered = names
                .iter()
                .enumerate()
                .all(|(i, name)| *name == format!("f{i}"));
            let names = match are_numbered && rules.default_format != "f%i" {
                true => rules.apply(&vec![""; names.len()])?,
                false => rules.apply(&names)?,
            };
            set_names(&mut fields, names);
        }
    }
    renamed(dtype, fields)
}

fn field(name: impl Into<String>, dtype: DType) -> Field {
    Field {
        name: name.into(),
        dtype,
        offset: 0,
        title: None,
    }
}

fn set_names(fields: &mut [Field], names: Vec<String>) {
    for (field, name) in fields.iter_mut().zip(names) {
        field.name = name;
    }
}

/// The same dtype, if the fields differ only in their names.
fn renamed(dtype: &DType, fields: Vec<Field>) -> engine::Result<DType> {
    let is_aligned = dtype.is_aligned_struct();
    dtype_of_fields(fields, is_aligned)
}

/// What is known about a column of the result.
struct Target {
    /// The texts that stand for missing values, besides an empty one.
    missing: Vec<String>,
    filling: Option<Array>,
    converter: Option<Converter>,
}

fn read(mut input: Input<'_>, options: &GenFromTxt) -> engine::Result<Array> {
    check_ndmin(options.ndmin)?;
    if let Some(max_rows) = options.max_rows {
        if options.skip_footer != 0 {
            return Err(Error::value(
                "The keywords 'skip_footer' and 'max_rows' can not be specified at the same time.",
            ));
        }
        if max_rows < 1 {
            return Err(Error::value("'max_rows' must be at least 1."));
        }
    }
    let name = input.name.clone();
    let text = Encoding::new(options.encoding.as_deref())?.read_all(&mut input)?;
    let skip_header = options.skip_header.max(0) as usize;
    let rules = options.rules();
    // `defaultfmt` is only for names that are not there at all.
    let rules_for_given = Rules {
        default_format: "f%i",
        ..rules
    };
    let names_are_first = options.names == Names::FirstLine;

    // The first line that has values tells how many columns there are.
    let mut first_line = String::new();
    let mut lines = lines(&text).skip(skip_header);
    let mut first_values: Vec<String> = Vec::new();
    while first_values.is_empty() {
        let Some(line) = lines.next() else {
            first_line.clear();
            warn(
                WarningKind::User,
                format!("genfromtxt: Empty input file: \"{name}\""),
            );
            break;
        };
        first_line = line.to_owned();
        if names_are_first {
            for comment in options.comments.as_slice() {
                if let Some((_, after)) = first_line.split_once(&comment[..]) {
                    first_line = after.replace(&comment[..], "");
                }
            }
        }
        let values = options.split(&first_line);
        first_values = values.into_iter().map(str::to_owned).collect();
    }
    if names_are_first && !first_values.is_empty() {
        let first = first_values[0].trim();
        let is_comment = |comment: &String| comment.contains(first);
        if options.comments.as_slice().iter().any(is_comment) {
            first_values.remove(0);
        }
    }
    let count = match options.usecols.0.len() {
        0 => first_values.len(),
        count => count,
    };

    let mut names = match &options.names {
        Names::None => None,
        Names::FirstLine => {
            first_line.clear();
            Some(rules_for_given.apply(&first_values)?)
        }
        Names::These(names) => Some(rules_for_given.apply(&names.split_commas())?),
    };
    let mut dtype = match options.auto_dtype {
        true => None,
        false => Some(with_names(
            options.dtype.get()?.unwrap_or(&float64.clone()),
            names.as_deref(),
            &rules,
        )?),
    };

    let position = |column: &Column| -> Option<isize> {
        match column {
            Column::Number(number) => Some(*number),
            Column::Name(name) => {
                let names = names.as_ref()?;
                let position = names.iter().position(|other| other == name)?;
                Some(position as isize)
            }
        }
    };
    let mut usecols: Vec<isize> = Vec::new();
    for column in &options.usecols.0 {
        let number = position(column).ok_or_else(|| match column {
            Column::Name(name) => Error::value(format!("{name:?} is not in list")),
            Column::Number(_) => Error::value("there is no such column"),
        })?;
        usecols.push(match number {
            ..0 => number + first_values.len() as isize,
            _ => number,
        });
    }
    // The column of the result.
    let target_of = |column: &Column| -> Option<usize> {
        let number = position(column)?;
        let position = usecols.iter().position(|&used| used == number);
        match position {
            Some(position) => Some(position),
            None => engine::dims::normalize_axis(number, count).ok(),
        }
    };
    let targets = targets(options, count, &usecols, target_of)?;

    if !usecols.is_empty() {
        let used = |len: usize| {
            usecols
                .iter()
                .filter_map(move |&i| usize::try_from(i).ok().filter(|&i| i < len))
        };
        match &dtype {
            Some(given) if given.fields().len() > count => {
                let fields = given.fields();
                let fields = used(fields.len())
                    .map(|i| fields[i].clone())
                    .collect::<Vec<_>>();
                names = Some(fields.iter().map(|field| field.name.clone()).collect());
                dtype = Some(dtype_of_fields(fields, false)?);
            }
            _ => {
                if let Some(all) = names.as_mut().filter(|names| names.len() > count) {
                    *all = used(all.len()).map(|i| all[i].clone()).collect();
                }
            }
        }
    }

    // The values of each column.
    let mut columns: Vec<Vec<String>> = vec![Vec::new(); count];
    let mut rows = 0;
    let mut invalid = Vec::new();
    let all_lines = std::iter::once(&first_line[..]).chain(lines);
    for (i, line) in all_lines.enumerate() {
        let values = options.split(line);
        if values.is_empty() {
            continue;
        }
        let is_valid = match usecols.is_empty() {
            true => values.len() == count,
            false => usecols
                .iter()
                .all(|&i| i >= 0 && (i as usize) < values.len()),
        };
        if !is_valid {
            invalid.push((i + skip_header + 1, values.len()));
            continue;
        }
        for (i, column) in columns.iter_mut().enumerate() {
            let place = usecols.get(i).map_or(i, |&i| i as usize);
            column.push(values[place].to_owned());
        }
        rows += 1;
        if options
            .max_rows
            .is_some_and(|max_rows| rows == max_rows as usize)
        {
            break;
        }
    }
    let mut skip_footer = options.skip_footer.max(0) as usize;
    report_invalid(&mut invalid, rows, count, &mut skip_footer, options)?;
    rows = rows.saturating_sub(skip_footer);
    if options.auto_dtype {
        // The lines at the end have an influence on the dtype.
        let columns = columns
            .iter()
            .zip(&targets)
            .enumerate()
            .map(|(i, (column, target))| guess(column, rows, target, i, options))
            .collect::<engine::Result<Vec<_>>>()?;
        let array = with_guessed_dtype(columns, rows, names, &rules)?;
        return Ok(with_ndmin(&array, options.ndmin)?.into_owned());
    }
    columns.iter_mut().for_each(|column| column.truncate(rows));
    let dtype = dtype.expect("the case without a dtype has returned");
    let array = with_given_dtype(&columns, &targets, rows, dtype, options)?;
    Ok(with_ndmin(&array, options.ndmin)?.into_owned())
}

/// Collects what the options say about each column of the result.
fn targets(
    options: &GenFromTxt,
    count: usize,
    usecols: &[isize],
    target_of: impl Fn(&Column) -> Option<usize>,
) -> engine::Result<Vec<Target>> {
    let mut targets: Vec<Target> = (0..count)
        .map(|_| Target {
            missing: Vec::new(),
            filling: None,
            converter: None,
        })
        .collect();
    match &options.missing_values.0 {
        StringsKind::One(texts) => {
            let texts = texts.split(',').map(str::to_owned);
            targets
                .iter_mut()
                .for_each(|target| target.missing.extend(texts.clone()));
        }
        StringsKind::Many(texts) => {
            for (target, text) in targets.iter_mut().zip(texts) {
                target.missing.push(text.clone());
            }
        }
    }
    for (column, text) in &options.column_missing {
        if let Some(i) = target_of(column) {
            targets[i].missing.push(text.clone());
        }
    }
    if let Some(values) = &options.filling_values {
        for (i, target) in targets.iter_mut().enumerate() {
            target.filling = match values.ndim() {
                0 => Some(values.clone()),
                _ if i < values.shape()[0] => Some(values.get(i)?.into_owned()),
                _ => None,
            };
        }
    }
    for (column, value) in &options.column_filling {
        if let Some(i) = target_of(column) {
            targets[i].filling = Some(value.clone());
        }
    }
    for (column, converter) in &options.converters {
        // A converter for a column that is not used is no mistake.
        let is_unused = !usecols.is_empty()
            && matches!(column, Column::Number(number) if !usecols.contains(number));
        if let Some(i) = target_of(column).filter(|_| !is_unused) {
            targets[i].converter = Some(converter.clone());
        }
    }
    Ok(targets)
}

/// Complains about lines with another number of columns.
fn report_invalid(
    invalid: &mut Vec<(usize, usize)>,
    rows: usize,
    count: usize,
    skip_footer: &mut usize,
    options: &GenFromTxt,
) -> engine::Result<()> {
    if invalid.is_empty() {
        return Ok(());
    }
    if *skip_footer > 0 {
        let last = (rows + invalid.len()) as isize - *skip_footer as isize + options.skip_header;
        let before = invalid.len();
        invalid.retain(|&(line, _)| line as isize <= last);
        *skip_footer = skip_footer.saturating_sub(before - invalid.len());
    }
    if invalid.is_empty() {
        return Ok(());
    }
    let mut message = "Some errors were detected !".to_owned();
    for (line, found) in invalid {
        message.push_str(&format!(
            "\n    Line #{line} (got {found} columns instead of {count})"
        ));
    }
    match options.invalid_raise {
        true => Err(Error::value(message)),
        false => {
            warn(WarningKind::User, message);
            Ok(())
        }
    }
}

fn with_guessed_dtype(
    columns: Vec<Guessed>,
    rows: usize,
    names: Option<Vec<String>>,
    rules: &Rules<'_>,
) -> engine::Result<Array> {
    let values: Vec<ArrayView<'_>> = columns.iter().map(|column| column.values.view()).collect();
    let names = match names {
        Some(names) => names,
        None => {
            let known = columns.iter().filter(|column| !column.is_missing);
            let mut known = known.map(|column| column.values.dtype());
            let first = known.next();
            let is_same = |dtype: DType| {
                first.as_ref().is_some_and(|first| {
                    dtype.kind() == Kind::Str && first.kind() == Kind::Str || dtype == *first
                })
            };
            let is_uniform = first.is_some() && known.all(is_same);
            if let Some(mut dtype) = first.filter(|_| is_uniform) {
                if dtype.kind() == Kind::Str {
                    let sizes = values.iter().map(|column| column.itemsize() / 4);
                    dtype = DType::unicode(sizes.max().unwrap_or(1));
                }
                return as_table(&values, rows, &dtype);
            }
            (0..columns.len())
                .map(|i| rules.default_name(i))
                .collect::<engine::Result<_>>()?
        }
    };
    let fields = names
        .into_iter()
        .zip(&values)
        .map(|(name, column)| field(name, column.dtype()));
    as_fields(&values, rows, &dtype_of_fields(fields, false)?)
}

/// The columns of an array with two dimensions.
fn as_table(columns: &[ArrayView<'_>], rows: usize, dtype: &DType) -> engine::Result<Array> {
    if rows == 0 {
        return Array::zeroed(&[0], dtype);
    }
    let mut table = Array::zeroed(&[rows as isize, columns.len() as isize], dtype)?;
    for (i, column) in columns.iter().enumerate() {
        table.slice_mut((.., i))?.assign(column)?;
    }
    Ok(table)
}

/// The fields of a structured array.
fn as_fields(columns: &[ArrayView<'_>], rows: usize, dtype: &DType) -> engine::Result<Array> {
    let mut records = Array::zeroed(&[rows as isize], dtype)?;
    for (field, column) in dtype.fields().iter().zip(columns) {
        records.field_mut(&field.name)?.assign(column)?;
    }
    Ok(records)
}

/// `flatten_dtype`: the dtype of each column.
fn flat_dtypes(dtype: &DType) -> Vec<DType> {
    if let Some((base, shape)) = dtype.subdtype() {
        return vec![base; shape.iter().product()];
    }
    match dtype.names() {
        None => vec![dtype.clone()],
        Some(_) => dtype
            .fields()
            .iter()
            .flat_map(|field| flat_dtypes(&field.dtype))
            .collect(),
    }
}

fn with_given_dtype(
    columns: &[Vec<String>],
    targets: &[Target],
    rows: usize,
    dtype: DType,
    options: &GenFromTxt,
) -> engine::Result<Array> {
    let is_structured = dtype.names().is_some();
    let flat = flat_dtypes(&dtype);
    if is_structured && rows > 0 && columns.len() < flat.len() {
        return Err(Error::value(format!(
            "could not assign tuple of length {} to structure with {} fields.",
            columns.len(),
            flat.len()
        )));
    }
    let dtype_of = |i: usize| if is_structured { &flat[i] } else { &dtype };
    let count = if is_structured {
        flat.len()
    } else {
        columns.len()
    };
    let values = columns
        .iter()
        .zip(targets)
        .take(count)
        .enumerate()
        .map(|(i, (texts, target))| match &target.converter {
            Some(converter) => target.call(converter, texts, Some(dtype_of(i)), options.loose),
            None => target.fill(texts, dtype_of(i), options.loose),
        })
        .collect::<engine::Result<Vec<_>>>()?;
    let views: Vec<ArrayView<'_>> = values.iter().map(|column| column.view()).collect();
    if is_structured {
        let fields = flat.into_iter().map(|dtype| field("", dtype));
        let records = as_fields(&views, rows, &dtype_of_fields(fields, false)?)?;
        return Ok(records.view_as(dtype)?.into_owned());
    }

    // The function for a column may have returned something else.
    let is_other = |(column, target): (&ArrayView<'_>, &Target)| {
        target.converter.is_some() && column.dtype().char() != dtype.char()
    };
    if views.iter().zip(targets).any(is_other) {
        let fields = views.iter().map(|column| field("", column.dtype()));
        return match &views[..] {
            [column] => Ok(column.to_owned()),
            _ => as_fields(&views, rows, &dtype_of_fields(fields, false)?),
        };
    }
    let dtype = match dtype.kind() {
        // The size is that of the longest text.
        Kind::Str | Kind::Bytes if dtype.itemsize() == 0 => {
            let longest = views.iter().max_by_key(|column| column.itemsize());
            longest.map_or(dtype, |column| column.dtype())
        }
        Kind::Datetime
            if dtype
                .datetime_data()
                .is_some_and(|(unit, _)| unit == "generic") =>
        {
            let operands: Vec<_> = views
                .iter()
                .map(|column| Operand::Borrowed(column))
                .collect();
            calls::result_type(&operands)?
        }
        _ => dtype,
    };
    as_table(&views, rows, &dtype)
}
