//! `{}` and `{:?}` print masked arrays like `str` and `repr` do in Python.

use super::{Masked, MaskedArray, masks};
use crate::array::fmt::{Printer, describe};
use crate::{Array, ArrayView, Kind};
use rustynumpy_core::format::arrayprint as ap;
use rustynumpy_core::format::scalar::LegacyMode;
use std::fmt;
use std::rc::Rc;

/// A masked array as the module that prints arrays wants it. As in NumPy, the elements are
/// Python objects, which show all digits of their numbers.
struct MaskedPrinter<'a> {
    data: Printer<'a>,
    mask: Printer<'a>,
    dtype: ap::DType,
    /// The full shape, and the one that is printed.
    full_shape: Vec<usize>,
    shape: Vec<usize>,
    legacy: LegacyMode,
}

/// Along an axis that is longer than this, only the first and the last elements are looked at. In
/// NumPy that saves much time, and here it gives the same width of the columns.
fn print_width(ndim: usize) -> usize {
    if ndim > 1 { 100 } else { 1500 }
}

impl<'a> MaskedPrinter<'a> {
    fn new(data: &'a ArrayView<'_>, mask: &'a ArrayView<'_>) -> MaskedPrinter<'a> {
        let limit = print_width(data.ndim());
        MaskedPrinter {
            data: Printer::new(data),
            mask: Printer::new(mask),
            dtype: with_objects(&describe(&data.raw().dtype)),
            full_shape: data.shape().to_vec(),
            shape: data.shape().iter().map(|&n| n.min(limit)).collect(),
            legacy: ap::print_options().legacy,
        }
    }
}

/// `_replace_dtype_fields(dtype, "O")`
fn with_objects(dtype: &ap::DType) -> ap::DType {
    match dtype {
        ap::DType::Struct(info) => {
            let fields = info.fields.iter().map(|field| ap::Field {
                dtype: with_objects(&field.dtype),
                ..field.clone()
            });
            ap::DType::Struct(ap::StructType {
                fields: fields.collect(),
                ..info.clone()
            })
        }
        ap::DType::Subarray { base, shape } => ap::DType::Subarray {
            base: Box::new(with_objects(base)),
            shape: shape.clone(),
        },
        _ => ap::DType::Object,
    }
}

impl ap::PrintableArray for MaskedPrinter<'_> {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> &ap::DType {
        &self.dtype
    }

    fn element(&self, index: &[usize], fields: &[usize]) -> ap::Element<'_> {
        let mut index = index.to_vec();
        for (i, (full, shown)) in index
            .iter_mut()
            .zip(self.full_shape.iter().zip(&self.shape))
        {
            if *i >= shown / 2 {
                *i += full - shown;
            }
        }
        if self.mask.element(&index, fields) == ap::Element::Bool(true) {
            return ap::Element::Object {
                repr: "--".into(),
                str: "--".into(),
                is_list: false,
            };
        }
        let (_, dtype) = self.data.dtype().locate(&index[self.shape.len()..], fields);
        let element = self.data.element(&index, fields);
        ap::Element::Object {
            repr: ap::item_repr(dtype, element.clone(), self.legacy).into(),
            str: ap::item_str(dtype, element, self.legacy).into(),
            is_list: false,
        }
    }
}

type Printed = Result<String, fmt::Error>;

/// `np.array2string(array, separator=", ", prefix=prefix, suffix=",")`
fn lines(array: &impl ap::PrintableArray, prefix: &str, options: &ap::PrintOptions) -> Printed {
    ap::array2string(array, ", ", prefix, ",", options).map_err(|_| fmt::Error)
}

/// How `repr` shows the fill value: with its type if that is not the one of the array.
fn fill_value_repr(array: &MaskedArray, options: &ap::PrintOptions) -> Printed {
    use ap::PrintableArray as _;
    let value = array.fill().map_err(|_| fmt::Error)?;
    let (dtype, wanted) = (value.dtype(), array.dtype());
    let printer = Printer::new(&value);
    let item = || ap::item_repr(printer.dtype(), printer.element(&[], &[]), options.legacy);
    let is_text = matches!(dtype.kind(), Kind::Str | Kind::Bytes);
    if is_text && dtype.kind() == wanted.kind() {
        return Ok(item());
    }
    if dtype == wanted {
        return ap::array_str(&printer, options).map_err(|_| fmt::Error);
    }
    let name = match dtype.kind() {
        Kind::Str => "str_".to_owned(),
        Kind::Bytes => "bytes_".to_owned(),
        _ => dtype.name(),
    };
    let item = item();
    let digits = item
        .strip_prefix('(')
        .and_then(|item| item.strip_suffix(')'));
    Ok(format!("np.{name}({})", digits.unwrap_or(&item)))
}

/// `MaskedArray.__repr__`
fn repr(array: &MaskedArray) -> Printed {
    let options: Rc<ap::PrintOptions> = ap::print_options();
    let data = array.data();
    let dtype = describe(&data.raw().dtype);
    let is_masked = |mask: &Array| masks::all(mask).unwrap_or(false);
    let needs_dtype = !dtype.is_implied(options.legacy)
        || array.known_mask().is_some_and(is_masked)
        || array.size() == 0;
    let (_, outer) = array.shape().split_last().unwrap_or((&1, &[]));
    let is_one_row = outer.iter().all(|&n| n == 1);
    let prefix = "masked_array(";
    let indent = |key: &str| match (is_one_row, key) {
        (true, "data") => prefix.to_owned(),
        (true, _) => " ".repeat(
            (prefix.len() + "data".len())
                .saturating_sub(key.len())
                .max(2),
        ),
        (false, _) => "  ".to_owned(),
    };
    let line = |key: &str| format!("{}{key}=", indent(key));
    let mut parts = Vec::new();
    let start = line("data");
    parts.push(match array.known_mask() {
        None => lines(&Printer::new(data), &start, &options)?,
        Some(mask) => lines(&MaskedPrinter::new(data, mask), &start, &options)?,
    });
    let nomask = crate::array(false);
    let mask = array.known_mask().unwrap_or(&nomask);
    parts.push(lines(&Printer::new(mask), &line("mask"), &options)?);
    parts.push(fill_value_repr(array, &options)?);
    if needs_dtype {
        parts.push(dtype.to_short_repr(options.legacy));
    }
    let keys = ["data", "mask", "fill_value", "dtype"];
    let lines = keys.iter().zip(parts).map(|(key, part)| line(key) + &part);
    let start = if is_one_row { "" } else { "masked_array(\n" };
    Ok(format!("{start}{})", lines.collect::<Vec<_>>().join(",\n")))
}

/// `str(m)`
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([1.5, 2.25, 3.0], [false, true, false])?;
/// assert_eq!(m.to_string(), "[1.5 -- 3.0]");
/// assert_eq!(format!("{:.1} {}", m.mean(())?, m.get(1)?), "2.2 --");
/// # Ok::<(), np::Error>(())
/// ```
///
/// As in Python, the elements of an array with a mask print all of their digits, whatever the
/// options for printing are. `m.round(2)?` makes them shorter.
impl fmt::Display for MaskedArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mask = match self.known_mask() {
            None => return fmt::Display::fmt(self.data(), f),
            Some(mask) => mask,
        };
        if self.ndim() == 0 && mask.dtype().names().is_none() {
            return match masks::all(mask) {
                Ok(true) => f.pad("--"),
                _ => fmt::Display::fmt(self.data(), f),
            };
        }
        ap::fmt_str(&MaskedPrinter::new(self.data(), mask), f)
    }
}

/// `repr(m)`
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([1, 2, 3], [false, true, false])?;
/// assert_eq!(
///     format!("{m:?}"),
///     "\
/// masked_array(data=[1, --, 3],
///              mask=[False,  True, False],
///        fill_value=999999)"
/// );
/// # Ok::<(), np::Error>(())
/// ```
impl fmt::Debug for MaskedArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&repr(self)?)
    }
}

/// `str(np.ma.masked)`
impl fmt::Display for Masked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad("--")
    }
}

/// `repr(np.ma.masked)`
impl fmt::Debug for Masked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("masked")
    }
}
