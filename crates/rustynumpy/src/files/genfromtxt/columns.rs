//! The conversion of the text of a column.

use super::*;
use crate::files::bytes_of;
use crate::files::loadtxt::Converter;
use crate::{Array, DType, Kind, bool_, complex128, float64, int64};
use rustynumpy_core::{self as engine, Error, ErrorKind};

/// The text without the spaces that Python ignores.
pub(super) fn is_blank(text: &str) -> bool {
    text.trim().is_empty()
}

/// Converts the texts to numbers. Those that are none become zero, and their positions are
/// returned.
pub(super) fn numbers(texts: &[String], dtype: &DType) -> engine::Result<(Array, Vec<usize>)> {
    let zero = |text: &String| match is_blank(text) {
        true => "0".to_owned(),
        false => text.clone(),
    };
    let mut candidates: Vec<String> = texts.iter().map(zero).collect();
    let all = Array::of_strings(&candidates).cast_to(dtype.engine());
    if let Ok(numbers) = all {
        let blank = (0..texts.len()).filter(|&i| is_blank(&texts[i]));
        return Ok((numbers, blank.collect()));
    }
    let mut failed = Vec::new();
    for (i, candidate) in candidates.iter_mut().enumerate() {
        let is_number = match is_blank(&texts[i]) {
            true => false,
            false => match Array::of_string(candidate).cast_to(dtype.engine()) {
                Ok(_) => true,
                Err(error) if error.kind() == ErrorKind::Value => false,
                Err(error) => return Err(error),
            },
        };
        if !is_number {
            *candidate = "0".to_owned();
            failed.push(i);
        }
    }
    let numbers = Array::of_strings(&candidates).cast_to(dtype.engine())?;
    Ok((numbers, failed))
}

/// `str2bool` for all texts.
pub(super) fn booleans(texts: &[String]) -> (Array, Vec<usize>) {
    let mut failed = Vec::new();
    let values = texts.iter().enumerate().map(|(i, text)| {
        let is_true = text.eq_ignore_ascii_case("true");
        if !is_true && !text.eq_ignore_ascii_case("false") {
            failed.push(i);
        }
        is_true
    });
    let values = values.collect();
    (Array::of_vec(values), failed)
}

/// `int(float(text))`, for all integers but those with 64 bits.
pub(super) fn whole_numbers(
    texts: &[String],
    dtype: &DType,
) -> engine::Result<(Array, Vec<usize>)> {
    let (floats, mut failed) = numbers(texts, &float64)?;
    let mut integers = Vec::with_capacity(texts.len());
    for (i, float) in floats.to_vec::<f64>()?.into_iter().enumerate() {
        if float.is_nan() {
            failed.push(i);
        } else if float.is_infinite() {
            return Err(Error::new(
                ErrorKind::Overflow,
                "cannot convert float infinity to integer",
            ));
        }
        integers.push(float as i64);
    }
    let mut result = Array::zeroed(&[texts.len() as isize], dtype)?;
    let is_integer = dtype.kind().is_integer();
    let fits = |array: &Array| -> engine::Result<bool> {
        Ok(array.astype(int64)?.to_vec::<i64>()? == integers)
    };
    let array = Array::of_vec(integers.clone()).astype(dtype)?;
    if !is_integer || fits(&array)? {
        return Ok((array, failed));
    }
    // One of them is too large, which this reports.
    for (i, &integer) in integers.iter().enumerate() {
        result.set(i, integer)?;
    }
    Ok((result, failed))
}

/// Converts a column to a dtype. Returns the positions of texts that cannot be converted.
pub(super) fn convert(texts: &[String], dtype: &DType) -> engine::Result<(Array, Vec<usize>)> {
    match dtype.kind() {
        Kind::Bool => Ok(booleans(texts)),
        Kind::SignedInteger | Kind::UnsignedInteger if dtype.itemsize() == 8 => {
            numbers(texts, dtype)
        }
        Kind::SignedInteger | Kind::UnsignedInteger | Kind::Timedelta => {
            whole_numbers(texts, dtype)
        }
        Kind::Float => {
            let (floats, failed) = numbers(texts, &float64)?;
            Ok((floats.astype(dtype)?, failed))
        }
        Kind::Complex => {
            let (numbers, failed) = numbers(texts, &complex128)?;
            Ok((numbers.astype(dtype)?, failed))
        }
        Kind::Bytes => {
            let bytes = bytes_of(texts)?;
            Ok((bytes.cast_to(dtype.engine())?, Vec::new()))
        }
        _ => {
            let texts = Array::of_strings(texts);
            Ok((texts.cast_to(dtype.engine())?, Vec::new()))
        }
    }
}

/// What missing values become if nobody says something else.
pub(super) fn default_filling(dtype: &DType) -> Array {
    match dtype.kind() {
        Kind::Bool => crate::array(false),
        Kind::Float | Kind::Complex => crate::array(f64::NAN),
        _ => crate::array(-1),
    }
}

/// Sets an element. An integer has to fit into the dtype, like one of Python.
fn set(column: &mut Array, i: usize, value: &Array) -> engine::Result<()> {
    match value.dtype().kind() {
        Kind::SignedInteger => column.set(i, value.item::<i64>()?)?,
        _ => column.set(i, value)?,
    }
    Ok(())
}

impl Target {
    fn is_missing(&self, text: &str) -> bool {
        let text = text.trim();
        text.is_empty() || self.missing.iter().any(|missing| missing == text)
    }

    /// The first position of a text that is neither valid nor missing.
    fn first_invalid(&self, texts: &[String], failed: &[usize]) -> Option<usize> {
        let mut failed = failed.iter().copied();
        failed.find(|&i| !self.is_missing(&texts[i]))
    }

    /// Converts a column, and replaces what cannot be converted.
    pub(super) fn fill(
        &self,
        texts: &[String],
        dtype: &DType,
        loose: bool,
    ) -> engine::Result<Array> {
        let (mut column, failed) = convert(texts, dtype)?;
        if !loose && let Some(i) = self.first_invalid(texts, &failed) {
            return Err(cannot_convert(&texts[i]));
        }
        if !failed.is_empty() {
            let filling = self
                .filling
                .clone()
                .unwrap_or_else(|| default_filling(dtype));
            for i in failed {
                set(&mut column, i, &filling)?;
            }
        }
        Ok(column)
    }

    /// Calls the function of the user. The dtype is that of its results.
    pub(super) fn call(
        &self,
        converter: &Converter,
        texts: &[String],
        dtype: Option<&DType>,
        loose: bool,
    ) -> engine::Result<Array> {
        let mut values = Vec::with_capacity(texts.len());
        for text in texts {
            values.push(match converter.convert(text) {
                Ok(value) => Some(value),
                Err(_) if loose || self.is_missing(text) => self.filling.clone(),
                Err(error) => return Err(cannot_convert(text).caused_by(error)),
            });
        }
        let dtype = match (&self.filling, dtype) {
            (Some(filling), _) => filling.dtype(),
            (None, given) => {
                let found = values.iter().flatten().next().map(|value| value.dtype());
                found.or(given.cloned()).unwrap_or(float64)
            }
        };
        let dtype = match dtype.kind() {
            Kind::Str => {
                let sizes = values.iter().flatten().map(|value| value.itemsize() / 4);
                DType::unicode(sizes.max().unwrap_or(0).max(1))
            }
            _ => dtype,
        };
        let filling = default_filling(&dtype);
        let mut column = Array::zeroed(&[texts.len() as isize], &dtype)?;
        for (i, value) in values.iter().enumerate() {
            set(&mut column, i, value.as_ref().unwrap_or(&filling))?;
        }
        Ok(column)
    }
}

pub(super) fn cannot_convert(text: &str) -> Error {
    Error::value(format!("Cannot convert string '{text}'"))
}

/// A column whose dtype was not known before.
pub(super) struct Guessed {
    pub(super) values: Array,
    /// Whether all of it is missing, so that any dtype will do.
    pub(super) is_missing: bool,
}

/// `StringConverter.iterupgrade`: the first kind of number that fits to all texts, or strings.
/// Keeps as many elements as there are `rows`.
pub(super) fn guess(
    texts: &[String],
    rows: usize,
    target: &Target,
    column: usize,
    options: &GenFromTxt,
) -> engine::Result<Guessed> {
    let kept = &texts[..rows];
    if let Some(converter) = &target.converter {
        for (i, text) in texts.iter().enumerate() {
            if converter.convert(text).is_err() && !target.is_missing(text) {
                return Err(Error::value(format!(
                    "Converter #{column} is locked and cannot be upgraded: (occurred line #{} for \
                     value '{text}')",
                    i as isize + 1 + options.skip_header
                )));
            }
        }
        return Ok(Guessed {
            values: target.call(converter, kept, None, options.loose)?,
            is_missing: false,
        });
    }
    for dtype in [bool_, int64, float64, complex128] {
        let (_, failed) = match convert(texts, &dtype) {
            Ok(converted) => converted,
            // A large integer can still be a float.
            Err(error) if error.kind() == ErrorKind::Overflow => continue,
            Err(error) => return Err(error),
        };
        if target.first_invalid(texts, &failed).is_none() {
            return Ok(Guessed {
                values: target.fill(kept, &dtype, options.loose)?,
                is_missing: dtype == bool_ && !failed.is_empty(),
            });
        }
    }
    Ok(Guessed {
        values: Array::of_strings(kept),
        is_missing: false,
    })
}
