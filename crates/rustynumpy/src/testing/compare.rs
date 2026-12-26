//! The comparison of arrays, and the messages about their differences.

use super::*;
use crate::args::{Number, Operand};
use crate::error::fail;
use crate::{
    Array, ArrayRepr, ArrayView, ErrMode, ErrState, Error, ErrorKind, Kind, Result, calls,
};
use rustynumpy_core::format::pyrepr::repr_str;
use rustynumpy_core::format::scalar::{format_g, python_complex_repr, python_float_repr};
use rustynumpy_core::{self as engine};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Names(pub(super) [&'static str; 2]);

impl Default for Names {
    fn default() -> Names {
        Names(["ACTUAL", "DESIRED"])
    }
}

/// Why a comparison ends early.
pub(super) enum Stop {
    /// The arrays differ: the text for the panic.
    Differs(String),
    Error(engine::Error),
}

impl From<engine::Error> for Stop {
    fn from(error: engine::Error) -> Stop {
        Stop::Error(error)
    }
}

impl From<Error> for Stop {
    fn from(error: Error) -> Stop {
        Stop::Error(error.into())
    }
}

pub(super) type Outcome<T = ()> = std::result::Result<T, Stop>;

#[track_caller]
pub(super) fn finish(outcome: Outcome) {
    match outcome {
        Ok(()) => {}
        Err(Stop::Differs(message)) => panic!("{message}"),
        Err(Stop::Error(error)) => fail(error.into()),
    }
}

/// `repr(x)` for values that are compared as a whole. A number without a dtype shows itself like
/// a number of Python.
pub(super) fn shown(x: &Operand<'_>) -> String {
    let array = match x {
        Operand::Number(Number::Int(number)) => return number.to_string(),
        Operand::Number(Number::Float(number)) => return python_float_repr(*number),
        Operand::Number(Number::Complex(number)) => return python_complex_repr(*number),
        Operand::Borrowed(array) => *array,
        Operand::Owned(array) | Operand::View(array) => array,
    };
    match (array.ndim(), array.dtype().kind()) {
        (0, Kind::Str) => repr_str(&array.to_string()),
        (0, Kind::Bool) => array.to_string(),
        _ => shown_array(array, 8),
    }
}

fn shown_array(array: &ArrayView<'_>, precision: usize) -> String {
    crate::array_repr(array, ArrayRepr::new().precision(precision))
        .unwrap_or_else(|error| format!("[repr failed for <ndarray>: {}]", error.message()))
}

/// The shape as Python writes it: `(2, 3)`.
fn python_tuple(shape: &[usize]) -> String {
    match shape {
        [len] => format!("({len},)"),
        _ => {
            let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", shape.join(", "))
        }
    }
}

/// `build_err_msg`, without the empty line at the start: Rust writes the message of a panic on a
/// line of its own.
pub(super) fn message(
    values: [String; 2],
    header: &str,
    err_msg: &str,
    options: &AssertArrayCompare,
) -> String {
    let mut text = header.to_owned();
    if !err_msg.is_empty() {
        let is_short =
            !err_msg.contains('\n') && err_msg.chars().count() + header.chars().count() < 79;
        text.push(if is_short { ' ' } else { '\n' });
        text.push_str(err_msg);
    }
    if options.verbose {
        for (value, name) in values.iter().zip(options.names.0) {
            // At most three lines of each array.
            let mut value = value.clone();
            if value.matches('\n').count() > 3 {
                let lines: Vec<&str> = value.lines().take(3).collect();
                value = lines.join("\n") + "...";
            }
            text.push_str(&format!("\n {name}: {value}"));
        }
    }
    text
}

pub(super) fn as_view<'a>(x: &Operand<'a>) -> ArrayView<'a> {
    match x {
        Operand::Number(number) => Operand::Number(*number).into_view(),
        Operand::Borrowed(array) => (*array).clone(),
        Operand::Owned(array) | Operand::View(array) => array.clone(),
    }
}

pub(super) fn is_number(array: &ArrayView<'_>) -> bool {
    let kind = array.dtype().kind();
    kind.is_number() || kind == Kind::Bool
}

pub(super) fn is_time(array: &ArrayView<'_>) -> bool {
    matches!(array.dtype().kind(), Kind::Datetime | Kind::Timedelta)
}

pub(super) fn are_all_true(array: Array) -> engine::Result<bool> {
    Ok(calls::count_nonzero(&array)? == array.size())
}

/// One element, given its index as a list.
pub(super) fn element<'a>(array: &ArrayView<'a>, index: &[isize]) -> Result<ArrayView<'a>> {
    match array.ndim() {
        0 => Ok(array.clone()),
        _ => index.iter().try_fold(array.clone(), |part, &i| part.get(i)),
    }
}

/// The arguments of [`assert_array_compare`], for all that takes part in it.
pub(super) struct Comparison<'a> {
    /// What was given, for messages.
    given: [&'a ArrayView<'a>; 2],
    options: &'a AssertArrayCompare,
}

impl Comparison<'_> {
    fn differs(&self, arrays: [&ArrayView<'_>; 2], reason: &str) -> Stop {
        let err_msg = format!("{}\n{reason}", self.options.err_msg);
        let precision = self.options.precision.max(0) as usize;
        Stop::Differs(message(
            arrays.map(|array| shown_array(array, precision)),
            &self.options.header,
            &err_msg,
            self.options,
        ))
    }

    /// `func_assert_same_pos`: whether `has_value` is true at the same places of both. Returns
    /// these, or a single `bool` if one of the arrays has no dimensions.
    fn same_places(
        &self,
        [x, y]: [&ArrayView<'_>; 2],
        what: &str,
        has_value: impl Fn(&ArrayView<'_>) -> Result<Array>,
    ) -> Outcome<Array> {
        let (in_x, in_y) = (has_value(x)?, has_value(y)?);
        if !are_all_true(in_x.equal(&in_y))? {
            return Err(self.differs(self.given, &format!("{what} location mismatch:")));
        }
        Ok(if in_x.ndim() == 0 { in_x } else { in_y })
    }

    fn run(
        &self,
        comparison: impl FnOnce(&ArrayView<'_>, &ArrayView<'_>) -> Result<Array>,
    ) -> Outcome {
        let Comparison {
            given: [x, y],
            options,
        } = *self;
        let is_same_shape = x.shape() == y.shape();
        let is_comparable = match options.strict {
            true => is_same_shape && x.dtype() == y.dtype(),
            false => is_same_shape || x.ndim() == 0 || y.ndim() == 0,
        };
        if !is_comparable {
            let reason = match is_same_shape {
                false => format!(
                    "(shapes {}, {} mismatch)",
                    python_tuple(x.shape()),
                    python_tuple(y.shape())
                ),
                true => format!("(dtypes {}, {} mismatch)", x.dtype(), y.dtype()),
            };
            return Err(self.differs(self.given, &reason));
        }

        // Where both have the same special value, which the comparison does not see.
        let mut flagged = crate::array(false);
        if is_number(x) && is_number(y) {
            if options.equal_nan {
                flagged = self.same_places([x, y], "nan", |a| crate::isnan(a))?;
            }
            if options.equal_inf {
                let is_inf = |a: &ArrayView<'_>| crate::logical_and(crate::isinf(a)?, !&flagged);
                let infinite = self.same_places([x, y], "inf", is_inf)?;
                self.same_infinities(x, y, &infinite)?;
                flagged = flagged | infinite;
            }
        } else if is_time(x)
            && is_time(y)
            && options.equal_nan
            && x.dtype().kind() == y.dtype().kind()
        {
            flagged = self.same_places([x, y], "NaT", |a| crate::isnat(a))?;
        }
        let is_left = !&flagged;
        let (x_left, y_left) = match flagged.ndim() {
            0 if flagged.item()? => return Ok(()),
            0 => (x.clone(), y.clone()),
            _ => (x.get(&is_left)?, y.get(&is_left)?),
        };
        if flagged.ndim() > 0 && x_left.size() == 0 {
            return Ok(());
        }

        let is_valid = comparison(&x_left, &y_left)?;
        let valid = calls::count_nonzero(&is_valid)?;
        if valid == is_valid.size() {
            return Ok(());
        }
        let mismatches = is_valid.size() - valid;
        let size = match flagged.ndim() {
            0 => is_valid.size(),
            _ => flagged.size(),
        };
        let percent = format_g(100.0 * mismatches as f64 / size as f64, 3);
        let mut remarks = vec![format!(
            "Mismatched elements: {mismatches} / {size} ({percent}%)"
        )];
        let is_wrong = !&is_valid;
        if is_wrong.ndim() > 0 {
            let positions = match flagged.ndim() {
                0 => crate::argwhere(&is_wrong)?,
                _ => crate::argwhere(&is_left)?.get(&is_wrong)?.into_owned(),
            };
            remarks.push(self.mismatches(x, y, &positions)?);
        }
        let quiet = ErrState::all(ErrMode::Ignore);
        let result = crate::errstate(quiet, || {
            largest_differences(&x_left, &y_left, &is_wrong, &mut remarks)
        });
        match result {
            Err(error) if !error.is(ErrorKind::Type) => return Err(error.into()),
            // There is no difference of strings, for example.
            _ => {}
        }
        Err(self.differs(self.given, &remarks.join("\n")))
    }

    /// `assert_same_inf_values`
    fn same_infinities(
        &self,
        x: &ArrayView<'_>,
        y: &ArrayView<'_>,
        infinite: &ArrayView<'_>,
    ) -> Outcome {
        if calls::count_nonzero(infinite)? == 0 {
            return Ok(());
        }
        let (x, y) = match x.ndim() > 0 && y.ndim() > 0 {
            true => (x.get(infinite)?, y.get(infinite)?),
            false => (x.clone(), y.clone()),
        };
        if are_all_true(x.equal(&y))? {
            return Ok(());
        }
        Err(self.differs([&x, &y], "inf values mismatch:"))
    }

    /// The first elements that are wrong.
    fn mismatches(
        &self,
        x: &ArrayView<'_>,
        y: &ArrayView<'_>,
        positions: &ArrayView<'_>,
    ) -> Result<String> {
        const MAX: usize = 5;
        let count = positions.shape()[0];
        let mut text = match count {
            1 => "Mismatch at index:".to_owned(),
            2..=MAX => "Mismatch at indices:".to_owned(),
            _ => format!("First {MAX} mismatches are at indices:"),
        };
        let [name_x, name_y] = self.options.names.0;
        for position in positions.rows()?.take(MAX) {
            let position = position.to_vec::<i64>()?;
            let index: Vec<isize> = position.iter().map(|&i| i as isize).collect();
            text.push_str(&format!(
                "\n {position:?}: {} ({name_x}), {} ({name_y})",
                element(x, &index)?,
                element(y, &index)?
            ));
        }
        Ok(text)
    }
}

/// Remarks about how much the elements differ that are wrong.
pub(super) fn largest_differences(
    x: &ArrayView<'_>,
    y: &ArrayView<'_>,
    is_wrong: &Array,
    remarks: &mut Vec<String>,
) -> Result<()> {
    let mut error = crate::absolute(crate::subtract(x, y)?)?;
    if x.dtype().kind() == Kind::UnsignedInteger {
        // One of the two differences did not wrap around.
        error = crate::minimum(&error, crate::absolute(crate::subtract(y, x)?)?)?;
    }
    let select = |array: &ArrayView<'_>, mask: &Array| -> Result<Array> {
        Ok(
            crate::broadcast_to(array, crate::dims_of(mask.shape()).to_vec())?
                .get(mask)?
                .into_owned(),
        )
    };
    let largest = select(&error, is_wrong)?.max(())?;
    remarks.push(format!(
        "Max absolute difference among violations: {}",
        crate::array2string(&largest, ())?
    ));
    let is_nonzero = crate::not_equal(y, crate::zeros_like(y, ())?)?;
    let mask = crate::logical_and(is_wrong, is_nonzero)?;
    let largest = match calls::count_nonzero(&mask)? {
        0 => crate::array(f64::INFINITY),
        _ => {
            let divisor = crate::absolute(select(y, &mask)?)?;
            crate::max(crate::divide(select(&error, &mask)?, divisor)?, ())?
        }
    };
    remarks.push(format!(
        "Max relative difference among violations: {}",
        crate::array2string(&largest, ())?
    ));
    Ok(())
}

pub(super) fn compare(
    x: &Operand<'_>,
    y: &Operand<'_>,
    options: &AssertArrayCompare,
    comparison: impl FnOnce(&ArrayView<'_>, &ArrayView<'_>) -> Result<Array>,
) -> Outcome {
    let (x, y) = (as_view(x), as_view(y));
    let given = [&x, &y];
    Comparison { given, options }.run(comparison)
}
