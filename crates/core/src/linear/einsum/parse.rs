//! Subscripts of `c_einsum`: which label belongs to which axis (`multiarray/einsum.cpp`, and
//! `einsum_sub_op_from_lists` of `multiarray/multiarraymodule.c`).

use smallvec::SmallVec;

use crate::args::{Dims, MAXDIMS, Strides};
use crate::array::NdArray;
use crate::error::{Error, Result};
use crate::ufunc::remap::OpAxis;
use crate::{bail, err};

use super::Subscript;

/// Labels of the axes of an operand: a letter, 0 for an axis that `...` stands for, or a negative
/// distance to the first axis with the same letter.
pub(super) type Labels = SmallVec<[i8; 8]>;

/// Most characters that subscripts given as lists may have together, including a final zero.
const LONGEST: usize = 256;

/// Subscripts as one text.
pub(super) fn text_from_lists(
    inputs: &[Vec<Subscript>],
    output: Option<&[Subscript]>,
) -> Result<Vec<u8>> {
    let mut text = Vec::new();
    let too_long = || Error::value("subscripts list is too long");
    let append = |text: &mut Vec<u8>, list: &[Subscript]| {
        let mut ellipsis = false;
        for subscript in list {
            match subscript {
                Subscript::Ellipsis => {
                    if ellipsis {
                        bail!(Value, "each subscripts list may have only one ellipsis");
                    }
                    if text.len() + 3 >= LONGEST {
                        return Err(too_long());
                    }
                    text.extend(b"...");
                    ellipsis = true;
                }
                Subscript::Index(index) => {
                    if text.len() + 1 >= LONGEST {
                        return Err(too_long());
                    }
                    let Some(&letter) =
                        usize::try_from(*index).ok().and_then(|i| super::LETTERS.get(i))
                    else {
                        bail!(Value, "subscript is not within the valid range [0, 52)");
                    };
                    text.push(letter);
                }
            }
        }
        Ok(())
    };
    for (i, list) in inputs.iter().enumerate() {
        if i > 0 {
            text.push(b',');
            if text.len() >= LONGEST {
                return Err(too_long());
            }
        }
        append(&mut text, list)?;
    }
    if let Some(output) = output {
        if text.len() + 2 >= LONGEST {
            return Err(too_long());
        }
        text.extend(b"->");
        append(&mut text, output)?;
    }
    Ok(text)
}

/// `invalid subscript`: neither a letter nor `...` nor a space.
#[cold]
fn invalid(c: u8) -> Error {
    if !c.is_ascii() {
        // The character of a C string is negative, which formatting it does not accept.
        return Error::overflow("character argument not in range(0x110000)");
    }
    err!(
        Value,
        "invalid subscript '{}' in einstein sum subscripts string, subscripts must be letters",
        c as char
    )
}

/// How often the letters appear in the inputs. NumPy counts in 8 bits, so 256 times count as never.
struct Counts([i8; 128]);

impl Counts {
    /// The letters in alphabetical order, capital ones first, with their numbers.
    fn letters(&self) -> impl Iterator<Item = (i8, i8)> {
        (0..=i8::MAX).map(|label| (label, self.0[label as usize])).filter(|(_, n)| *n != 0)
    }
}

/// Labels of input `iop`, which has `ndim` axes (`parse_operand_subscripts`).
fn input_labels(text: &[u8], ndim: usize, iop: usize, counts: &mut Counts) -> Result<Labels> {
    let mut labels = Labels::new();
    let mut ellipsis = None;
    let mut i = 0;
    while i < text.len() {
        match text[i] {
            c if c.is_ascii_alphabetic() => {
                if labels.len() >= ndim {
                    bail!(
                        Value,
                        "einstein sum subscripts string contains too many subscripts for operand {iop}"
                    );
                }
                labels.push(c as i8);
                let count = &mut counts.0[c as usize];
                *count = count.wrapping_add(1);
            }
            b'.' => {
                if ellipsis.is_some() || !text[i..].starts_with(b"...") {
                    bail!(
                        Value,
                        "einstein sum subscripts string contains a '.' that is not part of an \
                         ellipsis ('...') in operand {iop}"
                    );
                }
                ellipsis = Some(labels.len());
                i += 2;
            }
            b' ' => {}
            c => return Err(invalid(c)),
        }
        i += 1;
    }
    match ellipsis {
        Some(at) => {
            let unlabeled = ndim - labels.len();
            labels.insert_many(at, std::iter::repeat_n(0, unlabeled));
        }
        None if labels.len() != ndim => bail!(
            Value,
            "operand has more dimensions than subscripts given in einstein sum, but no '...' \
             ellipsis provided to broadcast the extra dimensions."
        ),
        None => {}
    }
    for i in 1..ndim {
        if labels[i] > 0
            && let Some(first) = labels[..i].iter().position(|l| *l == labels[i])
        {
            labels[i] = -((i - first) as i8);
        }
    }
    Ok(labels)
}

/// Labels of the output that the subscripts ask for (`parse_output_subscripts`).
fn output_labels(text: &[u8], ndim_broadcast: usize, counts: &Counts) -> Result<Labels> {
    let mut labels = Labels::new();
    let mut ellipsis = false;
    let too_many = "einstein sum subscripts string contains too many subscripts in the output";
    let mut i = 0;
    while i < text.len() {
        match text[i] {
            c if c.is_ascii_alphabetic() => {
                let name = c as char;
                if text[i + 1..].contains(&c) {
                    bail!(
                        Value,
                        "einstein sum subscripts string includes output subscript '{name}' multiple \
                         times"
                    );
                }
                if counts.0[c as usize] == 0 {
                    bail!(
                        Value,
                        "einstein sum subscripts string included output subscript '{name}' which \
                         never appeared in an input"
                    );
                }
                if labels.len() >= MAXDIMS {
                    return Err(Error::value(too_many));
                }
                labels.push(c as i8);
            }
            b'.' => {
                if ellipsis || !text[i..].starts_with(b"...") {
                    bail!(
                        Value,
                        "einstein sum subscripts string contains a '.' that is not part of an \
                         ellipsis ('...') in the output"
                    );
                }
                if labels.len() + ndim_broadcast > MAXDIMS {
                    return Err(Error::value(too_many));
                }
                ellipsis = true;
                labels.extend(std::iter::repeat_n(0, ndim_broadcast));
                i += 2;
            }
            b' ' => {}
            c => return Err(invalid(c)),
        }
        i += 1;
    }
    if !ellipsis && ndim_broadcast > 0 {
        bail!(
            Value,
            "output has more dimensions than subscripts given in einstein sum, but no '...' \
             ellipsis provided to broadcast the extra dimensions."
        );
    }
    Ok(labels)
}

/// The labels of all axes.
pub(super) struct Parsed {
    pub inputs: SmallVec<[Labels; 4]>,
    pub output: Labels,
    counts: Counts,
}

/// Read the subscripts for `ops`.
pub(super) fn parse(text: &[u8], ops: &[NdArray]) -> Result<Parsed> {
    // As in a C string.
    let mut text = text.split(|c| *c == 0).next().unwrap_or(text);
    let mut counts = Counts([0; 128]);
    let mut inputs: SmallVec<[Labels; 4]> = SmallVec::new();
    for (iop, op) in ops.iter().enumerate() {
        let length = text.iter().position(|c| matches!(c, b',' | b'-')).unwrap_or(text.len());
        let (own, rest) = text.split_at(length);
        let (comma, last) = (rest.first() == Some(&b','), iop + 1 == ops.len());
        if last && comma {
            bail!(
                Value,
                "more operands provided to einstein sum function than specified in the subscripts \
                 string"
            );
        }
        if !last && !comma {
            bail!(
                Value,
                "fewer operands provided to einstein sum function than specified in the subscripts \
                 string"
            );
        }
        inputs.push(input_labels(own, op.ndim(), iop, &mut counts)?);
        text = if last { rest } else { &rest[1..] };
    }
    let unlabeled = |labels: &Labels| labels.iter().filter(|l| **l == 0).count();
    let ndim_broadcast = inputs.iter().map(unlabeled).max().unwrap_or(0);

    let output = if text.is_empty() {
        let mut output = Labels::from_elem(0, ndim_broadcast);
        for (label, _) in counts.letters().filter(|(_, n)| *n == 1) {
            if output.len() >= MAXDIMS {
                bail!(Value, "einstein sum subscript string has too many distinct labels");
            }
            output.push(label);
        }
        output
    } else {
        let Some(text) = text.strip_prefix(b"->") else {
            bail!(
                Value,
                "einstein sum subscript string does not contain proper '->' output specified"
            );
        };
        output_labels(text, ndim_broadcast, &counts)?
    };
    Ok(Parsed { inputs, output, counts })
}

/// The letter of axis `i`, or 0.
fn letter(labels: &[i8], i: usize) -> i8 {
    if labels[i] < 0 { labels[i - labels[i].unsigned_abs() as usize] } else { labels[i] }
}

/// The result as a view of the only operand, if nothing has to be added
/// (`get_single_op_view`).
pub(super) fn single_view(op: &NdArray, labels: &[i8], output: &[i8]) -> Result<Option<NdArray>> {
    let mut shape: SmallVec<[Option<usize>; 4]> = SmallVec::from_elem(None, output.len());
    let mut strides = Strides::from_elem(0, output.len());
    let mut unlabeled = 0;
    for (i, (&n, &stride)) in op.shape().iter().zip(op.strides()).enumerate() {
        let label = letter(labels, i);
        let d = if label == 0 {
            let Some(d) = output[unlabeled..].iter().position(|l| *l == 0) else {
                bail!(Value, "output had too few broadcast dimensions");
            };
            unlabeled += d + 1;
            unlabeled - 1
        } else {
            let Some(d) = output.iter().position(|l| *l == label) else { return Ok(None) };
            d
        };
        if let Some(old) = shape[d]
            && old != n
        {
            bail!(
                Value,
                "dimensions in single operand for collapsing index '{}' don't match ({} != {})",
                label as u8 as char,
                old as i32,
                n as i32
            );
        }
        shape[d] = Some(n);
        strides[d] += stride;
    }
    // An axis of the output that no axis of the operand belongs to would have length 0, but there is
    // none: all its letters appear in the operand.
    let shape: Dims = shape.into_iter().map(|n| n.unwrap_or(0)).collect();
    op.view_layout(0, shape, strides).map(Some)
}

/// `op` with a single axis for all axes that have the same letter, and the labels of the axes left
/// (`get_combined_dims_view`).
pub(super) fn diagonals(op: NdArray, iop: usize, labels: &mut Labels) -> Result<NdArray> {
    if labels.iter().all(|l| *l >= 0) {
        return Ok(op);
    }
    let mut kept = Labels::new();
    let (mut shape, mut strides) = (Dims::new(), Strides::new());
    for (i, (&n, &stride)) in op.shape().iter().zip(op.strides()).enumerate() {
        if labels[i] >= 0 {
            kept.push(labels[i]);
            shape.push(n);
            strides.push(stride);
            continue;
        }
        let label = letter(labels, i);
        let first = kept.iter().position(|l| *l == label).expect("the first axis comes earlier");
        if shape[first] != n {
            bail!(
                Value,
                "dimensions in operand {iop} for collapsing index '{}' don't match ({} != {})",
                label as u8 as char,
                shape[first] as i32,
                n as i32
            );
        }
        strides[first] += stride;
    }
    *labels = kept;
    op.view_layout(0, shape, strides)
}

/// Axes of the operands for each axis of the iteration.
pub(super) type AxisMap = SmallVec<[OpAxis; 6]>;

/// The axes of the iteration, given the labels that [`diagonals`] left: first those of the output,
/// then those that are summed, in the order of their letters. The last entry is for the output.
pub(super) fn iteration_axes(parsed: &Parsed) -> Result<SmallVec<[AxisMap; 4]>> {
    let mut all = parsed.output.clone();
    for (label, _) in parsed.counts.letters().filter(|(_, n)| *n > 0) {
        if !parsed.output.contains(&label) {
            if all.len() >= MAXDIMS {
                bail!(Value, "too many subscripts in einsum");
            }
            all.push(label);
        }
    }
    let map = |labels: &Labels| {
        // Axes without a letter line up from the right.
        let mut unlabeled = (0..labels.len()).rev().filter(|i| labels[*i] == 0);
        let mut axes: AxisMap = (all.iter().rev())
            .map(|label| match label {
                0 => unlabeled.next(),
                _ => labels.iter().position(|l| l == label),
            })
            .map(|axis| axis.map_or(OpAxis::New, OpAxis::Own))
            .collect();
        axes.reverse();
        axes
    };
    let mut maps: SmallVec<[AxisMap; 4]> = parsed.inputs.iter().map(map).collect();
    let ndim_output = parsed.output.len();
    let output = |d| if d < ndim_output { OpAxis::Own(d) } else { OpAxis::Reduced(None) };
    maps.push((0..all.len()).map(output).collect());
    Ok(maps)
}
