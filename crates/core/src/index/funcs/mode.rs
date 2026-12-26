//! What to do with positions that are out of bounds (`clipmode_parser`,
//! `PyArray_ConvertClipmodeSequence` in `multiarray/conversion_utils.c`).

use std::str::FromStr;

use crate::bail;
use crate::dtype::repr_str;
use crate::error::{Error, Result};

/// What to do with positions that are out of bounds (`mode=`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum ClipMode {
    /// They are an error.
    #[default]
    Raise,
    /// Continue at the other end.
    Wrap,
    /// Take the first or the last element. Negative positions become 0.
    Clip,
}

impl FromStr for ClipMode {
    type Err = Error;
    fn from_str(s: &str) -> Result<ClipMode> {
        match s {
            "raise" => Ok(ClipMode::Raise),
            "wrap" => Ok(ClipMode::Wrap),
            "clip" => Ok(ClipMode::Clip),
            _ if s.starts_with(['c', 'C', 'w', 'W', 'r', 'R']) => {
                bail!(Value, "Use one of 'clip', 'raise', or 'wrap' for clip mode")
            }
            _ => bail!(
                Value,
                "clipmode must be one of 'clip', 'raise', or 'wrap' (got {})",
                repr_str(s)
            ),
        }
    }
}

/// `i` modulo `n > 0`, for positions that are usually within bounds.
#[inline(always)]
pub(super) fn wrap_around(i: isize, n: isize) -> isize {
    if (0..n).contains(&i) { i } else { i.rem_euclid(n) }
}

/// One [`ClipMode`] for all axes, or one for each.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ClipModes {
    All(ClipMode),
    Each(Vec<ClipMode>),
}

impl Default for ClipModes {
    fn default() -> Self {
        ClipModes::All(ClipMode::Raise)
    }
}
impl From<ClipMode> for ClipModes {
    fn from(mode: ClipMode) -> Self {
        ClipModes::All(mode)
    }
}
impl From<&[ClipMode]> for ClipModes {
    fn from(modes: &[ClipMode]) -> Self {
        ClipModes::Each(modes.to_vec())
    }
}
impl From<Vec<ClipMode>> for ClipModes {
    fn from(modes: Vec<ClipMode>) -> Self {
        ClipModes::Each(modes)
    }
}

impl ClipModes {
    /// The mode of each of `n` axes.
    pub(super) fn resolve(&self, n: usize) -> Result<Vec<ClipMode>> {
        match self {
            ClipModes::All(mode) => Ok(vec![*mode; n]),
            ClipModes::Each(modes) if modes.len() == n => Ok(modes.clone()),
            ClipModes::Each(modes) => {
                bail!(Value, "list of clipmodes has wrong length ({} instead of {n})", modes.len())
            }
        }
    }
}
