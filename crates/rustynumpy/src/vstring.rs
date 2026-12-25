//! Variable-width strings: the parameters of `numpy.dtypes.StringDType`.

use crate::dtype::Ext;
use std::sync::Arc;

/// How a `StringDType` represents missing data.
#[derive(Clone, Default)]
pub enum Missing {
    /// No missing values.
    #[default]
    None,
    /// A float-like NaN object: propagates through operations and sorts last.
    NanLike(Ext),
    /// A string used as the missing value, so it behaves like that string.
    Str { value: Arc<str>, object: Option<Ext> },
    /// Any other sentinel (`None`, say): operations on it raise.
    Other(Ext),
}

/// The parameters carried by a `StringDType` instance.
#[derive(Clone)]
pub struct VStringInfo {
    missing: Missing,
    coerce: bool,
    /// `repr` of the missing value object, for display.
    missing_repr: Arc<str>,
}

impl VStringInfo {
    pub fn new(missing: Missing, coerce: bool, missing_repr: &str) -> VStringInfo {
        VStringInfo { missing, coerce, missing_repr: missing_repr.into() }
    }

    pub fn missing(&self) -> &Missing {
        &self.missing
    }

    /// Whether non-strings are converted with `str()` on assignment.
    pub fn coerce(&self) -> bool {
        self.coerce
    }

    /// What goes between the parentheses of the repr.
    pub fn parameters_repr(&self) -> String {
        let mut parts = Vec::new();
        if !matches!(self.missing, Missing::None) {
            parts.push(format!("na_object={}", self.missing_repr));
        }
        if !self.coerce {
            parts.push("coerce=False".to_string());
        }
        parts.join(", ")
    }

    /// Whether two instances compare equal as dtypes.
    pub fn same_parameters(&self, other: &VStringInfo) -> bool {
        self.coerce == other.coerce
            && match (&self.missing, &other.missing) {
                (Missing::None, Missing::None) => true,
                (Missing::NanLike(_), Missing::NanLike(_)) => true,
                (Missing::Str { value: a, .. }, Missing::Str { value: b, .. }) => a == b,
                (Missing::Other(a), Missing::Other(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
}

impl Default for VStringInfo {
    fn default() -> VStringInfo {
        VStringInfo::new(Missing::None, true, "")
    }
}
