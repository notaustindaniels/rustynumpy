//! Names of fields from the first line of a file: `NameValidator` in `numpy/lib/_iotools.py`.

use crate::Array;
use crate::strings::format_rows;
use rustynumpy_core::Result;

/// The characters that names cannot have by default.
pub const DELETED: &str = "~!@#$%^&*()-=+~\\|]}[{';: /?.>,<\"";

/// How [`np::genfromtxt`](crate::genfromtxt) changes the letters of names: `case_sensitive=` in
/// Python. `true` and `false` stand for [`Keep`](Self::Keep) and [`Upper`](Self::Upper).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum NameCase {
    /// Not at all: `True`.
    #[default]
    Keep,
    /// To capital letters: `False` or `"upper"`.
    Upper,
    /// To small letters: `"lower"`.
    Lower,
}

impl From<bool> for NameCase {
    fn from(is_case_sensitive: bool) -> NameCase {
        match is_case_sensitive {
            true => NameCase::Keep,
            false => NameCase::Upper,
        }
    }
}

/// The rules for names.
#[derive(Clone, Copy)]
pub struct Rules<'a> {
    pub excluded: &'a [String],
    pub deleted: &'a str,
    pub case: NameCase,
    pub replace_space: &'a str,
    /// What fields without a name are called, like `"f%i"`.
    pub default_format: &'a str,
}

impl Rules<'_> {
    /// Changes the names so that they are valid and different.
    pub fn apply<S: AsRef<str>>(&self, names: &[S]) -> Result<Vec<String>> {
        let mut valid: Vec<String> = Vec::with_capacity(names.len());
        let mut seen: Vec<String> = Vec::with_capacity(names.len());
        let mut unnamed = 0;
        for name in names {
            let name = match self.case {
                NameCase::Keep => name.as_ref().to_owned(),
                NameCase::Upper => name.as_ref().to_uppercase(),
                NameCase::Lower => name.as_ref().to_lowercase(),
            };
            let mut name = name.trim().to_owned();
            if !self.replace_space.is_empty() {
                name = name.replace(' ', self.replace_space);
            }
            name.retain(|char| char != '"' && !self.deleted.contains(char));
            if name.is_empty() {
                name = self.default_name(unnamed)?;
                while names.iter().any(|other| other.as_ref() == name) {
                    unnamed += 1;
                    name = self.default_name(unnamed)?;
                }
                unnamed += 1;
            } else if ["return", "file", "print"].contains(&&name[..])
                || self.excluded.contains(&name)
            {
                name.push('_');
            }
            let count = seen.iter().filter(|other| **other == name).count();
            valid.push(match count {
                0 => name.clone(),
                _ => format!("{name}_{count}"),
            });
            seen.push(name);
        }
        Ok(valid)
    }

    /// `defaultfmt % i`
    pub fn default_name(&self, i: usize) -> Result<String> {
        let number = Array::of_sizes(vec![i]);
        Ok(format_rows(self.default_format, vec![number.into()])?.concat())
    }
}
