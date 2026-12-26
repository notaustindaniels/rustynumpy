//! One string, or several.

/// One string or several, for options like `comments` of [`np::loadtxt`](crate::loadtxt) and
/// `names` of [`np::genfromtxt`](crate::genfromtxt): `"#"`, `["#", "//"]`, a slice or `Vec` of
/// strings, or `()` for none at all.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Strings(pub(crate) StringsKind);

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum StringsKind {
    One(String),
    Many(Vec<String>),
}

impl Strings {
    pub(crate) fn as_slice(&self) -> &[String] {
        match &self.0 {
            StringsKind::One(text) => std::slice::from_ref(text),
            StringsKind::Many(texts) => texts,
        }
    }

    /// The names in a list, or in one string with commas between them, as in `"x, y"`.
    pub(crate) fn split_commas(&self) -> Vec<String> {
        match &self.0 {
            StringsKind::One(text) => text.split(',').map(|name| name.trim().to_owned()).collect(),
            StringsKind::Many(texts) => texts.clone(),
        }
    }
}

/// None at all.
impl Default for Strings {
    fn default() -> Strings {
        Strings(StringsKind::Many(Vec::new()))
    }
}

impl From<&str> for Strings {
    fn from(text: &str) -> Strings {
        Strings(StringsKind::One(text.to_owned()))
    }
}

impl From<&String> for Strings {
    fn from(text: &String) -> Strings {
        Strings(StringsKind::One(text.clone()))
    }
}

impl From<String> for Strings {
    fn from(text: String) -> Strings {
        Strings(StringsKind::One(text))
    }
}

/// None at all.
impl From<()> for Strings {
    fn from((): ()) -> Strings {
        Strings::default()
    }
}

impl<S: AsRef<str>> From<&[S]> for Strings {
    fn from(texts: &[S]) -> Strings {
        let texts = texts.iter().map(|text| text.as_ref().to_owned());
        Strings(StringsKind::Many(texts.collect()))
    }
}

impl<S: AsRef<str>> From<&Vec<S>> for Strings {
    fn from(texts: &Vec<S>) -> Strings {
        Strings::from(&texts[..])
    }
}

impl<S: AsRef<str>> From<Vec<S>> for Strings {
    fn from(texts: Vec<S>) -> Strings {
        Strings::from(&texts[..])
    }
}

impl<S: AsRef<str>, const N: usize> From<[S; N]> for Strings {
    fn from(texts: [S; N]) -> Strings {
        Strings::from(&texts[..])
    }
}
