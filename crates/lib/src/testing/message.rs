//! The text of a failed check: `build_err_msg`.

use rustynumpy_core::printing::{ArrayReprOpts, array_repr_with};
use rustynumpy_core::{Result, bail};

use super::item::Item;
use super::text::{len, split_lines};

/// Keyword arguments of [`build_err_msg_with`].
#[derive(Clone, Debug)]
pub struct BuildErrMsgOpts {
    pub header: String,
    /// Show the operands?
    pub verbose: bool,
    /// What to call the operands.
    pub names: Vec<String>,
    /// Digits to show of the elements of arrays; `None` takes the print options.
    pub precision: Option<isize>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for BuildErrMsgOpts {
    fn default() -> Self {
        BuildErrMsgOpts {
            header: "Items are not equal:".to_owned(),
            verbose: true,
            names: vec!["ACTUAL".to_owned(), "DESIRED".to_owned()],
            precision: Some(8),
            __more: (),
        }
    }
}

/// The text of a failed check: a header, the message of the user and the operands, of which it
/// shows at most three lines.
///
/// ```
/// use rustynumpy_lib::testing::build_err_msg;
/// assert_eq!(
///     build_err_msg([1, 2], "wrong number")?,
///     "\nItems are not equal: wrong number\n ACTUAL: 1\n DESIRED: 2"
/// );
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn build_err_msg<T: Into<Item>>(
    arrays: impl IntoIterator<Item = T>,
    err_msg: &str,
) -> Result<String> {
    build_err_msg_with(arrays, err_msg, &BuildErrMsgOpts::default())
}

/// [`build_err_msg`] with keyword arguments. More operands than names are an `IndexError`.
pub fn build_err_msg_with<T: Into<Item>>(
    arrays: impl IntoIterator<Item = T>,
    err_msg: &str,
    opts: &BuildErrMsgOpts,
) -> Result<String> {
    let shown = arrays.into_iter().map(|item| {
        let item = item.into();
        let repr = match &item {
            Item::Array(a) => {
                let precision = opts.precision;
                array_repr_with(a, &ArrayReprOpts { precision, ..Default::default() })
            }
            item => item.repr(),
        };
        repr.unwrap_or_else(|e| format!("[repr failed for <{}>: {e}]", short_name(&item)))
    });
    compose(shown, err_msg, opts)
}

/// The text with these representations of the operands.
pub(super) fn compose(
    shown: impl IntoIterator<Item = String>,
    err_msg: &str,
    opts: &BuildErrMsgOpts,
) -> Result<String> {
    let BuildErrMsgOpts { header, verbose, names, precision: _, __more: () } = opts;
    let mut text = format!("\n{header}");
    if !err_msg.is_empty() {
        let fits = !err_msg.contains('\n') && len(err_msg) + len(header) < 79;
        text.push(if fits { ' ' } else { '\n' });
        text.push_str(err_msg);
    }
    if !verbose {
        return Ok(text);
    }
    for (i, mut repr) in shown.into_iter().enumerate() {
        if repr.matches('\n').count() > 3 {
            repr = split_lines(&repr, false)[..3].join("\n") + "...";
        }
        let Some(name) = names.get(i) else { bail!(Index, "tuple index out of range") };
        text.push_str(&format!("\n {name}: {repr}"));
    }
    Ok(text)
}

/// `type(x).__name__`
fn short_name(item: &Item) -> String {
    let name = item.type_name();
    name.rsplit('.').next().unwrap_or_default().to_owned()
}
