//! The forms of `signature=` and `dtype=` (`_get_fixed_signature`, `_get_dtype`).

use smallvec::SmallVec;

use crate::bail;
use crate::dtype::{DType, TypeArg, TypeNum};
use crate::error::Result;
use crate::ufunc::{Classes, UFunc};

/// Value of [`UFuncOpts::signature`](super::UFuncOpts::signature): one entry per
/// operand, `None` where nothing is asked for.
pub type DTypeSignature = SmallVec<[Option<TypeArg>; 4]>;

impl UFunc {
    /// `dtype=`: the class of all outputs.
    pub fn signature_from_dtype(&self, dtype: impl Into<TypeArg>) -> Result<DTypeSignature> {
        if self.nout() == 0 {
            bail!(Type, "Cannot provide `dtype` when a ufunc has no outputs");
        }
        let dtype = dtype.into();
        let entry = |i: usize| (i >= self.nin()).then(|| dtype.clone());
        Ok((0..self.nargs()).map(entry).collect())
    }

    /// `signature=` as a tuple.
    pub fn signature_from_tuple(&self, items: &[Option<TypeArg>]) -> Result<DTypeSignature> {
        match items {
            [one] if self.nargs() != 1 => {
                if one.is_none() {
                    bail!(Type, "a single item type tuple cannot contain None.");
                }
                bail!(Type, "Use `dtype` or  fill the tuple with more than one 'None'.")
            }
            _ if items.len() != self.nargs() => bail!(
                Value,
                "a type-tuple must be specified of length {} for ufunc '{}'",
                self.nargs(),
                self.name()
            ),
            _ => Ok(items.into()),
        }
    }

    /// `signature=` as a string such as `"dd->d"`.
    pub fn signature_from_str(&self, text: &str) -> Result<DTypeSignature> {
        let (nin, nargs) = (self.nin(), self.nargs());
        // Python compares the number of UTF-8 bytes.
        let bytes = text.as_bytes();
        let well_formed = bytes.len() == nargs + 2 && bytes[nin..].starts_with(b"->");
        if bytes.len() != 1 && !well_formed {
            bail!(
                Value,
                "a type-string for {}, {nin} typecode(s) before and {} after the -> sign",
                self.name(),
                self.nout()
            );
        }
        if bytes.len() == 1 && nargs != 1 {
            bail!(Type, "Use `dtype` or  fill the tuple with more than one 'None'.");
        }
        let codes = bytes
            .iter()
            .enumerate()
            .filter(|(i, _)| bytes.len() == 1 || !(nin..nin + 2).contains(i));
        codes
            .map(|(_, &code)| match TypeNum::from_char(code as char) {
                Some(num) => Ok(Some(TypeArg::Class(num.into()))),
                None => bail!(Value, "Invalid data-type for array"),
            })
            .collect()
    }

    /// Classes of a signature.
    pub(super) fn classes_of(&self, signature: &DTypeSignature) -> Result<Classes> {
        if signature.len() != self.nargs() {
            bail!(
                Value,
                "a type-tuple must be specified of length {} for ufunc '{}'",
                self.nargs(),
                self.name()
            );
        }
        let mut classes = Classes::new();
        for (i, arg) in signature.iter().enumerate() {
            let Some(arg) = arg else {
                classes.push(None);
                continue;
            };
            if let Some(dtype) = arg.instance() {
                check_instance(dtype)?;
            }
            let class = arg.class();
            if i < self.nin() && class.is_weak() {
                bail!(
                    Type,
                    "Input DTypes to the signature must not be abstract.  The behaviour may be \
                     defined in the future."
                );
            }
            classes.push(Some(class));
        }
        Ok(classes)
    }
}

/// Can a dtype stand for its class in `dtype=` and `signature=`? Only if nothing gets lost.
///
/// The calls check this, too. Bindings use it to report the error before they convert other
/// arguments (`_get_dtype`).
pub fn check_instance(dtype: &DType) -> Result<()> {
    let class = dtype.class();
    if !class.is_legacy() {
        bail!(
            Type,
            "Cannot pass a new user DType instance to the `dtype` or `signature` arguments of \
             ufuncs. Pass the DType class instead."
        );
    }
    if !class.default_dtype().is_equivalent(dtype) {
        bail!(
            Type,
            "The `dtype` and `signature` arguments to ufuncs only select the general DType and \
             not details such as the byte order or time unit. You can avoid this error by using \
             the scalar types `np.float64` or the dtype string notation."
        );
    }
    Ok(())
}
