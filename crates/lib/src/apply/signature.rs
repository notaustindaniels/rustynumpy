//! Signatures of [`Vectorize`](super::Vectorize), such as `(m,n),(n)->(m)`.

use std::collections::HashMap;

use rustynumpy_core::strings::unicode::{is_alnum, is_space};
use rustynumpy_core::{Result, bail, pytext};

/// Names of the dimensions of one argument.
pub(super) type CoreDims = Vec<String>;

#[derive(Clone, Debug)]
pub(super) struct Signature {
    pub inputs: Vec<CoreDims>,
    pub outputs: Vec<CoreDims>,
}

impl Signature {
    /// `_parse_gufunc_signature`
    pub fn parse(text: &str) -> Result<Signature> {
        let text: String = text.chars().filter(|&c| !is_space(c as u32)).collect();
        let parsed = (text.split_once("->"))
            .and_then(|(inputs, outputs)| Some((arguments(inputs)?, arguments(outputs)?)));
        match parsed {
            Some((inputs, outputs)) => Ok(Signature { inputs, outputs }),
            None => bail!(Value, "not a valid gufunc signature: {text}"),
        }
    }
}

/// `(a,b),(c),()`; `None` if it does not look like that.
fn arguments(text: &str) -> Option<Vec<CoreDims>> {
    let inner = text.strip_prefix('(')?.strip_suffix(')')?;
    inner
        .split("),(")
        .map(|argument| {
            if argument.is_empty() {
                return Some(Vec::new());
            }
            let is_name =
                |s: &str| !s.is_empty() && s.chars().all(|c| c == '_' || is_alnum(c as u32));
            argument.split(',').map(|dim| is_name(dim).then(|| dim.to_owned())).collect()
        })
        .collect()
}

/// Sizes of the named dimensions.
#[derive(Clone, Debug, Default)]
pub(super) struct DimSizes(HashMap<String, usize>);

impl DimSizes {
    pub fn contains(&self, dim: &str) -> bool {
        self.0.contains_key(dim)
    }

    /// `_update_dim_sizes`
    pub fn update(&mut self, shape: &[usize], dims: &CoreDims) -> Result<()> {
        let quoted = |dim: &str| pytext::repr_str(&dim.chars().map(u32::from).collect::<Vec<_>>());
        let Some(first) = shape.len().checked_sub(dims.len()) else {
            let names: Vec<String> = dims.iter().map(|dim| quoted(dim)).collect();
            let comma = if names.len() == 1 { "," } else { "" };
            bail!(
                Value,
                "{}-dimensional argument does not have enough dimensions for all core dimensions \
                 ({}{comma})",
                shape.len(),
                names.join(", ")
            );
        };
        for (dim, &size) in dims.iter().zip(&shape[first..]) {
            let known = *self.0.entry(dim.clone()).or_insert(size);
            if known != size {
                bail!(
                    Value,
                    "inconsistent size for core dimension {}: {size} vs {known}",
                    quoted(dim)
                );
            }
        }
        Ok(())
    }

    /// `_calculate_shapes`. All dimensions must have a size.
    pub fn shape(&self, outer: &[usize], dims: &CoreDims) -> Vec<usize> {
        outer.iter().copied().chain(dims.iter().map(|dim| self.0[dim])).collect()
    }
}
