//! Data for `np.__array_namespace_info__()` (`_array_api_info.py`).

use super::python_repr;
use crate::args::MAXDIMS;
use crate::bail;
use crate::dtype::DType;
use crate::error::Result;

/// Inspection functions of the Python array API standard.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ArrayNamespaceInfo;

/// Optional features of the array API standard.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Capabilities {
    pub boolean_indexing: bool,
    pub data_dependent_shapes: bool,
    pub max_dimensions: usize,
}

/// Names that go with dtypes, in the order of NumPy's dictionaries.
type DTypes = Vec<(&'static str, DType)>;

const BOOL: &[DType] = &[DType::BOOL];
const SIGNED: &[DType] = &[DType::I8, DType::I16, DType::I32, DType::I64];
const UNSIGNED: &[DType] = &[DType::U8, DType::U16, DType::U32, DType::U64];
const REAL: &[DType] = &[DType::F32, DType::F64];
const COMPLEX: &[DType] = &[DType::C64, DType::C128];

impl ArrayNamespaceInfo {
    pub fn capabilities(&self) -> Capabilities {
        Capabilities {
            boolean_indexing: true,
            data_dependent_shapes: true,
            max_dimensions: MAXDIMS,
        }
    }
    /// Always `"cpu"`.
    pub fn default_device(&self) -> &'static str {
        "cpu"
    }
    /// All devices: only `"cpu"`.
    pub fn devices(&self) -> &'static [&'static str] {
        &["cpu"]
    }
    /// Dtype used for each kind of number if none is given. `device` has to be `None` or
    /// `"cpu"`.
    pub fn default_dtypes(&self, device: Option<&str>) -> Result<DTypes> {
        check_device(device)?;
        Ok(vec![
            ("real floating", DType::F64),
            ("complex floating", DType::C128),
            ("integral", DType::INTP),
            ("indexing", DType::INTP),
        ])
    }
    /// Dtypes of the array API standard, restricted to the given kinds, which have the names of
    /// [`DTypeKind`](super::DTypeKind). `None` stands for all.
    pub fn dtypes(&self, device: Option<&str>, kinds: Option<&[&str]>) -> Result<DTypes> {
        check_device(device)?;
        let mut all = DTypes::new();
        for &kind in kinds.unwrap_or(&["bool", "numeric"]) {
            let groups: &[&[DType]] = match kind {
                "bool" => &[BOOL],
                "signed integer" => &[SIGNED],
                "unsigned integer" => &[UNSIGNED],
                "integral" => &[SIGNED, UNSIGNED],
                "real floating" => &[REAL],
                "complex floating" => &[COMPLEX],
                "numeric" => &[SIGNED, UNSIGNED, REAL, COMPLEX],
                _ => bail!(Value, "unsupported kind: {}", python_repr(kind)),
            };
            for dtype in groups.iter().copied().flatten() {
                if !all.iter().any(|(_, known)| known == dtype) {
                    all.push((dtype.num().name(), dtype.clone()));
                }
            }
        }
        Ok(all)
    }
}

fn check_device(device: Option<&str>) -> Result<()> {
    match device {
        None | Some("cpu") => Ok(()),
        Some(other) => {
            bail!(Value, "Device not understood. Only \"cpu\" is allowed, but received: {other}")
        }
    }
}
