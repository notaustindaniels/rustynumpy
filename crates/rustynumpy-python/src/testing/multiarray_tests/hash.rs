//! A map from tuples of objects to objects (`npy_hashtable.c`), based on the one
//! in which ufuncs remember the method for the dtypes of a call. Unlike in C it
//! holds references to its keys and values.

use super::arguments::unpack;
use crate::prelude::*;
use crate::support::convert::parsed_int;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::PyCapsule;
use rustynumpy_core::ufunc::once_map::{Key, OnceMap};
use std::ffi::CStr;

/// The name of the capsules. It differs from that in NumPy, whose capsules have
/// other contents.
const NAME: &CStr = c"rustynumpy.PyArrayIdentityHash";

/// Objects that are compared by identity.
struct Objects(Box<[Py<PyAny>]>);

impl PartialEq for Objects {
    fn eq(&self, other: &Objects) -> bool {
        self.0.iter().zip(&other.0).all(|(a, b)| a.is(b))
    }
}

impl Eq for Objects {}

impl Key for Objects {
    fn digest(&self) -> u64 {
        // The lowest bits of addresses are always zero.
        self.0.iter().fold(0, |digest: u64, obj| {
            digest.rotate_left(7) ^ (obj.as_ptr() as u64 >> 4)
        })
    }
}

struct IdentityHash {
    key_len: usize,
    items: OnceMap<Objects, Py<PyAny>>,
}

/// `create_identity_hash(key_len)`
pub fn create<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [key_len] = unpack(args, "create_identity_hash")?;
    let key_len = parsed_int(key_len)?;
    // `NPY_MAXARGS` is 64.
    if !(1..64).contains(&key_len) {
        return Err(PyValueError::new_err("must have 1 to max-args keys."));
    }
    let hash = IdentityHash {
        key_len: key_len as usize,
        items: OnceMap::default(),
    };
    Ok(PyCapsule::new_with_value(py, hash, NAME)?.into_any())
}

/// The map in a capsule, and the key for a tuple.
fn open<'a>(capsule: &'a Obj<'_>, key: &Obj<'_>) -> PyResult<(&'a IdentityHash, Objects)> {
    let pointer = capsule
        .cast::<PyCapsule>()
        .ok()
        .and_then(|capsule| capsule.pointer_checked(Some(NAME)).ok())
        .ok_or_else(|| {
            PyTypeError::new_err("First argument must be a valid PyArrayIdentityHash capsule.")
        })?;
    // SAFETY: only `create` makes capsules of this name. They keep the map.
    let hash = unsafe { pointer.cast::<IdentityHash>().as_ref() };
    match key.cast_exact::<PyTuple>() {
        Ok(key) if key.len() == hash.key_len => {
            Ok((hash, Objects(key.iter().map(Bound::unbind).collect())))
        }
        _ => Err(PyTypeError::new_err(format!(
            "key must be a tuple of length {}",
            hash.key_len
        ))),
    }
}

/// `identity_hash_set_item_default(hash, key, value)`: the value that the key
/// already has, or else the new one.
pub fn set_item_default<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [capsule, key, value] = unpack(args, "identity_hash_set_item_default")?;
    let (hash, key) = open(capsule, key)?;
    let value = hash.items.get_or_insert(key, value.clone().unbind());
    Ok(value.bind(py).clone())
}

/// `identity_hash_get_item(hash, key)`
pub fn get_item<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [capsule, key] = unpack(args, "identity_hash_get_item")?;
    let (hash, key) = open(capsule, key)?;
    Ok(match hash.items.get(&key) {
        Some(value) => value.bind(py).clone(),
        None => py.None().into_bound(py),
    })
}
