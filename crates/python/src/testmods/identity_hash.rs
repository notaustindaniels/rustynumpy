//! `create_identity_hash` and its functions: a table whose keys are tuples of objects that are
//! compared by identity, and whose entries never change (`_core/src/common/npy_hashtable.c`).
//!
//! NumPy looks up the loops of ufuncs in such tables. In the core crate that is the work of a cache
//! whose keys are numbers, so that this one only serves the tests.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Mutex, PoisonError};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyTuple};
use rustynumpy_core::args::MAXARGS;

use crate::parse_tuple;
use crate::runtime::args::{number, required};
use crate::runtime::{Method, Object};

const NAME: &CStr = c"PyArrayIdentityHash";

/// The addresses of the objects of a key.
type Key = Box<[usize]>;

/// An entry with the key it was made with, which must live as long as its address is in the table.
struct Entry {
    key: Py<PyTuple>,
    value: Py<PyAny>,
}

struct Table {
    key_length: usize,
    /// A lock of its own, because the interpreter may not have one.
    entries: Mutex<HashMap<Key, Entry>>,
}

impl Drop for Table {
    fn drop(&mut self) {
        // SAFETY: a table is only dropped as part of its capsule. Without a token the references
        // would wait for the next one.
        let py = unsafe { Python::assume_attached() };
        for (_, entry) in self.entries.get_mut().unwrap_or_else(PoisonError::into_inner).drain() {
            drop((entry.key.into_bound(py), entry.value.into_bound(py)));
        }
    }
}

fn address_key(key: &Bound<'_, PyTuple>) -> Key {
    key.iter_borrowed().map(|object| object.as_ptr() as usize).collect()
}

impl Table {
    /// The value of the key, which becomes `value` if there is none
    /// (`PyArrayIdentityHash_SetItemDefault`).
    fn set_default<'py>(&self, key: Bound<'py, PyTuple>, value: Object<'py>) -> Object<'py> {
        let py = key.py();
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        let made = || Entry { value: value.unbind(), key: key.clone().unbind() };
        entries.entry(address_key(&key)).or_insert_with(made).value.bind(py).clone()
    }

    fn get<'py>(&self, key: &Bound<'py, PyTuple>) -> Option<Object<'py>> {
        let entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.get(&address_key(key)).map(|entry| entry.value.bind(key.py()).clone())
    }
}

/// `create_identity_hash(key_length)`
pub const CREATE: Method = Method::varargs(c"create_identity_hash", |slf, args| {
    parse_tuple!(args, c"i", key_length: number(0i32));
    let key_length = match usize::try_from(key_length) {
        Ok(n) if (1..MAXARGS).contains(&n) => n,
        _ => return Err(PyValueError::new_err("must have 1 to max-args keys.")),
    };
    let table = Table { key_length, entries: Mutex::default() };
    Ok(PyCapsule::new_with_value(slf.py(), table, NAME)?.into_any())
})
.doc(c"Create a new PyArrayIdentityHash wrapped in a PyCapsule.");

/// Call `f` with the table in a capsule and a key that fits it.
fn with_table<'py, R>(
    capsule: &Object<'py>,
    key: &Object<'py>,
    f: impl FnOnce(&Table, &Bound<'py, PyTuple>) -> R,
) -> PyResult<R> {
    let table = capsule.cast::<PyCapsule>().ok().filter(|c| c.is_valid_checked(Some(NAME)));
    let Some(table) = table else {
        let text = "First argument must be a valid PyArrayIdentityHash capsule.";
        return Err(PyTypeError::new_err(text));
    };
    // SAFETY: only `CREATE` makes capsules with this name.
    let table = unsafe { table.pointer_checked(Some(NAME))?.cast::<Table>().as_ref() };
    match key.cast_exact::<PyTuple>() {
        Ok(key) if key.len() == table.key_length => Ok(f(table, key)),
        _ => {
            Err(PyTypeError::new_err(format!("key must be a tuple of length {}", table.key_length)))
        }
    }
}

/// `identity_hash_set_item_default(table, key, value)`
pub const SET_ITEM_DEFAULT: Method =
    Method::varargs(c"identity_hash_set_item_default", |_, args| {
        parse_tuple!(args, c"OOO", table: required(), key: required(), value: required());
        with_table(&table, &key, |table, key| table.set_default(key.clone(), value))
    })
    .doc(c"Set a default item in a PyArrayIdentityHash capsule.");

/// `identity_hash_get_item(table, key)`
pub const GET_ITEM: Method = Method::varargs(c"identity_hash_get_item", |slf, args| {
    parse_tuple!(args, c"OO", table: required(), key: required());
    let found = with_table(&table, &key, |table, key| table.get(key))?;
    Ok(found.unwrap_or_else(|| slf.py().None().into_bound(slf.py())))
})
.doc(c"Get an item from a PyArrayIdentityHash capsule.");
