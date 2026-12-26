//! New names for the fields of a dtype that arrays use already.
//!
//! `a.dtype.names = names` changes the dtype object in place in NumPy, and with it every array that
//! refers to this object. Here arrays hold a core [`DType`], whose parameters they share with the
//! dtype object they were made with. This file remembers for each renamed set of parameters what it
//! has become, and arrays look here before they show their dtype.

use std::collections::HashMap;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use rustynumpy_core::dtype::DType;

/// Has any dtype been renamed yet? Hardly any program does it, and arrays ask all the time.
static ANY: AtomicBool = AtomicBool::new(false);

/// Dtypes before and after.
#[derive(Default)]
struct Renamed {
    /// By [`key`] of the dtype before, which stays valid because the entry holds that dtype.
    all: HashMap<usize, (DType, DType)>,
    /// How many entries there may be until the next search for those that nobody needs.
    limit: usize,
}

fn renamed() -> MutexGuard<'static, Option<Renamed>> {
    static RENAMED: Mutex<Option<Renamed>> = Mutex::new(None);
    RENAMED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The address of the parameters: the same for two dtypes that share them.
fn key(dtype: &DType) -> Option<usize> {
    dtype.ext().map(|parameters| ptr::from_ref(parameters).addr())
}

/// `old` became `new`, wherever it is used.
pub(super) fn remember(old: &DType, new: &DType) {
    let Some(address) = key(old) else { return };
    let mut guard = renamed();
    let renamed = guard.get_or_insert_default();
    let mut unused = Vec::new();
    if renamed.all.len() >= renamed.limit {
        // Nobody can ask for a dtype that only this table still knows.
        unused.extend(renamed.all.extract_if(|_, (old, _)| old.is_unshared()));
        renamed.limit = 2 * renamed.all.len() + 16;
    }
    let before = renamed.all.insert(address, (old.clone(), new.clone()));
    drop(guard);
    // Dtypes hold Python objects, which may run code when they are released.
    drop((unused, before));
    ANY.store(true, Ordering::Release);
}

/// Can [`current`] have anything to say?
#[inline]
pub fn happened() -> bool {
    ANY.load(Ordering::Relaxed)
}

/// What has become of a dtype that arrays use, `None` if it is as it was.
pub fn current(dtype: &DType) -> Option<DType> {
    let address = key(dtype)?;
    let guard = renamed();
    let all = &guard.as_ref()?.all;
    let mut found = &all.get(&address)?.1;
    while let Some((_, later)) = key(found).and_then(|address| all.get(&address)) {
        found = later;
    }
    Some(found.clone())
}
