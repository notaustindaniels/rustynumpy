//! Print options that are kept by somebody else, as the Python layer does. The provider is
//! global, so this is the only test here.

use std::sync::{Arc, Mutex};

use rustynumpy_core::printing::*;
use rustynumpy_core::{NdArray, Result, Scalar, err};

static OPTIONS: Mutex<Option<Arc<PrintOptions>>> = Mutex::new(None);

fn provide() -> Result<Arc<PrintOptions>> {
    OPTIONS.lock().unwrap().clone().ok_or_else(|| err!(Lookup, "no options"))
}

#[test]
fn options_from_elsewhere() {
    let own = PrintOptions { precision: 2, legacy: Legacy::V1_13, ..Default::default() };
    *OPTIONS.lock().unwrap() = Some(Arc::new(own));
    let a = NdArray::from([1.23456]);
    assert!(set_provider(Some(provide)).is_none());
    assert_eq!(array_repr(&a).unwrap(), "array([ 1.23])");
    assert_eq!(scalar_repr(&Scalar::F32(1.0)).unwrap(), "1.0");
    assert_eq!(get_printoptions().unwrap().precision, 2);

    // Blocks start from the options that are provided, and win over them.
    let modern = PrintOpts { legacy: Some(Legacy::Off), ..Default::default() };
    printoptions(&modern, |_| assert_eq!(array_repr(&a).unwrap(), "array([1.23])")).unwrap();
    assert_eq!(array_repr(&a).unwrap(), "array([ 1.23])");

    *OPTIONS.lock().unwrap() = None;
    assert_eq!(array_repr(&a).unwrap_err().message(), "no options");
    assert!(printoptions(&modern, |_| unreachable!("there are no options")).is_err());

    assert!(set_provider(None).is_some());
    assert_eq!(array_repr(&a).unwrap(), "array([1.23456])");
}
