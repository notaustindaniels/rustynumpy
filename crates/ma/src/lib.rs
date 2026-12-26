//! Arrays with missing values: a port of `numpy.ma`, plus the functions on
//! structured arrays of `numpy.lib.recfunctions`, which need masked arrays.
//!
//! Start with [`MaskedArray`]:
//!
//! ```
//! use rustynumpy_core::s;
//! use rustynumpy_ma::{MASKED, MaskedArray};
//!
//! let mut x = MaskedArray::with_mask([1.0, 2.0, 3.0], [false, true, false])?;
//! assert_eq!(x.filled(-1.0)?.to_vec::<f64>()?, [1.0, -1.0, 3.0]);
//! assert_eq!(x.compressed()?.to_vec::<f64>()?, [1.0, 3.0]);
//! x.set_i(0, MASKED)?; // hide an element
//! x.set_i(1, 5.0)?; // a new value makes it visible again
//! assert!(x.i(0)?.is_masked());
//! assert_eq!(x.i(1)?.item::<f64>()?, Some(5.0));
//! assert_eq!(x.mask().to_array(&x)?.to_vec::<bool>()?, [true, false, false]);
//! assert_eq!(x.i(s![1..])?.into_array()?.shape(), [2]);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

pub mod array;
mod constructors;
pub mod extras;
pub mod functions;
pub mod masks;
pub mod mrecords;
mod print;
pub mod recfunctions;

pub use array::{MASKED, MVoid, MaArg, MaskedArray, MaskedConstant, MaskedValue};
pub use masks::{Mask, MaskArg, NOMASK};
