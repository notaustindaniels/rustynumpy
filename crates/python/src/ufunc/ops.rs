//! The ufuncs behind the operators and methods of arrays (`_core/src/multiarray/number.c`,
//! `n_ops`).

use std::sync::LazyLock;

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use rustynumpy_core::ufunc::{UFunc, table};
use smallvec::SmallVec;

use super::{call, object};
use crate::runtime::{Args, Object};

/// A ufunc of the table that is called from Rust.
pub struct Op {
    core: &'static LazyLock<UFunc>,
    object: PyOnceLock<Py<PyAny>>,
}

impl Op {
    const fn new(core: &'static LazyLock<UFunc>) -> Op {
        Op { core, object: PyOnceLock::new() }
    }

    /// The Python object: `np.add`.
    #[inline]
    pub fn object<'py>(&'static self, py: Python<'py>) -> PyResult<&'py Object<'py>> {
        match self.object.get(py) {
            Some(made) => Ok(made.bind(py)),
            None => {
                let made = object(py, self.core)?;
                let _ = self.object.set(py, made.clone().unbind());
                Ok(made)
            }
        }
    }

    /// `np.add(*args)`: the inputs, and perhaps places for the outputs. Overrides take part.
    pub fn call<'py>(
        &'static self,
        py: Python<'py>,
        args: &[&Object<'py>],
    ) -> PyResult<Object<'py>> {
        let ufunc = self.object(py)?;
        let (inputs, out) = match args {
            [a, b, out] if self.core.nin() == 2 => (&[*a, *b][..], Some(*out)),
            [a, out] if self.core.nin() == 1 => (&[*a][..], Some(*out)),
            _ => (args, None),
        };
        if let Some(result) = call::simple(ufunc, self.core, inputs, out)? {
            return Ok(result);
        }
        let args: SmallVec<[Object<'py>; 4]> = args.iter().map(|&a| a.clone()).collect();
        call::general(ufunc, Args::positional_only(py, &args), false)
    }
}

macro_rules! ops {
    ($($name:ident)*) => {$(
        #[doc = concat!("The ufunc `", stringify!($name), "`, whose Python name is in lower case.")]
        pub static $name: Op = Op::new(&table::$name);
    )*};
}

ops! {
    ADD SUBTRACT MULTIPLY DIVIDE FLOOR_DIVIDE REMAINDER DIVMOD POWER MATMUL
    LEFT_SHIFT RIGHT_SHIFT BITWISE_AND BITWISE_OR BITWISE_XOR INVERT
    NEGATIVE POSITIVE ABSOLUTE RECIPROCAL SQUARE SQRT
    LESS LESS_EQUAL EQUAL NOT_EQUAL GREATER GREATER_EQUAL
    LOGICAL_AND LOGICAL_OR MAXIMUM MINIMUM CLIP CONJUGATE RINT REAL IMAG
}
