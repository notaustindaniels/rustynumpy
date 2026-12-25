//! Assignment between arrays (`array_assign_array.c`, `array_assign_scalar.c`).

use super::NdArray;
use crate::args::fmt_shape;
use crate::cast::{self, CastOpts};
use crate::error::{Error, Result};
use crate::operand::Operand;
use crate::strided::{LoopNest, NestOrder};

impl NdArray {
    /// `self[...] = src` with broadcasting and unchecked ("unsafe") casting.
    ///
    /// Overlapping memory is not handled yet.
    pub fn assign(&self, src: &NdArray) -> Result<()> {
        self.require_writeable("assignment destination")?;
        let Some(src_st) = src.broadcast_strides(&self.shape) else {
            return Err(Error::value(format!(
                "could not broadcast input array from shape {} into shape {}",
                fmt_shape(&src.shape),
                fmt_shape(&self.shape)
            )));
        };
        let kernel = cast::get_cast(&src.dtype, &self.dtype, CastOpts::default())?;
        let nest = LoopNest::new(
            &self.shape,
            &[(self.data, &self.strides), (src.data, &src_st)],
            NestOrder::Any,
        );
        kernel.checked(|| unsafe { nest.run(|p, s, n| kernel.call(p[1], s[1], p[0], s[0], n)) })
    }

    /// `self[...] = value`. Plain numbers must fit the dtype.
    pub fn assign_operand(&self, value: &Operand) -> Result<()> {
        match value {
            Operand::Array(a) => self.assign(a),
            Operand::Weak(w) => {
                self.require_writeable("assignment destination")?;
                self.assign(&w.to_array(&self.dtype.to_native())?)
            }
        }
    }
}
