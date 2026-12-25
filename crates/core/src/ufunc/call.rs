//! Elementwise calls: broadcasting, allocation of outputs, choice between the
//! direct and the buffered path, `out=` and `where=`.

use rustynumpy_math::fpe::FpFlags;
use smallvec::SmallVec;

use super::UFunc;
use crate::args::{Axis, Casting, Order};
use crate::array::NdArray;
use crate::dtype::TypeArg;
use crate::error::Result;
use crate::errstate;
use crate::operand::Operand;

/// Keyword arguments of a ufunc call.
#[derive(Clone, Debug)]
pub struct UFuncOpts {
    /// `out=`: empty, or one entry per output.
    pub out: SmallVec<[Option<NdArray>; 2]>,
    /// `where=`: a boolean array. Other elements of the output stay as they are.
    pub mask: Option<NdArray>,
    pub casting: Casting,
    pub order: Order,
    /// `signature=`, or `dtype=` for the outputs: empty, or one entry per
    /// operand.
    pub signature: SmallVec<[Option<TypeArg>; 4]>,
    /// `axes=` of generalized ufuncs: one entry per operand.
    pub axes: Option<Vec<Axis>>,
    /// `axis=` of generalized ufuncs with a single core dimension.
    pub axis: Option<isize>,
    /// `keepdims=` of generalized ufuncs.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for UFuncOpts {
    fn default() -> Self {
        UFuncOpts {
            out: SmallVec::new(),
            mask: None,
            casting: Casting::SameKind,
            order: Order::K,
            signature: SmallVec::new(),
            axes: None,
            axis: None,
            keepdims: false,
            __more: (),
        }
    }
}

impl UFunc {
    /// Call a ufunc with one output: `np.add(x, y)`.
    ///
    /// The operands are consumed, so that the memory of a temporary array can
    /// take the result.
    pub fn call<const N: usize>(&self, inputs: [Operand; N]) -> Result<NdArray> {
        debug_assert_eq!((self.nin, self.nout), (N, 1));
        let mut out = self.call_with(&inputs, &UFuncOpts::default())?;
        Ok(out.pop().expect("a ufunc returns all outputs"))
    }

    /// Call a ufunc with two outputs: `np.divmod(x, y)`.
    pub fn call2<const N: usize>(&self, inputs: [Operand; N]) -> Result<(NdArray, NdArray)> {
        debug_assert_eq!((self.nin, self.nout), (N, 2));
        let out = self.call_with(&inputs, &UFuncOpts::default())?;
        let [a, b] = out.into_inner().expect("a ufunc returns all outputs");
        Ok((a, b))
    }

    /// Call with keyword arguments. Returns all outputs.
    pub fn call_with(
        &self,
        inputs: &[Operand],
        opts: &UFuncOpts,
    ) -> Result<SmallVec<[NdArray; 2]>> {
        let (out, flags) = self.call_status(inputs, opts)?;
        errstate::report(&self.name, flags)?;
        Ok(out)
    }

    /// Like [`UFunc::call_with`], but returns the floating point errors of the
    /// loop instead of handling them as `errstate` says.
    pub fn call_status(
        &self,
        inputs: &[Operand],
        opts: &UFuncOpts,
    ) -> Result<(SmallVec<[NdArray; 2]>, FpFlags)> {
        let _ = (inputs, opts);
        crate::bail!(NotImplemented, "ufunc '{}' cannot be called yet", self.name)
    }
}
