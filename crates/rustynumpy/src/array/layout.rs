//! How the elements of an array lie in memory, and their bytes.

use super::{Array, ArrayView};
use crate::args::Order;
use crate::calls;
use crate::error::Result;
use rustynumpy_core as engine;
use std::fmt;

/// `np.ndarray.flags`: how the elements lie in memory. From [`ArrayView::flags`].
///
/// The other flags of NumPy have no meaning here: every [`Array`] can be changed, and no
/// [`ArrayView`], and whether an array shares its memory only matters for the time that a
/// [change](Array::is_shared) takes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct Flags {
    /// `C_CONTIGUOUS`: the elements lie one after the other in C order.
    pub c_contiguous: bool,
    /// `F_CONTIGUOUS`: the elements lie one after the other in Fortran order.
    pub f_contiguous: bool,
    /// `ALIGNED`: each element lies where the processor wants it.
    pub aligned: bool,
}

impl Flags {
    /// `FNC`: Fortran order, but not C order, which arrays with one dimension have, too.
    pub fn fnc(self) -> bool {
        self.f_contiguous && !self.c_contiguous
    }

    /// `FORC`: Fortran order or C order.
    pub fn forc(self) -> bool {
        self.f_contiguous || self.c_contiguous
    }
}

/// `print(a.flags)`
impl fmt::Display for Flags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = |flag| if flag { "True" } else { "False" };
        writeln!(f, "  C_CONTIGUOUS : {}", text(self.c_contiguous))?;
        writeln!(f, "  F_CONTIGUOUS : {}", text(self.f_contiguous))?;
        write!(f, "  ALIGNED : {}", text(self.aligned))
    }
}

/// # Bytes
impl ArrayView<'_> {
    /// `a.flags`: how the elements lie in memory.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::zeros((2, 3), ())?;
    /// assert!(a.flags().c_contiguous && a.t().flags().f_contiguous);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn flags(&self) -> Flags {
        Flags {
            c_contiguous: self.raw.is_c_contiguous(),
            f_contiguous: self.raw.is_f_contiguous(),
            aligned: self.raw.is_aligned(),
        }
    }

    /// `a.tobytes(order)`: a copy of the bytes of all elements.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([[1u8, 2], [3, 4]]);
    /// assert_eq!(a.tobytes(())?, [1, 2, 3, 4]);
    /// assert_eq!(a.tobytes(np::Order::F)?, [1, 3, 2, 4]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// [`np::frombuffer`](crate::frombuffer) is the inverse. Numbers have the byte order of the
    /// dtype.
    ///
    /// # Errors
    /// If these are strings of any length, which are elsewhere.
    #[track_caller]
    pub fn tobytes(&self, order: impl Into<Order>) -> Result<Vec<u8>> {
        let elements = calls::ravel(self, order.into().engine())?;
        match calls::as_bytes(&elements) {
            Some(bytes) => Ok(bytes.to_vec()),
            None => Err(engine::Error::type_(format!(
                "elements of the dtype {} do not consist of their bytes",
                self.dtype()
            )))?,
        }
    }

    /// `a.byteswap()`: reverses the bytes of all numbers. The dtype stays the same, therefore
    /// these are other numbers.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([1u16, 256]).byteswap()?;
    /// assert_eq!(a, [256, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// To change the byte order of the dtype and to keep the numbers, use
    /// `a.astype(a.dtype().new_byteorder(np::Endian::Swapped))`.
    ///
    /// # Errors
    /// If these are strings of any length.
    #[track_caller]
    pub fn byteswap(&self) -> Result<Array> {
        let mut swapped = calls::copy(self, None, engine::Order::Any)?;
        calls::swap_bytes(&mut *swapped.elements_mut()?)?;
        Ok(swapped)
    }
}
