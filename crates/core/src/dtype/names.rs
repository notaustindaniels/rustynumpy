//! Text forms of dtypes (`_core/_dtype.py`): `str`, `repr`, `name`, `str_`.

use std::fmt;

use super::{ByteOrder, DType, NATIVE_ORDER_CHAR, TypeNum};

impl fmt::Debug for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dtype('{}')", self)
    }
}

/// `str(dtype)`: the scalar name for native builtin types, else the type string.
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let order = match self.byteorder {
            ByteOrder::Native => NATIVE_ORDER_CHAR,
            o => o.char(),
        };
        match self.num {
            TypeNum::Unicode => write!(f, "{order}U{}", self.itemsize / 4),
            TypeNum::String => write!(f, "|S{}", self.itemsize),
            TypeNum::Void => write!(f, "|V{}", self.itemsize),
            n if self.byteorder == ByteOrder::Swapped => {
                write!(f, "{order}{}{}", n.kind(), self.itemsize)
            }
            n => f.write_str(n.name()),
        }
    }
}
