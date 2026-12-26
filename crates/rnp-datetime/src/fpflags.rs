//! Floating point exception flags as plain values.
//!
//! NumPy's loops raise flags in the processor's status register with
//! `npy_set_floatstatus_divbyzero()` and `npy_set_floatstatus_invalid()`, or by letting
//! floating point instructions do so. This crate returns them instead; the caller
//! merges them into its own status. The bits are those of `NPY_FPE_*`, so they can be
//! copied one to one.
//!
//! The status register itself means nothing after a call. Functions that compute with
//! floating point numbers may well raise flags there that NumPy does not report, or not
//! raise the ones that they return. A caller that uses the register has to restore it and
//! then raise the returned flags.

/// A set of floating point exception flags, numbered like NumPy's `NPY_FPE_*`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct FpFlags(pub u32);

impl FpFlags {
    /// No flag.
    pub const NONE: FpFlags = FpFlags(0);
    /// `NPY_FPE_DIVIDEBYZERO`
    pub const DIVIDE_BY_ZERO: FpFlags = FpFlags(1);
    /// `NPY_FPE_OVERFLOW`
    pub const OVERFLOW: FpFlags = FpFlags(2);
    /// `NPY_FPE_UNDERFLOW`
    pub const UNDERFLOW: FpFlags = FpFlags(4);
    /// `NPY_FPE_INVALID`
    pub const INVALID: FpFlags = FpFlags(8);

    /// Whether no flag is set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether all flags of `other` are set.
    #[inline]
    pub const fn contains(self, other: FpFlags) -> bool {
        self.0 & other.0 == other.0
    }

    /// The flags of both.
    #[inline]
    pub const fn union(self, other: FpFlags) -> FpFlags {
        FpFlags(self.0 | other.0)
    }

    /// `self` if `condition` holds, otherwise nothing. Free of branches.
    #[inline(always)]
    pub(crate) const fn when(self, condition: bool) -> FpFlags {
        FpFlags(self.0 & (condition as u32).wrapping_neg())
    }
}

impl core::ops::BitOr for FpFlags {
    type Output = FpFlags;
    #[inline]
    fn bitor(self, rhs: FpFlags) -> FpFlags {
        self.union(rhs)
    }
}

impl core::ops::BitOrAssign for FpFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: FpFlags) {
        *self = self.union(rhs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_operations() {
        let both = FpFlags::INVALID | FpFlags::DIVIDE_BY_ZERO;
        assert_eq!(both.0, 9);
        assert!(both.contains(FpFlags::INVALID));
        assert!(!both.contains(FpFlags::OVERFLOW));
        assert!(FpFlags::default().is_empty());
        assert_eq!(FpFlags::UNDERFLOW.when(false), FpFlags::NONE);
        assert_eq!(FpFlags::UNDERFLOW.when(true), FpFlags::UNDERFLOW);
    }
}
