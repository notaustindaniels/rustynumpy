//! `ndarray.flags` and `ndarray.setflags` (`flagsobject.c`, `methods.c`).

use std::fmt;

use super::{ArrayFlags, NdArray};
use crate::error::Result;
use crate::warnings::{self, Category};
use crate::{bail, err};

impl fmt::Display for ArrayFlags {
    /// The text Python shows for `a.flags`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let has = |flag| if self.contains(flag) { "True" } else { "False" };
        let warns = if self.contains(ArrayFlags::WARN_ON_WRITE) {
            "  (with WARN_ON_WRITE=True)"
        } else {
            ""
        };
        writeln!(f, "  C_CONTIGUOUS : {}", has(ArrayFlags::C_CONTIGUOUS))?;
        writeln!(f, "  F_CONTIGUOUS : {}", has(ArrayFlags::F_CONTIGUOUS))?;
        writeln!(f, "  OWNDATA : {}", has(ArrayFlags::OWNDATA))?;
        writeln!(f, "  WRITEABLE : {}{warns}", has(ArrayFlags::WRITEABLE))?;
        writeln!(f, "  ALIGNED : {}", has(ArrayFlags::ALIGNED))?;
        writeln!(f, "  WRITEBACKIFCOPY : {}", has(ArrayFlags::WRITEBACKIFCOPY))
    }
}

impl ArrayFlags {
    /// The flags of a NumPy scalar, which has no array behind it.
    pub const SCALAR: ArrayFlags = ArrayFlags::C_CONTIGUOUS
        .union(ArrayFlags::F_CONTIGUOUS)
        .union(ArrayFlags::OWNDATA)
        .union(ArrayFlags::ALIGNED);

    /// `flags.num`: the bits as the signed integer NumPy shows.
    pub fn num(self) -> i32 {
        self.bits() as i32
    }

    /// Look up a flag by one of its names (`flags['F_CONTIGUOUS']`, `flags['FNC']`).
    /// The names that include being writeable may issue a warning.
    pub fn get(self, name: &str) -> Result<bool> {
        Ok(match name {
            "C" | "CONTIGUOUS" | "C_CONTIGUOUS" => self.contains(ArrayFlags::C_CONTIGUOUS),
            "F" | "FORTRAN" | "F_CONTIGUOUS" => self.contains(ArrayFlags::F_CONTIGUOUS),
            "W" | "WRITEABLE" => self.writeable()?,
            "B" | "BEHAVED" => self.behaved()?,
            "O" | "OWNDATA" => self.contains(ArrayFlags::OWNDATA),
            "A" | "ALIGNED" => self.contains(ArrayFlags::ALIGNED),
            "X" | "WRITEBACKIFCOPY" => self.contains(ArrayFlags::WRITEBACKIFCOPY),
            "CA" | "CARRAY" => self.carray()?,
            "FA" | "FARRAY" => self.farray(),
            "FNC" => self.fnc(),
            "FORC" => self.forc(),
            _ => bail!(Key, "'Unknown flag'"),
        })
    }

    /// Test flags that include `WRITEABLE`, with the warning due for results of
    /// `broadcast_arrays`.
    fn has_writeable(self, all: ArrayFlags) -> Result<bool> {
        if self.contains(ArrayFlags::WARN_ON_WRITE) {
            warnings::warn(
                Category::Future,
                "future versions will not create a writeable array from broadcast_array. \
                 Set the writable flag explicitly to avoid this warning.",
            )?;
        }
        Ok(self.contains(all))
    }

    /// `flags.writeable`; use `contains(WRITEABLE)` to ask without a warning.
    pub fn writeable(self) -> Result<bool> {
        self.has_writeable(ArrayFlags::WRITEABLE)
    }
    /// `flags.behaved`: aligned and writeable.
    pub fn behaved(self) -> Result<bool> {
        self.has_writeable(ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE)
    }
    /// `flags.carray`: behaved and C contiguous.
    pub fn carray(self) -> Result<bool> {
        self.has_writeable(ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE | ArrayFlags::C_CONTIGUOUS)
    }
    /// `flags.farray`. NumPy documents "behaved, Fortran and not C contiguous", but
    /// any one of the first three properties is enough.
    pub fn farray(self) -> bool {
        self.intersects(ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE | ArrayFlags::F_CONTIGUOUS)
            && !self.contains(ArrayFlags::C_CONTIGUOUS)
    }
    /// `flags.fnc`: Fortran contiguous and not C contiguous.
    pub fn fnc(self) -> bool {
        self.contains(ArrayFlags::F_CONTIGUOUS) && !self.contains(ArrayFlags::C_CONTIGUOUS)
    }
    /// `flags.forc`: Fortran or C contiguous.
    pub fn forc(self) -> bool {
        self.intersects(ArrayFlags::F_CONTIGUOUS | ArrayFlags::C_CONTIGUOUS)
    }
}

impl NdArray {
    /// Change flags of this handle (`a.setflags(write, align, uic)`); `None` leaves
    /// a flag as it is. `ALIGNED` can be taken from an aligned array and given
    /// back, `WRITEBACKIFCOPY` only be cleared, and `WRITEABLE` be set if the memory
    /// and the array that owns it are writeable.
    pub fn set_flags(
        &mut self,
        write: Option<bool>,
        align: Option<bool>,
        uic: Option<bool>,
    ) -> Result<()> {
        let before = self.flags;
        if let Some(align) = align {
            if align && !self.has_aligned_layout() {
                bail!(Value, "cannot set aligned flag of mis-aligned array to True");
            }
            self.flags.set(ArrayFlags::ALIGNED, align);
        }
        if let Some(uic) = uic {
            if uic {
                self.flags = before;
                bail!(Value, "cannot set WRITEBACKIFCOPY flag to True");
            }
            self.flags.remove(ArrayFlags::WRITEBACKIFCOPY);
        }
        if uic.is_some() && write == Some(true) && !self.flags.contains(ArrayFlags::OWNDATA) {
            // NumPy has forgotten the base of a view by now.
            if !self.is_writeable() {
                bail!(
                    Value,
                    "Cannot make a non-writeable array writeable for arrays with a base that do \
                     not own their data."
                );
            }
            self.warn_on_write.set(false);
            return Ok(());
        }
        if let Some(write) = write
            && let Err(e) = self.set_writeable(write)
        {
            self.flags = before;
            return Err(e);
        }
        Ok(())
    }

    /// `a.flags[name] = value`.
    pub fn set_flag_by_name(&mut self, name: &str, value: bool) -> Result<()> {
        match name {
            "WRITEABLE" | "W" => self.set_flags(Some(value), None, None),
            "ALIGNED" | "A" => self.set_flags(None, Some(value), None),
            "WRITEBACKIFCOPY" | "X" => self.set_flags(None, None, Some(value)),
            _ => Err(err!(Key, "'Unknown flag'")),
        }
    }

    /// Mark the array so that the next write to it issues a warning
    /// (`flags._warn_on_write`). The mark goes away with that write or with
    /// `set_writeable`.
    pub fn set_warn_on_write(&mut self, value: bool) -> Result<()> {
        if !value {
            bail!(
                Value,
                "cannot clear '_warn_on_write', set writeable True to clear this private flag"
            );
        }
        if !self.is_writeable() {
            bail!(Value, "cannot set '_warn_on_write' flag when 'writable' is False");
        }
        self.warn_on_write.set(true);
        Ok(())
    }
}

/// Is `a` Fortran contiguous but not C contiguous (`np.isfortran`)?
pub fn isfortran(a: &NdArray) -> bool {
    a.flags().fnc()
}
