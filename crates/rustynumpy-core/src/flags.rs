//! Array flags and the small enums NumPy passes around (order, casting, ...).
//! Numeric values are those of NumPy's C API.

use std::fmt;

macro_rules! bit_flags {
    ($(#[$doc:meta])* $name:ident: $repr:ty { $($(#[$fdoc:meta])* $flag:ident = $value:expr;)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
        #[repr(transparent)]
        pub struct $name(pub $repr);

        // Private flags may not need everything.
        #[allow(dead_code)]
        impl $name {
            pub const NONE: $name = $name(0);
            $($(#[$fdoc])* pub const $flag: $name = $name($value);)*

            /// True when every bit of `other` is set.
            #[inline]
            pub const fn contains(self, other: $name) -> bool {
                self.0 & other.0 == other.0
            }
            /// True when at least one bit of `other` is set.
            #[inline]
            pub const fn intersects(self, other: $name) -> bool {
                self.0 & other.0 != 0
            }
            #[inline]
            pub const fn with(self, other: $name) -> $name {
                $name(self.0 | other.0)
            }
            #[inline]
            pub const fn without(self, other: $name) -> $name {
                $name(self.0 & !other.0)
            }
            #[inline]
            pub fn set(&mut self, other: $name, on: bool) {
                *self = if on { self.with(other) } else { self.without(other) };
            }
        }
        impl std::ops::BitOr for $name {
            type Output = $name;
            #[inline]
            fn bitor(self, rhs: $name) -> $name {
                self.with(rhs)
            }
        }
        impl std::ops::BitOrAssign for $name {
            #[inline]
            fn bitor_assign(&mut self, rhs: $name) {
                *self = self.with(rhs);
            }
        }
        impl std::ops::BitAnd for $name {
            type Output = $name;
            #[inline]
            fn bitand(self, rhs: $name) -> $name {
                $name(self.0 & rhs.0)
            }
        }
    };
}
pub(crate) use bit_flags;

bit_flags! {
    /// `NPY_ARRAY_*`.
    ArrayFlags: i32 {
        C_CONTIGUOUS = 0x0001;
        F_CONTIGUOUS = 0x0002;
        OWNDATA = 0x0004;
        FORCECAST = 0x0010;
        ENSURECOPY = 0x0020;
        ENSUREARRAY = 0x0040;
        ELEMENTSTRIDES = 0x0080;
        ALIGNED = 0x0100;
        NOTSWAPPED = 0x0200;
        WRITEABLE = 0x0400;
        WRITEBACKIFCOPY = 0x2000;
        ENSURENOCOPY = 0x4000;
        BEHAVED = 0x0100 | 0x0400;
        CARRAY = 0x0001 | 0x0100 | 0x0400;
        CARRAY_RO = 0x0001 | 0x0100;
        FARRAY = 0x0002 | 0x0100 | 0x0400;
        FARRAY_RO = 0x0002 | 0x0100;
        DEFAULT = 0x0001 | 0x0100 | 0x0400;
        UPDATE_ALL = 0x0001 | 0x0002 | 0x0100;
        /// Array came from broadcasting: warn when it is written to.
        WARN_ON_WRITE = i32::MIN;
    }
}

/// `NPY_ORDER`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum Order {
    /// Fortran if all inputs are Fortran, otherwise C.
    Any = -1,
    #[default]
    C = 0,
    F = 1,
    /// As close to the inputs' memory order as possible.
    Keep = 2,
}

/// `NPY_COPYMODE`: whether a function may answer with the memory of its argument.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum CopyMode {
    /// Fail if there would have to be a copy.
    Never = 0,
    Always = 1,
    #[default]
    IfNeeded = 2,
}

/// `NPY_CASTING`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(i32)]
pub enum Casting {
    No = 0,
    Equiv = 1,
    Safe = 2,
    SameKind = 3,
    Unsafe = 4,
    /// Unsafe, but fails if any value changes.
    SameValue = 4 | 64,
}

impl Casting {
    /// The level without the same-value modifier, for comparisons.
    #[inline]
    pub fn level(self) -> i32 {
        self as i32 & !64
    }

    /// Whether a cast that is known to be `self` is permitted by `rule`.
    #[inline]
    pub fn permitted_by(self, rule: Casting) -> bool {
        self.level() <= rule.level()
    }

    /// The weaker (less strict) of two safety levels (`PyArray_MinCastSafety`).
    pub fn min_safety(self, other: Casting) -> Casting {
        if self.level() > other.level() {
            self
        } else {
            other
        }
    }
}

/// For the datetime kernels, which have the same rules.
impl From<Casting> for rnp_datetime::unit::Casting {
    fn from(casting: Casting) -> Self {
        match casting {
            Casting::No => Self::No,
            Casting::Equiv => Self::Equiv,
            Casting::Safe => Self::Safe,
            Casting::SameKind => Self::SameKind,
            Casting::Unsafe => Self::Unsafe,
            Casting::SameValue => Self::SameValue,
        }
    }
}

impl fmt::Display for Casting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Casting::No => "no",
            Casting::Equiv => "equiv",
            Casting::Safe => "safe",
            Casting::SameKind => "same_kind",
            Casting::Unsafe => "unsafe",
            Casting::SameValue => "same_value",
        })
    }
}

/// `NPY_CLIPMODE`: what to do with out-of-bounds indices.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum ClipMode {
    Clip = 0,
    Wrap = 1,
    Raise = 2,
}

/// `NPY_SEARCHSIDE`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum SearchSide {
    Left = 0,
    Right = 1,
}

/// `NPY_CORRELATEMODE`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum CorrelateMode {
    Valid = 0,
    Same = 1,
    Full = 2,
}

bit_flags! {
    /// `NPY_SORTKIND`: default is quicksort, optionally stable and/or descending.
    SortFlags: i32 {
        HEAP = 1;
        STABLE = 2;
        DESCENDING = 4;
    }
}
