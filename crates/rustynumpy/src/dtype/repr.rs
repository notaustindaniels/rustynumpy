//! Text forms of dtypes. The Python layer has its own implementation in
//! `_core/_dtype.py`; this one serves Rust users and error messages.

use super::{ByteOrder, DType, DTypeClassName, DatetimeMeta, DatetimeUnit, Detail, Title, TypeNum};
use std::fmt::{self, Write};

impl DatetimeMeta {
    /// `[25s]`, or nothing for the generic unit (`metastr_to_unicode`).
    pub fn suffix(&self) -> String {
        match self.unit {
            DatetimeUnit::Generic => String::new(),
            unit if self.num == 1 => format!("[{}]", unit.name()),
            unit => format!("[{}{}]", self.num, unit.name()),
        }
    }
}

impl DType {
    /// `dtype.str`: byte order, kind and size, such as `<f8`.
    pub fn typestr(&self) -> String {
        if let Some(info) = self.vstring_info() {
            return format!("StringDType({})", info.parameters_repr());
        }
        let order = match self.byteorder() {
            ByteOrder::Native => ByteOrder::NATIVE_CHAR,
            ByteOrder::Swapped => ByteOrder::SWAPPED_CHAR,
            ByteOrder::NotApplicable => b'|',
        } as char;
        let kind = self.kind() as char;
        match self.num() {
            TypeNum::Object => "|O".to_string(),
            TypeNum::Unicode => format!("{order}U{}", self.itemsize() / 4),
            TypeNum::Datetime | TypeNum::Timedelta => {
                let suffix = self.datetime_meta().map(|m| m.suffix()).unwrap_or_default();
                format!("{order}{kind}8{suffix}")
            }
            _ => format!("{order}{kind}{}", self.itemsize()),
        }
    }

    /// `dtype.name`: `float64`, `str320`, `datetime64[ns]`.
    pub fn name(&self) -> String {
        match self.num() {
            TypeNum::String => match self.itemsize() {
                0 => "bytes".to_string(),
                n => format!("bytes{}", n * 8),
            },
            TypeNum::Unicode => match self.itemsize() {
                0 => "str".to_string(),
                n => format!("str{}", n * 8),
            },
            TypeNum::Void => match self.itemsize() {
                0 => "void".to_string(),
                n => format!("void{}", n * 8),
            },
            TypeNum::Object => "object".to_string(),
            TypeNum::Datetime | TypeNum::Timedelta => {
                let suffix = self.datetime_meta().map(|m| m.suffix()).unwrap_or_default();
                format!("{}{suffix}", self.num().scalar_name())
            }
            TypeNum::VString => self.typestr(),
            num => num.scalar_name().to_string(),
        }
    }

    /// The part between the parentheses of `repr(dtype)`, without quotes added
    /// for structured types.
    fn write_construction(&self, f: &mut dyn Write, short: bool) -> fmt::Result {
        match self.detail() {
            Detail::Struct { fields } => {
                let simple = fields.iter().try_fold(0, |end, field| {
                    (field.offset == end).then(|| end + field.dtype.itemsize())
                }) == Some(self.itemsize());
                if simple && !self.flags().contains(super::ItemFlags::ALIGNED_STRUCT) {
                    f.write_char('[')?;
                    for (i, field) in fields.iter().enumerate() {
                        if i > 0 {
                            f.write_str(", ")?;
                        }
                        f.write_char('(')?;
                        if let Some(Title::Str(title)) = &field.title {
                            write!(f, "('{title}', '{}')", field.name)?;
                        } else {
                            write!(f, "'{}'", field.name)?;
                        }
                        f.write_str(", ")?;
                        if let Some((base, shape)) = field.dtype.subarray_info() {
                            base.write_construction(f, true)?;
                            write!(f, ", {}", python_tuple(shape))?;
                        } else {
                            field.dtype.write_construction(f, true)?;
                        }
                        f.write_char(')')?;
                    }
                    return f.write_char(']');
                }
                let list = |items: Vec<String>| items.join(", ");
                write!(
                    f,
                    "{{'names': [{}], 'formats': [{}], 'offsets': [{}], 'itemsize': {}{}}}",
                    list(fields.iter().map(|x| format!("'{}'", x.name)).collect()),
                    list(fields.iter().map(|x| x.dtype.construction(true)).collect()),
                    list(fields.iter().map(|x| x.offset.to_string()).collect()),
                    self.itemsize(),
                    if self.flags().contains(super::ItemFlags::ALIGNED_STRUCT) {
                        ", 'aligned': True"
                    } else {
                        ""
                    }
                )
            }
            Detail::Subarray { base, shape } => {
                f.write_char('(')?;
                base.write_construction(f, short)?;
                write!(f, ", {})", python_tuple(shape))
            }
            Detail::VString(info) => write!(f, "StringDType({})", info.parameters_repr()),
            _ => {
                let builtin = self.is_native()
                    && (self.num().is_numeric() || self.num().is_object());
                if builtin && !short {
                    write!(f, "'{}'", if self.num().is_object() { "O".to_string() } else { self.name() })
                } else if self.num().is_flexible() && self.itemsize() == 0 {
                    write!(f, "'{}'", self.kind() as char)
                } else {
                    write!(f, "'{}'", self.typestr())
                }
            }
        }
    }

    fn construction(&self, short: bool) -> String {
        let mut s = String::new();
        self.write_construction(&mut s, short).expect("writing to a String cannot fail");
        s
    }

    /// The DType class name, `Float64DType` and so on.
    pub fn class_name(&self) -> String {
        DTypeClassName::Num(self.num()).to_string()
    }
}

/// Formats like a Python tuple: `(2, 3)`, `(3,)`.
fn python_tuple(dims: &[isize]) -> String {
    match dims {
        [one] => format!("({one},)"),
        _ => format!("({})", dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    }
}

/// `str(dtype)`
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.detail() {
            Detail::Struct { .. } | Detail::Subarray { .. } | Detail::VString(_) => {
                self.write_construction(f, true)
            }
            _ if self.num().is_flexible() || self.is_swapped() => f.write_str(&self.typestr()),
            _ => f.write_str(&self.name()),
        }
    }
}

/// `repr(dtype)`
impl fmt::Debug for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Detail::VString(info) = self.detail() {
            return write!(f, "StringDType({})", info.parameters_repr());
        }
        write!(f, "dtype({}", self.construction(false))?;
        if self.flags().contains(super::ItemFlags::ALIGNED_STRUCT) {
            f.write_str(", align=True")?;
        }
        f.write_char(')')
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_forms() {
        let f8 = DType::builtin(TypeNum::Double);
        assert_eq!((f8.to_string(), format!("{f8:?}")), ("float64".into(), "dtype('float64')".into()));
        assert_eq!(format!("{:?}", DType::unicode(5)), "dtype('<U5')");
        assert_eq!(DType::bytes(3).to_string(), "|S3");
        assert_eq!(format!("{:?}", DType::object()), "dtype('O')");
        let ns = DType::datetime64(DatetimeMeta::new(DatetimeUnit::Nanosecond, 1));
        assert_eq!(ns.to_string(), "datetime64[ns]");
        assert_eq!(format!("{ns:?}"), "dtype('<M8[ns]')");
        let s = DType::structured([("a", DType::builtin(TypeNum::Int)), ("b", f8)], false).unwrap();
        assert_eq!(s.to_string(), "[('a', '<i4'), ('b', '<f8')]");
    }
}
