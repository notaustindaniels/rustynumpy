//! Text forms of dtypes, as error messages have them: `dtype.str`, `dtype.name`,
//! `str()` and `repr()` (`numpy/_core/_dtype.py`).
//!
//! The host may show more than the engine knows about, such as `numpy.record` as
//! the type of a structured dtype.

use super::{
    ByteOrder, DType, DTypeClass, DatetimeMeta, DatetimeUnit, Detail, Field, ItemFlags, Title,
    TypeNum, user::UserClass,
};
use crate::dims::python_tuple;
use rnp_format::pyrepr::repr_str;
use std::fmt;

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
    /// `<` or `>`, or nothing where there is no byte order.
    fn order_text(&self) -> &'static str {
        let little = cfg!(target_endian = "little");
        match self.byteorder() {
            ByteOrder::NotApplicable => "",
            _ if little != self.is_swapped() => "<",
            _ => ">",
        }
    }

    /// `[25s]` for datetimes.
    fn unit_text(&self) -> String {
        self.datetime_meta()
            .map(|meta| meta.suffix())
            .unwrap_or_default()
    }

    /// `dtype.str`: byte order, kind and size, such as `<f8`.
    pub fn typestr(&self) -> String {
        if let Some(info) = self.vstring_info() {
            return format!("StringDType({})", info.parameters_repr());
        }
        if let Some(class) = self.new_style_class() {
            return class.describe(self);
        }
        let order = match self.order_text() {
            "" => "|",
            order => order,
        };
        let kind = self.kind() as char;
        match self.num() {
            TypeNum::Object => format!("{order}{kind}"),
            TypeNum::Unicode => format!("{order}{kind}{}", self.itemsize() / 4),
            _ => format!("{order}{kind}{}{}", self.itemsize(), self.unit_text()),
        }
    }

    /// The class if it is a user-defined one that does not follow the rules for old types.
    fn new_style_class(&self) -> Option<&'static dyn UserClass> {
        let user = self.user()?;
        Some(user.class()).filter(|class| !class.is_legacy())
    }

    /// `dtype.name`: `float64`, `str320`, `datetime64[ns]`.
    pub fn name(&self) -> String {
        if let Some(user) = self.user() {
            return match user.class().is_legacy() {
                true => user.class().describe(self),
                false => format!("{}{}", short_name(user.class()), self.itemsize() * 8),
            };
        }
        let stem = match self.kind() {
            b'b' => return "bool".to_string(),
            b'O' => return "object".to_string(),
            b'u' => "uint",
            b'i' => "int",
            b'f' => "float",
            b'c' => "complex",
            b'V' => "void",
            b'M' => "datetime",
            b'm' => "timedelta",
            b'S' => "bytes",
            b'U' => "str",
            _ => "StringDType",
        };
        if self.num().is_flexible() && self.itemsize() == 0 {
            return stem.to_string();
        }
        format!("{stem}{}{}", self.itemsize() * 8, self.unit_text())
    }

    /// What `np.dtype()` could be called with to get this dtype
    /// (`_construction_repr`). `with_align` includes the flag for aligned structs.
    fn construction(&self, with_align: bool, short: bool) -> String {
        match self.detail() {
            _ if let Some(fields) = self.any_fields() => self.struct_text(fields, with_align),
            Detail::Subarray { .. } => {
                let mut inner = self;
                let mut shapes = Vec::new();
                while let Some((base, shape)) = inner.subarray_info()
                    && inner.any_fields().is_none()
                {
                    shapes.push(shape);
                    inner = base;
                }
                let mut text = "(".repeat(shapes.len());
                text.push_str(&inner.construction(false, true));
                for shape in shapes.into_iter().rev() {
                    text.push_str(", ");
                    text.push_str(&python_tuple(shape));
                    text.push(')');
                }
                text
            }
            _ => self.scalar_text(short),
        }
    }

    /// `_scalar_str`
    fn scalar_text(&self, short: bool) -> String {
        let order = self.order_text();
        let kind = self.kind() as char;
        let size = self.itemsize();
        let has_order = matches!(self.byteorder(), ByteOrder::Swapped | ByteOrder::Explicit);
        match self.num() {
            TypeNum::User(user) if user.class().is_legacy() => user.class().describe(self),
            TypeNum::User(_) => format!("'{order}{}'", self.name()),
            TypeNum::Bool if short => "'?'".to_string(),
            TypeNum::Bool => "'bool'".to_string(),
            TypeNum::Object | TypeNum::VString => format!("'{kind}'"),
            num if num.is_flexible() && size == 0 => format!("'{order}{kind}'"),
            TypeNum::Unicode => format!("'{order}{kind}{}'", size / 4),
            num if num.is_datetime() => format!("'{order}{kind}8{}'", self.unit_text()),
            num if num.is_number() && !short && !has_order => format!("'{}'", self.name()),
            _ => format!("'{order}{kind}{size}'"),
        }
    }

    /// `_struct_str`: a list where it gives the same layout, a dictionary otherwise.
    fn struct_text(&self, fields: &[Field], with_align: bool) -> String {
        let aligned = self.flags().contains(ItemFlags::ALIGNED_STRUCT);
        let text = if !(with_align && aligned)
            && super::structs::is_default_layout(fields, self.itemsize(), aligned)
        {
            struct_list_text(fields)
        } else {
            self.struct_dict_text(fields, with_align && aligned)
        };
        match (self.ext().and_then(|ext| ext.type_name()), self.num()) {
            (Some(name), _) => format!("({name}, {text})"),
            (None, TypeNum::Void) => text,
            (None, num) => format!("({}.{}, {text})", crate::package::name(), num.scalar_name()),
        }
    }

    fn struct_dict_text(&self, fields: &[Field], aligned: bool) -> String {
        let join = |item: &dyn Fn(&Field) -> String| {
            fields.iter().map(item).collect::<Vec<_>>().join(", ")
        };
        let mut text = format!(
            "{{'names': [{}], 'formats': [{}], 'offsets': [{}]",
            join(&|field| repr_str(&field.name)),
            join(&|field| field.dtype.construction(false, true)),
            join(&|field| field.offset.to_string()),
        );
        if fields.iter().any(|field| field.title.is_some()) {
            let title = |field: &Field| field.title.as_ref().map_or("None".to_string(), title_repr);
            text += &format!(", 'titles': [{}]", join(&title));
        }
        text += &format!(", 'itemsize': {}", self.itemsize());
        text += if aligned { ", 'aligned': True}" } else { "}" };
        text
    }

    /// The DType class name, `Float64DType` and so on.
    pub fn class_name(&self) -> String {
        DTypeClass::Num(self.num()).to_string()
    }
}

/// The name of a class without its module.
fn short_name(class: &dyn UserClass) -> &str {
    class.name().rsplit('.').next().unwrap_or_default()
}

/// `_struct_list_str`
fn struct_list_text(fields: &[Field]) -> String {
    let item = |field: &Field| {
        let name = repr_str(&field.name);
        let name = match &field.title {
            Some(title) => format!("({}, {name})", title_repr(title)),
            None => name,
        };
        match field.dtype.subarray_info() {
            Some((base, shape)) => {
                format!(
                    "({name}, {}, {})",
                    base.construction(false, true),
                    python_tuple(shape)
                )
            }
            None => format!("({name}, {})", field.dtype.construction(false, true)),
        }
    };
    format!(
        "[{}]",
        fields.iter().map(item).collect::<Vec<_>>().join(", ")
    )
}

fn title_repr(title: &Title) -> String {
    match title {
        Title::Str(title) => repr_str(title),
        Title::Foreign(object) => format!("{object:?}"),
    }
}

/// `str(dtype)`
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&match self.detail() {
            _ if self.any_fields().is_some() => self.construction(true, true),
            Detail::Subarray { .. } => self.construction(true, true),
            Detail::VString(_) => self.typestr(),
            _ if self.num().is_flexible() || self.is_swapped() => self.typestr(),
            _ => match self.new_style_class() {
                Some(class) => class.describe(self),
                None => self.name(),
            },
        })
    }
}

/// `repr(dtype)`
impl fmt::Debug for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Detail::VString(_) = self.detail() {
            return f.write_str(&self.typestr());
        }
        if let Some(class) = self.new_style_class() {
            return f.write_str(&class.describe(self));
        }
        let align = if self.flags().contains(ItemFlags::ALIGNED_STRUCT) {
            ", align=True"
        } else {
            ""
        };
        write!(f, "dtype({}{align})", self.construction(false, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{ByteOrderChange, StructBuilder};

    fn dt(text: &str) -> DType {
        DType::parse(text).unwrap()
    }

    fn texts(dtype: &DType) -> (String, String) {
        (dtype.to_string(), format!("{dtype:?}"))
    }

    #[test]
    fn simple_types() {
        for (dtype, name, str, repr) in [
            ("f8", "float64", "float64", "dtype('float64')"),
            (">f8", "float64", ">f8", "dtype('>f8')"),
            ("?", "bool", "bool", "dtype('bool')"),
            ("i1", "int8", "int8", "dtype('int8')"),
            ("S3", "bytes24", "|S3", "dtype('S3')"),
            ("S", "bytes", "|S0", "dtype('S')"),
            ("U5", "str160", "<U5", "dtype('<U5')"),
            (">U", "str", ">U0", "dtype('>U')"),
            ("V4", "void32", "|V4", "dtype('V4')"),
            ("O", "object", "object", "dtype('O')"),
            (
                "M8[ns]",
                "datetime64[ns]",
                "datetime64[ns]",
                "dtype('<M8[ns]')",
            ),
            (
                ">m8[25s]",
                "timedelta64[25s]",
                ">m8[25s]",
                "dtype('>m8[25s]')",
            ),
            ("M8", "datetime64", "datetime64", "dtype('<M8')"),
            ("T", "StringDType128", "StringDType()", "StringDType()"),
        ] {
            let dtype = dt(dtype);
            assert_eq!(
                (dtype.name(), texts(&dtype)),
                (name.into(), (str.into(), repr.into()))
            );
        }
    }

    #[test]
    fn explicit_byte_order() {
        let swap = ByteOrderChange::Swap;
        let twice = |text: &str| texts(&dt(text).new_byteorder(swap).new_byteorder(swap));
        let native = char::from(ByteOrder::NATIVE_CHAR);
        let expected = |str: &str, repr: String| (str.to_string(), repr);
        assert_eq!(
            twice("f8"),
            expected("float64", format!("dtype('{native}f8')"))
        );
        assert_eq!(twice("i1"), expected("int8", "dtype('int8')".into()));
    }

    #[test]
    fn composite_types() {
        let block = DType::subarray(dt("i4"), &[2, 3]).unwrap();
        assert_eq!(
            texts(&block),
            ("('<i4', (2, 3))".into(), "dtype(('<i4', (2, 3)))".into())
        );

        let fields = [("a", dt("?")), ("b", block), ("it's", dt(">f8"))];
        let packed = DType::structured(fields.clone(), false).unwrap();
        let list = "[('a', '?'), ('b', '<i4', (2, 3)), (\"it's\", '>f8')]";
        assert_eq!(texts(&packed), (list.into(), format!("dtype({list})")));
        let aligned = DType::structured(fields, true).unwrap();
        assert_eq!(
            texts(&aligned),
            (
                "{'names': ['a', 'b', \"it's\"], 'formats': ['?', ('<i4', (2, 3)), '>f8'], 'offsets': \
                 [0, 4, 32], 'itemsize': 40, 'aligned': True}"
                    .into(),
                format!("dtype({list}, align=True)")
            )
        );

        let mut builder = StructBuilder::new(false);
        builder
            .push("x".into(), Some(Title::Str("t".into())), dt("i2"))
            .unwrap();
        let titled = builder.finish().unwrap();
        assert_eq!(titled.to_string(), "[(('t', 'x'), '<i2')]");
        let mut builder = StructBuilder::new(false);
        builder
            .place(Some(Title::Str("t".into())), dt("i2"), Some(2), || {
                Ok("x".into())
            })
            .unwrap();
        builder
            .place(None, titled, Some(4), || Ok("y".into()))
            .unwrap();
        let text = "{'names': ['x', 'y'], 'formats': ['<i2', [(('t', 'x'), '<i2')]], 'offsets': [2, 4], \
                    'titles': ['t', None], 'itemsize': 6}";
        assert_eq!(
            texts(&builder.finish().unwrap()),
            (text.into(), format!("dtype({text})"))
        );

        let halves = DType::structured([("lo", dt("i2")), ("hi", dt("i2"))], false).unwrap();
        assert_eq!(
            format!("{:?}", dt("i4").with_fields_of(&halves).unwrap()),
            "dtype((numpy.int32, [('lo', '<i2'), ('hi', '<i2')]))"
        );
    }
}
