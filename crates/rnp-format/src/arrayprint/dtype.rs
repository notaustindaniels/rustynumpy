//! A description of dtypes and its text form.
//!
//! Port of `numpy/_core/_dtype.py` and of `dtype_is_implied` and `dtype_short_repr` in
//! `numpy/_core/arrayprint.py`.

use crate::pyrepr::repr_str;
use crate::scalar::LegacyMode;
use std::fmt::Write;
use std::mem::{align_of, size_of};

/// The numeric types, in the order of NumPy's type numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Number {
    Bool,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    /// `np.longlong`, which prints as `int64` but is a type of its own.
    LongLong,
    /// `np.ulonglong`, which prints as `uint64` but is a type of its own.
    ULongLong,
    Float16,
    Float32,
    Float64,
    /// Native C long double.
    LongDouble,
    Complex64,
    Complex128,
    /// Two native C long doubles.
    CLongDouble,
}

impl Number {
    /// `dtype.kind`.
    pub const fn kind(self) -> char {
        use Number::*;
        match self {
            Bool => 'b',
            Int8 | Int16 | Int32 | Int64 | LongLong => 'i',
            UInt8 | UInt16 | UInt32 | UInt64 | ULongLong => 'u',
            Float16 | Float32 | Float64 | LongDouble => 'f',
            Complex64 | Complex128 | CLongDouble => 'c',
        }
    }

    /// `dtype.itemsize`.
    pub const fn itemsize(self) -> usize {
        use Number::*;
        match self {
            Bool | Int8 | UInt8 => 1,
            Int16 | UInt16 | Float16 => 2,
            Int32 | UInt32 | Float32 => 4,
            Int64 | UInt64 | LongLong | ULongLong | Float64 | Complex64 => 8,
            Complex128 => 16,
            LongDouble => size_of::<rnp_math::LongDouble>(),
            CLongDouble => size_of::<rnp_math::CLongDouble>(),
        }
    }

    const fn alignment(self) -> usize {
        match (self.kind(), self.itemsize()) {
            (_, 1) => 1,
            (_, 2) => 2,
            ('f', 4) | ('c', 8) => align_of::<f32>(),
            ('f', 16) | ('c', 32) => align_of::<rnp_math::LongDouble>(),
            ('f' | 'c', _) => align_of::<f64>(),
            (_, 4) => align_of::<i32>(),
            _ => align_of::<i64>(),
        }
    }
}

/// The base unit of a datetime or timedelta dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TimeUnit {
    Year,
    Month,
    Week,
    Day,
    Hour,
    Minute,
    Second,
    Millisecond,
    Microsecond,
    Nanosecond,
    Picosecond,
    Femtosecond,
    Attosecond,
    Generic,
}

impl TimeUnit {
    /// The abbreviation that dtypes use, or `"generic"`.
    pub const fn abbreviation(self) -> &'static str {
        match self {
            TimeUnit::Year => "Y",
            TimeUnit::Month => "M",
            TimeUnit::Week => "W",
            TimeUnit::Day => "D",
            TimeUnit::Hour => "h",
            TimeUnit::Minute => "m",
            TimeUnit::Second => "s",
            TimeUnit::Millisecond => "ms",
            TimeUnit::Microsecond => "us",
            TimeUnit::Nanosecond => "ns",
            TimeUnit::Picosecond => "ps",
            TimeUnit::Femtosecond => "fs",
            TimeUnit::Attosecond => "as",
            TimeUnit::Generic => "generic",
        }
    }

    /// Parses an abbreviation, e.g. `"ns"`.
    pub fn from_abbreviation(abbreviation: &str) -> Option<TimeUnit> {
        use TimeUnit::*;
        [
            Year,
            Month,
            Week,
            Day,
            Hour,
            Minute,
            Second,
            Millisecond,
            Microsecond,
            Nanosecond,
            Picosecond,
            Femtosecond,
            Attosecond,
            Generic,
        ]
        .into_iter()
        .find(|unit| unit.abbreviation() == abbreviation)
    }

    /// The name that `str(np.timedelta64(...))` uses.
    pub(super) const fn plural(self) -> &'static str {
        match self {
            TimeUnit::Year => "years",
            TimeUnit::Month => "months",
            TimeUnit::Week => "weeks",
            TimeUnit::Day => "days",
            TimeUnit::Hour => "hours",
            TimeUnit::Minute => "minutes",
            TimeUnit::Second => "seconds",
            TimeUnit::Millisecond => "milliseconds",
            TimeUnit::Microsecond => "microseconds",
            TimeUnit::Nanosecond => "nanoseconds",
            TimeUnit::Picosecond => "picoseconds",
            TimeUnit::Femtosecond => "femtoseconds",
            TimeUnit::Attosecond => "attoseconds",
            TimeUnit::Generic => "generic time units",
        }
    }
}

/// The type of the elements of an array, as far as printing needs to know it.
///
/// `swapped` stands for a byte order that is not the machine's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DType {
    Number {
        number: Number,
        swapped: bool,
    },
    /// `S`, given the number of bytes.
    Bytes(usize),
    /// `U`, given the number of characters.
    Str {
        len: usize,
        swapped: bool,
    },
    /// `V` without fields, given the number of bytes.
    Void(usize),
    /// `M8[<count><unit>]`.
    Datetime {
        unit: TimeUnit,
        count: i32,
        swapped: bool,
    },
    /// `m8[<count><unit>]`.
    Timedelta {
        unit: TimeUnit,
        count: i32,
        swapped: bool,
    },
    Object,
    /// A dtype with fields.
    Struct(StructType),
    /// A dtype with a shape.  Only fields can have such a dtype.
    Subarray {
        base: Box<DType>,
        shape: Vec<usize>,
    },
    /// Any other dtype, such as `StringDType()`, given its `repr`.
    Other {
        name: String,
        itemsize: usize,
        alignment: usize,
    },
}

/// A structured dtype.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructType {
    pub fields: Vec<Field>,
    /// `dtype.itemsize`.
    pub itemsize: usize,
    /// `dtype.alignment`, which is 1 unless `aligned` is set.
    pub alignment: usize,
    /// `dtype.isalignedstruct`: whether the dtype was created with `align=True`.
    pub aligned: bool,
    /// The full name of the scalar type if it is not `numpy.void`, for instance
    /// `numpy.record`.
    pub type_name: Option<String>,
}

/// A field of a structured dtype.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub name: String,
    pub title: Option<String>,
    pub dtype: DType,
    pub offset: usize,
}

impl StructType {
    /// The dtype that `np.dtype([(name, dtype), ...])` creates: fields without
    /// padding between them.
    pub fn packed<N: Into<String>>(fields: impl IntoIterator<Item = (N, DType)>) -> StructType {
        let mut itemsize = 0;
        let fields = fields.into_iter().map(|(name, dtype)| {
            let offset = itemsize;
            itemsize += dtype.itemsize();
            Field {
                name: name.into(),
                title: None,
                dtype,
                offset,
            }
        });
        let fields = fields.collect();
        StructType {
            fields,
            itemsize,
            alignment: 1,
            aligned: false,
            type_name: None,
        }
    }

    /// `_is_packed`: whether a list of the fields is enough to recreate the dtype.
    fn is_packed(&self) -> bool {
        let mut total = 0usize;
        let mut max_alignment = 1;
        for field in &self.fields {
            if self.aligned {
                let alignment = field.dtype.alignment();
                total = total.next_multiple_of(alignment);
                max_alignment = max_alignment.max(alignment);
            }
            if field.offset != total {
                return false;
            }
            total += field.dtype.itemsize();
        }
        total.next_multiple_of(max_alignment) == self.itemsize
    }

    /// `_struct_list_str`.
    fn list_str(&self, legacy: LegacyMode) -> String {
        let items = self.fields.iter().map(|field| {
            let name = repr_str(&field.name);
            let name = match &field.title {
                Some(title) => format!("({}, {name})", repr_str(title)),
                None => name,
            };
            match &field.dtype {
                // The parentheses of the subarray are left out.
                DType::Subarray { base, shape } => {
                    format!(
                        "({name}, {}, {})",
                        base.construction_str(legacy),
                        tuple_repr(shape)
                    )
                }
                dtype => format!("({name}, {})", dtype.construction_str(legacy)),
            }
        });
        format!("[{}]", items.collect::<Vec<_>>().join(", "))
    }

    /// `_struct_dict_str`.
    fn dict_str(&self, include_aligned_flag: bool, legacy: LegacyMode) -> String {
        let (colon, separator) = if legacy <= LegacyMode::V1_21 {
            (":", ",")
        } else {
            (": ", ", ")
        };
        let list = |item: &dyn Fn(&Field) -> String| {
            format!(
                "[{}]",
                self.fields
                    .iter()
                    .map(item)
                    .collect::<Vec<_>>()
                    .join(separator)
            )
        };
        let mut out = format!("{{'names'{colon}{}", list(&|field| repr_str(&field.name)));
        let formats = list(&|field| field.dtype.construction_str(legacy));
        let offsets = list(&|field| field.offset.to_string());
        write!(
            out,
            ", 'formats'{colon}{formats}, 'offsets'{colon}{offsets}"
        )
        .unwrap();
        if self.fields.iter().any(|field| field.title.is_some()) {
            let titles = list(&|field| {
                field
                    .title
                    .as_ref()
                    .map_or("None".to_owned(), |t| repr_str(t))
            });
            write!(out, ", 'titles'{colon}{titles}").unwrap();
        }
        write!(out, ", 'itemsize'{colon}{}", self.itemsize).unwrap();
        if include_aligned_flag && self.aligned {
            write!(out, ", 'aligned'{colon}True").unwrap();
        }
        out + "}"
    }

    /// `_struct_str`.
    fn str(&self, include_align: bool, legacy: LegacyMode) -> String {
        // The list cannot include the `align` flag.
        let fields = if !(include_align && self.aligned) && self.is_packed() {
            self.list_str(legacy)
        } else {
            self.dict_str(include_align, legacy)
        };
        match &self.type_name {
            Some(type_name) => format!("({type_name}, {fields})"),
            None => fields,
        }
    }
}

/// The `repr` of a Python tuple of integers.
pub(super) fn tuple_repr(items: &[usize]) -> String {
    match items {
        [item] => format!("({item},)"),
        _ => format!(
            "({})",
            items
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

impl From<Number> for DType {
    /// The dtype in native byte order.
    fn from(number: Number) -> DType {
        DType::Number {
            number,
            swapped: false,
        }
    }
}

impl DType {
    /// `dtype.itemsize`.
    pub fn itemsize(&self) -> usize {
        match self {
            DType::Number { number, .. } => number.itemsize(),
            DType::Bytes(len) | DType::Void(len) => *len,
            DType::Str { len, .. } => 4 * len,
            DType::Datetime { .. } | DType::Timedelta { .. } => size_of::<i64>(),
            DType::Object => size_of::<usize>(),
            DType::Struct(info) => info.itemsize,
            DType::Subarray { base, shape } => shape.iter().product::<usize>() * base.itemsize(),
            DType::Other { itemsize, .. } => *itemsize,
        }
    }

    /// `dtype.alignment`.
    pub fn alignment(&self) -> usize {
        match self {
            DType::Number { number, .. } => number.alignment(),
            DType::Bytes(_) | DType::Void(_) => 1,
            DType::Str { .. } => align_of::<u32>(),
            DType::Datetime { .. } | DType::Timedelta { .. } => align_of::<i64>(),
            DType::Object => align_of::<usize>(),
            DType::Struct(info) => info.alignment.max(1),
            DType::Subarray { base, .. } => base.alignment(),
            DType::Other { alignment, .. } => (*alignment).max(1),
        }
    }

    /// `dtype.isnative`, except that a structured dtype counts as native.
    fn is_native(&self) -> bool {
        match self {
            DType::Number { number, swapped } => number.itemsize() == 1 || !swapped,
            DType::Str { swapped, .. }
            | DType::Datetime { swapped, .. }
            | DType::Timedelta { swapped, .. } => !swapped,
            _ => true,
        }
    }

    /// `issubclass(dtype.type, np.flexible)`.
    pub(super) fn is_flexible(&self) -> bool {
        matches!(
            self,
            DType::Bytes(_)
                | DType::Str { .. }
                | DType::Void(_)
                | DType::Struct(_)
                | DType::Subarray { .. }
        )
    }

    /// Finds the data that belongs to an element of a structured array.
    ///
    /// Takes what [`super::PrintableArray::element`] gets: the fields to go through,
    /// and the part of the index that is left after the dimensions of the array
    /// itself.  Returns the offset within the element and the dtype of the data there.
    ///
    /// ```
    /// use rnp_format::arrayprint::{DType, Number, StructType};
    /// let int16 = DType::from(Number::Int16);
    /// let subarray = DType::Subarray { base: Box::new(int16.clone()), shape: vec![2, 3] };
    /// let dtype = DType::Struct(StructType::packed([("a", int16.clone()), ("b", subarray)]));
    /// assert_eq!(dtype.locate(&[1, 2], &[1]), (12, &int16));
    /// ```
    ///
    /// # Panics
    ///
    /// If there is no such field.
    pub fn locate(&self, mut index: &[usize], fields: &[usize]) -> (usize, &DType) {
        let mut offset = 0;
        let mut dtype = self;
        for &number in fields {
            let DType::Struct(info) = dtype else {
                panic!("only structured dtypes have fields");
            };
            let field = &info.fields[number];
            offset += field.offset;
            dtype = &field.dtype;
            // The elements of a subarray that has itself a subarray dtype are arrays,
            // but NumPy merges the shapes.
            while let DType::Subarray { base, shape } = dtype {
                let (head, tail) = index.split_at(shape.len());
                let position = shape
                    .iter()
                    .zip(head)
                    .fold(0, |position, (n, i)| position * n + i);
                offset += position * base.itemsize();
                index = tail;
                dtype = base;
            }
        }
        (offset, dtype)
    }

    /// `[10ms]`, or nothing for generic units.
    fn metadata_str(unit: TimeUnit, count: i32) -> String {
        match (unit, count) {
            (TimeUnit::Generic, _) => String::new(),
            (_, 1) => format!("[{}]", unit.abbreviation()),
            _ => format!("[{count}{}]", unit.abbreviation()),
        }
    }

    /// `dtype.name`, e.g. `float64`.
    pub fn name(&self) -> String {
        let bits = |stem: &str| match self.itemsize() {
            0 => stem.to_owned(),
            itemsize => format!("{stem}{}", 8 * itemsize),
        };
        match self {
            DType::Number { number, .. } => match number.kind() {
                'b' => "bool".to_owned(),
                'i' => bits("int"),
                'u' => bits("uint"),
                'f' => bits("float"),
                _ => bits("complex"),
            },
            DType::Bytes(_) => bits("bytes"),
            DType::Str { .. } => bits("str"),
            DType::Void(_) | DType::Subarray { .. } => bits("void"),
            DType::Struct(StructType { type_name, .. }) => {
                let name = type_name.as_deref().unwrap_or("void");
                bits(name.rsplit('.').next().unwrap_or(name))
            }
            DType::Datetime { unit, count, .. } => {
                format!("datetime64{}", DType::metadata_str(*unit, *count))
            }
            DType::Timedelta { unit, count, .. } => {
                format!("timedelta64{}", DType::metadata_str(*unit, *count))
            }
            DType::Object => "object".to_owned(),
            DType::Other { name, .. } => name.clone(),
        }
    }

    /// `dtype.str`, e.g. `<f8`.
    pub fn type_str(&self) -> String {
        match self {
            DType::Number {
                number: Number::Bool,
                ..
            } => "|b1".to_owned(),
            DType::Number {
                number: Number::Int8,
                ..
            } => "|i1".to_owned(),
            DType::Number {
                number: Number::UInt8,
                ..
            } => "|u1".to_owned(),
            DType::Bytes(len) => format!("|S{len}"),
            DType::Void(_) | DType::Struct(_) | DType::Subarray { .. } => {
                format!("|V{}", self.itemsize())
            }
            DType::Object => "|O".to_owned(),
            DType::Str { len, .. } => format!("{}U{len}", self.byte_order()),
            _ => self.short_str(),
        }
    }

    /// `_byte_order_str`, except that types that have none do not call it.
    fn byte_order(&self) -> char {
        if self.is_native() == cfg!(target_endian = "little") {
            '<'
        } else {
            '>'
        }
    }

    /// `_scalar_str(dtype, short=True)` without quotes.
    fn short_str(&self) -> String {
        let order = self.byte_order();
        let sized = |text: String, size: usize| {
            if size == 0 {
                text
            } else {
                format!("{text}{size}")
            }
        };
        match self {
            DType::Number {
                number: Number::Bool,
                ..
            } => "?".to_owned(),
            DType::Number {
                number: Number::Int8,
                ..
            } => "i1".to_owned(),
            DType::Number {
                number: Number::UInt8,
                ..
            } => "u1".to_owned(),
            DType::Number { number, .. } => {
                format!("{order}{}{}", number.kind(), number.itemsize())
            }
            DType::Bytes(len) => sized("S".to_owned(), *len),
            DType::Str { len, .. } => sized(format!("{order}U"), *len),
            DType::Void(len) => sized("V".to_owned(), *len),
            DType::Datetime { unit, count, .. } => {
                format!("{order}M8{}", DType::metadata_str(*unit, *count))
            }
            DType::Timedelta { unit, count, .. } => {
                format!("{order}m8{}", DType::metadata_str(*unit, *count))
            }
            DType::Object => "O".to_owned(),
            DType::Struct(_) | DType::Subarray { .. } => {
                unreachable!("the caller handles composite dtypes")
            }
            DType::Other { name, .. } => name.clone(),
        }
    }

    /// `_construction_repr(dtype, short=True)`: what a field shows as its dtype.
    fn construction_str(&self, legacy: LegacyMode) -> String {
        match self {
            DType::Struct(info) => info.str(false, legacy),
            DType::Subarray { base, shape } => {
                format!("({}, {})", base.construction_str(legacy), tuple_repr(shape))
            }
            DType::Other { name, .. } => name.clone(),
            _ => format!("'{}'", self.short_str()),
        }
    }

    /// `str(dtype)`.
    ///
    /// Only structured dtypes depend on the `legacy` print option.
    ///
    /// ```
    /// use rnp_format::arrayprint::{DType, Number, StructType};
    /// use rnp_format::scalar::LegacyMode;
    /// let float32 = DType::from(Number::Float32);
    /// assert_eq!(float32.to_str(LegacyMode::Off), "float32");
    /// let dtype = DType::Struct(StructType::packed([("x", float32.clone()), ("y", float32)]));
    /// assert_eq!(dtype.to_str(LegacyMode::Off), "[('x', '<f4'), ('y', '<f4')]");
    /// ```
    pub fn to_str(&self, legacy: LegacyMode) -> String {
        match self {
            DType::Struct(info) => info.str(true, legacy),
            DType::Subarray { .. } => self.construction_str(legacy),
            _ if self.is_flexible() || !self.is_native() => self.type_str(),
            _ => self.name(),
        }
    }

    /// `repr(dtype)`.
    pub fn to_repr(&self, legacy: LegacyMode) -> String {
        match self {
            DType::Struct(info) if info.aligned => {
                format!("dtype({}, align=True)", info.str(false, legacy))
            }
            DType::Number { .. } if self.is_native() => format!("dtype('{}')", self.name()),
            DType::Other { name, .. } => name.clone(),
            _ => format!("dtype({})", self.construction_str(legacy)),
        }
    }

    /// `dtype_is_implied`: whether the values of an array are enough to know its dtype.
    pub fn is_implied(&self, legacy: LegacyMode) -> bool {
        match self {
            DType::Number {
                number: Number::Bool,
                ..
            } => legacy > LegacyMode::V1_13,
            DType::Number { number, .. } => {
                self.is_native()
                    && matches!(number, Number::Int64 | Number::Float64 | Number::Complex128)
            }
            _ => false,
        }
    }

    /// `dtype_short_repr`: a short form that evaluates to the same dtype, given names
    /// like `int8`.
    pub fn to_short_repr(&self, legacy: LegacyMode) -> String {
        let text = self.to_str(legacy);
        match self {
            DType::Struct(_) | DType::Other { .. } => text,
            _ if self.is_flexible() || !self.is_native() => format!("'{text}'"),
            // Names that are no identifiers, such as `datetime64[s]`, need quotes.
            _ if text.ends_with(']') => format!("'{text}'"),
            _ => text,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFF: LegacyMode = LegacyMode::Off;

    /// `str`, `repr`, `name`, `str` attribute and `itemsize`.
    fn check(dtype: DType, str: &str, repr: &str, name: &str, type_str: &str, itemsize: usize) {
        assert_eq!(dtype.to_str(OFF), str);
        assert_eq!(dtype.to_repr(OFF), repr);
        assert_eq!(dtype.name(), name);
        assert_eq!(dtype.type_str(), type_str);
        assert_eq!(dtype.itemsize(), itemsize);
    }

    #[test]
    fn simple_dtypes() {
        let time = |unit, count, swapped| DType::Timedelta {
            unit,
            count,
            swapped,
        };
        let swapped = DType::Number {
            number: Number::Int32,
            swapped: true,
        };
        check(swapped.clone(), ">i4", "dtype('>i4')", "int32", ">i4", 4);
        check(
            Number::Bool.into(),
            "bool",
            "dtype('bool')",
            "bool",
            "|b1",
            1,
        );
        check(DType::Bytes(0), "|S0", "dtype('S')", "bytes", "|S0", 0);
        check(DType::Bytes(5), "|S5", "dtype('S5')", "bytes40", "|S5", 5);
        let str = DType::Str {
            len: 0,
            swapped: false,
        };
        check(str, "<U0", "dtype('<U')", "str", "<U0", 0);
        check(DType::Void(0), "|V0", "dtype('V')", "void", "|V0", 0);
        check(DType::Object, "object", "dtype('O')", "object", "|O", 8);
        check(
            time(TimeUnit::Generic, 1, false),
            "timedelta64",
            "dtype('<m8')",
            "timedelta64",
            "<m8",
            8,
        );
        check(
            time(TimeUnit::Day, 2, true),
            ">m8[2D]",
            "dtype('>m8[2D]')",
            "timedelta64[2D]",
            ">m8[2D]",
            8,
        );
        assert_eq!(swapped.to_short_repr(OFF), "'>i4'");
        assert_eq!(DType::from(Number::Int32).to_short_repr(OFF), "int32");
        assert_eq!(
            time(TimeUnit::Generic, 1, false).to_short_repr(OFF),
            "timedelta64"
        );
        assert_eq!(
            time(TimeUnit::Day, 1, false).to_short_repr(OFF),
            "'timedelta64[D]'"
        );
    }

    /// The byte order does not matter for types with a single byte.
    #[test]
    fn bytes_are_never_swapped() {
        for number in [Number::Bool, Number::Int8, Number::UInt8] {
            let swapped = DType::Number {
                number,
                swapped: true,
            };
            assert_eq!(swapped.to_repr(OFF), DType::from(number).to_repr(OFF));
            assert_eq!(swapped.type_str(), DType::from(number).type_str());
        }
    }

    fn two_fields(offset: usize, itemsize: usize, alignment: usize) -> DType {
        let field = |name: &str, number: Number, offset| Field {
            name: name.to_owned(),
            title: None,
            dtype: number.into(),
            offset,
        };
        DType::Struct(StructType {
            fields: vec![
                field("a", Number::Int8, 0),
                field("b", Number::Float64, offset),
            ],
            itemsize,
            alignment,
            aligned: alignment > 1,
            type_name: None,
        })
    }

    #[test]
    fn structured_dtypes() {
        check(
            two_fields(1, 9, 1),
            "[('a', 'i1'), ('b', '<f8')]",
            "dtype([('a', 'i1'), ('b', '<f8')])",
            "void72",
            "|V9",
            9,
        );
        // With padding.
        check(
            two_fields(16, 32, 1),
            "{'names': ['a', 'b'], 'formats': ['i1', '<f8'], 'offsets': [0, 16], 'itemsize': 32}",
            "dtype({'names': ['a', 'b'], 'formats': ['i1', '<f8'], 'offsets': [0, 16], \
             'itemsize': 32})",
            "void256",
            "|V32",
            32,
        );
        assert_eq!(
            two_fields(16, 32, 1).to_str(LegacyMode::V1_21),
            "{'names':['a','b'], 'formats':['i1','<f8'], 'offsets':[0,16], 'itemsize':32}"
        );
        // Aligned.
        check(
            two_fields(8, 16, 8),
            "{'names': ['a', 'b'], 'formats': ['i1', '<f8'], 'offsets': [0, 8], 'itemsize': 16, \
             'aligned': True}",
            "dtype([('a', 'i1'), ('b', '<f8')], align=True)",
            "void128",
            "|V16",
            16,
        );
        let empty: [(&str, DType); 0] = [];
        check(
            DType::Struct(StructType::packed(empty)),
            "[]",
            "dtype([])",
            "void",
            "|V0",
            0,
        );
    }

    #[test]
    fn records() {
        let mut info = StructType::packed([("a", Number::Int8.into())]);
        info.type_name = Some("numpy.record".to_owned());
        check(
            DType::Struct(info),
            "(numpy.record, [('a', 'i1')])",
            "dtype((numpy.record, [('a', 'i1')]))",
            "record8",
            "|V1",
            1,
        );
    }

    #[test]
    fn all_kinds_of_fields() {
        let datetime = DType::Datetime {
            unit: TimeUnit::Second,
            count: 25,
            swapped: false,
        };
        let subarray = DType::Subarray {
            base: Box::new(Number::Float64.into()),
            shape: vec![2, 3],
        };
        let str = DType::Str {
            len: 3,
            swapped: true,
        };
        let mut info = StructType::packed([
            ("a", Number::Int8.into()),
            ("b", subarray),
            ("c", DType::Bytes(5)),
            ("d", str),
            ("e", datetime),
            ("f", DType::Object),
        ]);
        info.fields[0].title = Some("t".to_owned());
        let fields = "[(('t', 'a'), 'i1'), ('b', '<f8', (2, 3)), ('c', 'S5'), ('d', '>U3'), \
                      ('e', '<M8[25s]'), ('f', 'O')]";
        check(
            DType::Struct(info),
            fields,
            &format!("dtype({fields})"),
            "void656",
            "|V82",
            82,
        );
    }

    #[test]
    fn implied_dtypes() {
        for number in [
            Number::Int64,
            Number::Float64,
            Number::Complex128,
            Number::Bool,
        ] {
            assert!(DType::from(number).is_implied(OFF), "{number:?}");
        }
        assert!(!DType::from(Number::Bool).is_implied(LegacyMode::V1_13));
        for number in [
            Number::Int32,
            Number::LongLong,
            Number::LongDouble,
            Number::UInt64,
        ] {
            assert!(!DType::from(number).is_implied(OFF), "{number:?}");
        }
        let swapped = DType::Number {
            number: Number::Int64,
            swapped: true,
        };
        assert!(!swapped.is_implied(OFF));
    }

    #[test]
    fn location_of_nested_fields() {
        // A subarray of a structured dtype that has a subarray of subarrays.
        let inner = DType::Subarray {
            base: Box::new(DType::Subarray {
                base: Box::new(Number::Int16.into()),
                shape: vec![3],
            }),
            shape: vec![2],
        };
        let outer = DType::Subarray {
            base: Box::new(DType::Struct(StructType::packed([
                ("x", Number::Int8.into()),
                ("y", inner),
            ]))),
            shape: vec![4],
        };
        let dtype = DType::Struct(StructType::packed([
            ("a", Number::Int32.into()),
            ("b", outer),
        ]));
        assert_eq!(dtype.itemsize(), 4 + 4 * 13);
        assert_eq!(dtype.locate(&[], &[0]), (0, &Number::Int32.into()));
        assert_eq!(
            dtype.locate(&[2], &[1, 0]),
            (4 + 2 * 13, &Number::Int8.into())
        );
        assert_eq!(
            dtype.locate(&[3, 1, 2], &[1, 1]),
            (4 + 3 * 13 + 1 + 2 * (3 + 2), &Number::Int16.into())
        );
    }

    #[test]
    fn units() {
        for unit in [
            "Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as",
        ] {
            assert_eq!(
                TimeUnit::from_abbreviation(unit).unwrap().abbreviation(),
                unit
            );
        }
        assert_eq!(
            TimeUnit::from_abbreviation("generic"),
            Some(TimeUnit::Generic)
        );
        assert_eq!(TimeUnit::from_abbreviation("H"), None);
        assert!(TimeUnit::Year < TimeUnit::Day && TimeUnit::Day < TimeUnit::Nanosecond);
    }
}
