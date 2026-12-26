//! Text of single elements that line up with the others: the `...Format` classes and
//! `_get_format_function` of `_core/arrayprint.py`.

use super::floating::{ComplexFormat, FloatFormat, Part, Real};
use super::number::{TextKind, write_int, write_number};
use super::options::{FormatFn, FormatterKey, Formatters, PrintOptions};
use super::python::push_right;
use super::scalar::{object_text, void_text};
use super::{FloatMode, Legacy, Sign};
use crate::args::{Casting, Dims, Strides, c_strides};
use crate::array::NdArray;
use crate::bail;
use crate::create::{Nested, array};
use crate::datetime::calendar::{DateTimeFields, NAT};
use crate::datetime::iso::{IsoOptions, make_iso_8601_datetime};
use crate::dtype::{DType, DateTimeMeta, NaKind, ScalarType, TypeNum};
use crate::element::Element;
use crate::error::Result;
use crate::object::{self, ObjectRef};
use crate::pytext;
use crate::scalar::Scalar;
use crate::strided::{LoopNest, NestOrder};
use crate::strings::vstring;

/// The options that matter for elements.
pub(super) struct ElementOptions {
    pub precision: isize,
    pub floatmode: FloatMode,
    pub suppress: bool,
    pub sign: Sign,
    pub legacy: Legacy,
    pub formatter: Option<Formatters>,
    /// Print floats like scalars, unless there is a formatter for them.
    pub plain_floats: bool,
    pub threshold: f64,
    pub edgeitems: isize,
    /// NumPy always takes these two from the active options.
    pub nanstr: String,
    pub infstr: String,
}

impl ElementOptions {
    pub fn new(options: &PrintOptions) -> ElementOptions {
        ElementOptions {
            precision: options.precision,
            floatmode: options.floatmode,
            suppress: options.suppress,
            sign: options.sign,
            legacy: options.legacy,
            formatter: options.formatter.clone(),
            plain_floats: false,
            threshold: options.threshold,
            edgeitems: options.edgeitems,
            nanstr: options.nanstr.clone(),
            infstr: options.infstr.clone(),
        }
    }
}

/// Bounds of the Python slice `[start:stop]` of an axis of `n` elements.
pub(super) fn slice_bounds(n: usize, start: Option<isize>, stop: Option<isize>) -> (usize, usize) {
    let resolve =
        |i: isize| if i < 0 { n.saturating_sub(i.unsigned_abs()) } else { n.min(i as usize) };
    let start = start.map_or(0, resolve);
    (start, stop.map_or(n, resolve).max(start))
}

/// The elements that are shown: all, or the corners of a summarised array.
pub(super) struct Elements {
    /// Gives the dtype, also when there are no elements.
    whole: NdArray,
    corners: Vec<NdArray>,
    /// The array has no axes.
    pub is_scalar: bool,
    /// The "summary" of an array without axes, which is its element and no array in NumPy.
    is_item: bool,
}

impl Elements {
    pub fn all(a: &NdArray) -> Elements {
        let is_scalar = a.ndim() == 0;
        Elements { whole: a.clone(), corners: vec![a.clone()], is_scalar, is_item: false }
    }

    /// `_leading_trailing`
    pub fn corners(a: &NdArray, edgeitems: isize) -> Result<Elements> {
        let mut corners = vec![a.clone()];
        for axis in 0..a.ndim() {
            let n = a.shape()[axis];
            if edgeitems.saturating_mul(2) >= n as isize {
                continue;
            }
            let ends = [
                slice_bounds(n, None, Some(edgeitems)),
                slice_bounds(n, Some(edgeitems.saturating_neg()), None),
            ];
            let mut parts = Vec::with_capacity(2 * corners.len());
            for whole in &corners {
                for (start, stop) in ends {
                    if start < stop {
                        let mut shape = Dims::from_slice(whole.shape());
                        shape[axis] = stop - start;
                        let strides = Strides::from_slice(whole.strides());
                        let offset = start as isize * strides[axis];
                        parts.push(whole.view_layout(offset, shape, strides)?);
                    }
                }
            }
            corners = parts;
        }
        let is_scalar = a.ndim() == 0;
        Ok(Elements { whole: a.clone(), corners, is_scalar, is_item: is_scalar })
    }

    pub fn dtype(&self) -> &DType {
        self.whole.dtype()
    }

    /// `data[name]`
    fn field(&self, name: &str) -> Result<Elements> {
        let whole = self.whole.field_view(name)?;
        let corners = self.corners.iter().map(|c| c.field_view(name)).collect::<Result<_>>()?;
        let is_scalar = whole.ndim() == 0;
        Ok(Elements { whole, corners, is_scalar, is_item: self.is_item && is_scalar })
    }

    /// Call `f` with the address of every element, in any order.
    pub fn visit(&self, mut f: impl FnMut(*const u8) -> Result<()>) -> Result<()> {
        for a in &self.corners {
            let nest = LoopNest::new(a.shape(), &[(a.data_ptr(), a.strides())], NestOrder::Any);
            // SAFETY: the addresses are those of the elements of `a`.
            unsafe {
                nest.run(|p, strides, n| {
                    for i in 0..n as isize {
                        f(p[0].wrapping_offset(i * strides[0]))?;
                    }
                    Ok(())
                })?
            }
        }
        Ok(())
    }

    /// NumPy asks what it is about to print for its dtype. Items that are Python objects have
    /// none: arrays of them without axes cannot be printed if the threshold is below 1.
    fn require_dtype(&self) -> Result<()> {
        let runtime = object::runtime();
        let item = match self.dtype().num() {
            _ if !self.is_item => return Ok(()),
            // SAFETY: the only element of an array of objects.
            TypeNum::Object => unsafe { ObjectRef::load(self.whole.data_ptr()) },
            // SAFETY: as above, of strings.
            TypeNum::VString => match unsafe { present_text(self.dtype(), self.whole.data_ptr())? }
            {
                Scalar::Object(item) => item,
                _ => bail!(Attribute, "'str' object has no attribute 'dtype'"),
            },
            _ => return Ok(()),
        };
        match runtime.get_attr(&item, "dtype")? {
            Some(_) => Ok(()),
            None => {
                let name = runtime.type_name(&item);
                bail!(Attribute, "'{name}' object has no attribute 'dtype'")
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.corners.iter().all(|c| c.size() == 0)
    }
}

/// Reads numbers of one dtype in any byte order.
#[derive(Clone, Copy)]
pub(super) struct Reader {
    num: TypeNum,
    /// Bytes of a number, or of half a complex number.
    size: usize,
    swapped: bool,
}

impl Reader {
    pub fn new(dtype: &DType) -> Reader {
        let parts = if dtype.num().is_complex() { 2 } else { 1 };
        Reader { num: dtype.num(), size: dtype.itemsize() / parts, swapped: dtype.is_swapped() }
    }

    /// The bytes of a part of the element in native order.
    ///
    /// # Safety
    /// `p` must point to an element of the dtype.
    #[inline]
    unsafe fn load(&self, p: *const u8, part: Part) -> [u8; 8] {
        let mut bytes = [0; 8];
        // SAFETY: no part of a number is larger than eight bytes.
        unsafe {
            let p = if part == Part::Imag { p.add(self.size) } else { p };
            std::ptr::copy_nonoverlapping(p, bytes.as_mut_ptr(), self.size);
        }
        if self.swapped {
            bytes[..self.size].reverse();
        }
        bytes
    }

    /// # Safety
    /// `p` must point to an element of the dtype, a float or complex number.
    #[inline]
    pub unsafe fn real(&self, p: *const u8, part: Part) -> Real {
        // SAFETY: guaranteed by the caller; the buffer has room for all types.
        unsafe {
            let bytes = self.load(p, part);
            let p = bytes.as_ptr();
            match self.size {
                2 => Real::Half(Element::read(p)),
                4 => Real::Single(Element::read(p)),
                _ => Real::Double(Element::read(p)),
            }
        }
    }

    /// # Safety
    /// `p` must point to an element of the dtype, an integer.
    #[inline]
    unsafe fn int(&self, p: *const u8) -> i128 {
        // SAFETY: as above.
        unsafe {
            let bytes = self.load(p, Part::Real);
            crate::with_integer_type!(self.num, T => <T>::read(bytes.as_ptr()) as i128, _ => {
                unreachable!("an integer dtype")
            })
        }
    }

    /// # Safety
    /// `p` must point to an element of the dtype, a datetime or timedelta.
    #[inline]
    unsafe fn ticks(&self, p: *const u8) -> i64 {
        // SAFETY: as above.
        i64::from_ne_bytes(unsafe { self.load(p, Part::Real) })
    }
}

/// How to make the text of an element.
pub(super) enum ElementFormat {
    Custom {
        f: FormatFn,
        array: NdArray,
    },
    Bool {
        padded: bool,
    },
    Int {
        reader: Reader,
        sign: Sign,
        width: usize,
    },
    Float(FloatFormat),
    /// `str` of the scalar.
    PlainFloat(NdArray),
    Complex(ComplexFormat),
    DateTime {
        reader: Reader,
        meta: DateTimeMeta,
        options: IsoOptions,
        width: usize,
    },
    TimeDelta {
        reader: Reader,
        width: usize,
    },
    /// `bytes_` and `str_`
    Text(NdArray),
    VString(DType),
    Object,
    /// `str` of a void element, or one of a class NumPy does not know.
    Void(NdArray),
    Struct(Vec<(usize, ElementFormat)>),
    SubArray(Box<SubArray>),
}

/// The elements of a subarray, in one line.
pub(super) struct SubArray {
    format: ElementFormat,
    shape: Dims,
    strides: Strides,
    summary: bool,
    edgeitems: isize,
}

fn int_text(v: i128) -> String {
    let mut out = String::new();
    write_int(&mut out, v < 0, v.unsigned_abs() as u64);
    out
}

fn datetime_text(v: i64, meta: DateTimeMeta, options: &IsoOptions) -> Result<String> {
    let fields = DateTimeFields::from_value(v, meta)?;
    Ok(format!("'{}'", make_iso_8601_datetime(&fields, options)?))
}

/// Width of the longest text of times, given those of the first and the last one.
fn time_width(
    data: &Elements,
    reader: Reader,
    text: impl Fn(i64) -> Result<String>,
) -> Result<usize> {
    let (mut min, mut max, mut any_nat) = (i64::MAX, NAT, false);
    data.visit(|p| {
        // SAFETY: `p` is an element of the dtype the reader is for.
        let v = unsafe { reader.ticks(p) };
        if v == NAT {
            any_nat = true;
        } else {
            min = min.min(v);
            max = max.max(v);
        }
        Ok(())
    })?;
    let mut width = if max == NAT { 0 } else { text(max)?.len().max(text(min)?.len()) };
    if any_nat {
        width = width.max("'NaT'".len());
    }
    Ok(width)
}

impl ElementFormat {
    /// `_get_format_function`
    pub fn new(data: &Elements, options: &ElementOptions) -> Result<ElementFormat> {
        use FormatterKey as Key;
        data.require_dtype()?;
        let dtype = data.dtype();
        let num = dtype.num();
        let foreign = matches!(dtype.scalar_type(), Some(ScalarType::Other { .. }));
        let key = match num {
            _ if foreign => Key::Void,
            TypeNum::User => Key::Void,
            TypeNum::Void if dtype.has_fields() => return Self::for_fields(data, options),
            TypeNum::Void => Key::Void,
            TypeNum::Bool => Key::Bool,
            TypeNum::TimeDelta => Key::TimeDelta,
            TypeNum::DateTime => Key::DateTime,
            TypeNum::LongDouble => Key::LongFloat,
            TypeNum::CLongDouble => Key::LongComplexFloat,
            TypeNum::Object => Key::Object,
            TypeNum::String | TypeNum::Unicode | TypeNum::VString => Key::NumpyStr,
            _ if num.is_complex() => Key::ComplexFloat,
            _ if num.is_float() => Key::Float,
            _ => Key::Int,
        };
        if let Some(f) = options.formatter.as_ref().and_then(|f| f.lookup_kind(key)) {
            return Ok(ElementFormat::Custom { f: f.clone(), array: data.whole.clone() });
        }
        if options.plain_floats && matches!(key, Key::Float | Key::LongFloat) {
            return Ok(ElementFormat::PlainFloat(data.whole.clone()));
        }
        if let Some(f) = options.formatter.as_ref().and_then(|f| f.get(Key::All)) {
            return Ok(ElementFormat::Custom { f: f.clone(), array: data.whole.clone() });
        }
        let reader = Reader::new(dtype);
        Ok(match key {
            Key::Bool => ElementFormat::Bool { padded: !data.is_scalar },
            Key::Int => {
                let (sign, width) = int_layout(data, reader, options.sign)?;
                ElementFormat::Int { reader, sign, width }
            }
            Key::Float | Key::LongFloat => {
                let (mode, sign) = (options.floatmode, options.sign);
                ElementFormat::Float(FloatFormat::new(data, Part::Real, mode, sign, options)?)
            }
            Key::ComplexFloat | Key::LongComplexFloat => {
                ElementFormat::Complex(ComplexFormat::new(data, options)?)
            }
            Key::TimeDelta => {
                let width = time_width(data, reader, |v| Ok(int_text(v.into())))?;
                ElementFormat::TimeDelta { reader, width }
            }
            Key::DateTime => {
                let meta = dtype.datetime_meta();
                let unit = Some(meta.base.as_str().as_bytes());
                let iso =
                    IsoOptions::for_datetime_as_string(meta.base, unit, None, Casting::SameKind)?;
                let mut width = time_width(data, reader, |v| datetime_text(v, meta, &iso))?;
                if options.legacy <= Legacy::V1_13 {
                    width = 0;
                }
                ElementFormat::DateTime { reader, meta, options: iso, width }
            }
            Key::NumpyStr if num == TypeNum::VString => ElementFormat::VString(dtype.clone()),
            Key::NumpyStr => ElementFormat::Text(data.whole.clone()),
            Key::Object => ElementFormat::Object,
            _ => ElementFormat::Void(data.whole.clone()),
        })
    }

    /// `StructuredVoidFormat.from_data`
    pub fn for_fields(data: &Elements, options: &ElementOptions) -> Result<ElementFormat> {
        let fields = data.dtype().fields().unwrap_or_default();
        let formats = fields.iter().map(|field| {
            let format = ElementFormat::new(&data.field(&field.name)?, options)?;
            let Some((base, shape)) = field.dtype.subarray_parts() else {
                return Ok((field.offset, format));
            };
            let size: f64 = shape.iter().map(|&n| n as f64).product();
            let format = ElementFormat::SubArray(Box::new(SubArray {
                format,
                strides: Strides::from_slice(&c_strides(shape, base.itemsize())),
                shape: Dims::from_slice(shape),
                summary: size > options.threshold,
                edgeitems: options.edgeitems,
            }));
            Ok((field.offset, format))
        });
        Ok(ElementFormat::Struct(formats.collect::<Result<_>>()?))
    }

    /// Append the text of the element at `p`.
    ///
    /// # Safety
    /// `p` must point to an element of the array that this format was made for, or to one of the
    /// same dtype that is as valid.
    pub unsafe fn write(&self, out: &mut String, p: *const u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            match self {
                ElementFormat::Custom { f, array } => {
                    let item = match array.dtype().num() {
                        TypeNum::VString => present_text(array.dtype(), p)?,
                        _ => array.scalar_at(p as _)?,
                    };
                    out.push_str(&f(&item)?);
                }
                ElementFormat::Bool { padded } => out.push_str(match (*p != 0, padded) {
                    (false, _) => "False",
                    (true, true) => " True",
                    (true, false) => "True",
                }),
                ElementFormat::Int { reader, sign, width } => {
                    let v = reader.int(p);
                    let mut text = match sign {
                        _ if v < 0 => String::new(),
                        Sign::Minus => String::new(),
                        sign => sign.as_str().to_owned(),
                    };
                    write_int(&mut text, v < 0, v.unsigned_abs() as u64);
                    push_right(out, &text, *width);
                }
                ElementFormat::Float(format) => format.write(out, p)?,
                ElementFormat::Complex(format) => format.write(out, p)?,
                ElementFormat::PlainFloat(array) => {
                    let v = Reader::new(array.dtype()).load(p, Part::Real);
                    let legacy = super::legacy_mode()?;
                    write_number(out, array.dtype().num(), v.as_ptr(), legacy, TextKind::Str);
                }
                ElementFormat::DateTime { reader, meta, options, width } => match reader.ticks(p) {
                    NAT => push_right(out, "'NaT'", *width),
                    v => push_right(out, &datetime_text(v, *meta, options)?, *width),
                },
                ElementFormat::TimeDelta { reader, width } => match reader.ticks(p) {
                    NAT => push_right(out, "'NaT'", *width),
                    v => push_right(out, &int_text(v.into()), *width),
                },
                ElementFormat::Text(array) => match array.scalar_at(p as _)? {
                    Scalar::Bytes(v) => out.push_str(&pytext::repr_bytes(&v)),
                    Scalar::Str(v) => out.push_str(&pytext::repr_str(&v)),
                    _ => unreachable!("a string dtype"),
                },
                ElementFormat::VString(dtype) => {
                    out.push_str(&vstring_repr(dtype, vstring::get(p)));
                }
                ElementFormat::Object => {
                    let object = ObjectRef::load(p);
                    let text = object_text(&object, TextKind::Repr)?;
                    if object::runtime().type_name(&object) == "list" {
                        out.push_str(&format!("list({text})"));
                    } else {
                        out.push_str(&text);
                    }
                }
                ElementFormat::Void(array) => {
                    out.push_str(&match array.scalar_at(p as _)? {
                        Scalar::Void(v) => void_text(&v, TextKind::Str)?,
                        v => super::scalar_str(&v)?,
                    });
                }
                ElementFormat::Struct(fields) => {
                    out.push('(');
                    for (i, (offset, format)) in fields.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        format.write(out, p.add(*offset))?;
                    }
                    out.push_str(if fields.len() == 1 { ",)" } else { ")" });
                }
                ElementFormat::SubArray(sub) => sub.write(out, p, 0)?,
            }
        }
        Ok(())
    }
}

impl SubArray {
    /// Append the text from `axis` on.
    ///
    /// # Safety
    /// `p` must point to a subarray for the axes from `axis` on.
    unsafe fn write(&self, out: &mut String, p: *const u8, axis: usize) -> Result<()> {
        let Some(&n) = self.shape.get(axis) else {
            // SAFETY: guaranteed by the caller.
            return unsafe {
                if self.has_objects() {
                    return self.write_object(out, &ObjectRef::load(p));
                }
                self.format.write(out, p)
            };
        };
        self.write_items(out, n, |out, i| {
            // SAFETY: the index is within the bounds of the axis.
            unsafe { self.write(out, p.offset(i as isize * self.strides[axis]), axis + 1) }
        })
    }

    fn has_objects(&self) -> bool {
        match &self.format {
            ElementFormat::Object => true,
            ElementFormat::Custom { array, .. } => array.dtype().num() == TypeNum::Object,
            _ => false,
        }
    }

    /// Append the text of an object. NumPy cannot tell a list or array among the elements from
    /// another dimension of the subarray.
    fn write_object(&self, out: &mut String, object: &ObjectRef) -> Result<()> {
        let runtime = object::runtime();
        if let Some(a) = runtime.as_array(object).filter(|a| a.ndim() > 0) {
            return self.write_items(out, a.shape()[0], |out, i| {
                let part = a.view_layout(
                    i as isize * a.strides()[0],
                    a.shape()[1..].into(),
                    a.strides()[1..].into(),
                )?;
                let item = match part.ndim() {
                    0 => match part.to_scalar()? {
                        Scalar::Object(item) => item,
                        item => runtime.from_numpy_scalar(&item)?,
                    },
                    _ => runtime.from_array(&part)?,
                };
                self.write_object(out, &item)
            });
        }
        let items = match runtime.items(object)? {
            Some(items) if array(Nested::from_object(object)?)?.ndim() > 0 => items,
            _ => {
                let element = object.as_raw();
                // SAFETY: an element of an array of objects is the address of an object.
                return unsafe { self.format.write(out, (&raw const element).cast()) };
            }
        };
        if self.summary {
            bail!(Attribute, "'{}' object has no attribute 'shape'", runtime.type_name(object));
        }
        self.write_items(out, items.len(), |out, i| self.write_object(out, &items[i]))
    }

    /// Append the text of `n` items, or of those at the ends.
    fn write_items(
        &self,
        out: &mut String,
        n: usize,
        mut write: impl FnMut(&mut String, usize) -> Result<()>,
    ) -> Result<()> {
        let short = self.summary && n as isize > self.edgeitems.saturating_mul(2);
        let (first, last) = match short {
            false => ((0, n), (n, n)),
            true => (
                slice_bounds(n, None, Some(self.edgeitems)),
                slice_bounds(n, Some(self.edgeitems.saturating_neg()), None),
            ),
        };
        out.push('[');
        let mut separator = "";
        for (range, is_last) in [(first, false), (last, true)] {
            if is_last && short {
                out.push_str(separator);
                out.push_str("...");
                separator = ", ";
            }
            for i in range.0..range.1 {
                out.push_str(separator);
                separator = ", ";
                write(out, i)?;
            }
        }
        out.push(']');
        Ok(())
    }
}

/// An element of a `StringDType` as Python code gets it: a missing one is the missing-value
/// object.
///
/// # Safety
/// `p` must point to an element of `dtype`, a `StringDType`.
pub(super) unsafe fn present_text(dtype: &DType, p: *const u8) -> Result<Scalar> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if let Some(text) = vstring::get(p) {
            return Ok(Scalar::VString(Some(text.to_owned())));
        }
        match dtype.vstring_params().na.as_ref().map(|na| &na.kind) {
            Some(NaKind::Str(text)) => Ok(Scalar::VString(Some(text.clone()))),
            _ => Ok(Scalar::Object(object::runtime().load(dtype, p)?)),
        }
    }
}

/// `repr` of an element of a `StringDType`, which is a Python string or the missing value.
pub(super) fn vstring_repr(dtype: &DType, element: Option<&str>) -> String {
    match (element, &dtype.vstring_params().na) {
        (None, Some(na)) => object::runtime().metadata_repr(&na.object),
        (element, _) => {
            let chars: Vec<u32> = element.unwrap_or_default().chars().map(u32::from).collect();
            pytext::repr_str(&chars)
        }
    }
}

/// `IntegerFormat.__init__`
fn int_layout(data: &Elements, reader: Reader, sign: Sign) -> Result<(Sign, usize)> {
    if data.is_empty() {
        return Ok((sign, 0));
    }
    let (mut min, mut max) = (i128::MAX, i128::MIN);
    data.visit(|p| {
        // SAFETY: `p` is an element of the dtype the reader is for.
        let v = unsafe { reader.int(p) };
        min = min.min(v);
        max = max.max(v);
        Ok(())
    })?;
    let sign = if sign == Sign::Space && min < 0 { Sign::Minus } else { sign };
    let room = (max >= 0 && sign != Sign::Minus) as usize;
    Ok((sign, (int_text(max).len() + room).max(int_text(min).len())))
}
