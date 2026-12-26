//! The elements of an array in C order, taken out of memory for comparison.

use rustynumpy_core::dtype::{ExtKind, NaKind, TypeNum};
use rustynumpy_core::{DType, NdArray, c64, c128, f16};

use crate::adapt;
use crate::raw::Ulp;

/// Allowed difference between recorded and computed floating point numbers.
///
/// NaNs always match each other, and infinities only themselves. Everything that is not
/// a floating point or complex number is always compared exactly.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Tol {
    /// Same bits: zeros must have the same sign.
    #[default]
    Exact,
    /// At most this many representable numbers apart (per component of complex numbers).
    /// Zeros must have the same sign.
    Ulp(u64),
    /// `|actual - expected| <= atol + rtol * |expected|`
    Close { rtol: f64, atol: f64 },
    /// `|actual - expected| <= tol * m`, where `m` is the largest finite magnitude in the
    /// expected array: the usual guarantee of linear algebra and transforms.
    Norm(f64),
}

/// Contents of an array.
#[derive(Clone)]
pub struct Elements {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Bytes of all elements in C order. Object pointers are replaced by zeros;
    /// empty for `StringDType`.
    pub bytes: Vec<u8>,
    /// `repr` of every object, in the order of [`object_slots`].
    pub objects: Vec<String>,
    /// Elements of a `StringDType` array.
    pub strings: Vec<Option<Vec<u32>>>,
}

/// One plain value inside an element.
pub struct Leaf {
    pub offset: usize,
    pub dtype: DType,
    /// How to reach it from the element: `.x[1]`.
    pub path: String,
}

/// The values an element consists of, without padding.
pub fn leaves(dtype: &DType) -> Vec<Leaf> {
    fn walk(dtype: &DType, offset: usize, path: String, out: &mut Vec<Leaf>) {
        match dtype.ext_kind() {
            ExtKind::Struct { fields, .. } => {
                for f in fields {
                    walk(&f.dtype, offset + f.offset, format!("{path}.{}", f.name), out);
                }
            }
            ExtKind::SubArray { base, shape } => {
                for i in 0..shape.iter().product::<usize>() {
                    let index = unravel(i, shape);
                    walk(base, offset + i * base.itemsize(), format!("{path}{index:?}"), out);
                }
            }
            _ => out.push(Leaf { offset, dtype: dtype.clone(), path }),
        }
    }
    let mut out = Vec::new();
    walk(dtype, 0, String::new(), &mut out);
    out
}

/// Offsets of the object pointers in one element.
pub fn object_slots(dtype: &DType) -> Vec<usize> {
    if !dtype.is_refcounted() {
        return Vec::new();
    }
    leaves(dtype)
        .into_iter()
        .filter(|l| l.dtype.num() == TypeNum::Object)
        .map(|l| l.offset)
        .collect()
}

/// Index of the `i`-th element in C order.
pub fn unravel(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut index = vec![0; shape.len()];
    for (x, &n) in index.iter_mut().zip(shape).rev() {
        *x = i % n;
        i /= n;
    }
    index
}

/// Byte offsets of all elements, in C order.
pub fn offsets(shape: &[usize], strides: &[isize]) -> Vec<isize> {
    if shape.contains(&0) {
        return Vec::new(); // an enormous axis may stand before the empty one
    }
    let mut out = vec![0];
    for (&n, &s) in shape.iter().zip(strides) {
        out = out.iter().flat_map(|&o| (0..n as isize).map(move |i| o + i * s)).collect();
    }
    out
}

impl Elements {
    /// Read all elements of `a`.
    pub fn of(a: &NdArray) -> Result<Elements, String> {
        Elements::head(a, usize::MAX)
    }

    /// Read at most `limit` elements of `a`, enough for [`Elements::text`].
    pub fn head(a: &NdArray, limit: usize) -> Result<Elements, String> {
        let dtype = a.dtype().clone();
        let mut out = Elements::empty(&dtype, a.shape());
        let slots = object_slots(&dtype);
        let offsets = if a.size() <= limit {
            offsets(a.shape(), a.strides())
        } else {
            let offset = |i| {
                let index = unravel(i, a.shape());
                index.iter().zip(a.strides()).map(|(&i, &s)| i as isize * s).sum()
            };
            (0..limit).map(offset).collect()
        };
        for offset in offsets {
            let p = a.data_ptr().wrapping_offset(offset);
            // SAFETY: `p` points at an element of `a`, whose memory is alive.
            unsafe {
                if dtype.num() == TypeNum::VString {
                    out.strings.push(adapt::load_string(p));
                    continue;
                }
                let start = out.bytes.len();
                out.bytes.resize(start + dtype.itemsize(), 0);
                p.copy_to_nonoverlapping(out.bytes[start..].as_mut_ptr(), dtype.itemsize());
                for &s in &slots {
                    out.objects.push(adapt::object_repr(p.add(s))?);
                    out.bytes[start + s..start + s + 8].fill(0);
                }
            }
        }
        Ok(out)
    }

    pub fn empty(dtype: &DType, shape: &[usize]) -> Elements {
        Elements {
            dtype: dtype.clone(),
            shape: shape.to_vec(),
            bytes: Vec::new(),
            objects: Vec::new(),
            strings: Vec::new(),
        }
    }

    /// The length of `bytes` for elements of a fixed size.
    pub fn nbytes(&self) -> usize {
        self.count() * self.dtype.itemsize()
    }

    /// An array with these elements, which must not be objects or strings of any length.
    pub fn to_array(&self) -> NdArray {
        assert!(!self.dtype.is_refcounted() && self.bytes.len() == self.nbytes());
        let a = NdArray::zeros(&self.shape[..], &self.dtype).expect("a small array");
        // SAFETY: `a` is C-contiguous and has as many bytes.
        unsafe { a.data_ptr().copy_from_nonoverlapping(self.bytes.as_ptr(), self.bytes.len()) };
        a
    }

    /// Number of elements.
    pub fn count(&self) -> usize {
        self.shape.iter().product()
    }

    /// Describe the first differences to `self`, the expected contents, for an array of
    /// the same dtype and shape.
    pub fn compare(&self, actual: &Elements, tol: Tol) -> Result<(), String> {
        let n = self.count();
        let size = self.dtype.itemsize();
        let mut differing = 0usize;
        let mut first = None;
        let mut note = |i: usize, path: &str, expected: String, got: String| {
            first.get_or_insert_with(|| {
                let index = unravel(i, &self.shape);
                let place =
                    if index.is_empty() { path.to_owned() } else { format!("{index:?}{path}") };
                let place = if place.is_empty() { String::new() } else { format!("at {place} ") };
                format!("{place}expected {expected}, got {got}")
            });
        };
        let mut worst = 0u64;

        if self.dtype.num() == TypeNum::VString {
            // The generator cannot tell a missing element from an empty text if Python shows
            // the same object for both.
            let na = self.dtype.vstring_params().na.as_ref();
            let none_is_empty = na.is_some_and(|na| na.kind == NaKind::Str(String::new()));
            for i in 0..n {
                let same = self.strings[i] == actual.strings[i]
                    || none_is_empty
                        && [&self.strings[i], &actual.strings[i]]
                            .iter()
                            .all(|s| s.as_ref().is_none_or(Vec::is_empty));
                if !same {
                    differing += 1;
                    note(i, "", string_text(&self.strings[i]), string_text(&actual.strings[i]));
                }
            }
        } else if self.bytes != actual.bytes || self.objects != actual.objects {
            let leaves = leaves(&self.dtype);
            let scale = if let Tol::Norm(_) = tol { self.scale(&leaves) } else { 0.0 };
            let objects = leaves.iter().filter(|l| l.dtype.num() == TypeNum::Object).count();
            for i in 0..n {
                let mut object = i * objects;
                let mut same = true;
                for leaf in &leaves {
                    if leaf.dtype.num() == TypeNum::Object {
                        let (e, a) = (&self.objects[object], &actual.objects[object]);
                        object += 1;
                        if e != a {
                            same = false;
                            note(i, &leaf.path, e.clone(), a.clone());
                        }
                        continue;
                    }
                    let at = i * size + leaf.offset;
                    let at = at..at + leaf.dtype.itemsize();
                    let (e, a) = (&self.bytes[at.clone()], &actual.bytes[at]);
                    if e == a {
                        continue;
                    }
                    let (ok, ulps) = numbers_match(&leaf.dtype, e, a, tol, scale);
                    if let Some(ulps) = ulps {
                        worst = worst.max(ulps);
                    }
                    if !ok {
                        same = false;
                        let (mut e_text, mut a_text) =
                            (leaf_text(&leaf.dtype, e), leaf_text(&leaf.dtype, a));
                        if e_text == a_text {
                            e_text += &format!(" ({})", hex(e));
                            a_text += &format!(" ({})", hex(a));
                        }
                        note(i, &leaf.path, e_text, a_text);
                    }
                }
                differing += !same as usize;
            }
        }
        let Some(first) = first else { return Ok(()) };
        let ulps = match worst {
            0 => String::new(),
            u64::MAX => "; not all of them are close".to_owned(),
            u => format!("; largest distance {u} ulp"),
        };
        if n == 1 {
            return Err(format!("{first}{ulps}"));
        }
        Err(format!("{differing} of {n} elements differ, first {first}{ulps}"))
    }

    /// Largest finite magnitude of any number.
    fn scale(&self, leaves: &[Leaf]) -> f64 {
        let size = self.dtype.itemsize();
        let mut scale = 0.0f64;
        for i in 0..self.count() {
            for leaf in leaves {
                for part in parts(&leaf.dtype, &self.bytes[i * size + leaf.offset..]) {
                    if part.is_finite() {
                        scale = scale.max(part.abs());
                    }
                }
            }
        }
        scale
    }

    /// The elements in native byte order.
    pub fn to_native(&self) -> Elements {
        let mut out = self.clone();
        out.dtype = self.dtype.to_native();
        let size = self.dtype.itemsize();
        if self.bytes.is_empty() {
            return out;
        }
        for leaf in leaves(&self.dtype).iter().filter(|l| l.dtype.is_swapped()) {
            let unit = swap_unit(&leaf.dtype);
            for element in out.bytes.chunks_exact_mut(size) {
                element[leaf.offset..leaf.offset + leaf.dtype.itemsize()]
                    .chunks_exact_mut(unit)
                    .for_each(<[u8]>::reverse);
            }
        }
        out
    }

    /// Text of up to `limit` elements.
    pub fn text(&self, limit: usize) -> String {
        let n = self.count();
        let size = self.dtype.itemsize();
        let leaves = leaves(&self.dtype);
        let objects = leaves.iter().filter(|l| l.dtype.num() == TypeNum::Object).count();
        let mut items = Vec::new();
        for i in 0..n.min(limit) {
            if self.dtype.num() == TypeNum::VString {
                items.push(string_text(&self.strings[i]));
                continue;
            }
            let mut object = i * objects;
            let mut texts = leaves.iter().map(|leaf| {
                if leaf.dtype.num() == TypeNum::Object {
                    object += 1;
                    return self.objects[object - 1].clone();
                }
                let at = i * size + leaf.offset;
                leaf_text(&leaf.dtype, &self.bytes[at..at + leaf.dtype.itemsize()])
            });
            items.push(if self.dtype.num() == TypeNum::Void && self.dtype.ext().is_some() {
                format!("({})", texts.collect::<Vec<_>>().join(", "))
            } else {
                texts.next().unwrap_or_default()
            });
        }
        if n > limit {
            items.push(format!("... {n} elements"));
        }
        format!("[{}]", items.join(", "))
    }
}

/// Bytes of one number in the unit that byte swapping reverses.
fn swap_unit(dtype: &DType) -> usize {
    match dtype.num() {
        TypeNum::Unicode => 4,
        n if n.is_complex() => dtype.itemsize() / 2,
        _ => dtype.itemsize().max(1),
    }
}

/// Real numbers in a floating point or complex element, as `f64`.
fn parts(dtype: &DType, bytes: &[u8]) -> Vec<f64> {
    let s = dtype.is_swapped();
    let half = dtype.itemsize() / 2;
    match dtype.num().canonical() {
        TypeNum::Half => vec![adapt::read_number::<f16>(bytes, s).to_f64()],
        TypeNum::Float => vec![adapt::read_number::<f32>(bytes, s) as f64],
        TypeNum::Double => vec![adapt::read_number::<f64>(bytes, s)],
        TypeNum::CFloat => vec![
            adapt::read_number::<f32>(bytes, s) as f64,
            adapt::read_number::<f32>(&bytes[half..], s) as f64,
        ],
        TypeNum::CDouble => {
            vec![adapt::read_number::<f64>(bytes, s), adapt::read_number::<f64>(&bytes[half..], s)]
        }
        _ => Vec::new(),
    }
}

/// Do two numbers match, and how far are they apart?
fn numbers_match(dtype: &DType, e: &[u8], a: &[u8], tol: Tol, scale: f64) -> (bool, Option<u64>) {
    let s = dtype.is_swapped();
    macro_rules! real {
        ($t:ty, $e:expr, $a:expr) => {{
            let (e, a) = (adapt::read_number::<$t>($e, s), adapt::read_number::<$t>($a, s));
            let ulps = e.ulps(a);
            (close(tol, f64::from(e), f64::from(a), ulps, scale), Some(ulps))
        }};
    }
    macro_rules! complex {
        ($t:ty) => {{
            let half = dtype.itemsize() / 2;
            let re = real!($t, &e[..half], &a[..half]);
            let im = real!($t, &e[half..], &a[half..]);
            (re.0 && im.0, re.1.max(im.1))
        }};
    }
    match dtype.num().canonical() {
        TypeNum::Half => real!(f16, e, a),
        TypeNum::Float => real!(f32, e, a),
        TypeNum::Double => real!(f64, e, a),
        TypeNum::CFloat => complex!(f32),
        TypeNum::CDouble => complex!(f64),
        _ => (false, None),
    }
}

/// Is `a` close enough to `e`, given their distance in ULPs?
pub fn close(tol: Tol, e: f64, a: f64, ulps: u64, scale: f64) -> bool {
    if ulps == 0 {
        return true;
    }
    if !e.is_finite() || !a.is_finite() {
        return false;
    }
    match tol {
        Tol::Exact => false,
        Tol::Ulp(n) => ulps <= n && !(e == 0.0 && a == 0.0),
        Tol::Close { rtol, atol } => (a - e).abs() <= atol + rtol * e.abs(),
        Tol::Norm(tol) => (a - e).abs() <= tol * scale,
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Text of a missing or present string.
fn string_text(s: &Option<Vec<u32>>) -> String {
    s.as_ref().map_or("<NA>".to_owned(), |s| code_points_text(s))
}

/// Code points as a quoted string.
pub fn code_points_text(s: &[u32]) -> String {
    let text: String =
        s.iter().map(|&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER)).collect();
    if s.iter().any(|&c| char::from_u32(c).is_none()) {
        return format!("{text:?} (code points {s:x?})");
    }
    format!("{text:?}")
}

/// Readable text of one plain value.
fn leaf_text(dtype: &DType, bytes: &[u8]) -> String {
    let s = dtype.is_swapped();
    match dtype.num() {
        TypeNum::Bool => match bytes[0] {
            0 => "False".to_owned(),
            1 => "True".to_owned(),
            b => format!("True (byte {b})"),
        },
        TypeNum::String => format!("b\"{}\"", bytes.escape_ascii()),
        TypeNum::Unicode => {
            let points: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                .map(|c| adapt::read_number::<u32>(c, s))
                .collect();
            code_points_text(&points)
        }
        TypeNum::DateTime | TypeNum::TimeDelta => match adapt::read_number::<i64>(bytes, s) {
            i64::MIN => "NaT".to_owned(),
            v => v.to_string(),
        },
        num => rustynumpy_core::with_number_type!(num, T => {
            number_text(&adapt::read_number::<T>(bytes, s))
        }, _ => format!("0x{}", hex(bytes))),
    }
}

/// Text of a number that tells -0.0 from 0.0.
fn number_text(v: &dyn std::any::Any) -> String {
    macro_rules! try_types {
        ($($t:ty => |$x:ident| $text:expr),* $(,)?) => {
            $(if let Some($x) = v.downcast_ref::<$t>() { return $text; })*
        };
    }
    try_types! {
        f16 => |x| format!("{:?}", x.to_f32()),
        f32 => |x| format!("{x:?}"),
        f64 => |x| format!("{x:?}"),
        c64 => |x| format!("({:?}{:+?}j)", x.re, x.im),
        c128 => |x| format!("({:?}{:+?}j)", x.re, x.im),
        i8 => |x| x.to_string(),
        u8 => |x| x.to_string(),
        i16 => |x| x.to_string(),
        u16 => |x| x.to_string(),
        i32 => |x| x.to_string(),
        u32 => |x| x.to_string(),
        i64 => |x| x.to_string(),
        u64 => |x| x.to_string(),
    }
    "?".to_owned()
}
