//! Lists of Python objects, which records are often made of, as [`Nested`] values.

use rustynumpy_core::args::{MAXDIMS, fmt_shape};
use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::datetime::calendar::{
    DateTimeItem, TimeDeltaItem, datetime_item, timedelta_item,
};
use rustynumpy_core::object::{self, ObjectRef};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{DType, Ellipsis, NdArray, Result, Scalar, TypeNum, bail};

/// `np.array(a.tolist())` before the conversion: the elements as Python objects. Numbers lose
/// their size, texts the space around them, and records become tuples.
pub fn python_values(a: &NdArray) -> Result<Nested> {
    let num = a.dtype().num();
    Ok(match num {
        TypeNum::Void if a.dtype().names().is_some() => return each(a, tuple_of),
        TypeNum::Void => {
            let bytes = DType::bytes(a.itemsize());
            Nested::Values(if a.itemsize() == 0 { a.astype(bytes)? } else { a.view_dtype(bytes)? })
        }
        // Python has no such numbers, so that they stay what they are.
        TypeNum::LongDouble | TypeNum::CLongDouble => Nested::Scalars(a.clone()),
        TypeNum::Bool => Nested::Values(a.clone()),
        n if n.is_integer() => return integers(a),
        n if n.is_float() => Nested::Values(a.astype(DType::F64)?),
        n if n.is_complex() => Nested::Values(a.astype(DType::C128)?),
        TypeNum::String | TypeNum::Unicode => Nested::Values(shortest(a)?),
        TypeNum::DateTime | TypeNum::TimeDelta => return each(a, time_of),
        TypeNum::VString => {
            return each(a, |a| match a.to_scalar()? {
                Scalar::VString(Some(text)) => Ok(text.into_nested()),
                _ => Ok(load(a)?.into_nested()),
            });
        }
        TypeNum::Object => {
            return each(a, |a| match a.to_scalar()? {
                Scalar::Object(o) => object::runtime().nested(&o),
                other => Ok(other.into_nested()),
            });
        }
        // Elements of user dtypes have no other form.
        _ => Nested::Scalars(a.clone()),
    })
}

/// Nested lists of what `f` makes of the elements, which it gets without dimensions.
fn each(a: &NdArray, f: fn(&NdArray) -> Result<Nested>) -> Result<Nested> {
    if a.ndim() == 0 {
        return f(a);
    }
    let rows = (0..a.shape()[0]).map(|i| each(&a.basic_view(&[(i as isize).into()])?, f));
    Ok(Nested::List(rows.collect::<Result<_>>()?))
}

/// `a.item()` of a structured element: fields with a shape stay arrays.
fn tuple_of(a: &NdArray) -> Result<Nested> {
    let names = a.dtype().names().into_iter().flatten();
    let fields = names.map(|name| match a.field_view(name)? {
        field if field.ndim() == 0 => python_values(&field),
        field => Ok(Nested::Array(field)),
    });
    Ok(Nested::Tuple(fields.collect::<Result<_>>()?))
}

fn integers(a: &NdArray) -> Result<Nested> {
    let is_wide = a.dtype().kind() == 'u' && a.itemsize() == 8;
    if is_wide {
        let values = a.astype(DType::U64)?;
        if values.iter::<u64>()?.any(|v| i64::try_from(v).is_err()) {
            return each(&values, |a| Ok(PyInt::from(a.item::<u64>()?).into_nested()));
        }
    }
    Ok(Nested::Values(a.astype(DType::I64)?))
}

/// Texts with as much space as the longest one needs.
fn shortest(a: &NdArray) -> Result<NdArray> {
    let is_bytes = a.dtype().num() == TypeNum::String;
    let mut longest = 0;
    for i in 0..a.size() {
        longest = longest.max(match a.item_at(&[i as isize])? {
            Scalar::Bytes(v) => v.len(),
            Scalar::Str(v) => v.len(),
            _ => 0,
        });
    }
    a.astype(if is_bytes { DType::bytes(longest) } else { DType::str_(longest) })
}

fn time_of(a: &NdArray) -> Result<Nested> {
    let number = match a.to_scalar()? {
        Scalar::DateTime(v, meta) => match datetime_item(v, meta)? {
            DateTimeItem::Int(v) => Some(v),
            _ => None,
        },
        Scalar::TimeDelta(v, meta) => match timedelta_item(v, meta)? {
            TimeDeltaItem::Int(v) => Some(v),
            _ => None,
        },
        _ => None,
    };
    match number {
        Some(v) => Ok(v.into_nested()),
        None => Ok(load(a)?.into_nested()),
    }
}

/// The only element of `a` as an object.
fn load(a: &NdArray) -> Result<ObjectRef> {
    // SAFETY: the address of an element, whose dtype has no fields.
    unsafe { object::runtime().load(a.dtype(), a.data_ptr()) }
}

/// The value without the object that it was made of.
fn content(value: &Nested) -> &Nested {
    match value {
        Nested::Object(_, value) => content(value),
        value => value,
    }
}

/// The entries of a list, a tuple or an array. `None` for everything else.
pub fn children(value: &Nested) -> Result<Option<Vec<Nested>>> {
    let value = content(value);
    let (Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a)) = value else {
        return Ok(match value {
            Nested::List(v) | Nested::Tuple(v) => Some(v.clone()),
            _ => None,
        });
    };
    let Some(&n) = a.shape().first() else { return Ok(None) };
    let rows = (0..n).map(|i| Ok(like(value, a.basic_view(&[(i as isize).into()])?)));
    rows.collect::<Result<_>>().map(Some)
}

/// `a` as the same kind of value.
fn like(value: &Nested, a: NdArray) -> Nested {
    match value {
        Nested::Values(_) => Nested::Values(a),
        // Elements of an array inside of an array are scalars.
        Nested::Array(_) if a.ndim() > 0 => Nested::Array(a),
        _ => Nested::Scalars(a),
    }
}

/// Is this a list or a tuple?
pub fn is_sequence(value: &Nested) -> bool {
    match content(value) {
        Nested::List(_) | Nested::Tuple(_) => true,
        Nested::Scalars(a) | Nested::Values(a) => a.ndim() > 0,
        _ => false,
    }
}

/// `len(value)`
pub fn length(value: &Nested) -> Result<usize> {
    let value = content(value);
    match value {
        Nested::List(v) | Nested::Tuple(v) => Ok(v.len()),
        Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) => {
            if let Some(&n) = a.shape().first() {
                return Ok(n);
            }
            match (value, a.dtype().names(), a.to_scalar()?) {
                (Nested::Array(_), ..) => bail!(Type, "len() of unsized object"),
                (_, Some(names), _) => Ok(names.len()),
                (_, _, Scalar::Str(v)) => Ok(v.len()),
                (_, _, Scalar::Bytes(v)) => Ok(v.len()),
                (_, _, v) => bail!(Type, "object of type '{}' has no len()", type_name(value, &v)),
            }
        }
        _ => bail!(Type, "object of type 'int' has no len()"),
    }
}

/// `type(value).__name__` of a value that is a single element, with what is in it.
pub(super) fn type_name(value: &Nested, element: &Scalar) -> String {
    let num = element.num();
    match element {
        Scalar::Object(o) => return object::runtime().type_name(o),
        _ if matches!(value, Nested::Scalars(_)) => return format!("numpy.{}", num.name()),
        _ => {}
    }
    let name = match num {
        TypeNum::Bool => "bool",
        n if n.is_integer() => "int",
        n if n.is_complex() => "complex",
        _ => "float",
    };
    name.to_owned()
}

/// `np.array(value, dtype=object)` without converting the elements: the shape, and what has a
/// place in it. Lists of different length are elements.
pub struct ObjectArray<'a> {
    value: &'a Nested,
    shape: Vec<usize>,
}

/// The search for the shape of nested lists (`PyArray_DiscoverDTypeAndShape` for objects).
struct Discovery {
    shape: Vec<usize>,
    /// The number of dimensions there can be, given what was seen so far.
    max_ndim: usize,
    /// The first element or empty list has been reached: `shape` is known.
    reached: bool,
}

impl Discovery {
    /// Take the shape of a value at this depth into account and tell if it fits. `is_list` means
    /// that what it contains is yet to be visited.
    fn update(&mut self, depth: usize, shape: &[usize], is_list: bool) -> bool {
        let mut fits = true;
        let mut shape = shape;
        if depth + shape.len() > self.max_ndim {
            fits = false;
            shape = &shape[..self.max_ndim - depth];
        } else if !is_list && self.max_ndim != depth + shape.len() {
            self.max_ndim = depth + shape.len();
            fits = !self.reached;
        }
        for (i, &n) in shape.iter().enumerate() {
            if !self.reached {
                self.shape.truncate(depth + i);
                self.shape.push(n);
            } else if self.shape[depth + i] != n {
                fits = false;
                self.max_ndim = if is_list { depth } else { self.max_ndim - (shape.len() - i) };
                break;
            }
        }
        self.reached |= !is_list;
        fits
    }

    /// Account for a list of `n` entries. False if they need not be visited.
    fn enter(&mut self, depth: usize, n: usize) -> bool {
        if !self.update(depth, &[n], true) {
            return false;
        }
        if n == 0 {
            self.reached = true;
            self.max_ndim = depth + 1;
        }
        n > 0
    }

    fn visit(&mut self, value: &Nested, depth: usize) {
        match content(value) {
            Nested::List(v) | Nested::Tuple(v) if depth < self.max_ndim => {
                if self.enter(depth, v.len()) {
                    v.iter().for_each(|item| self.visit(item, depth + 1));
                }
            }
            Nested::Array(a) => {
                self.update(depth, a.shape(), false);
            }
            Nested::Scalars(a) | Nested::Values(a) => {
                for (i, &n) in a.shape().iter().enumerate() {
                    if depth + i == self.max_ndim {
                        self.update(depth + i, &[], false);
                        return;
                    }
                    if !self.enter(depth + i, n) {
                        return;
                    }
                }
                self.update(depth + a.ndim(), &[], false);
            }
            _ => {
                self.update(depth, &[], false);
            }
        }
    }
}

impl ObjectArray<'_> {
    pub fn new(value: &Nested) -> ObjectArray<'_> {
        let max_ndim = MAXDIMS;
        let mut found = Discovery { shape: Vec::new(), max_ndim, reached: false };
        found.visit(value, 0);
        found.shape.truncate(found.max_ndim);
        ObjectArray { value, shape: found.shape }
    }

    /// The shape of the array.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// `a[..., i].tolist()`
    pub fn column(&self, i: usize) -> Result<Nested> {
        column(self.value, &self.shape, i)
    }
}

/// `value` has at least the dimensions `shape`.
fn column(value: &Nested, shape: &[usize], i: usize) -> Result<Nested> {
    let value = content(value);
    let pick = |v: &[Nested]| match shape.len() {
        1 => Ok(v[i].clone()),
        _ => {
            let rows = v.iter().map(|row| column(row, &shape[1..], i));
            Ok(Nested::List(rows.collect::<Result<_>>()?))
        }
    };
    match value {
        Nested::List(v) | Nested::Tuple(v) => pick(v),
        Nested::Array(a) if a.ndim() == shape.len() => {
            let index = [Ellipsis.into(), (i as isize).into()];
            python_values(&a.basic_view(&index)?)
        }
        Nested::Array(a) => {
            let (from, to) = (fmt_shape(a.shape()), fmt_shape(shape));
            bail!(Value, "could not broadcast input array from shape {from} into shape {to}")
        }
        Nested::Scalars(a) | Nested::Values(a) if a.ndim() == shape.len() => {
            let index = [Ellipsis.into(), (i as isize).into()];
            Ok(like(value, a.basic_view(&index)?))
        }
        _ => pick(&children(value)?.unwrap_or_default()),
    }
}
