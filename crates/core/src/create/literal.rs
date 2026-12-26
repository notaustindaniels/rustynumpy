//! `np.array` on Rust values: shape and dtype of nested lists (`array_coercion.c`).

use super::convert::NO_COPY;
use super::nested::Nested;
use super::pack::{store, weak_from_scalar};
use super::setitem::number_text;
use crate::args::{Dims, Order, fmt_tuple};
use crate::array::{NdArray, as_type_arg, sized};
use crate::cast;
use crate::datetime::calendar::metadata_gcd;
use crate::datetime::convert::{TimeSource, unit_of};
use crate::dtype::{DType, DTypeClass, DateTimeMeta, TypeArg, TypeNum, promote_types};
use crate::error::{Error, ErrorKind, Result};
use crate::operand::WeakScalar;
use crate::printing::scalar_str;
use crate::scalar::Scalar;

/// How the dtype of the result is found.
enum Wanted<'a> {
    /// It is given.
    Exact(&'a DType),
    /// Only its class is given.
    Class(DTypeClass),
    /// From the values alone.
    Any,
}

/// `PyArray_DiscoverDTypeAndShape`
struct Discovery<'a> {
    wanted: Wanted<'a>,
    /// Tuples are elements, not lists.
    tuples_are_elements: bool,
    shape: Dims,
    /// Number of dimensions there can be, given what was seen so far.
    max_ndim: usize,
    /// The first element or empty list has been reached: `shape` is known.
    reached: bool,
    ragged: bool,
    dtype: Option<DType>,
}

impl Discovery<'_> {
    /// Take the shape of a value at this depth into account and tell if it fits.
    /// `is_list` means that what it contains is yet to be visited.
    fn update_shape(&mut self, depth: usize, shape: &[usize], is_list: bool) -> bool {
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
        self.ragged |= !fits;
        fits
    }

    fn visit(&mut self, value: &Nested, depth: usize) -> Result<()> {
        match value {
            Nested::Tuple(v) if !self.tuples_are_elements => self.visit_list(value, v, depth),
            Nested::List(v) => self.visit_list(value, v, depth),
            Nested::Array(a) => {
                if depth == 0 {
                    self.shape = Dims::from_slice(a.shape());
                    self.max_ndim = a.ndim();
                } else {
                    if !self.update_shape(depth, a.shape(), false) {
                        return Ok(());
                    }
                }
                self.add_dtype(value)
            }
            Nested::Scalars(a) | Nested::Values(a) => {
                for (i, &n) in a.shape().iter().enumerate() {
                    if depth + i == self.max_ndim {
                        return self.visit_deep_list(&Nested::List(vec![]), depth + i);
                    }
                    if !self.enter_list(depth + i, n) {
                        // An empty list, whose type is still known.
                        return if n > 0 { Ok(()) } else { self.add_dtype(value) };
                    }
                }
                self.visit_element(value, depth + a.ndim())
            }
            Nested::Tuple(_) | Nested::Int(_) => self.visit_element(value, depth),
            Nested::Object(_, content) => self.visit(content, depth),
        }
    }

    /// A list below the last dimension: an element, if at all.
    fn visit_deep_list(&mut self, list: &Nested, depth: usize) -> Result<()> {
        self.ragged = true;
        self.visit_element(list, depth)
    }

    fn visit_list(&mut self, list: &Nested, items: &[Nested], depth: usize) -> Result<()> {
        if depth == self.max_ndim {
            return self.visit_deep_list(list, depth);
        }
        if self.enter_list(depth, items.len()) {
            for item in items {
                self.visit(item, depth + 1)?;
            }
        }
        Ok(())
    }

    /// Account for a list of `n` entries. False if they need not be visited.
    fn enter_list(&mut self, depth: usize, n: usize) -> bool {
        if !self.update_shape(depth, &[n], true) {
            return false;
        }
        if n == 0 {
            self.reached = true;
            self.max_ndim = depth + 1;
        }
        n > 0
    }

    fn visit_element(&mut self, value: &Nested, depth: usize) -> Result<()> {
        if !self.update_shape(depth, &[], false) {
            return Ok(());
        }
        self.add_dtype(value)
    }

    /// Promote the dtype found so far with that of `value`.
    fn add_dtype(&mut self, value: &Nested) -> Result<()> {
        let found = match self.wanted {
            Wanted::Exact(_) => return Ok(()),
            Wanted::Class(class) => dtype_of_class(value, class)?,
            Wanted::Any => natural_dtype(value),
        };
        self.dtype = Some(match self.dtype.take() {
            None => found,
            // Equal is not enough: `int64` and `longlong` are.
            Some(old) if old.is_same(&found) => old,
            Some(old) => match (promote_types(&found, &old), &self.wanted) {
                (Ok(common), _) => common,
                (Err(e), Wanted::Class(_)) => return Err(e),
                (Err(e), _) if e.kind() != ErrorKind::DTypePromotion => return Err(e),
                (Err(_), _) => DType::OBJECT,
            },
        });
        Ok(())
    }
}

fn natural_dtype(value: &Nested) -> DType {
    match value {
        Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) => a.dtype().clone(),
        Nested::Int(v) => WeakScalar::Int(v.clone()).discovered_dtype(),
        Nested::List(_) | Nested::Tuple(_) => DType::OBJECT,
        Nested::Object(_, content) => natural_dtype(content),
    }
}

/// The dtype of this class that `value` needs.
fn dtype_of_class(value: &Nested, class: DTypeClass) -> Result<DType> {
    if !class.is_parametric() {
        return Ok(class.default_dtype());
    }
    let (is_text, type_name) = match value {
        Nested::Int(_) => (false, "int"),
        Nested::Values(a) => match a.dtype().num() {
            TypeNum::Bool => (false, "bool"),
            n if n.is_integer() => (false, "int"),
            n if n.is_float() => (false, "float"),
            n if n.is_complex() => (false, "complex"),
            TypeNum::Unicode => (true, "str"),
            _ => (true, "bytes"),
        },
        Nested::Object(_, content) => return dtype_of_class(content, class),
        Nested::Tuple(_) => (false, "tuple"),
        Nested::List(_) => (false, "list"),
        _ => (true, ""),
    };
    if class == TypeNum::Void && !type_name.is_empty() && type_name != "bytes" {
        crate::bail!(Type, "A bytes-like object is required, not '{type_name}'");
    }
    let is_time = class.type_num().is_some_and(TypeNum::is_datetime);
    match value {
        // Only text and times tell a unit.
        _ if is_time && !is_text => Ok(class.default_dtype()),
        // Text that is no date is reported when it is stored.
        Nested::Scalars(a) | Nested::Values(a)
            if class == TypeNum::DateTime
                && matches!(a.dtype().num(), TypeNum::String | TypeNum::Unicode) =>
        {
            let mut meta = DateTimeMeta::GENERIC;
            for i in 0..a.size() {
                let source = TimeSource::from_scalar(&a.view_element(i).to_scalar()?);
                meta = metadata_gcd(unit_of(&source, false)?, meta, false, false)?;
            }
            Ok(DType::datetime(meta))
        }
        // The length of the text of each Python object.
        Nested::Int(v) if class == TypeNum::String || class == TypeNum::Unicode => {
            Ok(text_dtype(class, v.to_string().len()))
        }
        Nested::Values(a)
            if a.dtype().num().is_number()
                && (class == TypeNum::String || class == TypeNum::Unicode) =>
        {
            let mut longest = 0;
            for i in 0..a.size() {
                longest = longest.max(match a.view_element(i).to_scalar()? {
                    Scalar::Bool(true) => "True".len(),
                    Scalar::Bool(false) => "False".len(),
                    number => number_text(&weak_from_scalar(&number)?).len(),
                });
            }
            Ok(text_dtype(class, longest))
        }
        // The length of `str(date)`.
        Nested::Scalars(a)
            if a.dtype().num() == TypeNum::DateTime
                && (class == TypeNum::String || class == TypeNum::Unicode) =>
        {
            let mut longest = 0;
            for i in 0..a.size() {
                longest = longest.max(scalar_str(&a.view_element(i).to_scalar()?)?.len());
            }
            Ok(text_dtype(class, longest))
        }
        Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) => cast::adapt_dtype(a, class),
        _ => Ok(class.default_dtype()),
    }
}

/// `S{n}` or `U{n}`
fn text_dtype(class: DTypeClass, n: usize) -> DType {
    if class == TypeNum::String { DType::bytes(n) } else { DType::str_(n) }
}

/// Dtype and shape of `np.array(value, dtype)` for everything but a single array.
/// `dtype` may leave lengths and units open.
fn discover(
    value: &Nested,
    dtype: Option<&DType>,
    max_ndim: usize,
    can_copy: bool,
) -> Result<(DType, Dims)> {
    let arg = dtype.map(as_type_arg);
    let mut found = Discovery {
        wanted: match &arg {
            None => Wanted::Any,
            Some(TypeArg::Class(c)) => Wanted::Class(*c),
            Some(TypeArg::Instance(d)) => Wanted::Exact(d),
        },
        tuples_are_elements: dtype.is_some_and(|d| d.is_structured()),
        shape: Dims::new(),
        max_ndim,
        reached: false,
        ragged: false,
        dtype: None,
    };
    found.visit(value, 0)?;
    let ndim = found.max_ndim;
    let shape = &found.shape[..ndim.min(found.shape.len())];
    // Object arrays take the lists below as elements.
    if found.ragged && !dtype.is_some_and(|d| d.num() == TypeNum::Object) {
        return Err(ragged(ndim, max_ndim, shape));
    }
    if !can_copy {
        return Err(Error::value(NO_COPY));
    }
    let dtype = match (&found.wanted, found.dtype) {
        (Wanted::Exact(d), _) => (*d).clone(),
        (_, Some(d)) => d,
        // Nothing but empty lists. A void without a size gets NumPy's default.
        (Wanted::Class(c), None) if *c == TypeNum::Void => DType::void(8),
        (Wanted::Class(c), None) => c.default_dtype(),
        (Wanted::Any, None) => DType::F64,
    };
    Ok((sized(&dtype), shape.into()))
}

/// `np.array(value, dtype)` for everything but a single array.
pub(super) fn build(
    value: &Nested,
    dtype: Option<&DType>,
    order: Order,
    max_ndim: usize,
    can_copy: bool,
) -> Result<NdArray> {
    let (dtype, shape) = discover(value, dtype, max_ndim, can_copy)?;
    let out = NdArray::zeros_order(&shape[..], &dtype, order)?;
    store(&out, &dtype, shape.len(), value)?;
    Ok(out)
}

/// `out[...] = value` for everything but a single array.
pub(super) fn build_into(out: &NdArray, value: &Nested) -> Result<()> {
    let (dtype, shape) = discover(value, Some(out.dtype()), out.ndim(), true)?;
    if out.shape() == &shape[..] {
        // Like NumPy, keep what was stored before an error.
        return store(out, out.dtype(), shape.len(), value);
    }
    let order = if out.is_f_contiguous() && !out.is_c_contiguous() { Order::F } else { Order::C };
    let part = NdArray::zeros_order(&shape[..], &dtype, order)?;
    store(&part, &dtype, shape.len(), value)?;
    out.assign(&part)
}

#[cold]
fn ragged(ndim: usize, max_ndim: usize, shape: &[usize]) -> Error {
    let sequence = "setting an array element with a sequence. The requested array";
    if ndim == max_ndim {
        return Error::value(format!(
            "{sequence} would exceed the maximum number of dimension of {max_ndim}."
        ));
    }
    Error::value(format!(
        "{sequence} has an inhomogeneous shape after {ndim} dimensions. The detected shape was \
         {} + inhomogeneous part.",
        fmt_tuple(shape)
    ))
}
