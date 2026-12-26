//! Functions that call other functions (`apply_along_axis` and `apply_over_axes` in
//! `ma/extras.py`).

use rustynumpy_core::args::{IntoShape, normalize_axis_index};
use rustynumpy_core::create::{self, ArrayOpts, Nested};
use rustynumpy_core::dtype::{DateTimeUnit, can_cast};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::{
    Axis, Casting, DType, Index, NdArray, Result, Slice, TypeNum, array, bail,
};

use crate::array::{MaskedArrayOpts, asanyarray, asarray, default_fill_value};
use crate::functions::{args::data_of, expand_dims};
use crate::masks::{Mask, is_structured};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Call a function with all one-dimensional parts of `arr` along `axis`, and put its results
/// together. They replace the axis: numbers and [`MASKED`](crate::MASKED) remove it, arrays put
/// their own axes in its place.
///
/// All results must have the shape of the first one, or fit to it. The result has the largest of
/// their dtypes: one to which the others convert safely, or else the last one that did not fit to
/// those before.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::apply_along_axis};
/// let x = MaskedArray::with_mask([[1, 2, 3], [4, 5, 6]], [[true, false, false], [true, true, true]])?;
/// let sums = apply_along_axis(|row| row.sum(None), 1, &x)?;
/// assert_eq!(sums.filled(-1.0)?.to_vec::<f64>()?, [5.0, -1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn apply_along_axis<R: Into<MaArg>>(
    mut func: impl FnMut(&MaskedArray) -> Result<R>,
    axis: isize,
    arr: impl Into<MaArg>,
) -> Result<MaskedArray> {
    let arr = asanyarray(arr)?;
    let axis = normalize_axis_index(axis, arr.ndim(), None)?;
    let mut outer: Vec<usize> = arr.shape().to_vec();
    outer.remove(axis);
    let mut call = |position: &[usize]| -> Result<MaArg> {
        let mut index = integers(position);
        index.insert(axis, Slice::default().into());
        match arr.index(&index)? {
            MaskedValue::Array(lane) => Ok(func(&lane)?.into()),
            _ => unreachable!("a slice selects an array"),
        }
    };
    // The first call takes place even if there is nothing to call the function with.
    let mut position = vec![0; outer.len()];
    let mut value = call(&position)?;
    let scalar = is_scalar(&value);
    let mut shape = outer.clone();
    if !scalar {
        let first = asanyarray(value)?;
        if first.ndim() == 0 && axis + 1 == arr.ndim() {
            // Nothing takes the place of the axis, for which NumPy's lists are not prepared.
            bail!(Index, "list index out of range");
        }
        shape.splice(axis..axis, first.shape().iter().copied());
        value = first.into();
    }
    let added = shape.len() - outer.len();
    let mut results = Results::new(&shape)?;
    let mut rest = array::ndindex(&outer[..]);
    rest.next();
    loop {
        let mut place = integers(&position);
        place.splice(axis..axis, vec![Slice::default().into(); added]);
        results.push(place, value, scalar)?;
        let Some(next) = rest.next() else { break };
        position = next.to_vec();
        value = call(&position)?;
    }
    results.finish(scalar)
}

fn integers(position: &[usize]) -> Vec<Index> {
    position.iter().map(|&i| Index::Int(i as isize)).collect()
}

/// Does Python know no length of this?
fn is_scalar(v: &MaArg) -> bool {
    match v {
        MaArg::Masked | MaArg::Nested(Nested::Int(_)) => true,
        // Records have the length of their dtype.
        MaArg::Array(a) => a.ndim() == 0 && !is_structured(a.dtype()),
        MaArg::Nested(Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a)) => a.ndim() == 0,
        MaArg::List(_) | MaArg::Tuple(_) | MaArg::Nested(Nested::List(_) | Nested::Tuple(_)) => {
            false
        }
    }
}

/// The results of the calls. NumPy keeps them in an object array and converts that in the end.
struct Results {
    /// The mask, which counts if anything had one.
    mask: NdArray,
    has_mask: bool,
    dtype: Option<DType>,
    items: Vec<(Vec<Index>, MaArg)>,
}

impl Results {
    fn new(shape: &[usize]) -> Result<Results> {
        let mask = create::zeros(shape.into_shape(), DType::BOOL)?;
        Ok(Results { mask, has_mask: false, dtype: None, items: Vec::new() })
    }

    /// `out[place] = value`
    fn push(&mut self, place: Vec<Index>, value: MaArg, scalar: bool) -> Result<()> {
        if let MaArg::List(v) | MaArg::Tuple(v) = &value
            && !scalar
            && v.iter().all(is_scalar)
        {
            // A wrong length is noticed before the elements become numbers.
            self.mask.set_index(&place, create::zeros(v.len(), DType::BOOL)?)?;
        }
        let data = value.to_ndarray()?;
        if value.is_masked_constant() {
            self.has_mask = true;
            self.mask.set_index(&place, true)?;
        } else if let Mask::Array(m) = value.mask() {
            self.has_mask = true;
            self.mask.set_index(&place, m)?;
        } else if !scalar {
            // An error if the shapes do not fit.
            self.mask.set_index(&place, create::zeros(data.shape(), DType::BOOL)?)?;
        }
        // Scalars do not keep another order of bytes.
        let is_native = matches!(value, MaArg::Nested(Nested::Scalars(_)));
        let dtype = if is_native { data.dtype().to_native() } else { data.dtype().clone() };
        match &self.dtype {
            Some(largest) if can_cast(&dtype, largest, Casting::Safe)? => {}
            _ => self.dtype = Some(dtype),
        }
        self.items.push((place, value));
        Ok(())
    }

    fn finish(self, scalar: bool) -> Result<MaskedArray> {
        let dtype = self.dtype.expect("there is a result");
        let opts = ArrayOpts { dtype: Some(dtype.clone()), copy: None, ..Default::default() };
        let out = create::empty(self.mask.shape(), &dtype)?;
        for (place, value) in &self.items {
            let value = if value.is_masked_constant() {
                // Below the mask is what the object array had there from the beginning.
                create::array_with(Nested::Values(NdArray::from_elem(0i64)), &opts)?
            } else {
                if scalar && !is_scalar(value) {
                    let element = sequence_as_element(value, &dtype)?;
                    out.set_index(place, element)?;
                    continue;
                }
                converted(value, &dtype)?
            };
            out.set_index(place, value)?;
        }
        let mask = if self.has_mask { Mask::Array(self.mask) } else { Mask::NoMask };
        let opts = MaskedArrayOpts { mask: mask.into(), ..Default::default() };
        let mut out = MaskedArray::new_with(out, &opts)?;
        out.set_shared_mask(true);
        out.set_fill_value(default_fill_value(&out)?)?;
        Ok(out)
    }
}

/// What an object that is a whole list or array becomes as an element of `dtype`.
fn sequence_as_element(v: &MaArg, dtype: &DType) -> Result<bool> {
    let list = match v {
        MaArg::List(v) => Some(("list", v.len())),
        MaArg::Tuple(v) => Some(("tuple", v.len())),
        MaArg::Nested(Nested::List(v)) => Some(("list", v.len())),
        MaArg::Nested(Nested::Tuple(v)) => Some(("tuple", v.len())),
        _ => None,
    };
    match (dtype.kind(), list) {
        ('b', Some((_, len))) => Ok(len > 0),
        ('b', None) if data_of(v)?.size() == 1 => truth_value(&data_of(v)?.reshape(())?),
        ('i' | 'u', Some((class, _))) => bail!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not '{class}'"
        ),
        ('c', Some((class, _))) => bail!(Type, "must be real number, not {class}"),
        ('c', None) => {
            bail!(Type, "only 0-dimensional arrays can be converted to Python scalars")
        }
        ('S' | 'U', _) => bail!(Value, "setting an array element with a sequence"),
        _ => bail!(Value, "setting an array element with a sequence."),
    }
}

/// The data of `v` with another dtype, by way of Python objects.
fn converted(v: &MaArg, dtype: &DType) -> Result<NdArray> {
    let opts = ArrayOpts { dtype: Some(dtype.clone()), copy: None, ..Default::default() };
    let (a, scalar) = match v {
        MaArg::Array(a) => (a.data(), false),
        MaArg::Nested(Nested::Array(a)) => (a, false),
        MaArg::Nested(Nested::Scalars(a)) => (a, true),
        MaArg::Nested(v) => return create::array_with(v.clone(), &opts),
        v => return create::array_with(v.converted(dtype)?, &opts),
    };
    let (from, to) = (a.dtype().kind(), dtype.kind());
    let number = |kind| matches!(kind, 'b' | 'i' | 'u' | 'f' | 'c');
    if a.dtype() == dtype
        || number(from) && number(to) && can_cast(a.dtype(), dtype, Casting::Safe)?
    {
        return a.astype(dtype);
    }
    if scalar {
        // NumPy's scalars know their dtype, so that they convert like arrays do. But signed
        // integers have to be in range, and only Python makes numbers of text.
        let python = to == 'i' && matches!(from, 'u' | 'i' | 'f')
            || number(to) && matches!(from, 'S' | 'U' | 'M' | 'm');
        if !python {
            return create::array_with(Nested::Scalars(a.clone()), &opts);
        }
    }
    create::array_with(objects(a, dtype)?, &opts)
}

/// What Python sees when it takes the elements out of an array, on their way to `dtype`.
fn objects(a: &NdArray, dtype: &DType) -> Result<Nested> {
    let (num, to) = (a.dtype().num(), dtype.kind());
    if num.is_datetime() {
        return times(a, to);
    }
    Ok(match a.dtype().kind() {
        'f' if num != TypeNum::LongDouble => Nested::Values(a.astype(DType::F64)?),
        'c' if num != TypeNum::CLongDouble => Nested::Values(a.astype(DType::C128)?),
        'i' => Nested::Values(a.astype(DType::I64)?),
        'u' => Nested::Values(a.astype(DType::U64)?),
        'b' | 'S' | 'U' => Nested::Values(a.clone()),
        _ => Nested::Scalars(a.clone()),
    })
}

/// Dates and time spans are integers if Python's classes cannot hold them.
fn times(a: &NdArray, to: char) -> Result<Nested> {
    use DateTimeUnit as Unit;
    let is_date = a.dtype().kind() == 'M';
    let unit = a.dtype().datetime_meta().base;
    let is_integer = match unit {
        Unit::Generic | Unit::Ns | Unit::Ps | Unit::Fs | Unit::As => true,
        Unit::Y | Unit::M => !is_date,
        _ => false,
    };
    if is_integer {
        return Ok(Nested::Values(a.astype(DType::I64)?));
    }
    let class = match unit {
        _ if !is_date => "datetime.timedelta",
        Unit::Y | Unit::M | Unit::W | Unit::D => "datetime.date",
        _ => "datetime.datetime",
    };
    match to {
        'i' | 'u' => bail!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not '{class}'"
        ),
        'f' => bail!(Type, "float() argument must be a string or a real number, not '{class}'"),
        'M' if !is_date => bail!(Value, "Could not convert object to NumPy datetime"),
        'm' if is_date => bail!(Value, "Could not convert object to NumPy timedelta"),
        _ => Ok(Nested::Array(a.clone())),
    }
}

/// Call a function with `a` and the first axis, then with the result and the next axis, and so on.
/// Negative axes are counted from the end before the function gets them.
///
/// The function has to return an array with as many dimensions as it got, or with one less, as
/// reductions do. The axis then comes back with length 1.
///
/// ```
/// use rustynumpy_ma::extras::apply_over_axes;
/// use rustynumpy_ma::functions::{arange, sum};
/// let x = arange(24)?.reshape([2, 3, 4])?;
/// let y = apply_over_axes(|x, axis| sum(x, axis), &x, [0, 2])?.into_array()?;
/// assert_eq!(y.shape(), [1, 3, 1]);
/// assert_eq!(y.data().to_vec::<i64>()?, [60, 92, 124]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn apply_over_axes(
    mut func: impl FnMut(&MaskedValue, isize) -> Result<MaskedValue>,
    a: impl Into<MaArg>,
    axes: impl Into<Axis>,
) -> Result<MaskedValue> {
    let a = a.into();
    let mut value = MaskedValue::from(asarray(&a)?);
    if a.array_dtype().is_none() {
        let class = crate::functions::args::type_name(&a, false);
        bail!(Attribute, "'{class}' object has no attribute 'ndim'");
    }
    let axes = match axes.into() {
        Axis::None => {
            bail!(Type, "'<' not supported between instances of 'NoneType' and 'int'")
        }
        Axis::One(axis) => vec![axis],
        Axis::Many(axes) => axes.to_vec(),
    };
    let ndim = data_of(&a)?.ndim() as isize;
    for mut axis in axes {
        if axis < 0 {
            axis += ndim;
        }
        let mut result = func(&value, axis)?;
        let wanted = value.data().ndim();
        if result.data().ndim() != wanted {
            result = expand_dims(result, axis)?;
            if result.data().ndim() != wanted {
                bail!(Value, "function is not returning an array of the correct shape");
            }
        }
        value = result;
    }
    Ok(value)
}
