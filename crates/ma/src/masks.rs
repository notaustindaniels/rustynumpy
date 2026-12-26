//! Making and combining masks (`ma/core.py`).

use rustynumpy_core::args::{Dims, IntoShape};
use rustynumpy_core::array::broadcast;
use rustynumpy_core::create::{self, ArrayOpts, IntoArray, Nested};
use rustynumpy_core::dtype::StructBuilder;
use rustynumpy_core::reductions::AnyOpts;
use rustynumpy_core::{Axis, DType, NdArray, Result, TypeNum, bail, err, ufuncs, umath};

use crate::array::{MaArg, MaskedArray, MaskedConstant, MaskedValue, filled};

/// The mask of a [`MaskedArray`]: which elements are hidden.
#[derive(Clone, Debug, Default)]
pub enum Mask {
    /// `np.ma.nomask`: nothing is masked, and there is no array that says so. This is a state
    /// of its own, different from an array of `false`.
    #[default]
    NoMask,
    /// An array in the shape of the data. Its dtype is [`make_mask_descr`] of that of the data:
    /// `bool`, or a structured dtype with a `bool` in place of every element. Masked elements
    /// are true.
    Array(NdArray),
}

/// `np.ma.nomask`
#[allow(clippy::declare_interior_mutable_const, reason = "`NoMask` holds no array")]
pub const NOMASK: Mask = Mask::NoMask;

impl Mask {
    /// `mask is nomask`
    pub fn is_nomask(&self) -> bool {
        matches!(self, Mask::NoMask)
    }

    /// The array, unless this is `nomask`.
    pub fn as_array(&self) -> Option<&NdArray> {
        match self {
            Mask::NoMask => None,
            Mask::Array(m) => Some(m),
        }
    }

    /// The array of truth values for the masked array `of`, all false in place of `nomask`
    /// (`np.ma.getmaskarray`).
    pub fn to_array(&self, of: &MaskedArray) -> Result<NdArray> {
        match self {
            Mask::NoMask => none_like(of.data()),
            Mask::Array(m) => Ok(m.clone()),
        }
    }

    /// `mask.any()`: is anything masked? A `TypeError` for structured masks, as in NumPy.
    pub fn any(&self) -> Result<bool> {
        self.as_array().map_or(Ok(false), |m| m.any(None)?.item())
    }

    /// Apply a function to the array and leave `nomask` as it is.
    pub fn map(&self, f: impl FnOnce(&NdArray) -> Result<NdArray>) -> Result<Mask> {
        Ok(match self {
            Mask::NoMask => Mask::NoMask,
            Mask::Array(m) => Mask::Array(f(m)?),
        })
    }

    /// `nomask` in place of an array without masked elements (`_shrink_mask`). Structured masks
    /// stay as they are.
    pub fn shrunk(self) -> Result<Mask> {
        Ok(match self {
            Mask::Array(m) if !is_structured(m.dtype()) && !m.any(None)?.item::<bool>()? => {
                Mask::NoMask
            }
            mask => mask,
        })
    }

    /// The mask as a value to assign: `false` for `nomask`.
    pub(crate) fn into_value(self) -> Nested {
        match self {
            Mask::NoMask => false.into_nested(),
            Mask::Array(m) => Nested::Array(m),
        }
    }
}

impl From<NdArray> for Mask {
    fn from(m: NdArray) -> Mask {
        Mask::Array(m)
    }
}

/// What functions take as a mask: `nomask` (the default), one value for all elements, or an
/// array, a masked array or a list of truth values. Everything that converts to a [`MaArg`],
/// and [`Mask`], converts to it. Python's `None` means [`MaskArg::All`]`(false)`.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
#[allow(clippy::large_enum_variant, reason = "arguments live as long as one call")]
pub enum MaskArg {
    /// `nomask`
    #[default]
    NoMask,
    /// Python's `True` or `False`.
    All(bool),
    /// Truth values.
    Like(MaArg),
}

impl From<Mask> for MaskArg {
    fn from(m: Mask) -> MaskArg {
        match m {
            Mask::NoMask => MaskArg::NoMask,
            Mask::Array(m) => MaskArg::Like(m.into()),
        }
    }
}
impl From<&Mask> for MaskArg {
    fn from(m: &Mask) -> MaskArg {
        m.clone().into()
    }
}
impl From<MaArg> for MaskArg {
    fn from(m: MaArg) -> MaskArg {
        MaskArg::Like(m)
    }
}
impl From<MaskedArray> for MaskArg {
    fn from(m: MaskedArray) -> MaskArg {
        MaskArg::Like(m.into())
    }
}
impl From<&MaskedArray> for MaskArg {
    fn from(m: &MaskedArray) -> MaskArg {
        MaskArg::Like(m.into())
    }
}
/// In the constructor and in [`mask_or`] the constant stands for its data, which is false. Only
/// [`MaskedArray::set_mask`] takes it as a request to mask everything.
impl From<MaskedConstant> for MaskArg {
    fn from(m: MaskedConstant) -> MaskArg {
        MaskArg::Like(m.into())
    }
}
impl From<MaskedValue> for MaskArg {
    fn from(m: MaskedValue) -> MaskArg {
        MaskArg::Like(m.into())
    }
}
impl<T: IntoArray> From<T> for MaskArg {
    fn from(m: T) -> MaskArg {
        let truth = |a: &NdArray| {
            (a.ndim() == 0 && a.dtype().num().is_bool()).then(|| a.item::<bool>().ok()).flatten()
        };
        match m.into_nested() {
            Nested::Values(a) if truth(&a).is_some() => MaskArg::All(truth(&a) == Some(true)),
            // `np.ma.nomask` is NumPy's scalar `False`.
            Nested::Scalars(a) if truth(&a) == Some(false) => MaskArg::NoMask,
            m => MaskArg::Like(MaArg::Nested(m)),
        }
    }
}

/// The dtype of masks: `bool` (`np.ma.MaskType`, `np.ma.bool_`).
pub const MASK_TYPE: DType = DType::BOOL;

/// `np.ma.harden_mask(a)`, see [`MaskedArray::harden_mask`].
pub fn harden_mask(a: &mut MaskedArray) -> &mut MaskedArray {
    a.harden_mask()
}

/// `np.ma.soften_mask(a)`, see [`MaskedArray::soften_mask`].
pub fn soften_mask(a: &mut MaskedArray) -> &mut MaskedArray {
    a.soften_mask()
}

/// Does the dtype have fields (`dtype.names is not None`)?
pub(crate) fn is_structured(dtype: &DType) -> bool {
    dtype.names().is_some()
}

/// Names of the fields; none for other dtypes.
pub(crate) fn field_names(dtype: &DType) -> Vec<String> {
    dtype.names().map_or_else(Vec::new, |names| names.map(str::to_owned).collect())
}

/// The same dtype with `primitive` in place of every element of a field or subarray
/// (`_replace_dtype_fields`). The fields lie next to each other.
pub fn replace_dtype_fields(dtype: &DType, primitive: &DType) -> Result<DType> {
    let new = if is_structured(dtype) {
        let mut fields = StructBuilder::new(false);
        for field in dtype.fields().unwrap_or_default() {
            let dtype = replace_dtype_fields(&field.dtype, primitive)?;
            fields.push(&field.name, field.title.clone(), dtype)?;
        }
        fields.finish()?
    } else if let Some((base, shape)) = dtype.subarray_parts() {
        DType::subarray(replace_dtype_fields(base, primitive)?, shape)?
    } else {
        primitive.clone()
    };
    Ok(if new == *dtype { dtype.clone() } else { new })
}

/// The dtype of the mask for data of the given dtype: `bool`, or the same fields and
/// subarrays made of `bool`.
///
/// ```
/// use rustynumpy_core::DType;
/// use rustynumpy_ma::masks::make_mask_descr;
/// assert_eq!(make_mask_descr(&DType::F32)?, DType::BOOL);
/// assert_eq!(make_mask_descr(&"f4, i8".parse()?)?, "?, ?".parse()?);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn make_mask_descr(ndtype: &DType) -> Result<DType> {
    if ndtype.num() != TypeNum::Void && !is_structured(ndtype) {
        return Ok(DType::BOOL);
    }
    replace_dtype_fields(ndtype, &DType::BOOL)
}

/// The mask of `a`: `nomask` for everything but masked arrays. It shares its memory with that
/// of `a`.
pub fn getmask(a: impl Into<MaArg>) -> Mask {
    a.into().mask()
}

/// The mask of `arr` as an array: all false if it has none.
pub fn getmaskarray(arr: impl Into<MaArg>) -> Result<NdArray> {
    match arr.into() {
        MaArg::Array(a) => a.mask().to_array(&a),
        MaArg::Masked => Ok(NdArray::from_elem(true)),
        MaArg::Nested(Nested::Array(a) | Nested::Scalars(a)) => none_like(&a),
        // Lists have a shape, but no dtype.
        list => make_mask_none(Dims::from_slice(list.to_ndarray()?.shape())),
    }
}

/// Is `m` a standard mask: an array of `bool`, or `nomask`? The elements do not matter. Lists,
/// numbers and structured masks are none.
pub fn is_mask(m: impl Into<MaskArg>) -> bool {
    match m.into() {
        MaskArg::NoMask => true,
        MaskArg::All(_) => false,
        MaskArg::Like(m) => m.array_dtype().is_some_and(|d| d.num().is_bool()),
    }
}

/// Does `x` have masked elements? False for everything that is no masked array.
pub fn is_masked(x: impl Into<MaArg>) -> Result<bool> {
    getmask(x).any()
}

/// Options of [`make_mask_with`].
#[derive(Clone, Debug)]
pub struct MakeMaskOpts {
    /// Always copy, instead of only if a conversion is needed.
    pub copy: bool,
    /// Return `nomask` if no element is true.
    pub shrink: bool,
    /// Dtype of the data, of which the mask gets the [`make_mask_descr`].
    pub dtype: DType,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MakeMaskOpts {
    fn default() -> Self {
        MakeMaskOpts { copy: false, shrink: true, dtype: DType::BOOL, __more: () }
    }
}

/// Convert numbers to a mask: zeros are false, everything else is true. Without anything true
/// the result is `nomask`.
///
/// ```
/// use rustynumpy_ma::masks::make_mask;
/// let m = make_mask([1, 0, -3])?;
/// assert_eq!(m.as_array().unwrap().to_vec::<bool>()?, [true, false, true]);
/// assert!(make_mask([0, 0])?.is_nomask());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn make_mask(m: impl Into<MaskArg>) -> Result<Mask> {
    make_mask_with(m, &MakeMaskOpts::default())
}

/// `np.ma.make_mask(m, copy, shrink, dtype)`. Masked elements of `m` count as true. An array with
/// fields gives a mask of trues if `dtype` has none.
pub fn make_mask_with(m: impl Into<MaskArg>, opts: &MakeMaskOpts) -> Result<Mask> {
    let m = match m.into() {
        MaskArg::NoMask => return Ok(Mask::NoMask),
        MaskArg::All(value) => MaArg::from(value),
        // The truth value of `None`.
        m if m.is_none() => false.into(),
        MaskArg::Like(m) => m,
    };
    let dtype = make_mask_descr(&opts.dtype)?;
    if dtype.num().is_bool() && m.array_dtype().is_some_and(|d| d.has_fields()) {
        return Ok(Mask::Array(create::ones(m.to_ndarray()?.shape(), DType::BOOL)?));
    }
    let copy = opts.copy.then_some(true);
    let array_opts = ArrayOpts { dtype: Some(dtype), copy, ..Default::default() };
    let result = create::array_with(filled(m, true)?, &array_opts)?;
    if opts.shrink { Mask::Array(result).shrunk() } else { Ok(Mask::Array(result)) }
}

/// Options of [`make_mask_none_with`].
#[derive(Clone, Debug, Default)]
pub struct MakeMaskNoneOpts {
    /// Dtype of the data, of which the mask gets the [`make_mask_descr`].
    pub dtype: Option<DType>,
    #[doc(hidden)]
    pub __more: (),
}

/// A mask of the given shape with nothing masked: an array of `false`.
pub fn make_mask_none(newshape: impl IntoShape) -> Result<NdArray> {
    create::zeros(newshape, DType::BOOL)
}

/// `np.ma.make_mask_none(newshape, dtype)`
pub fn make_mask_none_with(newshape: impl IntoShape, opts: &MakeMaskNoneOpts) -> Result<NdArray> {
    match &opts.dtype {
        None => make_mask_none(newshape),
        Some(dtype) => create::zeros(newshape, make_mask_descr(dtype)?),
    }
}

/// A mask for `a` with nothing masked.
pub(crate) fn none_like(a: &NdArray) -> Result<NdArray> {
    create::zeros(Dims::from_slice(a.shape()), make_mask_descr(a.dtype())?)
}

/// Options of [`mask_or_with`].
#[derive(Clone, Debug)]
pub struct MaskOrOpts {
    /// Copy a mask that is returned because the other one is `nomask`.
    pub copy: bool,
    /// Return `nomask` if nothing is masked.
    pub shrink: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaskOrOpts {
    fn default() -> Self {
        MaskOrOpts { copy: false, shrink: true, __more: () }
    }
}

/// What is masked in one mask or the other. If one of them is `nomask`, the result is the other
/// one and shares its memory.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_ma::masks::mask_or;
/// let (a, b) = (NdArray::from([true, false]), NdArray::from([false, false]));
/// let both = mask_or(&a, &b)?;
/// assert_eq!(both.as_array().unwrap().to_vec::<bool>()?, [true, false]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn mask_or(m1: impl Into<MaskArg>, m2: impl Into<MaskArg>) -> Result<Mask> {
    mask_or_with(m1, m2, &MaskOrOpts::default())
}

/// `np.ma.mask_or(m1, m2, copy, shrink)`. Fails with a `ValueError` if the masks have different
/// dtypes.
pub fn mask_or_with(
    m1: impl Into<MaskArg>,
    m2: impl Into<MaskArg>,
    opts: &MaskOrOpts,
) -> Result<Mask> {
    let (m1, m2) = (m1.into(), m2.into());
    let MaskOrOpts { copy, shrink, .. } = *opts;
    let one = |m: MaskArg| {
        let dtype = m.dtype().unwrap_or(DType::BOOL);
        make_mask_with(m, &MakeMaskOpts { copy, shrink, dtype, ..Default::default() })
    };
    let is_none = |m: &MaskArg| matches!(m, MaskArg::NoMask | MaskArg::All(false));
    if is_none(&m1) {
        return one(m2);
    }
    if is_none(&m2) {
        return one(m1);
    }
    if let (Some(a), Some(b)) = (m1.as_plain(), m2.as_plain())
        && a.dtype().num().is_bool()
        && same_elements(a, b)
    {
        let mask = Mask::Array(a.clone());
        return if shrink { mask.shrunk() } else { Ok(mask) };
    }
    let (dtype1, dtype2) = (m1.dtype(), m2.dtype());
    // `None` is equal to the default dtype.
    let known = |d: &Option<DType>| d.clone().unwrap_or(DType::F64);
    if known(&dtype1) != known(&dtype2) {
        let text = |d: Option<DType>| d.map_or_else(|| "None".to_owned(), |d| d.to_string());
        bail!(Value, "Incompatible dtypes '{}'<>'{}'", text(dtype1), text(dtype2));
    }
    let Some(dtype) = dtype1 else {
        bail!(Attribute, "'NoneType' object has no attribute 'names'");
    };
    if is_structured(&dtype) {
        let (m1, m2) = (m1.to_ndarray()?, m2.to_ndarray()?);
        let new = create::empty(broadcast(&[m1.shape(), m2.shape()])?, dtype)?;
        or_fields(&m1, &m2, &new)?;
        return Ok(Mask::Array(new));
    }
    let opts = MakeMaskOpts { copy, shrink, ..Default::default() };
    // What is masked in a mask counts as true.
    let truth = |m: &MaskArg| match m {
        MaskArg::Like(m) => filled(m, true),
        m => m.to_ndarray(),
    };
    make_mask_with(umath::logical_or(truth(&m1)?, truth(&m2)?)?, &opts)
}

/// `out = m1 | m2` for each field (`_recursive_mask_or`).
fn or_fields(m1: &NdArray, m2: &NdArray, out: &NdArray) -> Result<()> {
    for name in field_names(m1.dtype()) {
        let current = m1.field_view(&name)?;
        let (other, out) = (m2.field_view(&name)?, out.field_view(&name)?);
        if is_structured(current.dtype()) {
            or_fields(&current, &other, &out)?;
        } else {
            ufuncs::LOGICAL_OR.call_into([current.into(), other.into()], &out)?;
        }
    }
    Ok(())
}

/// `a |= b` for each field of `a`, also those inside of others (`_recursive_or`).
pub(crate) fn or_fields_into(a: &NdArray, b: &NdArray) -> Result<()> {
    for name in field_names(a.dtype()) {
        let (a, b) = (a.field_view(&name)?, b.field_view(&name)?);
        if is_structured(a.dtype()) {
            or_fields_into(&a, &b)?;
        } else {
            or_into(&a, &b)?;
        }
    }
    Ok(())
}

/// `a |= b`
pub(crate) fn or_into(a: &NdArray, b: &NdArray) -> Result<()> {
    ufuncs::BITWISE_OR.call_into([a.into(), b.into()], a)
}

/// Are both handles to the same elements in the same order?
fn same_elements(a: &NdArray, b: &NdArray) -> bool {
    a.data_ptr() == b.data_ptr()
        && a.shape() == b.shape()
        && a.strides() == b.strides()
        && a.dtype() == b.dtype()
        && a.storage().ptr_eq(b.storage())
}

impl MaskArg {
    /// The dtype attribute, which only arrays have.
    fn dtype(&self) -> Option<DType> {
        match self {
            MaskArg::NoMask => Some(DType::BOOL),
            MaskArg::All(_) => None,
            MaskArg::Like(m) => m.array_dtype(),
        }
    }

    fn as_plain(&self) -> Option<&NdArray> {
        match self {
            MaskArg::Like(MaArg::Nested(Nested::Array(a))) => Some(a),
            _ => None,
        }
    }

    /// `np.asarray(mask)`
    pub(crate) fn to_ndarray(&self) -> Result<NdArray> {
        match self {
            MaskArg::Like(m) => m.to_ndarray(),
            mask => Ok(NdArray::from_elem(matches!(mask, MaskArg::All(true)))),
        }
    }

    /// `np.array(mask, ...)`
    pub(crate) fn to_ndarray_with(&self, opts: &ArrayOpts) -> Result<NdArray> {
        match self {
            MaskArg::Like(m) => m.to_ndarray_with(opts),
            mask => create::array_with(matches!(mask, MaskArg::All(true)), opts),
        }
    }

    /// The value to assign to elements of the given dtype.
    /// Is this Python's `None`?
    pub(crate) fn is_none(&self) -> bool {
        matches!(self, MaskArg::Like(m) if m.is_none())
    }

    pub(crate) fn to_nested(&self, dtype: &DType) -> Result<Nested> {
        match self {
            MaskArg::Like(m) => m.to_nested(dtype),
            mask => Ok(matches!(mask, MaskArg::All(true)).into_nested()),
        }
    }
}

/// A flat array of the truth values in `mask`, where every field counts on its own: first those
/// of the first field, then those of the next one.
///
/// ```
/// use rustynumpy_core::create::{ArrayOpts, array_with};
/// use rustynumpy_ma::masks::flatten_mask;
/// let opts = ArrayOpts { dtype: Some("?, ?".parse()?), ..Default::default() };
/// let mask = array_with([(false, false), (false, true)], &opts)?;
/// assert_eq!(flatten_mask(&mask)?.to_vec::<bool>()?, [false, false, false, true]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn flatten_mask(mask: impl Into<MaskArg>) -> Result<NdArray> {
    fn leaves(mask: &NdArray, out: &mut Vec<NdArray>) -> Result<()> {
        if is_structured(mask.dtype()) {
            for name in field_names(mask.dtype()) {
                leaves(&mask.field_view(&name)?, out)?;
            }
        } else {
            out.push(mask.ravel()?.astype(DType::BOOL)?);
        }
        Ok(())
    }
    let mut parts = Vec::new();
    leaves(&mask.into().to_ndarray()?, &mut parts)?;
    if parts.is_empty() {
        return make_mask_none(0);
    }
    create::concatenate(&parts, 0)
}

/// The dtypes of the elements that a record becomes when it is flattened. Records in a field with a
/// shape stay as they are.
fn flat_items(dtype: &DType, in_subarray: bool, out: &mut Vec<DType>) {
    if let Some((base, shape)) = dtype.subarray_parts() {
        if shape.iter().all(|&n| n > 0) {
            flat_items(base, true, out);
        }
        return;
    }
    match dtype.fields() {
        Some(fields) if !in_subarray => {
            fields.iter().for_each(|field| flat_items(&field.dtype, false, out));
        }
        _ => out.push(dtype.clone()),
    }
}

/// Can an element with this dtype become one truth value?
fn is_single(dtype: &DType) -> bool {
    match dtype.fields() {
        Some([field]) => is_single(&field.dtype),
        Some(_) => false,
        None => true,
    }
}

/// Which records of a structured mask are masked in every field (`recordmask`).
pub(crate) fn all_fields(mask: &NdArray) -> Result<NdArray> {
    fn and_fields(mask: &NdArray, ndim: usize, out: &NdArray) -> Result<()> {
        for name in field_names(mask.dtype()) {
            let field = mask.field_view(&name)?;
            if is_structured(field.dtype()) {
                // The axes of a subarray of records count as more fields.
                let inner = create::ones(Dims::from_slice(field.shape()), DType::BOOL)?;
                and_fields(&field, field.ndim(), &inner)?;
                and_extra_axes(&inner, ndim, out)?;
            } else {
                and_extra_axes(&field, ndim, out)?;
            }
        }
        Ok(())
    }
    fn and_extra_axes(field: &NdArray, ndim: usize, out: &NdArray) -> Result<()> {
        let axes: Vec<isize> = (ndim as isize..field.ndim() as isize).collect();
        let all = if axes.is_empty() { field.clone() } else { field.all(axes)? };
        ufuncs::LOGICAL_AND.call_into([out.into(), all.into()], out)
    }
    // NumPy builds a list of the flattened records, which has a shape of its own for arrays
    // without dimensions or elements.
    match *mask.shape() {
        [0] => return Ok(NdArray::from_elem(true)),
        _ if mask.size() == 0 => {
            let (_, outer) = mask.shape().split_last().expect("no elements, so there are axes");
            return create::ones(Dims::from_slice(outer), DType::BOOL);
        }
        _ => {}
    }
    let mut items = Vec::new();
    flat_items(mask.dtype(), false, &mut items);
    if let Some(record) = items.iter().find(|dtype| !is_single(dtype)) {
        let to = DType::BOOL;
        if items.iter().any(|dtype| dtype != record) {
            bail!(Type, "Cannot cast array data from {record:?} to {to:?}.");
        }
        bail!(
            Type,
            "Iterator operand 1 dtype could not be cast from {record:?} to {to:?} according to \
             the rule 'unsafe'"
        );
    }
    let shape = if mask.ndim() == 0 { Dims::from_slice(&[1]) } else { mask.shape().into() };
    let out = create::ones(&shape, DType::BOOL)?;
    let mask = mask.reshape(&shape)?;
    and_fields(&mask, mask.ndim(), &out)?;
    Ok(out)
}

/// `dst.flat = values`: the values in C order, from the start again if there are too few.
/// Nothing changes if there are none.
pub(crate) fn assign_flat(dst: &NdArray, values: &NdArray) -> Result<()> {
    dst.require_writeable("array")?;
    if values.size() == 0 || dst.size() == 0 {
        return Ok(());
    }
    if values.size() == 1 {
        return dst.assign(&values.reshape(())?);
    }
    dst.assign(&create::resize(values, &Dims::from_slice(dst.shape()))?)
}

/// `[tuple([m] * n) for m in mask]` as an array of a mask dtype with `n` fields: every truth
/// value stands for all fields of a record.
pub(crate) fn repeat_for_fields(mask: Nested, dtype: &DType) -> Result<NdArray> {
    let n = dtype.names().map_or(0, |names| names.len());
    let row = |m: Nested| Nested::Tuple(vec![m; n]);
    let rows = match mask {
        Nested::List(items) | Nested::Tuple(items) => items.into_iter().map(row).collect(),
        Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) if a.ndim() > 0 => {
            (0..a.shape()[0]).map(|i| Ok(row(Nested::Array(a.i(i)?)))).collect::<Result<_>>()?
        }
        Nested::Values(a) => return Err(err!(Type, "'{}' object is not iterable", type_name(&a))),
        Nested::Int(_) => bail!(Type, "'int' object is not iterable"),
        Nested::Array(_) | Nested::Scalars(_) => bail!(Type, "iteration over a 0-d array"),
    };
    let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
    create::array_with(Nested::List(rows), &opts)
}

/// Name of the Python type that elements from Rust values have.
pub(crate) fn type_name(a: &NdArray) -> &'static str {
    match a.dtype().kind() {
        'b' => "bool",
        'f' => "float",
        'c' => "complex",
        'S' => "bytes",
        'U' => "str",
        _ => "int",
    }
}

/// Where all elements along `axis` are masked (`_check_mask_axis`): the mask of a reduction.
pub fn check_mask_axis(mask: &Mask, axis: impl Into<Axis>, keepdims: bool) -> Result<Mask> {
    let axis = axis.into();
    mask.map(|m| m.all_with(axis, &AnyOpts { keepdims, ..Default::default() }))
}
