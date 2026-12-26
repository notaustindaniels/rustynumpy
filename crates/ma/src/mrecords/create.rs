//! `fromarrays`, `fromrecords` and `addfield`.

use rustynumpy_core::create::{self, ArrayOpts, Nested};
use rustynumpy_core::dtype::StructBuilder;
use rustynumpy_core::{DType, Ellipsis, Index, NdArray, Result, bail};
use rustynumpy_lib::rec::values::python_values;
use rustynumpy_lib::rec::{self, FieldNames, Formats, RecShape};

use super::{MaskedRecords, RESERVED_FIELDS};
use crate::array::{MaArg, filled_default, getdata};
use crate::masks::{Mask, MaskArg, assign_flat, field_names, getmaskarray, make_mask_descr};

macro_rules! options {
    ($(
        $(#[$doc:meta])*
        $name:ident => $base:path { $($(#[$field_doc:meta])* $field:ident: $t:ty,)* }
    )*) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug, Default)]
        pub struct $name {
            /// The dtype. By default it is made of `formats`, `names`, `titles`, `aligned` and
            /// `byteorder`, which have no effect if it is given.
            pub dtype: Option<DType>,
            /// The shape, inferred by default.
            pub shape: Option<RecShape>,
            /// The formats of the fields.
            pub formats: Option<Formats>,
            /// See [`rec::FormatParserOpts::names`].
            pub names: Option<FieldNames>,
            /// See [`rec::FormatParserOpts::titles`].
            pub titles: Option<Vec<String>>,
            /// See [`rec::FormatParserOpts::aligned`].
            pub aligned: bool,
            /// See [`rec::FormatParserOpts::byteorder`].
            pub byteorder: Option<String>,
            /// A record with a value for each field. By default they depend on the dtypes.
            pub fill_value: Option<MaArg>,
            $($(#[$field_doc])* pub $field: $t,)*
            #[doc(hidden)]
            pub __more: (),
        }
        impl $name {
            /// The options that concern the data.
            fn data(&self) -> $base {
                $base {
                    dtype: self.dtype.clone(),
                    shape: self.shape.clone(),
                    formats: self.formats.clone(),
                    names: self.names.clone(),
                    titles: self.titles.clone(),
                    aligned: self.aligned,
                    byteorder: self.byteorder.clone(),
                    ..Default::default()
                }
            }
        }
    )*};
}
options! {
    /// Options of [`fromarrays_with`].
    FromarraysOpts => rec::FromarraysOpts {}
    /// Options of [`fromrecords_with`].
    FromrecordsOpts => rec::FromrecordsOpts {
        /// The mask: a value for each record, or for each field of each record. The mask of
        /// `records` has precedence if they are a masked array.
        mask: MaskArg,
    }
}

/// Records with one field for each array, which bring their masks along:
/// `np.ma.mrecords.fromarrays(arrays)`.
///
/// ```
/// use rustynumpy_ma::MaskedArray;
/// use rustynumpy_ma::mrecords::fromarrays;
/// let r = fromarrays([
///     MaskedArray::with_mask([1i64, 2], [false, true])?,
///     MaskedArray::new([0.5, 1.5])?,
/// ])?;
/// assert_eq!(r.filled((0i64, 0.0))?.to_string(), "[(1, 0.5) (0, 1.5)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromarrays<A: Into<MaArg>>(arrays: impl IntoIterator<Item = A>) -> Result<MaskedRecords> {
    fromarrays_with(arrays, &FromarraysOpts::default())
}

/// `np.ma.mrecords.fromarrays(arrays, dtype, shape, formats, names, titles, aligned, byteorder,
/// fill_value)`
pub fn fromarrays_with<A: Into<MaArg>>(
    arrays: impl IntoIterator<Item = A>,
    opts: &FromarraysOpts,
) -> Result<MaskedRecords> {
    let arrays: Vec<MaArg> = arrays.into_iter().map(Into::into).collect();
    let data = arrays.iter().map(getdata).collect::<Result<Vec<_>>>()?;
    let masks = arrays.iter().map(getmaskarray).collect::<Result<Vec<_>>>()?;
    let out = MaskedRecords::from_ndarray(rec::fromarrays_with(&data, &opts.data())?.into_array())?;
    fill_mask(&out.fieldmask()?, &masks)?;
    if let Some(value) = &opts.fill_value {
        out.set_fill_value(value)?;
    }
    Ok(out)
}

/// `mask.flat = list(zip(*masks))`
fn fill_mask(mask: &NdArray, masks: &[NdArray]) -> Result<()> {
    let names = field_names(mask.dtype());
    let one_by_one = names.len() == masks.len()
        && names.iter().zip(masks).all(|(name, m)| {
            let same = |dtype: &DType| dtype == m.dtype();
            m.ndim() == 1
                && m.shape() == mask.shape()
                && mask.dtype().field(name).is_some_and(|f| same(&f.dtype))
        });
    if one_by_one {
        for (name, m) in names.iter().zip(masks) {
            mask.field_view(name)?.set_i(Ellipsis, m)?;
        }
        return Ok(());
    }
    let masks = masks
        .iter()
        .map(|m| if m.ndim() == 0 { m.reshape(1) } else { Ok(m.clone()) })
        .collect::<Result<Vec<_>>>()?;
    let n = masks.iter().map(|m| m.shape()[0]).min().unwrap_or(0);
    let row = |i: usize| -> Result<Nested> {
        let entries = masks.iter().map(|m| entry(m, i));
        Ok(Nested::Tuple(entries.collect::<Result<_>>()?))
    };
    assign_rows(mask, (0..n).map(row).collect::<Result<_>>()?)
}

/// `a[i]`
fn entry(a: &NdArray, i: usize) -> Result<Nested> {
    let entry = a.basic_view(&[Index::Int(i as isize)])?;
    Ok(if entry.ndim() == 0 { Nested::Scalars(entry) } else { Nested::Array(entry) })
}

/// `mask.flat = rows`
fn assign_rows(mask: &NdArray, rows: Vec<Nested>) -> Result<()> {
    let opts = ArrayOpts { dtype: Some(mask.dtype().clone()), ..Default::default() };
    assign_flat(mask, &create::array_with(Nested::List(rows), &opts)?)
}

/// Records of a list of tuples or of a structured array, whose mask is used if it has one:
/// `np.ma.mrecords.fromrecords(records)`.
///
/// ```
/// use rustynumpy_ma::mrecords::{FromrecordsOpts, fromrecords_with};
/// let opts = FromrecordsOpts {
///     names: Some("a, b".into()),
///     mask: rustynumpy_core::create::array([true, false])?.into(),
///     ..Default::default()
/// };
/// let r = fromrecords_with([(1i64, 0.5), (2, 1.5)], &opts)?;
/// assert_eq!(r.attr("a")?.into_array()?.filled(0)?.to_vec::<i64>()?, [0, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn fromrecords(records: impl Into<MaArg>) -> Result<MaskedRecords> {
    fromrecords_with(records, &FromrecordsOpts::default())
}

/// `np.ma.mrecords.fromrecords(records, dtype, shape, formats, names, titles, aligned, byteorder,
/// fill_value, mask)`
pub fn fromrecords_with(
    records: impl Into<MaArg>,
    opts: &FromrecordsOpts,
) -> Result<MaskedRecords> {
    let records = records.into();
    let own_mask = records.as_masked_array().map(|a| a.mask().clone());
    let mut data_opts = opts.data();
    let mut of_array = |a: &NdArray| {
        data_opts.dtype.get_or_insert_with(|| a.dtype().clone());
        python_values(a)
    };
    let values = match &records {
        MaArg::Masked | MaArg::Array(_) => of_array(&filled_default(&records)?)?,
        MaArg::Nested(Nested::Array(a)) => of_array(a)?,
        records => records.to_nested(&DType::OBJECT)?,
    };
    let data = rec::fromrecords_with(values, &data_opts)?;
    let mut out = MaskedRecords::from_ndarray(data.into_array())?;
    if let Some(value) = &opts.fill_value {
        out.set_fill_value(value)?;
    }
    let target = out.fieldmask()?;
    if !matches!(opts.mask, MaskArg::NoMask) {
        let mask = opts.mask.to_ndarray()?;
        if !mask.dtype().is_empty() {
            assign_flat(&target, &mask.astype(target.dtype())?)?;
        } else if mask.ndim() == 2 {
            let row = |i| -> Result<Nested> {
                let row = mask.basic_view(&[Index::Int(i as isize)])?;
                let entries = (0..mask.shape()[1]).map(|j| entry(&row, j));
                Ok(Nested::Tuple(entries.collect::<Result<_>>()?))
            };
            assign_rows(&target, (0..mask.shape()[0]).map(row).collect::<Result<_>>()?)?;
        } else {
            out.set_mask(mask)?;
        }
    }
    match own_mask {
        None => {}
        Some(Mask::NoMask) => target.set_i(.., false)?,
        Some(Mask::Array(mask)) => target.set_i(.., mask)?,
    }
    Ok(out)
}

/// The records with one more field, whose values can be a masked array:
/// `np.ma.mrecords.addfield(records, newfield, newfieldname)`. Without a name it is called `f`
/// and its position. The fill value is lost.
///
/// Padding between the fields becomes fields of its own, and titles are an error, as in NumPy.
///
/// ```
/// use rustynumpy_ma::MASKED;
/// use rustynumpy_ma::mrecords::{addfield, fromrecords};
/// let r = fromrecords([(1i64, 0.5), (2, 1.5)])?;
/// let r = addfield(&r, ["x", "y"], Some("text"))?;
/// assert_eq!(r.records().to_string(), "[(1, 0.5, 'x') (2, 1.5, 'y')]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn addfield(
    mrecord: &MaskedRecords,
    newfield: impl Into<MaArg>,
    newfieldname: Option<&str>,
) -> Result<MaskedRecords> {
    let (data, mask) = (mrecord.records(), mrecord.fieldmask()?);
    let default_name = format!("f{}", data.dtype().len());
    let name = newfieldname.filter(|name| !RESERVED_FIELDS.contains(name)).unwrap_or(&default_name);
    let newfield = crate::array::array(newfield)?;

    let mut dtype = StructBuilder::new(false);
    for f in data.dtype().descr()? {
        dtype.push(&f.name, f.title, f.descr.to_dtype()?)?;
    }
    dtype.push(name, None, newfield.dtype().clone())?;
    let dtype = dtype.finish()?;
    let new = MaskedRecords::new(data.shape(), &dtype)?;
    let fields = data.dtype().fields().unwrap_or_default();
    if fields.iter().any(|f| f.title.is_some()) {
        bail!(Type, "getfield() takes at most 2 arguments (3 given)");
    }
    for f in fields {
        let offset = f.offset as isize;
        new.data().setfield(&data.getfield(&f.dtype, offset)?, &f.dtype, offset)?;
    }
    let Some(last) = dtype.field(name) else {
        // Only an empty name, which has become another one.
        bail!(Key, "{name}");
    };
    new.data().setfield(newfield.data(), &last.dtype, last.offset as isize)?;

    // NumPy copies the masks by their position in memory, which is right only if every field has
    // a single value and there is no padding.
    let new_mask = create::zeros(data.shape(), make_mask_descr(&dtype)?)?;
    for name in field_names(mask.dtype()) {
        new_mask.field_view(&name)?.set_i(Ellipsis, mask.field_view(&name)?)?;
    }
    // A new field with fields of its own is an error.
    new_mask.field_view(name)?.set_i(Ellipsis, getmaskarray(&newfield)?.astype(DType::BOOL)?)?;
    let mut new = MaskedRecords::from_ndarray(new.data().clone())?;
    new.set_raw_mask(new_mask);
    Ok(new)
}
