//! Joining the elements of several arrays.

use super::*;
use crate::args::{Strings, options::options};
use crate::dtype::dtype_of_fields;
use crate::error::Result;
use crate::files::NamedArrays;
use crate::{Array, ArrayLike, ArrayList, ArrayView, DType, Field, calls};
use rustynumpy_core::format::pyrepr::repr_str;
use rustynumpy_core::{self as engine, Error, ErrorKind};

options! {
    /// Options of [`stack_arrays`]. `()` stands for the defaults.
    StackArrays {
        /// `autoconvert=`: whether fields with the same name may have different dtypes. The
        /// result has the larger one.
        autoconvert: flag;
        /// The values for fields that an array does not have.
        default_values: hidden(Vec<(String, Array)>);
    }
}

impl StackArrays {
    /// `defaults=`: the values for fields that an array does not have, as pairs like
    /// `(("x", -1), ("label", "?"))`.
    pub fn defaults(self, defaults: impl NamedArrays) -> StackArrays {
        StackArrays {
            default_values: owned(&defaults),
            ..self
        }
    }
}

fn owned(arrays: &impl NamedArrays) -> Vec<(String, Array)> {
    let arrays = arrays.arrays().into_iter();
    arrays
        .map(|(name, array)| (name.to_owned(), array.into_view().into_owned()))
        .collect()
}

/// `max(a, b)`: the dtype that the other one can be converted to.
fn larger(a: DType, b: DType) -> engine::Result<DType> {
    let is_smaller = a != b && crate::can_cast(&a, &b, ())?;
    Ok(if is_smaller { b } else { a })
}

/// An array for results, where some fields have other values than the usual ones if they are
/// missing.
fn missing_with(len: usize, dtype: &DType, defaults: &[(String, Array)]) -> engine::Result<Array> {
    let mut output = missing(len, dtype)?;
    for (name, value) in defaults {
        if dtype.names().unwrap_or_default().contains(&&name[..]) {
            output.field_mut(name)?.assign(value)?;
        }
    }
    Ok(output)
}

/// `np.lib.recfunctions.stack_arrays(arrays, defaults, autoconvert)`: the elements of all arrays one
/// after the other, with all the fields that any of them has.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([("A", 1), ("B", 2)], [("name", "U1"), ("n", "i8")])?;
/// let b = np::rec::array([("C", 0.5)], [("name", "U1"), ("x", "f8")])?;
/// let both = rfn::stack_arrays((&a, &b), rfn::StackArrays::new().defaults((("n", 0), ("x", -1.0))))?;
/// assert_eq!(both.field("n")?, [1, 2, 0]);
/// assert_eq!(both.field("x")?, [-1.0, -1.0, 0.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If fields with the same name have different dtypes.
#[track_caller]
pub fn stack_arrays(arrays: impl ArrayList, options: impl Into<StackArrays>) -> Result<Array> {
    Ok(stack(&arrays_of(&arrays), &options.into())?)
}

fn stack(arrays: &[ArrayView<'_>], options: &StackArrays) -> engine::Result<Array> {
    if let [array] = arrays {
        return Ok(array.to_owned());
    }
    let arrays = arrays
        .iter()
        .map(|array| array.ravel())
        .collect::<Result<Vec<_>>>()?;
    let mut fields: Vec<Field> = Vec::new();
    for new in arrays.iter().flat_map(|array| fields_of(&array.dtype())) {
        match fields.iter_mut().find(|field| field.name == new.name) {
            None => fields.push(new),
            Some(field) if options.autoconvert => {
                field.dtype = larger(new.dtype, field.dtype.clone())?;
            }
            Some(field) if field.dtype != new.dtype => {
                return Err(Error::type_(format!(
                    "Incompatible type '{}' <> '{}'",
                    field.dtype, new.dtype
                )));
            }
            Some(_) => {}
        }
    }
    if fields.is_empty() {
        return Err(Error::value("need at least one array to concatenate"));
    }
    if fields.len() == 1 {
        return Ok(crate::concatenate(&arrays, 0)?);
    }

    let len = arrays.iter().map(|array| array.size()).sum();
    let dtype = dtype_of_fields(fields, false)?;
    let mut output = missing_with(len, &dtype, &options.default_values)?;
    let mut start = 0;
    let mut seen: Vec<String> = Vec::new();
    for array in &arrays {
        let stop = start + array.size();
        if is_structured(&array.dtype()) {
            for field in array.dtype().fields() {
                let mut target = output.field_mut(&field.name)?;
                target
                    .slice_mut(start..stop)?
                    .assign(array.field(&field.name)?)?;
                if !seen.contains(&field.name) {
                    seen.push(field.name);
                }
            }
        } else {
            let mut target = output.field_mut(&format!("f{}", seen.len()))?;
            target.slice_mut(start..stop)?.assign(array)?;
        }
        start = stop;
    }
    Ok(output)
}

/// `np.lib.recfunctions.find_duplicates(a, key)`: the elements that are in a structured array more
/// than once, sorted. With a `key`, only this field has to be the same.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, "a"), (2, "b"), (1, "c")], [("id", "i8"), ("name", "U1")])?;
/// assert_eq!(rfn::find_duplicates(&a, ())?.size(), 0);
/// assert_eq!(rfn::find_duplicates(&a, "id")?.field("name")?, ["a", "c"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`find_duplicates_with_index`] also tells where they are.
///
/// # Errors
/// If the array has no fields, or none with this name.
#[track_caller]
pub fn find_duplicates(a: impl ArrayLike, key: impl Into<FindDuplicates>) -> Result<Array> {
    Ok(duplicates(&a.asarray(), &key.into())?.0)
}

/// `np.lib.recfunctions.find_duplicates(a, key, return_index=True)`: like [`find_duplicates`], and
/// the indices of the elements in addition.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, "a"), (2, "b"), (1, "c")], [("id", "i8"), ("name", "U1")])?;
/// let (duplicates, index) = rfn::find_duplicates_with_index(&a, "id")?;
/// assert_eq!(index, [0, 2]);
/// assert_eq!(duplicates, a.get(&index)?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no fields, or none with this name.
#[track_caller]
pub fn find_duplicates_with_index(
    a: impl ArrayLike,
    key: impl Into<FindDuplicates>,
) -> Result<(Array, Array)> {
    Ok(duplicates(&a.asarray(), &key.into())?)
}

options! {
    /// The key of [`find_duplicates`], which is a field like `"id"`, or `()` for all of them.
    FindDuplicates from value(key: &str) {
        /// `key=`: the only field that is compared, which can be inside of another one.
        key: some_into(String);
    }
}

fn duplicates(array: &ArrayView<'_>, options: &FindDuplicates) -> engine::Result<(Array, Array)> {
    let array = array.ravel()?;
    let dtype = structured_dtype(&array)?;
    let mut base = array.clone();
    if let Some(key) = &options.key {
        let parents = get_fieldstructure(&dtype).remove(key);
        let parents = parents.ok_or_else(|| Error::new(ErrorKind::Key, repr_str(key)))?;
        for name in parents.iter().chain([key]) {
            base = base.field(name)?;
        }
    }
    let order = calls::argsort(&base, Some(-1), &().into())?;
    let is_repeated = repeated(&base.get(&order)?)?;
    let index = order.get(&is_repeated)?.into_owned();
    Ok((array.get(&index)?.into_owned(), index))
}

/// Whether the elements of a sorted array are equal to one next to them.
fn repeated(sorted: &ArrayView<'_>) -> engine::Result<Array> {
    let len = sorted.shape()[0];
    let mut flags = vec![false; len];
    if len > 1 {
        let is_equal = sorted.get(1..)?.equal(sorted.get(..len - 1)?);
        for (i, is_equal) in is_equal.to_vec::<bool>()?.into_iter().enumerate() {
            if is_equal {
                flags[i] = true;
                flags[i + 1] = true;
            }
        }
    }
    Ok(Array::of_vec(flags))
}

/// Which elements [`join_by`] returns.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum JoinType {
    /// `"inner"`: those whose key is in both arrays.
    #[default]
    Inner,
    /// `"outer"`: all of them.
    Outer,
    /// `"leftouter"`: those whose key is in the first array.
    LeftOuter,
}

options! {
    /// Options of [`join_by`]. The type of the join can also be given directly.
    JoinBy from value(jointype: JoinType) {
        /// `jointype=`: which elements the result has.
        jointype: value(JoinType) = JoinType::Inner;
        /// `r1postfix=`: what comes after the names of fields of `r1` that `r2` has, too, except
        /// for the key.
        r1postfix: into(String) = "1".to_owned();
        /// `r2postfix=`: the same for `r2`.
        r2postfix: into(String) = "2".to_owned();
        /// The values for fields that are missing.
        default_values: hidden(Vec<(String, Array)>);
    }
}

impl JoinBy {
    /// `defaults=`: the values for fields that are missing, as pairs like
    /// `(("x", -1), ("label", "?"))`.
    pub fn defaults(self, defaults: impl NamedArrays) -> JoinBy {
        JoinBy {
            default_values: owned(&defaults),
            ..self
        }
    }
}

/// `np.lib.recfunctions.join_by(key, r1, r2, jointype, ...)`: puts the elements of two arrays
/// together that have the same key, sorted by the key.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// use np::lib::recfunctions::{JoinBy, JoinType};
/// let prices = np::rec::array([(1, 9.5), (2, 20.0)], [("id", "i8"), ("price", "f8")])?;
/// let stock = np::rec::array([(2, 7), (3, 5)], [("id", "i8"), ("count", "i8")])?;
/// let both = rfn::join_by("id", &prices, &stock, ())?;
/// assert_eq!(both, np::rec::array([(2, 20.0, 7)], both.dtype())?);
///
/// let all = JoinBy::from(JoinType::Outer).defaults((("price", -1.0), ("count", 0)));
/// let all = rfn::join_by("id", &prices, &stock, all)?;
/// assert_eq!(all.field("id")?, [1, 2, 3]);
/// assert_eq!(all.field("count")?, [0, 7, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The key is a field, or a list of fields. There should not be two elements with the same key in
/// one of the arrays: this is not checked, as in NumPy.
///
/// # Errors
/// If an array does not have the key, or fields with the same name cannot be told apart.
#[track_caller]
pub fn join_by(
    key: impl Into<Strings>,
    r1: impl ArrayLike,
    r2: impl ArrayLike,
    options: impl Into<JoinBy>,
) -> Result<Array> {
    Ok(join(
        key.into().as_slice(),
        &r1.asarray().ravel()?,
        &r2.asarray().ravel()?,
        &options.into(),
    )?)
}

/// `np.lib.recfunctions.rec_join(key, r1, r2, ...)`: the same as [`join_by`], since arrays of records
/// are ordinary arrays here.
///
/// ```
/// # use rustynumpy as np;
/// use np::lib::recfunctions as rfn;
/// let a = np::rec::array([(1, 9.5), (2, 20.0)], [("id", "i8"), ("price", "f8")])?;
/// let b = np::rec::array([(2, 7), (3, 5)], [("id", "i8"), ("count", "i8")])?;
/// assert_eq!(rfn::rec_join("id", &a, &b, ())?.field("count")?, [7]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an array does not have the key, or fields with the same name cannot be told apart.
#[track_caller]
pub fn rec_join(
    key: impl Into<Strings>,
    r1: impl ArrayLike,
    r2: impl ArrayLike,
    options: impl Into<JoinBy>,
) -> Result<Array> {
    join_by(key, r1, r2, options)
}

fn join(
    key: &[String],
    r1: &ArrayView<'_>,
    r2: &ArrayView<'_>,
    options: &JoinBy,
) -> engine::Result<Array> {
    let (postfix1, postfix2) = (&options.r1postfix, &options.r2postfix);
    let (fields1, fields2) = (
        structured_dtype(r1)?.fields(),
        structured_dtype(r2)?.fields(),
    );
    let contains = |fields: &[Field], name: &String| fields.iter().any(|field| field.name == *name);
    if let Some((_, name)) = (key.iter().enumerate()).find(|(i, name)| key[i + 1..].contains(name))
    {
        return Err(Error::value(format!(
            "duplicate join key {}",
            repr_str(name)
        )));
    }
    for name in key {
        for (array, fields) in [("r1", &fields1), ("r2", &fields2)] {
            if !contains(fields, name) {
                let name = repr_str(name);
                return Err(Error::value(format!(
                    "{array} does not have key field {name}"
                )));
            }
        }
    }
    let is_common = |field: &&Field| contains(&fields2, &field.name) && !key.contains(&field.name);
    if fields1.iter().filter(is_common).count() > 0 && postfix1.is_empty() && postfix2.is_empty() {
        return Err(Error::value(
            "r1 and r2 contain common names, r1postfix and r2postfix can't both be empty",
        ));
    }

    // Sort the keys of both arrays together, to find those that are in both.
    let keys1: Vec<Field> = fields1
        .iter()
        .filter(|field| key.contains(&field.name))
        .cloned()
        .collect();
    let keep = |array: &ArrayView<'_>| -> engine::Result<Array> {
        let fields = keys1
            .iter()
            .filter_map(|field| array.dtype().field(&field.name))
            .map(|field| named(field.name, field.dtype));
        let mut kept = Array::zeroed(
            &[array.shape()[0] as isize],
            &dtype_of_fields(fields, false)?,
        )?;
        fill_fields(array, &mut kept.elements_mut()?)?;
        Ok(kept)
    };
    let keys = crate::concatenate((keep(r1)?, keep(r2)?), 0)?;
    let by_key: crate::Sort = crate::Sort::new().order(key.to_vec());
    let order = calls::argsort(&keys, Some(-1), &by_key)?;
    let is_in_both = repeated(&keys.get(&order)?)?.to_vec::<bool>()?;
    let len1 = r1.shape()[0];
    let order: Vec<usize> = order
        .to_vec::<i64>()?
        .into_iter()
        .map(|i| i as usize)
        .collect();
    let select = |in_both: bool| {
        let found = order.iter().zip(&is_in_both);
        found
            .filter(move |&(_, &is_in_both)| is_in_both == in_both)
            .map(|(&i, _)| i)
    };
    let (mut index1, mut index2): (Vec<usize>, Vec<usize>) = select(true).partition(|&i| i < len1);
    let (common1, common2) = (index1.len(), index2.len());
    if options.jointype != JoinType::Inner {
        index1.extend(select(false).filter(|&i| i < len1));
    }
    if options.jointype == JoinType::Outer {
        index2.extend(select(false).filter(|&i| i >= len1));
    }
    index2.iter_mut().for_each(|i| *i -= len1);

    // The fields of the result.
    let mut fields = keys1;
    let others = fields1.iter().filter(|field| !key.contains(&field.name));
    fields.extend(others.cloned());
    for field in &fields2 {
        let Some(place) = fields.iter().position(|other| other.name == field.name) else {
            fields.push(field.clone());
            continue;
        };
        let other = fields[place].dtype.clone();
        if key.contains(&field.name) {
            fields[place].dtype = larger(field.dtype.clone(), other)?;
        } else {
            let name = &field.name;
            let both = [
                named(format!("{name}{postfix1}"), other),
                named(format!("{name}{postfix2}"), field.dtype.clone()),
            ];
            fields.splice(place..=place, both);
        }
    }
    let dtype = dtype_of_fields(fields, false)?;
    let common = common1.max(common2);
    let (only1, only2) = (index1.len() - common1, index2.len() - common2);
    let mut output = missing_with(common + only1 + only2, &dtype, &options.default_values)?;
    let names = dtype.names().unwrap_or_default();

    let sides = [
        (r1, index1, common1, common, postfix1, &fields1),
        (r2, index2, common2, common + only1, postfix2, &fields2),
    ];
    for (side, (array, index, in_both, start, postfix, fields)) in sides.into_iter().enumerate() {
        let selected = array.get(&Array::of_sizes(index))?;
        let (other_fields, other_postfix) = match side {
            0 => (&fields2, postfix2),
            _ => (&fields1, postfix1),
        };
        for field in fields {
            let name = &field.name;
            let is_ambiguous =
                contains(other_fields, name) && other_postfix.is_empty() && !key.contains(name);
            let target = match !names.contains(&&name[..]) || is_ambiguous {
                true => format!("{name}{postfix}"),
                false => name.clone(),
            };
            let column = selected.field(name)?;
            let mut target = output.field_mut(&target)?;
            target
                .slice_mut(..in_both)?
                .assign(column.get(..in_both)?)?;
            let rest = column.get(in_both..)?;
            let stop = start + rest.shape()[0];
            target.slice_mut(start..stop)?.assign(rest)?;
        }
    }
    calls::sort(&mut *output.elements_mut()?, -1, &by_key)?;
    Ok(output)
}
