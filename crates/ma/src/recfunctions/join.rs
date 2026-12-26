//! `join_by`: records of two arrays that have the same key.

use std::str::FromStr;

use rustynumpy_core::dtype::FieldSpec;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::pytext::repr_str;
use rustynumpy_core::{DType, Error, Index, NdArray, Result, bail, create, umath};
use rustynumpy_lib::rec::RecArray;

use super::fields::keep_fields;
use super::stack::{range, with_neighbours};
use super::{
    StructuredArray, fieldspec, fix_defaults, fix_output, has_name, into_records, larger,
    masked_all, names_of, same_name,
};
use crate::array::MaArg;
use crate::functions::{MaSortOpts, concatenate};

/// Which records without a partner [`join_by`] keeps.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum JoinType {
    /// None of them.
    #[default]
    Inner,
    /// Those of both arrays.
    Outer,
    /// Those of the first array.
    LeftOuter,
}

impl FromStr for JoinType {
    type Err = Error;
    fn from_str(name: &str) -> Result<JoinType> {
        Ok(match name {
            "inner" => JoinType::Inner,
            "outer" => JoinType::Outer,
            "leftouter" => JoinType::LeftOuter,
            _ => bail!(
                Value,
                "The 'jointype' argument should be in 'inner', 'outer' or 'leftouter' (got \
                 '{name}' instead)"
            ),
        })
    }
}

/// Options of [`join_by_with`].
#[derive(Clone, Debug)]
pub struct JoinByOpts {
    pub jointype: JoinType,
    /// Added to the names of fields of the first array that the second one has, too.
    pub r1postfix: String,
    /// Added to the names of fields of the second array that the first one has, too.
    pub r2postfix: String,
    /// Values for the elements of some fields that are missing. Others get the default fill value
    /// of their dtype.
    pub defaults: Vec<(String, MaArg)>,
    /// Return a masked array.
    pub usemask: bool,
    /// Return a record array, or masked records.
    pub asrecarray: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for JoinByOpts {
    fn default() -> Self {
        JoinByOpts {
            jointype: JoinType::Inner,
            r1postfix: "1".to_owned(),
            r2postfix: "2".to_owned(),
            defaults: Vec::new(),
            usemask: true,
            asrecarray: false,
            __more: (),
        }
    }
}

/// One record for each pair of records of `r1` and `r2` with the same values in the fields `key`:
/// `join_by(key, r1, r2)`. The result has the fields of both arrays and is sorted by the keys.
///
/// Neither of the arrays should have the same key twice, as in NumPy: the result would not have
/// all pairs then.
///
/// ```
/// use rustynumpy_lib::rec::{FromrecordsOpts, fromrecords_with};
/// use rustynumpy_ma::recfunctions::{JoinByOpts, join_by_with};
/// let names = FromrecordsOpts { names: Some("key, x".into()), ..Default::default() };
/// let a = fromrecords_with([(1i64, 10i64), (2, 20)], &names)?;
/// let b = fromrecords_with([(2i64, 21i64), (3, 31)], &names)?;
/// let opts = JoinByOpts { jointype: "outer".parse()?, ..Default::default() };
/// let both = join_by_with(&["key"], &a, &b, &opts)?.into_masked_array()?;
/// assert_eq!(both.dtype().names().unwrap().collect::<Vec<_>>(), ["key", "x1", "x2"]);
/// assert_eq!(both.filled(-1)?.to_string(), "[(1, 10, -1) (2, 20, 21) (3, -1, 31)]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn join_by<S: AsRef<str>>(
    key: &[S],
    r1: impl Into<StructuredArray>,
    r2: impl Into<StructuredArray>,
) -> Result<StructuredArray> {
    join_by_with(key, r1, r2, &JoinByOpts::default())
}

/// [`join_by`] with a record array as its result.
pub fn rec_join<S: AsRef<str>>(
    key: &[S],
    r1: impl Into<StructuredArray>,
    r2: impl Into<StructuredArray>,
) -> Result<RecArray> {
    rec_join_with(key, r1, r2, &JoinByOpts::default())
}

/// `rec_join(key, r1, r2, jointype, r1postfix, r2postfix, defaults)`: the result is a record array
/// whatever `usemask` and `asrecarray` are.
pub fn rec_join_with<S: AsRef<str>>(
    key: &[S],
    r1: impl Into<StructuredArray>,
    r2: impl Into<StructuredArray>,
    opts: &JoinByOpts,
) -> Result<RecArray> {
    let opts = JoinByOpts { usemask: false, asrecarray: true, ..opts.clone() };
    join_by_with(key, r1, r2, &opts).map(into_records)
}

fn quoted(name: &str) -> String {
    repr_str(&name.chars().map(u32::from).collect::<Vec<_>>())
}

/// `join_by(key, r1, r2, jointype, r1postfix, r2postfix, defaults, usemask, asrecarray)`
pub fn join_by_with<S: AsRef<str>>(
    key: &[S],
    r1: impl Into<StructuredArray>,
    r2: impl Into<StructuredArray>,
    opts: &JoinByOpts,
) -> Result<StructuredArray> {
    let key: Vec<String> = key.iter().map(|name| name.as_ref().to_owned()).collect();
    let (r1, r2) = (r1.into(), r2.into());
    if let Some(name) = key.iter().enumerate().find(|(i, name)| key[i + 1..].contains(name)) {
        bail!(Value, "duplicate join key {}", quoted(name.1));
    }
    for name in &key {
        for (r, which) in [(&r1, "r1"), (&r2, "r2")] {
            if !has_name(r.dtype(), name)? {
                bail!(Value, "{which} does not have key field {}", quoted(name));
            }
        }
    }
    let (r1, r2) = (r1.ravel()?, r2.ravel()?);
    let (names1, names2) = (names_of(r1.dtype())?, names_of(r2.dtype())?);
    let collision = names1.iter().any(|name| names2.contains(name) && !key.contains(name));
    if collision && opts.r1postfix.is_empty() && opts.r2postfix.is_empty() {
        bail!(Value, "r1 and r2 contain common names, r1postfix and r2postfix can't both be empty");
    }

    let keys: Vec<&String> = names1.iter().filter(|name| key.contains(name)).collect();
    let (keys1, keys2) = (keep_fields(&r1, &keys)?, keep_fields(&r2, &keys)?);
    let pairs = Pairs::find([&keys1, &keys2], &key, opts.jointype)?;
    let (s1, s2) =
        (r1.index(&[Index::Array(pairs.first)])?, r2.index(&[Index::Array(pairs.second)])?);

    let dtype = joined_dtype(&keys1, [&r1, &r2], &key, opts)?;
    let common = pairs.common1.max(pairs.common2);
    let mut output = masked_all(common + pairs.rest1 + pairs.rest2, &dtype)?;
    let target = StructuredArray::from(&output);
    for name in &names1 {
        let selected = s1.field(name)?;
        let shared = names2.contains(name) && opts.r2postfix.is_empty() && !key.contains(name);
        let postfix = if shared || !has_name(&dtype, name)? { &opts.r1postfix } else { "" };
        let current = target.field(&format!("{name}{postfix}"))?;
        let n = pairs.common1;
        current.assign(&range(0, n), selected.index(&range(0, n))?)?;
        if opts.jointype != JoinType::Inner {
            let rest = range(common, common + pairs.rest1);
            current.assign(&rest, selected.index(&[Index::from(n as isize..)])?)?;
        }
    }
    for name in &names2 {
        let selected = s2.field(name)?;
        let shared = names1.contains(name) && opts.r1postfix.is_empty() && !key.contains(name);
        let postfix = if shared || !has_name(&dtype, name)? { &opts.r2postfix } else { "" };
        let current = target.field(&format!("{name}{postfix}"))?;
        let n = pairs.common2;
        current.assign(&range(0, n), selected.index(&range(0, n))?)?;
        if opts.jointype == JoinType::Outer && pairs.rest2 > 0 {
            let rest = [Index::from(-(pairs.rest2 as isize)..)];
            current.assign(&rest, selected.index(&[Index::from(n as isize..)])?)?;
        }
    }
    output.sort_with(-1, &MaSortOpts { order: Some(key), ..Default::default() })?;
    fix_defaults(&output, &opts.defaults)?;
    fix_output(output, opts.usemask, opts.asrecarray)
}

/// Which records of both arrays belong together.
struct Pairs {
    /// Positions in the first array: those with a partner, then those without one.
    first: NdArray,
    /// Positions in the second array.
    second: NdArray,
    /// How many records have a partner, and how many are kept nevertheless.
    common1: usize,
    common2: usize,
    rest1: usize,
    rest2: usize,
}

impl Pairs {
    fn find(keys: [&NdArray; 2], key: &[String], jointype: JoinType) -> Result<Pairs> {
        let n = keys[0].size() as i64;
        let all = concatenate(keys, 0)?;
        let opts = MaSortOpts { order: Some(key.to_vec()), ..Default::default() };
        let order = all.argsort_with(-1, &opts)?;
        let sorted = all.index(&[Index::Array(order.clone())])?.into_array()?;
        let part = |index: Index| sorted.index(&[index])?.into_array();
        let equal = part((1..).into())?.rich_compare(part((..-1).into())?, CmpOp::Eq)?.data();
        let paired = with_neighbours(&equal)?;

        let select = |a: &NdArray, flag: NdArray| a.index(&[Index::Array(flag)]);
        let split = |positions: NdArray| -> Result<(NdArray, NdArray)> {
            let first = select(&positions, umath::less(&positions, n)?)?;
            let second = select(&positions, umath::greater_equal(&positions, n)?)?;
            Ok((first, umath::subtract(second, n)?))
        };
        let (first, second) = split(select(&order, paired.clone())?)?;
        let (common1, common2) = (first.size(), second.size());
        let mut out = Pairs { first, second, common1, common2, rest1: 0, rest2: 0 };
        if jointype != JoinType::Inner {
            let (first, second) = split(select(&order, umath::logical_not(&paired)?)?)?;
            out.rest1 = first.size();
            out.first = create::concatenate(&[out.first, first], 0)?;
            if jointype == JoinType::Outer {
                out.rest2 = second.size();
                out.second = create::concatenate(&[out.second, second], 0)?;
            }
        }
        Ok(out)
    }
}

/// The dtype of the result: the keys, the other fields of the first array, those of the second
/// one.
fn joined_dtype(
    keys: &NdArray,
    [r1, r2]: [&StructuredArray; 2],
    key: &[String],
    opts: &JoinByOpts,
) -> Result<DType> {
    // Python compares the names of fields with a title, which are pairs there, with the keys.
    let is_key = |f: &FieldSpec| f.title.is_none() && key.contains(&f.name);
    let mut fields = fieldspec(keys.dtype());
    fields.extend(fieldspec(r1.dtype()).into_iter().filter(|f| !is_key(f)));
    for new in fieldspec(r2.dtype()) {
        let Some(i) = fields.iter().position(|f| same_name(f, &new)) else {
            fields.push(new);
            continue;
        };
        if is_key(&new) {
            fields[i].dtype = larger(&new.dtype, &fields[i].dtype);
            continue;
        }
        if new.title.is_some() {
            bail!(Type, "can only concatenate tuple (not \"str\") to tuple");
        }
        let old = fields[i].dtype.clone();
        fields[i] = FieldSpec::new(format!("{}{}", new.name, opts.r1postfix), old);
        fields.insert(i + 1, FieldSpec::new(new.name + &opts.r2postfix, new.dtype));
    }
    DType::from_list(&fields, false)
}
