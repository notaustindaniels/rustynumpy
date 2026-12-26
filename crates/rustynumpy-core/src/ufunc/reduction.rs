//! What `reduce`, `accumulate` and `reduceat` have in common: which ufuncs have
//! these methods, their `axis` argument, and how they find their loop
//! (`PyUFunc_GenericReduction`, `_parse_axis` and
//! `reducelike_promote_and_resolve` in `ufunc_object.c`).

use super::dispatch::{self, Classes};
use super::operands::{self, Operand, Selection};
use super::{ArrayMethod, Ufunc};
use crate::MAXDIMS;
use crate::dims::normalize_axis;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Casting;
use crate::raw::RawArray;
use smallvec::{SmallVec, smallvec};

/// A method of ufuncs that combines elements of one array.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reduction {
    Reduce,
    Accumulate,
    ReduceAt,
}

impl Reduction {
    pub fn name(self) -> &'static str {
        match self {
            Reduction::Reduce => "reduce",
            Reduction::Accumulate => "accumulate",
            Reduction::ReduceAt => "reduceat",
        }
    }

    /// Fails if a ufunc does not support this. NumPy checks it before it looks at
    /// any argument.
    pub fn check(self, ufunc: &Ufunc) -> Result<()> {
        if ufunc.signature.is_some() {
            return Err(Error::runtime(
                "Reduction not defined on ufunc with signature",
            ));
        }
        let name = self.name();
        if ufunc.nin != 2 {
            return Err(Error::value(format!(
                "{name} only supported for binary functions"
            )));
        }
        if ufunc.nout != 1 {
            return Err(Error::value(format!(
                "{name} only supported for functions returning a single value"
            )));
        }
        Ok(())
    }

    /// The axis for the operations that work along a single one.
    pub(super) fn single_axis(self, axes: ReduceAxes<'_>, ndim: usize) -> Result<usize> {
        let axes = axes.normalize(ndim)?;
        if ndim == 0 {
            return Err(Error::type_(format!("cannot {} on a scalar", self.name())));
        }
        match axes[..] {
            [axis] => Ok(axis),
            _ => Err(Error::value(format!(
                "{} does not allow multiple axes",
                self.name()
            ))),
        }
    }
}

/// The `axis` argument of reductions.
#[derive(Clone, Copy, Debug)]
pub enum ReduceAxes<'a> {
    /// Not given: the first axis, if there is one.
    First,
    /// `axis=None`
    All,
    /// An integer. 0 and -1 are allowed for 0-d arrays.
    One(isize),
    /// A tuple.
    Several(&'a [isize]),
}

impl ReduceAxes<'_> {
    /// The numbers of the axes, which may still be repeated.
    pub fn normalize(self, ndim: usize) -> Result<SmallVec<[usize; 4]>> {
        match self {
            ReduceAxes::First => Ok((0..ndim.min(1)).collect()),
            ReduceAxes::All => Ok((0..ndim).collect()),
            ReduceAxes::One(0 | -1) if ndim == 0 => Ok(SmallVec::new()),
            ReduceAxes::One(axis) => Ok(smallvec![normalize_axis(axis, ndim)?]),
            ReduceAxes::Several(axes) if axes.len() > MAXDIMS => {
                Err(Error::value("too many values for 'axis'"))
            }
            ReduceAxes::Several(axes) => axes
                .iter()
                .map(|&axis| normalize_axis(axis, ndim))
                .collect(),
        }
    }
}

/// Finds the method for a reduction, and the dtypes of its operands: the result
/// so far, the elements, and the result.
///
/// `signature` has the classes that are fixed for the first two of them: that of the
/// `dtype` argument, and usually none. Accumulations need `uniform` dtypes. `name`
/// is for error messages.
pub(super) fn find_loop<'a>(
    ufunc: &'a Ufunc,
    array: &DType,
    out: Option<&DType>,
    signature: [Option<DTypeClass>; 2],
    uniform: bool,
    casting: Casting,
    name: &str,
) -> Result<(&'a ArrayMethod, [DType; 3])> {
    let class = match (signature[0], out) {
        (None, None) => wider_class(ufunc, array),
        (class, _) => class,
    };
    if let Some(method) = known_loop(ufunc, array, out, [class, signature[1]]) {
        return Ok((method, [array.clone(), array.clone(), array.clone()]));
    }
    let open = |dtype: Option<&DType>| {
        dtype.map_or(Operand::Open, |dtype| {
            Operand::Type(dtype.clone(), DTypeClass::Num(dtype.num()))
        })
    };
    let mut operands = [open(out), open(Some(array)), open(out)];
    let mut signature: Classes = smallvec![class, signature[1], class];
    let method = {
        let types = [0, 1, 2].map(|i| operands[i].op_type());
        dispatch::find_method(ufunc, &types, &mut signature, true)?
    };
    // Type resolvers expect that the first operand exists.
    operands[0] = open(Some(out.unwrap_or(array)));
    let Selection { method, dtypes, .. } =
        operands::resolve(ufunc, method, &mut operands, &[], casting)?;
    let [first, second, output] = &dtypes[..] else {
        return Err(Error::runtime(format!(
            "{} has the wrong number of dtypes",
            ufunc.name
        )));
    };
    // The first operand is the output. Which one of two equivalent dtypes it has
    // is up to the user.
    let mut dtypes = [first, second, output].map(DType::clone);
    if !dtypes[0].equiv(&dtypes[2]) || (uniform && !dtypes[0].equiv(&dtypes[1])) {
        let [first, second, output] = &dtypes;
        return Err(Error::type_(format!(
            "the resolved dtypes are not compatible with {}.{name}. Resolved ({first:?}, \
             {second:?}, {output:?})",
            ufunc.name
        )));
    }
    dtypes[0] = dtypes[2].clone();
    let types = [0, 1, 2].map(|i| operands[i].op_type());
    operands::validate_casting(ufunc, method, &types, &dtypes, casting)?;
    Ok((method, dtypes))
}

/// [`find_loop`] for the usual case: that an earlier call has found a method which
/// works with the dtype of the array throughout.
fn known_loop<'a>(
    ufunc: &'a Ufunc,
    array: &DType,
    out: Option<&DType>,
    signature: [Option<DTypeClass>; 2],
) -> Option<&'a ArrayMethod> {
    let class = Some(DTypeClass::Num(array.num()));
    let is_same = |dtype: &DType| dtype.ptr_eq(array);
    let follows = |fixed: &Option<DTypeClass>| fixed.is_none() || *fixed == class;
    if !out.is_none_or(is_same) || !signature.iter().all(follows) {
        return None;
    }
    let classes = match (signature[0], out) {
        (None, None) => [None, class, None],
        (None, Some(_)) => [class, class, None],
        (Some(_), _) => [class; 3],
    };
    dispatch::known_method(ufunc, classes.into_iter())
        .filter(|method| !method.defaults.is_empty() && method.defaults.iter().all(is_same))
}

/// Sums and products of small integers are computed with at least the size of a
/// pointer, to avoid overflows.
fn wider_class(ufunc: &Ufunc, array: &DType) -> Option<DTypeClass> {
    if !matches!(&*ufunc.name, "add" | "multiply") {
        return None;
    }
    let num = array.num();
    let num = match num {
        TypeNum::Bool => TypeNum::INTP,
        _ if !num.is_integer() => return None,
        _ if num.itemsize() >= size_of::<isize>() => num,
        _ if num.is_unsigned() => TypeNum::UINTP,
        _ => TypeNum::INTP,
    };
    Some(DTypeClass::Num(num))
}

/// Checks an array for results.
pub(super) fn check_out(out: Option<&RawArray>) -> Result<()> {
    match out {
        Some(out) if !out.is_writeable() => Err(Error::value("output array is read-only")),
        _ => Ok(()),
    }
}
