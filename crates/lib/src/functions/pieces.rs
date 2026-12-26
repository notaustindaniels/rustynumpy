//! `np.piecewise` and `np.select`.

use rustynumpy_core::array::broadcast_arrays;
use rustynumpy_core::create::{
    ArrayOpts, CopytoOpts, FullOpts, IntoArray, Nested, array_with, asanyarray, concatenate,
    copyto_with, full_with, zeros_like,
};
use rustynumpy_core::dtype::result_type;
use rustynumpy_core::index::funcs::Sequence;
use rustynumpy_core::reductions::{AnyOpts, any_with};
use rustynumpy_core::{DType, NdArray, Operand, Result, bail, err, umath};

/// What [`piecewise`] does where a condition is true.
pub enum Piece<'a> {
    /// Set the elements to this value.
    Value(Operand),
    /// Call a function with the elements of `x` as a one-dimensional array, unless there are
    /// none.
    Function(Box<dyn Fn(&NdArray) -> Result<Operand> + 'a>),
}

impl<'a> Piece<'a> {
    pub fn value(v: impl Into<Operand>) -> Piece<'a> {
        Piece::Value(v.into())
    }
    pub fn func<R: Into<Operand>>(f: impl Fn(&NdArray) -> Result<R> + 'a) -> Piece<'a> {
        Piece::Function(Box::new(move |x| f(x).map(Into::into)))
    }
}

/// Are the entries single truth values, so that the list is one condition?
fn is_single_condition(condlist: &Nested, x: &NdArray) -> Result<bool> {
    let entries_are_scalars = match condlist {
        Nested::List(v) | Nested::Tuple(v) => match v.first() {
            None => bail!(Index, "list index out of range"),
            Some(Nested::Scalars(a) | Nested::Values(a)) => a.ndim() == 0,
            Some(Nested::Int(_) | Nested::Tuple(_)) => true,
            Some(_) => false,
        },
        Nested::Int(_) => return Ok(true),
        Nested::Scalars(a) | Nested::Values(a) if a.ndim() == 0 => return Ok(true),
        other => {
            let a = asanyarray(other.clone())?;
            a.i(0)?;
            a.ndim() == 1
        }
    };
    Ok(entries_are_scalars && x.ndim() != 0)
}

/// A number with a dtype is converted before anybody looks at the condition, so that there is a
/// warning if it does not fit, even if it is not needed.
fn as_element(v: &Operand, dtype: &DType) -> Result<Operand> {
    let is_number = dtype.num().is_number() || dtype.num().is_datetime();
    match v {
        Operand::Array(a) if a.ndim() == 0 && a.dtype().num().is_number() && is_number => {
            Ok(a.astype(dtype)?.into())
        }
        // An object array gets the NumPy scalar itself.
        Operand::Array(a) if a.ndim() == 0 && dtype.kind() == 'O' && a.dtype().kind() != 'O' => {
            let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
            Ok(array_with(Nested::Scalars(a.clone()), &opts)?.into())
        }
        v => Ok(v.clone()),
    }
}

/// Evaluate a function that is defined in pieces: `np.piecewise(x, condlist, funclist)`.
///
/// `condlist` has one boolean array for each piece, as a list or stacked along the first axis.
/// Where several are true, the last one counts. One more piece than conditions is for
/// everything else, which is 0 otherwise. The result has the dtype of `x`.
///
/// ```
/// use rustynumpy_core::{create::array, umath};
/// use rustynumpy_lib::functions::{Piece, piecewise};
/// let x = array([-2.0, -1.0, 0.0, 1.0])?;
/// let pieces = [Piece::func(|x| umath::negative(x)), Piece::func(|x| Ok(x.clone()))];
/// let y = piecewise(&x, vec![x.lt(0)?, x.ge(0)?], &pieces)?;
/// assert_eq!(y.to_vec::<f64>()?, [2.0, 1.0, 0.0, 1.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn piecewise(
    x: impl IntoArray,
    condlist: impl IntoArray,
    funclist: &[Piece],
) -> Result<NdArray> {
    let x = asanyarray(x)?;
    let mut condlist = condlist.into_nested();
    if is_single_condition(&condlist, &x)? {
        condlist = Nested::List(vec![condlist]);
    }
    let opts = ArrayOpts { dtype: Some(DType::BOOL), copy: None, ..Default::default() };
    let mut condlist = array_with(condlist, &opts)?;
    let n = condlist.shape()[0];
    if funclist.len() == n + 1 {
        let opts = AnyOpts { keepdims: true, ..Default::default() };
        let otherwise = umath::invert(any_with(&condlist, 0, &opts)?)?;
        condlist = concatenate(&[condlist, otherwise], 0)?;
    } else if funclist.len() != n {
        bail!(Value, "with {n} condition(s), either {n} or {} functions are expected", n + 1);
    }
    let y = zeros_like(&x)?;
    for (i, piece) in funclist.iter().enumerate() {
        let cond = condlist.i(i)?;
        match piece {
            Piece::Value(v) => y.set_i(&cond, as_element(v, y.dtype())?)?,
            Piece::Function(f) => {
                let values = x.i(&cond)?;
                if values.size() > 0 {
                    y.set_i(&cond, f(&values)?)?;
                }
            }
        }
    }
    Ok(y)
}

/// Options of [`select_with`].
#[derive(Clone, Debug)]
pub struct SelectOpts {
    /// Value where no condition is true, 0 unless given.
    pub default: Operand,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for SelectOpts {
    fn default() -> Self {
        SelectOpts { default: 0.into(), __more: () }
    }
}

/// Take every element from the first choice whose condition is true, or 0 if there is none:
/// `np.select(condlist, choicelist)`.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_lib::functions::select;
/// let x = array([0i64, 1, 2, 3])?;
/// let y = select([x.lt(1)?, x.gt(2)?], [&x - 10, &x * 10])?;
/// assert_eq!(y.to_vec::<i64>()?, [-10, 0, 0, 30]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn select(condlist: impl Into<Sequence>, choicelist: impl Into<Sequence>) -> Result<NdArray> {
    select_with(condlist, choicelist, &SelectOpts::default())
}

/// `np.select(condlist, choicelist, default)`
pub fn select_with(
    condlist: impl Into<Sequence>,
    choicelist: impl Into<Sequence>,
    opts: &SelectOpts,
) -> Result<NdArray> {
    let items =
        |list: Sequence| list.items().ok_or_else(|| err!(Type, "iteration over a 0-d array"));
    let (condlist, mut choicelist) = (items(condlist.into())?, items(choicelist.into())?);
    if condlist.len() != choicelist.len() {
        bail!(Value, "list of cases must be same length as list of conditions");
    }
    if condlist.is_empty() {
        bail!(Value, "select with an empty condition list is not possible");
    }
    choicelist.push(opts.default.clone());
    // Plain numbers adapt to the others here, but not when they are copied below.
    let dtype = result_type(&choicelist).map_err(|e| {
        if !e.is_type_error() {
            return e;
        }
        err!(Type, "Choicelist and default value do not have a common dtype: {e}")
    })?;
    let arrays = |list: &[Operand]| -> Result<Vec<NdArray>> {
        broadcast_arrays(&list.iter().map(Operand::to_array).collect::<Result<Vec<_>>>()?)
    };
    let (condlist, choicelist) = (arrays(&condlist)?, arrays(&choicelist)?);
    for (i, cond) in condlist.iter().enumerate() {
        if !cond.dtype().num().is_bool() {
            bail!(Type, "invalid entry {i} in condlist: should be boolean ndarray");
        }
    }
    let shape = if choicelist[0].ndim() == 0 {
        condlist[0].shape().to_vec()
    } else {
        broadcast_arrays(&[&condlist[0], &choicelist[0]])?[0].shape().to_vec()
    };
    let (default, choices) = choicelist.split_last().expect("the default is one of them");
    let out = full_with(shape, default, &FullOpts { dtype: Some(dtype), ..Default::default() })?;
    for (choice, cond) in choices.iter().zip(condlist).rev() {
        copyto_with(&out, choice, &CopytoOpts { where_: Some(cond), ..Default::default() })?;
    }
    Ok(out)
}
