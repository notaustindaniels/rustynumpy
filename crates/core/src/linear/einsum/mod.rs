//! `einsum` and `einsum_path` (`multiarray/einsum.cpp`, `multiarray/einsum_sumprod.c.src`,
//! `_core/einsumfunc.py`).

mod iterate;
mod kernels;
mod pairwise;
mod parse;
mod path;

use smallvec::SmallVec;

use crate::args::{Casting, MAXARGS, Order};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::index::Ellipsis;
use crate::operand::{Operand, WeakScalar};

use path::LETTERS;

/// An axis in subscripts that are given as lists: `...` or the number of a label.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Subscript {
    /// From 0 to 25 for `A` to `Z`, and up to 51 for `a` to `z`.
    Index(i64),
    /// All axes that have no label.
    Ellipsis,
}

impl From<Ellipsis> for Subscript {
    fn from(_: Ellipsis) -> Subscript {
        Subscript::Ellipsis
    }
}
macro_rules! subscript_from {
    ($($t:ty)*) => {$(
        impl From<$t> for Subscript {
            fn from(index: $t) -> Subscript {
                Subscript::Index(index as i64)
            }
        }
    )*};
}
subscript_from!(i32 i64 isize);

/// The labels of all axes of an [`einsum`].
///
/// This is a text like `"ij,jk->ik"`, or lists of numbers: see [`Subscripts::lists`].
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Subscripts {
    Text(String),
    /// Python's `bytes`, which only [`c_einsum`] accepts.
    Bytes(Vec<u8>),
    Lists {
        /// One list per operand.
        inputs: Vec<Vec<Subscript>>,
        output: Option<Vec<Subscript>>,
    },
}

impl Subscripts {
    /// Lists of labels, like `einsum(a, [0, 1], b, [1, 2], [0, 2])` in Python. The labels of the
    /// result are optional, as in a text.
    ///
    /// ```
    /// use rustynumpy_core::create::array;
    /// use rustynumpy_core::linear::einsum::{Subscripts, einsum};
    /// let (a, b) = (array([[1i64, 2], [3, 4]])?, array([10i64, 1])?);
    /// let subscripts = Subscripts::lists([vec![0, 1], vec![1]], None);
    /// assert_eq!(einsum(subscripts, [&a, &b])?.to_vec::<i64>()?, [12, 34]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn lists<S: Into<Subscript>>(
        inputs: impl IntoIterator<Item = Vec<S>>,
        output: Option<Vec<S>>,
    ) -> Subscripts {
        let convert = |list: Vec<S>| list.into_iter().map(Into::into).collect();
        Subscripts::Lists {
            inputs: inputs.into_iter().map(convert).collect(),
            output: output.map(convert),
        }
    }
}

impl From<&str> for Subscripts {
    fn from(text: &str) -> Subscripts {
        Subscripts::Text(text.to_owned())
    }
}
impl From<String> for Subscripts {
    fn from(text: String) -> Subscripts {
        Subscripts::Text(text)
    }
}
impl From<&[u8]> for Subscripts {
    fn from(text: &[u8]) -> Subscripts {
        Subscripts::Bytes(text.to_vec())
    }
}
impl From<&Subscripts> for Subscripts {
    fn from(subscripts: &Subscripts) -> Subscripts {
        subscripts.clone()
    }
}

/// How to split an [`einsum`] with several operands into steps (`optimize=`).
#[derive(Clone, PartialEq, Debug, Default)]
#[non_exhaustive]
pub enum Optimize {
    /// Not at all.
    #[default]
    False,
    /// By an algorithm: `greedy` or `optimal`. Another name is an error if there is anything to
    /// decide.
    Strategy {
        name: String,
        /// Most elements that an intermediate result may have. Without this, as many as the largest
        /// operand or the result.
        memory_limit: Option<WeakScalar>,
    },
    /// These steps: positions of the operands to combine. They are removed from the list of
    /// operands, and the result is appended to it.
    Path(Vec<Vec<isize>>),
}

impl From<bool> for Optimize {
    /// `true` is `greedy`.
    fn from(optimize: bool) -> Optimize {
        if optimize { "greedy".into() } else { Optimize::False }
    }
}
impl From<&str> for Optimize {
    fn from(name: &str) -> Optimize {
        Optimize::Strategy { name: name.to_owned(), memory_limit: None }
    }
}
macro_rules! limited {
    ($($t:ty => $weak:ident),*) => {$(
        /// An algorithm and the most elements that an intermediate result may have.
        impl From<(&str, $t)> for Optimize {
            fn from((name, limit): (&str, $t)) -> Optimize {
                let memory_limit = Some(WeakScalar::$weak(limit.into()));
                Optimize::Strategy { name: name.to_owned(), memory_limit }
            }
        }
    )*};
}
limited!(i32 => Int, i64 => Int, usize => Int, f64 => Float);
impl From<Vec<Vec<isize>>> for Optimize {
    fn from(path: Vec<Vec<isize>>) -> Optimize {
        Optimize::Path(path)
    }
}
impl From<&EinsumPath> for Optimize {
    fn from(path: &EinsumPath) -> Optimize {
        Optimize::Path(path.path.clone())
    }
}
impl From<&Optimize> for Optimize {
    fn from(optimize: &Optimize) -> Optimize {
        optimize.clone()
    }
}

/// Options of [`einsum_with`] and [`c_einsum_with`].
#[derive(Clone, Debug)]
pub struct EinsumOpts {
    /// Array for the result.
    pub out: Option<NdArray>,
    /// Calculate in this dtype instead of the common dtype of the operands (and `out`).
    pub dtype: Option<DType>,
    /// Memory layout of the result.
    pub order: Order,
    /// Which conversions are allowed. By default `safe`, or `same_kind` in steps of [`einsum_with`]
    /// that are left to `matmul` or `multiply`.
    pub casting: Option<Casting>,
    /// Combine the operands step by step. [`c_einsum_with`] never does.
    pub optimize: Optimize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for EinsumOpts {
    fn default() -> Self {
        EinsumOpts {
            out: None,
            dtype: None,
            order: Order::K,
            casting: None,
            optimize: Optimize::False,
            __more: (),
        }
    }
}

type Arrays = SmallVec<[NdArray; 4]>;

fn arrays<O: Into<Operand>>(operands: impl IntoIterator<Item = O>) -> Result<Arrays> {
    operands
        .into_iter()
        .map(|operand| match operand.into() {
            Operand::Array(a) => Ok(a),
            number => number.to_array(),
        })
        .collect()
}

/// Sum of products of the operands over labeled axes: `np.einsum(subscripts, *operands)`.
///
/// Every axis gets a letter. The products of elements are added up over all letters that are not in
/// the output, which is the part after `->`. Without this part, the output has the letters that
/// appear once, in alphabetical order. `...` stands for axes without a letter, which are broadcast.
///
/// If there is a single operand and nothing to add up, the result is a view of it.
///
/// ```
/// use rustynumpy_core::create::array;
/// use rustynumpy_core::linear::einsum::einsum;
/// let a = array([[1i64, 2], [3, 4]])?;
/// let trace = einsum("ii", [&a])?;
/// assert_eq!(trace.item::<i64>()?, 5);
/// let product = einsum("ij,jk->ik", [&a, &a])?;
/// assert_eq!(product.to_vec::<i64>()?, [7, 10, 15, 22]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn einsum<O: Into<Operand>>(
    subscripts: impl Into<Subscripts>,
    operands: impl IntoIterator<Item = O>,
) -> Result<NdArray> {
    c_einsum(subscripts, operands)
}

/// [`einsum`] with options, among them [`EinsumOpts::optimize`]: three and more operands are often
/// combined much faster in several steps.
///
/// ```
/// use rustynumpy_core::linear::einsum::{EinsumOpts, einsum_with};
/// use rustynumpy_core::{DType, NdArray};
/// let a = NdArray::zeros([8, 8], DType::F64)?;
/// let opts = EinsumOpts { optimize: true.into(), ..Default::default() };
/// let product = einsum_with("ij,jk,kl,lm->im", [&a, &a, &a, &a], &opts)?;
/// assert_eq!(product.shape(), [8, 8]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn einsum_with<O: Into<Operand>>(
    subscripts: impl Into<Subscripts>,
    operands: impl IntoIterator<Item = O>,
    opts: &EinsumOpts,
) -> Result<NdArray> {
    let (subscripts, operands) = (subscripts.into(), arrays(operands)?);
    if opts.optimize == Optimize::False {
        return sum_directly(&subscripts, &operands, opts);
    }
    stepwise(&subscripts, operands, opts)
}

#[inline(never)]
fn stepwise(subscripts: &Subscripts, operands: Arrays, opts: &EinsumOpts) -> Result<NdArray> {
    require_arguments(subscripts, &operands)?;
    let plan = path::plan(subscripts, &operands, &opts.optimize, false)?;
    let mut operands = operands.into_vec();
    let last = plan.contractions.len();
    for (i, step) in plan.contractions.iter().enumerate() {
        let mut taken: Arrays =
            step.positions.iter().map(|p| path::pop(&mut operands, *p)).collect::<Result<_>>()?;
        let out = opts.out.as_ref().filter(|_| i + 1 == last);
        let result = if taken.len() == 2 {
            let b = taken.pop().expect("there are two");
            let a = taken.pop().expect("there are two");
            pairwise::contract(&step.equation, a, b, out, opts)?
        } else {
            let opts = EinsumOpts {
                out: out.cloned(),
                dtype: opts.dtype.clone(),
                optimize: Optimize::False,
                ..*opts
            };
            sum_directly(&step.equation[..].into(), &taken, &opts)?
        };
        operands.push(result);
    }
    match &opts.out {
        Some(out) => Ok(out.clone()),
        None => Ok(operands.swap_remove(0)),
    }
}

/// A text counts as an argument.
fn require_arguments(subscripts: &Subscripts, operands: &[NdArray]) -> Result<()> {
    if operands.is_empty() && matches!(subscripts, Subscripts::Lists { .. }) {
        bail!(Value, "No input operands");
    }
    Ok(())
}

/// [`einsum`] in one step: `np.core.multiarray.c_einsum(subscripts, *operands)`.
pub fn c_einsum<O: Into<Operand>>(
    subscripts: impl Into<Subscripts>,
    operands: impl IntoIterator<Item = O>,
) -> Result<NdArray> {
    c_einsum_with(subscripts, operands, &EinsumOpts::default())
}

/// [`c_einsum`] with options.
pub fn c_einsum_with<O: Into<Operand>>(
    subscripts: impl Into<Subscripts>,
    operands: impl IntoIterator<Item = O>,
    opts: &EinsumOpts,
) -> Result<NdArray> {
    sum_directly(&subscripts.into(), &arrays(operands)?, opts)
}

/// The error of `str.encode('ascii')`.
#[cold]
fn not_ascii(text: &str) -> Error {
    let text: Vec<u32> = text.chars().map(u32::from).collect();
    let start = text.iter().position(|c| *c >= 128).unwrap_or(0);
    let length = text[start..].iter().take_while(|c| **c >= 128).count();
    Error::unicode_encode("ascii", &text, start, start + length, "ordinal not in range(128)")
}

fn sum_directly(subscripts: &Subscripts, ops: &[NdArray], opts: &EinsumOpts) -> Result<NdArray> {
    let nop = ops.len();
    let lists = matches!(subscripts, Subscripts::Lists { .. });
    if nop == 0 {
        bail!(
            Value,
            "must {}",
            if lists {
                "provide at least an operand and a subscripts list to einsum"
            } else {
                "specify the einstein sum subscripts string and at least one operand"
            }
        );
    }
    if nop >= MAXARGS {
        bail!(Value, "too many operands");
    }
    let joined;
    let text = match subscripts {
        Subscripts::Text(text) if !text.is_ascii() => return Err(not_ascii(text)),
        Subscripts::Text(text) => text.as_bytes(),
        Subscripts::Bytes(text) => text,
        Subscripts::Lists { inputs, output } => {
            if inputs.len() != nop {
                bail!(
                    Value,
                    "Number of einsum subscripts must be equal to the number of operands."
                );
            }
            joined = parse::text_from_lists(inputs, output.as_deref())?;
            &joined
        }
    };
    let casting = opts.casting.unwrap_or(Casting::Safe);
    casting.reject_same_value()?;

    let mut parsed = parse::parse(text, ops)?;
    let out = opts.out.as_ref();
    if let Some(out) = out
        && out.ndim() != parsed.output.len()
    {
        bail!(
            Value,
            "out parameter does not have the correct number of dimensions, has {} but should have {}",
            out.ndim(),
            parsed.output.len()
        );
    }
    if let ([op], None) = (ops, out)
        && let Some(view) = parse::single_view(op, &parsed.inputs[0], &parsed.output)?
    {
        return Ok(view);
    }
    let ops: Arrays = (ops.iter().zip(&mut parsed.inputs).enumerate())
        .map(|(i, (op, labels))| parse::diagonals(op.clone(), i, labels))
        .collect::<Result<_>>()?;
    let maps = parse::iteration_axes(&parsed)?;
    iterate::sum_of_products(ops, out, &maps, opts.dtype.as_ref(), opts.order, casting)
}

/// The steps that [`einsum_path`] found.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EinsumPath {
    /// Positions of the operands to combine in each step, for [`Optimize::Path`]. In Python the text
    /// `"einsum_path"` comes first.
    pub path: Vec<Vec<isize>>,
    /// A table of the steps with their costs.
    pub report: String,
}

/// The cheapest order to combine the operands of an [`einsum`], found by the `greedy` algorithm:
/// `np.einsum_path(subscripts, *operands)`.
///
/// ```
/// use rustynumpy_core::linear::einsum::einsum_path;
/// use rustynumpy_core::{DType, NdArray};
/// let a = NdArray::zeros([2, 2], DType::F64)?;
/// let b = NdArray::zeros([2, 5], DType::F64)?;
/// let c = NdArray::zeros([5, 2], DType::F64)?;
/// let found = einsum_path("ij,jk,kl->il", [&a, &b, &c])?;
/// assert_eq!(found.path, [[1, 2], [0, 1]]);
/// assert!(found.report.contains("Optimized FLOP count:  5.700e+01"));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn einsum_path<O: Into<Operand>>(
    subscripts: impl Into<Subscripts>,
    operands: impl IntoIterator<Item = O>,
) -> Result<EinsumPath> {
    einsum_path_with(subscripts, operands, true)
}

/// [`einsum_path`] with another algorithm, or the report for a given path.
pub fn einsum_path_with<O: Into<Operand>>(
    subscripts: impl Into<Subscripts>,
    operands: impl IntoIterator<Item = O>,
    optimize: impl Into<Optimize>,
) -> Result<EinsumPath> {
    let (subscripts, operands) = (subscripts.into(), arrays(operands)?);
    require_arguments(&subscripts, &operands)?;
    let plan = path::plan(&subscripts, &operands, &optimize.into(), true)?;
    Ok(EinsumPath { path: plan.path, report: plan.report })
}

/// The text for `order=` where [`einsum_with`] leaves the last step to `matmul` or `multiply`. Its
/// error message differs from that of [`Order::from_str`](std::str::FromStr).
pub fn parse_pairwise_order(text: &str) -> Result<Order> {
    let text = text.to_uppercase();
    match text.parse() {
        Ok(order) => Ok(order),
        Err(_) => {
            bail!(Value, "ValueError: order must be one of 'C', 'F', 'A', or 'K' (got '{text}')")
        }
    }
}
