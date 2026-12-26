//! `einsum` and `einsum_path` (`numpy/_core/einsumfunc.py`).

mod pairs;
mod path;
mod subscripts;

use crate::args::{Casting, IntoFloat, Order, options::options};
use crate::error::Result;
use crate::{Array, ArrayList, ArrayView, calls};
use path::Plan;
use rustynumpy_core as engine;

/// In which order [`np::einsum`](einsum) multiplies its operands. For three or more, this can make a
/// huge difference.
///
/// | | |
/// |---|---|
/// | `()` | the default of the function |
/// | `false` | all of them at the same time |
/// | `true`, `"greedy"` | always the pair next that seems best |
/// | `"optimal"` | the best order, after trying all of them |
/// | `("greedy", 1e6)`, `("optimal", 1e6)` | the same, but no intermediate array may be larger |
/// | `&path`, `vec![vec![0, 1], vec![0, 1]]` | these operands, as from [`np::einsum_path`](einsum_path) |
#[derive(Clone, Debug, Default)]
pub struct Optimize(Strategy);

#[derive(Clone, Debug, Default)]
enum Strategy {
    #[default]
    Default,
    AllAtOnce,
    Named {
        name: String,
        memory_limit: Option<i128>,
    },
    Path(Vec<Vec<usize>>),
}

impl From<()> for Optimize {
    fn from((): ()) -> Optimize {
        Optimize::default()
    }
}

impl From<bool> for Optimize {
    fn from(optimize: bool) -> Optimize {
        match optimize {
            true => Optimize::from("greedy"),
            false => Optimize(Strategy::AllAtOnce),
        }
    }
}

impl From<&str> for Optimize {
    fn from(name: &str) -> Optimize {
        Optimize::from((name, ()))
    }
}

impl<L: IntoFloat> From<(&str, L)> for Optimize {
    fn from((name, memory_limit): (&str, L)) -> Optimize {
        Optimize(Strategy::Named {
            name: name.to_owned(),
            memory_limit: memory_limit.into_float().map(|limit| limit as i128),
        })
    }
}

impl From<Vec<Vec<usize>>> for Optimize {
    fn from(path: Vec<Vec<usize>>) -> Optimize {
        Optimize(Strategy::Path(path))
    }
}

impl From<&Vec<Vec<usize>>> for Optimize {
    fn from(path: &Vec<Vec<usize>>) -> Optimize {
        Optimize::from(path.clone())
    }
}

options! {
    /// Options of [`np::einsum`](crate::einsum). `optimize` can also be given directly.
    Einsum from into(optimize: Optimize) {
        /// `optimize=`: in which order to multiply the operands, see [`Optimize`]. By default, that
        /// is all at the same time.
        optimize: into(Optimize) = Optimize::default();
        /// `dtype=`: what to calculate with.
        dtype: dtype;
        /// `order=`: the order of the elements of the result in memory.
        order: value(Order) = Order::K;
        /// `casting=`: how the operands may be converted. The default is `Safe`.
        casting: some(Casting);
    }
}

/// `np.einsum(subscripts, *operands, optimize, dtype, order, casting)`: sums of products, in the
/// notation of Einstein.
///
/// Each letter is an axis. The product is taken over all combinations of indices, and what does not
/// appear after `->` is summed over. Without `->`, the result has the letters that appear once, in
/// alphabetical order. `...` stands for the other axes, which are broadcast.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(6)?.reshape((2, 3))?;
/// let x = np::array([1, 0, 2]);
/// assert_eq!(np::einsum("ij->ji", &a, ())?, a.t()); // transpose
/// assert_eq!(np::einsum("ij->j", &a, ())?, [3, 5, 7]); // sum over the rows
/// assert_eq!(np::einsum("ij,j->i", [&a, &x], ())?, a.matmul(&x)); // product with a vector
/// assert_eq!(np::einsum("ij,kj->ik", [&a, &a], ())?, a.matmul(&a.t())); // product of matrices
/// # Ok::<(), np::Error>(())
/// ```
///
/// A single `np::array` does not need brackets. Several operands are given as an array, a tuple, or a
/// slice. So a list of numbers would be several operands: write `([1, 2],)` for a single one.
///
/// Three or more operands are often multiplied much faster one after the other, with
/// `optimize`:
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ones((20, 20), ())?;
/// let product = np::einsum("ij,jk,kl->il", [&a, &a, &a], true)?;
/// assert_eq!(product.at::<f64>((0, 0))?, 400.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the subscripts are wrong or do not fit the shapes, or the elements cannot be multiplied.
#[track_caller]
pub fn einsum(
    subscripts: &str,
    operands: impl ArrayList,
    options: impl Into<Einsum>,
) -> Result<Array> {
    let options = options.into();
    let mut operands = operands.arguments();
    if matches!(options.optimize.0, Strategy::Default | Strategy::AllAtOnce) {
        return Ok(all_at_once(subscripts, &operands, &options)?.into_owned());
    }
    let plan = Plan::new(subscripts, &operands, &options.optimize)?;
    for step in &plan.steps {
        let taken = step.operands.iter().map(|&i| operands.remove(i));
        let result = pairs::contract(&step.subscripts, &taken.collect::<Vec<_>>(), &options)?;
        operands.push(result);
    }
    let result = operands.pop();
    Ok(result.expect("a plan ends with one array").into_owned())
}

/// `c_einsum`
fn all_at_once<'a>(
    subscripts: &str,
    operands: &[ArrayView<'a>],
    options: &Einsum,
) -> engine::Result<ArrayView<'a>> {
    let dtype = options.dtype.get()?;
    let casting = options.casting.unwrap_or(Casting::Safe).engine();
    calls::einsum(subscripts, operands, dtype, options.order.engine(), casting)
}

/// `np.einsum_path(subscripts, *operands, optimize)`: finds a good order for the calculation of
/// [`einsum`], and describes it.
///
/// The first result has the operands of each step. They are removed from the list of operands, and
/// their product is appended to it. It can be given to `einsum` as `optimize`, which only makes sense
/// if the same shapes are used many times.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ones((10, 10), ())?;
/// let b = np::ones((10, 1000), ())?;
/// let c = np::ones(1000, ())?;
/// let (path, description) = np::einsum_path("ij,jk,k->i", [&a, &b, &c], ())?;
/// assert_eq!(path, [[1, 2], [0, 1]]);
/// println!("{description}");
/// let result = np::einsum("ij,jk,k->i", [&a, &b, &c], &path)?;
/// assert_eq!(result.at::<f64>(0)?, 10000.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The default of `optimize` is `"greedy"`.
///
/// # Errors
/// If the subscripts are wrong or do not fit the shapes.
#[track_caller]
pub fn einsum_path(
    subscripts: &str,
    operands: impl ArrayList,
    optimize: impl Into<Optimize>,
) -> Result<(Vec<Vec<usize>>, String)> {
    let optimize = match optimize.into() {
        Optimize(Strategy::Default) => Optimize::from("greedy"),
        optimize => optimize,
    };
    let plan = Plan::new(subscripts, &operands.arguments(), &optimize)?;
    let description = plan.describe()?;
    Ok((plan.path, description))
}

/// The number of elements for each letter, or for a combination of them. It may be larger than what
/// fits into memory.
type Size = i128;

fn invalid(message: impl Into<String>) -> engine::Error {
    engine::Error::value(message.into())
}
