//! Choosing from arrays, and changing the order of their elements. The methods of `Generator` and
//! `RandomState` differ only in details here, which `legacy` stands for.

use super::bit_generators::Bits;
use super::draw::converted;
use super::kernel::ChoiceOptions;
use super::kernel::sampling::{self, P_TOLERANCE_F16, P_TOLERANCE_F32, P_TOLERANCE_F64};
use crate::args::options::{options, unexpected};
use crate::array::check_shape;
use crate::{Array, ArrayView, ArrayViewMut, calls, float16, float32};
use rustynumpy_core as engine;
use rustynumpy_core::dims::{Dims, normalize_axis};
use rustynumpy_core::flags::{ClipMode, Order};

options! {
    /// Options of [`choice`](super::Generator::choice). The size can also be given directly.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::Choice;
    /// let mut rng = np::random::default_rng(1)?;
    /// let hand = rng.choice(52, Choice::new().size(5).replace(false))?;
    /// assert_eq!(hand, [25, 1, 37, 48, 22]);
    /// let coins = rng.choice(["heads", "tails"], Choice::new().size(1000).p([0.9, 0.1]))?;
    /// assert_eq!(np::count_nonzero(coins.equal("heads"), ())?, 893);
    /// # Ok::<(), np::Error>(())
    /// ```
    Choice from shape(size) {
        /// `size=`: the shape of the result. Without it, only one element is chosen.
        size: some_shape;
        /// `replace=`: whether an element can be chosen more than once, which is the default.
        replace: value(bool) = true;
        /// `p=`: the probability of each element. The default is that all have the same.
        p: array;
        /// `axis=`: the axis to choose along, which is the first one by default.
        axis: some_integer;
        /// `shuffle=`: whether the order of the result is random as well if `replace` is false.
        /// This is the default; it takes less time without.
        shuffle: some(bool);
    }
}

/// `choice(a, size, replace, p, axis, shuffle)`
pub(super) fn choice(
    rng: &mut Bits,
    a: &ArrayView<'_>,
    options: &Choice,
    legacy: bool,
) -> engine::Result<Array> {
    let by_flavour =
        |old: &'static str, new: &'static str| engine::Error::value(if legacy { old } else { new });
    if legacy && options.axis.is_some() {
        return Err(unexpected("choice", "axis"));
    }
    if legacy && options.shuffle.is_some() {
        return Err(unexpected("choice", "shuffle"));
    }
    let size = options.size.as_deref().unwrap_or(&[]);
    let count = check_shape(size, size_of::<i64>())?;
    let axis = options.axis.unwrap_or(0);
    let population = if a.ndim() == 0 {
        if !a.dtype().kind().is_integer() {
            return Err(engine::Error::value(match legacy {
                true => "a must be 1-dimensional or an integer".to_owned(),
                false => format!("a must be a sequence or an integer, not {}", a.dtype()),
            }));
        }
        let population = a.only_item::<i64>()?;
        if population <= 0 && count > 0 {
            return Err(by_flavour(
                "a must be greater than 0 unless no samples are taken",
                "a must be a positive integer unless no samples are taken",
            ));
        }
        population.max(0) as usize
    } else {
        if legacy && a.ndim() != 1 {
            return Err(engine::Error::value("a must be 1-dimensional"));
        }
        let population = a.shape()[normalize_axis(axis, a.ndim())?];
        if population == 0 && count > 0 {
            return Err(by_flavour(
                "'a' cannot be empty unless no samples are taken",
                "a cannot be empty unless no samples are taken",
            ));
        }
        population
    };

    let mut p_tolerance = P_TOLERANCE_F64;
    let mut p = None;
    if let Some(given) = &options.p {
        if given.dtype() == float16 {
            p_tolerance = P_TOLERANCE_F16;
        } else if given.dtype() == float32 {
            p_tolerance = P_TOLERANCE_F32;
        }
        let given = converted::<f64>(given.view())?;
        if given.ndim() != 1 {
            return Err(by_flavour(
                "'p' must be 1-dimensional",
                "p must be 1-dimensional",
            ));
        }
        p = Some(given.to_vec::<f64>()?);
    }
    let options = ChoiceOptions {
        replace: options.replace,
        p: p.as_deref(),
        shuffle: options.shuffle.unwrap_or(true),
        p_tolerance,
    };
    let mut indices = vec![0; count];
    match legacy {
        true => sampling::legacy_choice(rng, population, &options, &mut indices)?,
        false => sampling::choice(rng, population, &options, &mut indices)?,
    }
    let indices = Array::of_vec(indices).reshaped(size)?;
    match a.ndim() {
        0 => Ok(indices.into_owned()),
        _ => calls::take(a, &indices, Some(axis), ClipMode::Raise),
    }
}

/// The numbers from 0 to `n` in a random order.
fn shuffled_indices(rng: &mut Bits, n: usize) -> Array {
    Array::of_vec(sampling::permutation(rng, n))
}

/// The parts of an array along an axis, in a random order.
fn shuffled(rng: &mut Bits, x: &ArrayView<'_>, axis: usize) -> engine::Result<Array> {
    let order = shuffled_indices(rng, x.shape()[axis]);
    calls::take(x, &order, Some(axis as isize), ClipMode::Raise)
}

/// `permutation(x, axis)`
pub(super) fn permutation(
    rng: &mut Bits,
    x: &ArrayView<'_>,
    axis: isize,
    legacy: bool,
) -> engine::Result<Array> {
    if x.ndim() == 0 && x.dtype().kind().is_integer() {
        let n = usize::try_from(x.only_item::<i64>()?).unwrap_or(0);
        check_shape(&[n as isize], size_of::<i64>())?;
        return Ok(shuffled_indices(rng, n));
    }
    if legacy && x.ndim() == 0 {
        return Err(engine::Error::index(
            "x must be an integer or at least 1-dimensional",
        ));
    }
    shuffled(rng, x, normalize_axis(axis, x.ndim())?)
}

/// `permuted(x, axis)`
pub(super) fn permuted(
    rng: &mut Bits,
    x: &ArrayView<'_>,
    axis: Option<isize>,
) -> engine::Result<Array> {
    let Some(axis) = axis else {
        // In the order of the elements in memory, if there are no gaps between them.
        let order = match x.is_f_contiguous() && !x.is_c_contiguous() {
            true => Order::F,
            false => Order::C,
        };
        let flat = shuffled(rng, &calls::ravel(x, order)?, 0)?;
        let shape = &x.raw().shape;
        let result = calls::reshape(&flat, shape, order, engine::flags::CopyMode::IfNeeded)?;
        return Ok(result.into_owned());
    };
    let axis = normalize_axis(axis, x.ndim())?;
    // The lanes become rows, whose elements get their new places one row after the other.
    let last = x.ndim() - 1;
    let mut axes: Dims = (0..x.ndim() as isize)
        .filter(|&i| i != axis as isize)
        .collect();
    axes.push(axis as isize);
    let rows = calls::transpose(x, Some(&axes))?;
    let n = x.shape()[axis];
    let mut places = Vec::with_capacity(x.size());
    if n > 0 {
        for start in (0..x.size() as i64).step_by(n) {
            places.extend(sampling::permutation(rng, n).into_iter().map(|i| start + i));
        }
    }
    let places = Array::of_vec(places).reshaped(&rows.raw().shape)?;
    let flat = calls::ravel(&rows, Order::C)?;
    let rows = calls::take(&flat, &places, None, ClipMode::Raise)?;
    let mut back: Dims = (0..last as isize).collect();
    back.insert(axis, last as isize);
    Ok(calls::transpose(&rows, Some(&back))?.into_owned())
}

/// What [`shuffle`](super::Generator::shuffle) can change: arrays, and the slices and lists of
/// Rust with elements of any type.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be shuffled",
    label = "expected `&mut` of an array, a slice or a `Vec`"
)]
pub trait Shuffle {
    #[doc(hidden)]
    fn shuffle(&mut self, rng: &mut Bits, axis: isize) -> engine::Result<()>;
}

impl<T> Shuffle for [T] {
    fn shuffle(&mut self, rng: &mut Bits, axis: isize) -> engine::Result<()> {
        if axis != 0 {
            return Err(engine::Error::not_implemented(
                "Axis argument is only supported on ndarray objects",
            ));
        }
        sampling::shuffle(rng, self);
        Ok(())
    }
}

impl<T> Shuffle for Vec<T> {
    fn shuffle(&mut self, rng: &mut Bits, axis: isize) -> engine::Result<()> {
        self[..].shuffle(rng, axis)
    }
}

impl<T, const N: usize> Shuffle for [T; N] {
    fn shuffle(&mut self, rng: &mut Bits, axis: isize) -> engine::Result<()> {
        self[..].shuffle(rng, axis)
    }
}

impl Shuffle for ArrayViewMut<'_> {
    fn shuffle(&mut self, rng: &mut Bits, axis: isize) -> engine::Result<()> {
        if self.ndim() == 0 {
            return Err(engine::Error::type_("len() of unsized object"));
        }
        let axis = normalize_axis(axis, self.ndim())?;
        if self.size() == 0 {
            return Ok(());
        }
        let shuffled = shuffled(rng, &self.view(), axis)?;
        self.assign(shuffled)?;
        Ok(())
    }
}

impl Shuffle for Array {
    fn shuffle(&mut self, rng: &mut Bits, axis: isize) -> engine::Result<()> {
        self.view_mut()?.shuffle(rng, axis)
    }
}
