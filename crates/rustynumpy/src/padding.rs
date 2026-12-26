//! Adding elements around an array (`numpy/lib/_arraypad_impl.py`).

use crate::args::{Integer, Item, Order, Sequence, Single, Slice, along, options::options};
use crate::error::Result;
use crate::indexing::{advance, count};
use crate::{Array, ArrayLike, ArrayView, ArrayViewMut, Linspace, axis, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use std::collections::{BTreeMap, HashMap};

/// Whether [`np::pad`](pad) reflects the values as they are.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ReflectType {
    /// `"even"`: as they are.
    #[default]
    Even,
    /// `"odd"`: and turned around the value at the edge, so that a line stays a line.
    Odd,
}

options! {
    /// What [`np::pad`](crate::pad) puts around an array. This can also be a string with the name
    /// of the mode.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use rustynumpy::{Pad, ReflectType};
    /// let a = np::array([1, 2, 4]);
    /// assert_eq!(np::pad(&a, 2, Pad::constant(9))?, [9, 9, 1, 2, 4, 9, 9]);
    /// assert_eq!(np::pad(&a, 2, "edge")?, [1, 1, 1, 2, 4, 4, 4]);
    /// assert_eq!(np::pad(&a, 2, "reflect")?, [4, 2, 1, 2, 4, 2, 1]);
    /// assert_eq!(np::pad(&a, 2, "symmetric")?, [2, 1, 1, 2, 4, 4, 2]);
    /// assert_eq!(np::pad(&a, 2, "wrap")?, [2, 4, 1, 2, 4, 1, 2]);
    /// let odd = Pad::new().mode("reflect").reflect_type(ReflectType::Odd);
    /// assert_eq!(np::pad(&a, 2, odd)?, [-2, 0, 1, 2, 4, 6, 7]);
    /// let maximum = Pad::new().mode("maximum").stat_length(2);
    /// assert_eq!(np::pad(&a, 1, maximum)?, [2, 1, 2, 4, 4]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// Values and lengths are given in the same way as the widths: one for all sides, a pair for
    /// both sides of each axis, or a pair for each axis.
    Pad from value(mode: &str) {
        /// `mode=`: one of
        ///
        /// * `"constant"`: the `constant_values`. This is the default.
        /// * `"edge"`: the values at the edge.
        /// * `"linear_ramp"`: numbers that go from the edge to the `end_values`.
        /// * `"maximum"`, `"mean"`, `"median"`, `"minimum"`: these of each vector along the axis,
        ///   or of the `stat_length` elements at the edge.
        /// * `"reflect"`: the array in a mirror which stands at the last element.
        /// * `"symmetric"`: the array in a mirror which stands behind the last element.
        /// * `"wrap"`: the elements from the other side.
        /// * `"empty"`: anything. (These are zeros, but NumPy does not promise that.)
        mode: into(String) = "constant".to_owned();
        /// `constant_values=`: 0 by default. Only for the mode `"constant"`.
        constant_values: some_into(PadValues);
        /// `end_values=`: what is at the outer ends, which is 0 by default. Only for the mode
        /// `"linear_ramp"`.
        end_values: some_into(PadValues);
        /// `stat_length=`: how many elements at the edge to use, which are all by default. Only
        /// for the modes `"maximum"`, `"mean"`, `"median"` and `"minimum"`.
        stat_length: some_into(PadValues);
        /// `reflect_type=`: only for the modes `"reflect"` and `"symmetric"`.
        reflect_type: some(ReflectType);
    }
}

impl Pad {
    /// `mode="constant", constant_values=values`
    pub fn constant(values: impl Into<PadValues>) -> Pad {
        Pad::new().constant_values(values)
    }

    /// `mode="linear_ramp", end_values=values`
    pub fn linear_ramp(end_values: impl Into<PadValues>) -> Pad {
        Pad::new().mode("linear_ramp").end_values(end_values)
    }

    /// Refuses options that the mode does not have.
    fn check(&self) -> engine::Result<()> {
        let allowed = match &self.mode[..] {
            "empty" | "edge" | "wrap" => "",
            "constant" => "constant_values",
            "linear_ramp" => "end_values",
            "maximum" | "mean" | "median" | "minimum" => "stat_length",
            "reflect" | "symmetric" => "reflect_type",
            mode => return Err(Error::value(format!("mode '{mode}' is not supported"))),
        };
        let given = [
            ("constant_values", self.constant_values.is_some()),
            ("end_values", self.end_values.is_some()),
            ("stat_length", self.stat_length.is_some()),
            ("reflect_type", self.reflect_type.is_some()),
        ];
        let unsupported: Vec<String> = given
            .iter()
            .filter(|&&(name, is_given)| is_given && name != allowed)
            .map(|(name, _)| format!("'{name}'"))
            .collect();
        if unsupported.is_empty() {
            return Ok(());
        }
        Err(Error::value(format!(
            "unsupported keyword arguments for mode '{}': {{{}}}",
            self.mode,
            unsupported.join(", ")
        )))
    }
}

/// Values for [`Pad`]: a number, a pair for the two sides of each axis, or a list with a pair for
/// each axis. Whatever is a [`Sequence`] can be converted to this.
#[derive(Clone, Debug)]
pub struct PadValues(Result<Array, (engine::ErrorKind, String)>);

impl PadValues {
    fn get(&self) -> engine::Result<&Array> {
        let error =
            |(kind, message): &(engine::ErrorKind, String)| Error::new(*kind, message.clone());
        self.0.as_ref().map_err(error)
    }
}

impl<S: Sequence> From<S> for PadValues {
    fn from(values: S) -> PadValues {
        PadValues(match values.sequence() {
            Ok(values) => Ok(values.into_owned()),
            Err(error) => Err((error.kind(), error.message().to_owned())),
        })
    }
}

impl From<bool> for PadValues {
    fn from(value: bool) -> PadValues {
        PadValues(Ok(Array::of_number(value)))
    }
}

/// How much [`np::pad`](pad) adds: one number for all sides, a pair for the two sides of each axis,
/// or a list with a pair for each axis. For only some of the axes, this can be a `HashMap` or
/// `BTreeMap` from axes to a number or a pair.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not say how much to pad",
    label = "expected a number, `(before, after)`, or a list of such pairs"
)]
pub trait PadWidth {
    #[doc(hidden)]
    fn widths(&self, ndim: usize) -> engine::Result<Vec<[isize; 2]>>;
}

#[diagnostic::do_not_recommend]
impl<T: Sequence + ?Sized> PadWidth for T {
    fn widths(&self, ndim: usize) -> engine::Result<Vec<[isize; 2]>> {
        let widths = self.sequence()?;
        if !widths.dtype().kind().is_integer() {
            return Err(Error::type_("`pad_width` must be of integral type."));
        }
        index_pairs(&widths, ndim)
    }
}

macro_rules! maps {
    ($($Map:ident [$($S:ident)?])*) => {$(
        impl<I: Integer, W: Sequence $(, $S)?> PadWidth for $Map<I, W $(, $S)?> {
            fn widths(&self, ndim: usize) -> engine::Result<Vec<[isize; 2]>> {
                let mut widths = vec![[0, 0]; ndim];
                for (axis, width) in self {
                    let axis = engine::dims::normalize_axis(axis.to_isize(), ndim)?;
                    widths[axis] = width.widths(1)?[0];
                }
                Ok(widths)
            }
        }

        impl<I: Integer, W: Sequence $(, $S)?> PadWidth for &$Map<I, W $(, $S)?> {
            fn widths(&self, ndim: usize) -> engine::Result<Vec<[isize; 2]>> {
                (**self).widths(ndim)
            }
        }
    )*};
}

maps!(HashMap[S] BTreeMap[]);

/// A pair for each axis (`_as_pairs`).
fn pairs(x: &ArrayView<'_>, ndim: usize) -> engine::Result<Vec<[Single; 2]>> {
    if x.ndim() < 3 && (x.size() == 1 || x.size() == 2 && x.shape() != [2, 1]) {
        let x = x.ravel()?;
        let side = |i: isize| -> engine::Result<Single> {
            Ok(Single::Array(calls::get(&x, &along(0, i))?.into_owned()))
        };
        return Ok(vec![[side(0)?, side(-1)?]; ndim]);
    }
    let x = calls::broadcast_to(x, &[ndim as isize, 2])?;
    let single = |axis: usize, side: usize| -> engine::Result<Single> {
        Ok(Single::of_python(&x.get((axis, side))?))
    };
    (0..ndim)
        .map(|axis| Ok([single(axis, 0)?, single(axis, 1)?]))
        .collect()
}

/// The same for numbers of elements.
fn index_pairs(x: &ArrayView<'_>, ndim: usize) -> engine::Result<Vec<[isize; 2]>> {
    let x = crate::round(x, ())?.astype(crate::int64)?;
    if x.min(())?.only_item::<i64>()? < 0 {
        return Err(Error::value("index can't contain negative values"));
    }
    let item = |single: &Single| single.asarray().only_item::<isize>();
    pairs(&x, ndim)?
        .iter()
        .map(|[before, after]| Ok([item(before)?, item(after)?]))
        .collect()
}

/// `np.pad(array, pad_width, mode, **kwargs)`: a larger array with something around the old one. By
/// default, these are zeros; for other modes see [`Pad`].
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// // The same on all sides, the same for all axes, and a pair for each axis:
/// assert_eq!(np::pad(&a, 1, ())?.shape(), [4, 4]);
/// assert_eq!(np::pad(&a, (0, 1), ())?, [[1, 2, 0], [3, 4, 0], [0, 0, 0]]);
/// assert_eq!(np::pad(&a, ((1, 0), (0, 2)), "edge")?, [[1, 2, 2, 2], [1, 2, 2, 2], [3, 4, 4, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The function [`np::pad_with`](pad_with) stands for a function as the mode.
///
/// # Errors
/// If a width is negative, or there are not as many pairs as axes, if there is no such mode or it
/// does not have one of the options, or if there are no elements that the mode needs.
#[track_caller]
pub fn pad(
    array: impl ArrayLike,
    pad_width: impl PadWidth,
    options: impl Into<Pad>,
) -> Result<Array> {
    let (array, options) = (array.asarray(), options.into());
    let widths = pad_width.widths(array.ndim())?;
    options.check()?;
    Ok(padded(&array, &widths, &options)?)
}

fn padded(array: &ArrayView<'_>, widths: &[[isize; 2]], options: &Pad) -> engine::Result<Array> {
    let mut padded = enlarged(array, widths)?;
    let mode = &options.mode[..];
    if array.size() == 0 && !matches!(mode, "constant" | "empty") {
        for (axis, (&len, &width)) in array.shape().iter().zip(widths).enumerate() {
            if len == 0 && width != [0, 0] {
                return Err(Error::value(format!(
                    "can't extend empty axis {axis} using modes other than 'constant' or 'empty'"
                )));
            }
        }
        return Ok(padded);
    }
    let values = |values: &Option<PadValues>| match values {
        Some(values) => pairs(values.get()?, array.ndim()),
        None => pairs(&crate::array(0), array.ndim()),
    };
    let (constants, ends) = (
        values(&options.constant_values)?,
        values(&options.end_values)?,
    );
    let lengths = match &options.stat_length {
        Some(lengths) => index_pairs(lengths.get()?, array.ndim())?,
        None => vec![[isize::MAX; 2]; array.ndim()],
    };
    for (axis, &width) in widths.iter().enumerate() {
        // The corners are filled along the later axes, together with the sides.
        let mut index = vec![Item::from(..); axis + 1];
        for (&len, &[before, _]) in array.shape().iter().zip(widths).skip(axis + 1) {
            index.push(Item::from(before..before + len as isize));
        }
        let mut region = Region {
            elements: padded.slice_mut(index)?,
            axis,
            period: array.shape()[axis] as isize,
        };
        match mode {
            "constant" => {
                let [before, after] = &constants[axis];
                region.set_sides(width, before, after)?;
            }
            "empty" => {}
            "edge" => {
                let [before, after] = region.edges(width)?;
                region.set_sides(width, before, after)?;
            }
            "linear_ramp" => {
                let [before, after] = region.ramps(width, &ends[axis])?;
                region.set_sides(width, before, after)?;
            }
            "reflect" | "symmetric" if region.period == 1 => {
                let [before, after] = region.edges(width)?;
                region.set_sides(width, before, after)?;
            }
            "reflect" | "symmetric" => {
                let is_odd = options.reflect_type == Some(ReflectType::Odd);
                let mut rest = width;
                while rest != [0, 0] {
                    rest = region.reflect(rest, mode == "symmetric", is_odd)?;
                }
            }
            "wrap" => {
                let mut rest = width;
                while rest != [0, 0] {
                    rest = region.wrap(rest)?;
                }
            }
            _ => {
                let [before, after] = region.statistics(width, lengths[axis], mode)?;
                region.set_sides(width, before, after)?;
            }
        }
    }
    Ok(padded)
}

/// The array with zeros around it (`_pad_simple`).
fn enlarged(array: &ArrayView<'_>, widths: &[[isize; 2]]) -> engine::Result<Array> {
    let sides = || array.shape().iter().zip(widths);
    let shape: Vec<isize> = sides()
        .map(|(&len, [before, after])| before.saturating_add(len as isize).saturating_add(*after))
        .collect();
    let order = match array.is_f_contiguous() && !array.is_c_contiguous() {
        true => Order::F,
        false => Order::C,
    };
    let mut padded = Array::zeroed_in(&shape, &array.dtype(), order.engine())?;
    let old: Vec<Item<'_>> = sides()
        .map(|(&len, &[before, _])| Item::from(before..before + len as isize))
        .collect();
    padded.set(old, array)?;
    Ok(padded)
}

/// A part of the array to fill along an axis. Parts that are read are copied, since the same
/// memory is written.
struct Region<'a> {
    elements: ArrayViewMut<'a>,
    axis: usize,
    /// The length of the original array along the axis.
    period: isize,
}

impl Region<'_> {
    fn len(&self) -> isize {
        self.elements.shape()[self.axis] as isize
    }

    fn part(&self, slice: impl Into<Slice>) -> engine::Result<Array> {
        let part = calls::get(&self.elements.view(), &along(self.axis, slice.into()))?;
        Ok(part.into_owned())
    }

    fn set(&mut self, slice: impl Into<Slice>, value: impl ArrayLike) -> engine::Result<()> {
        let index = along(self.axis, slice.into());
        calls::set_index(&mut self.elements, &index, &value.operand())
    }

    /// `_set_pad_area`
    fn set_sides(
        &mut self,
        [left, right]: [isize; 2],
        before: impl ArrayLike,
        after: impl ArrayLike,
    ) -> engine::Result<()> {
        self.set(..left, before)?;
        self.set(self.len() - right.., after)
    }

    /// `_get_edges`
    fn edges(&self, [left, right]: [isize; 2]) -> engine::Result<[Array; 2]> {
        let end = self.len() - right;
        Ok([self.part(left..left + 1)?, self.part(end - 1..end)?])
    }

    /// `_get_linear_ramps`
    fn ramps(&self, width: [isize; 2], ends: &[Single; 2]) -> engine::Result<[Array; 2]> {
        let edges = self.edges(width)?;
        let ramp = |side: usize| {
            let options = Linspace::new()
                .num(width[side])
                .endpoint(false)
                .dtype(self.elements.dtype())
                .axis(self.axis);
            crate::linspace(&ends[side], edges[side].squeeze(self.axis)?, options)
        };
        let after = ramp(1)?;
        let reversed = along(self.axis, Slice::from(..).step(-1));
        Ok([ramp(0)?, calls::get(&after, &reversed)?.into_owned()])
    }

    /// `_get_stats`
    fn statistics(
        &self,
        [left, right]: [isize; 2],
        lengths: [isize; 2],
        mode: &str,
    ) -> engine::Result<[Array; 2]> {
        let end = self.len() - right;
        let all = end - left;
        let [first, last] = lengths.map(|length| length.min(all));
        if (first == 0 || last == 0) && matches!(mode, "maximum" | "minimum") {
            return Err(Error::value("stat_length of 0 yields no value for padding"));
        }
        let statistic = |part: Array| -> engine::Result<Array> {
            let options = axis(self.axis).keepdims(true);
            let result = match mode {
                "maximum" => part.max(options)?,
                "minimum" => part.min(options)?,
                "median" => crate::median(&part, options)?,
                _ => part.mean(options)?,
            };
            match part.dtype().kind().is_integer() {
                true => Ok(crate::round(result, ())?),
                false => Ok(result),
            }
        };
        let before = statistic(self.part(left..left + first)?)?;
        if first == all && last == all {
            return Ok([before.clone(), before]);
        }
        Ok([before, statistic(self.part(end - last..end)?)?])
    }

    /// Fills as much as there are elements to reflect, and returns what is left then
    /// (`_set_reflect_both`).
    fn reflect(
        &mut self,
        [mut left, mut right]: [isize; 2],
        include_edge: bool,
        is_odd: bool,
    ) -> engine::Result<[isize; 2]> {
        // Whole periods, or else there would be a jump in the middle of one.
        let known = self.len() - right - left;
        let (len, offset) = match include_edge {
            true => (known / self.period * self.period, 1),
            false => ((known - 1) / (self.period - 1) * (self.period - 1), 0),
        };
        let turned = |chunk: Array, edge: Array| match is_odd {
            true => crate::subtract(crate::multiply(2, edge)?, chunk),
            false => Ok(chunk),
        };
        if left > 0 {
            let count = len.min(left);
            let stop = left - offset;
            let chunk = self.part(Slice::from(stop + count..stop).step(-1))?;
            let chunk = turned(chunk, self.part(left..left + 1)?)?;
            self.set(left - count..left, chunk)?;
            left -= count;
        }
        if right > 0 {
            let count = len.min(right);
            let start = -right + offset - 2;
            let chunk = self.part(Slice::from(start..start - count).step(-1))?;
            let chunk = turned(chunk, self.part(-right - 1..-right)?)?;
            let start = self.len() - right;
            self.set(start..start + count, chunk)?;
            right -= count;
        }
        Ok([left, right])
    }

    /// Fills as much as there are elements to repeat, and returns what is left then
    /// (`_set_wrap_both`).
    fn wrap(&mut self, [left, right]: [isize; 2]) -> engine::Result<[isize; 2]> {
        let end = self.len() - right;
        // Whole periods, or else there would be a jump in the middle of one.
        let len = (end - left) / self.period * self.period;
        let (before, after) = (len.min(left), len.min(right));
        if left > 0 {
            let chunk = self.part(left + len - before..left + len)?;
            self.set(left - before..left, chunk)?;
        }
        if right > 0 {
            let chunk = self.part(end - len..end - len + after)?;
            self.set(end..end + after, chunk)?;
        }
        Ok([left - before, right - after])
    }
}

/// `np.pad(array, pad_width, function)`: a larger array with zeros around the old one, whose
/// vectors along each axis are given to a function that can change them.
///
/// The arguments of the function are the vector including the new elements, how many of these are
/// before and after the old ones, and the axis.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// let padded = np::pad_with(&a, 1, |mut vector, (before, after), axis| {
///     let end = vector.size() - after;
///     vector.set(..before, 10 * (axis + 1))?;
///     vector.set(end.., 10 * (axis + 1))
/// })?;
/// assert_eq!(padded, [[20, 10, 10, 20], [20, 1, 2, 20], [20, 3, 4, 20], [20, 10, 10, 20]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a width is negative, there are not as many pairs as axes, or the function fails.
#[track_caller]
pub fn pad_with(
    array: impl ArrayLike,
    pad_width: impl PadWidth,
    mut function: impl FnMut(ArrayViewMut<'_>, (usize, usize), usize) -> Result<()>,
) -> Result<Array> {
    let array = array.asarray();
    let widths = pad_width.widths(array.ndim())?;
    let mut padded = enlarged(&array, &widths)?;
    let mut elements = padded.elements_mut()?;
    for (axis, &[before, after]) in widths.iter().enumerate() {
        let mut shape = elements.shape().to_vec();
        // The vectors along the axis start where its index is 0.
        shape[axis] = 1;
        let mut place = vec![0; shape.len()];
        for _ in 0..count(&shape) {
            let index: Vec<Item<'_>> = (0..shape.len())
                .map(|dim| match dim == axis {
                    true => Item::from(..),
                    false => Item::from(place[dim]),
                })
                .collect();
            let vector = elements.slice_mut(index)?;
            function(vector, (before as usize, after as usize), axis)?;
            advance(&mut place, &shape);
        }
    }
    Ok(padded)
}
