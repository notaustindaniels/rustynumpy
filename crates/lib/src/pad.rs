//! `pad` (`lib/_arraypad_impl.py`).

mod area;
mod arguments;
mod modes;

use rustynumpy_core::array::{moveaxis, ndindex};
use rustynumpy_core::index::Ellipsis;
use rustynumpy_core::{Index, NdArray, Result, bail};

use area::Padded;
pub use arguments::{PadMode, PadOpts, PadWidth, ReflectType};
use arguments::{lengths, pad_widths, values};

/// `array` with zeros around it. `pad_width` says how many: a number for all sides, a pair for
/// the sides before and after the elements of each axis, a list of such pairs, or
/// [`PadWidth::Axes`]. See [`pad_with`] for other values.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::pad::{PadMode, PadOpts, pad, pad_with};
///
/// let a = NdArray::from_vec(vec![1, 2, 3]);
/// assert_eq!(pad(&a, (2, 1))?.to_vec::<i64>()?, [0, 0, 1, 2, 3, 0]);
/// let opts = PadOpts { mode: PadMode::Reflect, ..Default::default() };
/// assert_eq!(pad_with(&a, 2, &opts)?.to_vec::<i64>()?, [3, 2, 1, 2, 3, 2, 1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn pad(array: &NdArray, pad_width: impl Into<PadWidth>) -> Result<NdArray> {
    pad_with(array, pad_width, &PadOpts::default())
}

/// `np.pad(array, pad_width, mode, **kwargs)`. Options that the mode does not use are an error.
pub fn pad_with(
    array: &NdArray,
    pad_width: impl Into<PadWidth>,
    opts: &PadOpts,
) -> Result<NdArray> {
    let widths = pad_widths(pad_width.into(), array.ndim())?;
    opts.check()?;
    let padded = Padded::new(array, &widths)?;
    let axes = || widths.iter().copied().enumerate();
    match opts.mode {
        PadMode::Constant => {
            let values = values(opts.constant_values.as_ref(), array.ndim())?;
            for ((axis, width), (before, after)) in axes().zip(values) {
                padded.axis(axis, width)?.set(before, after)?;
            }
        }
        PadMode::Empty => {}
        _ if array.size() == 0 => {
            // There is nothing to fill unless an empty axis gets longer.
            for (axis, width) in axes() {
                if array.shape()[axis] == 0 && width != (0, 0) {
                    bail!(
                        Value,
                        "can't extend empty axis {axis} using modes other than 'constant' or \
                         'empty'"
                    );
                }
            }
        }
        PadMode::Edge => {
            for (axis, width) in axes() {
                let area = padded.axis(axis, width)?;
                let (before, after) = area.edges()?;
                area.set(before, after)?;
            }
        }
        PadMode::LinearRamp => {
            let values = values(opts.end_values.as_ref(), array.ndim())?;
            for ((axis, width), ends) in axes().zip(values) {
                modes::linear_ramp(&padded.axis(axis, width)?, ends)?;
            }
        }
        PadMode::Maximum | PadMode::Mean | PadMode::Median | PadMode::Minimum => {
            let lengths = lengths(opts.stat_length.as_ref(), array.ndim())?;
            for ((axis, width), length) in axes().zip(lengths) {
                modes::statistic(&padded.axis(axis, width)?, length, opts.mode)?;
            }
        }
        PadMode::Reflect | PadMode::Symmetric => {
            let is_odd = opts.reflect_type == Some(ReflectType::Odd);
            let repeats_edge = opts.mode == PadMode::Symmetric;
            for (axis, width) in axes() {
                modes::reflect(&padded, axis, width, is_odd, repeats_edge)?;
            }
        }
        PadMode::Wrap => {
            for (axis, width) in axes() {
                modes::wrap(padded.axis(axis, width)?, array.shape()[axis])?;
            }
        }
    }
    Ok(padded.array)
}

/// `np.pad(array, pad_width, function)`: `array` with zeros around it, which `function` can
/// replace. It is called for each lane along the first axis, then along the next one and so on,
/// with
///
/// * the lane, a view with one dimension to write to,
/// * how many elements at the start and at the end of the lane are padding,
/// * the axis.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::pad::pad_by;
///
/// let a = NdArray::from_vec(vec![1, 2]);
/// let padded = pad_by(&a, (2, 1), |lane, (before, _), _| {
///     lane.set_i(..before, 9)?;
///     lane.set_i(-1, 7)
/// })?;
/// assert_eq!(padded.to_vec::<i64>()?, [9, 9, 1, 2, 7]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn pad_by(
    array: &NdArray,
    pad_width: impl Into<PadWidth>,
    mut function: impl FnMut(&NdArray, (usize, usize), usize) -> Result<()>,
) -> Result<NdArray> {
    let widths = pad_widths(pad_width.into(), array.ndim())?;
    let padded = Padded::filled(array, &widths, 0)?.array;
    for (axis, &width) in widths.iter().enumerate() {
        let lanes = moveaxis(&padded, axis, -1)?;
        for lane in ndindex(&lanes.shape()[..lanes.ndim() - 1]) {
            let lane: Vec<Index> =
                lane.iter().map(|&i| Index::from(i)).chain([Ellipsis.into()]).collect();
            function(&lanes.index(&lane)?, width, axis)?;
        }
    }
    Ok(padded)
}
