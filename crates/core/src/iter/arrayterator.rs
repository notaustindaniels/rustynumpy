//! `np.lib.Arrayterator` (`lib/_arrayterator_impl.py`).

use crate::array::NdArray;
use crate::bail;
use crate::error::Result;
use crate::index::{Index, IntoIndex, Slice};
use crate::scalar::Scalar;

/// Iterator over a large array in blocks of a limited size, for arrays that do not fit into
/// memory. Each block is a view with as many dimensions as the array.
///
/// ```
/// use rustynumpy_core::create::arange;
/// use rustynumpy_core::iter::Arrayterator;
///
/// let a = arange(0i64, 24, 1)?.reshape([2, 3, 4])?;
/// let blocks = Arrayterator::new(&a, Some(8));
/// let shapes: Vec<_> =
///     blocks.blocks().map(|b| b.map(|b| b.shape().to_vec())).collect::<Result<_, _>>()?;
/// assert_eq!(shapes, [[1, 2, 4], [1, 1, 4], [1, 2, 4], [1, 1, 4]]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Arrayterator {
    var: NdArray,
    buf_size: Option<isize>,
    range: Ranges,
}

/// The part of the array that is iterated over.
#[derive(Clone, Debug)]
struct Ranges {
    start: Vec<isize>,
    stop: Vec<isize>,
    step: Vec<isize>,
}

impl Ranges {
    /// Number of elements for each axis. It can be less than zero for unusual slices.
    fn shape(&self) -> Vec<isize> {
        let axes = self.start.iter().zip(&self.stop).zip(&self.step);
        axes.map(|((&start, &stop), &step)| {
            let n = stop.saturating_sub(start).saturating_sub(1);
            floor_div(n, step).saturating_add(1)
        })
        .collect()
    }

    fn slices(&self) -> Vec<Slice> {
        let axes = self.start.iter().zip(&self.stop).zip(&self.step);
        axes.map(|((&start, &stop), &step)| Slice {
            start: Some(start),
            stop: Some(stop),
            step: Some(step),
        })
        .collect()
    }
}

fn part(var: &NdArray, slices: Vec<Slice>) -> Result<NdArray> {
    var.i(slices.into_iter().map(Index::Slice).collect::<Vec<_>>())
}

/// `a // b` for `b` other than zero.
///
/// Python's integers have no limits. The numbers here stop at the largest ones, which are beyond
/// all arrays as well.
fn floor_div(a: isize, b: isize) -> isize {
    let q = a.saturating_div(b);
    if a.wrapping_rem(b) != 0 && (a < 0) != (b < 0) { q - 1 } else { q }
}

impl Arrayterator {
    /// Blocks of at most `buf_size` elements, or all at once without a size (or with zero).
    pub fn new(var: &NdArray, buf_size: Option<isize>) -> Arrayterator {
        let ndim = var.ndim();
        let stop = var.shape().iter().map(|&n| n as isize).collect();
        let range = Ranges { start: vec![0; ndim], stop, step: vec![1; ndim] };
        Arrayterator { var: var.clone(), buf_size, range }
    }

    /// The array.
    pub fn var(&self) -> &NdArray {
        &self.var
    }
    /// The size given to [`Arrayterator::new`].
    pub fn buf_size(&self) -> Option<isize> {
        self.buf_size
    }
    /// First position for each axis.
    pub fn start(&self) -> &[isize] {
        &self.range.start
    }
    /// End for each axis.
    pub fn stop(&self) -> &[isize] {
        &self.range.stop
    }
    /// Step for each axis.
    pub fn step(&self) -> &[isize] {
        &self.range.step
    }
    /// Shape of the part that is iterated over.
    pub fn shape(&self) -> Vec<isize> {
        self.range.shape()
    }

    /// Iterator over a part of the array (`it[index]`), given by slices, integers and `...`.
    /// An integer keeps its axis, with length one. As in NumPy, positions from the end are not
    /// supported in a useful way, and entries for axes that do not exist are ignored.
    pub fn slice(&self, index: impl IntoIndex) -> Result<Arrayterator> {
        let index = index.into_index();
        let dims = self.var.ndim();
        let all = Slice::default();
        let mut length = index.len();
        let mut fixed: Vec<Slice> = vec![];
        for entry in &index {
            match entry {
                Index::Ellipsis => {
                    fixed.extend(vec![all; (dims + 1).saturating_sub(length)]);
                    length = fixed.len();
                }
                Index::Int(i) => {
                    fixed.push(Slice {
                        start: Some(*i),
                        stop: Some(i.saturating_add(1)),
                        step: Some(1),
                    });
                }
                Index::Slice(s) => fixed.push(*s),
                _ => bail!(Type, "an Arrayterator is indexed with integers, slices and `...`"),
            }
        }
        fixed.resize(fixed.len().max(dims), all);
        let mut out = self.clone();
        let given = |value: Option<isize>| value.filter(|&v| v != 0);
        for (i, s) in fixed.iter().take(dims).enumerate() {
            let (start, stop, step) = (self.start()[i], self.stop()[i], self.step()[i]);
            out.range.start[i] = start.saturating_add(s.start.unwrap_or(0));
            out.range.step[i] = step.saturating_mul(given(s.step).unwrap_or(1));
            let end = given(s.stop).unwrap_or(stop.saturating_sub(start));
            out.range.stop[i] = start.saturating_add(end).min(stop);
        }
        Ok(out)
    }

    /// The part of the array that is iterated over, as a view (`it.__array__()`).
    pub fn to_array(&self) -> Result<NdArray> {
        part(&self.var, self.range.slices())
    }

    /// Iterator over the blocks (`iter(it)`).
    pub fn blocks(&self) -> Blocks {
        let slices = self.block_slices();
        Blocks { var: self.var.clone(), slices }
    }

    /// Iterator over the slices that give the blocks. They can be applied to anything that has
    /// the shape of the array, like the variable of a file.
    pub fn block_slices(&self) -> BlockSlices {
        let shape = self.shape();
        BlockSlices {
            done: shape.iter().any(|&n| n <= 0),
            next: self.range.clone(),
            range: self.range.clone(),
            buf_size: self.buf_size.unwrap_or(0),
            shape,
            failed: false,
        }
    }

    /// Iterator over all elements, block by block (`it.flat`).
    pub fn flat(&self) -> impl Iterator<Item = Result<Scalar>> + use<> {
        self.blocks().flat_map(|block| {
            let (elements, error) = match block.and_then(|b| b.flat()) {
                Ok(it) => (Some(it), None),
                Err(e) => (None, Some(Err(e))),
            };
            elements.into_iter().flatten().chain(error)
        })
    }
}

/// See [`Arrayterator::block_slices`].
#[derive(Debug)]
pub struct BlockSlices {
    range: Ranges,
    shape: Vec<isize>,
    buf_size: isize,
    next: Ranges,
    done: bool,
    failed: bool,
}

impl BlockSlices {
    /// Slices of the current block and its running dimension.
    fn block(&mut self) -> usize {
        let mut count = match self.buf_size {
            0 => self.shape.iter().fold(1isize, |n, &k| n.saturating_mul(k)),
            n => n,
        };
        let (range, next) = (&self.range, &mut self.next);
        let mut running = 0;
        for i in (0..self.shape.len()).rev() {
            let stop = if count == 0 {
                next.start[i].saturating_add(1)
            } else if count <= self.shape[i] {
                running = i;
                next.start[i].saturating_add(count.saturating_mul(range.step[i]))
            } else {
                range.stop[i]
            };
            next.stop[i] = stop.min(range.stop[i]);
            count = floor_div(count, self.shape[i]);
        }
        running
    }
}

impl Iterator for BlockSlices {
    type Item = Result<Vec<Slice>>;

    fn next(&mut self) -> Option<Result<Vec<Slice>>> {
        if self.failed {
            self.failed = false;
            // What Python says where NumPy forgets about arrays without dimensions.
            return Some(Err(crate::err!(Index, "list index out of range")));
        }
        if self.done {
            return None;
        }
        let ndim = self.shape.len();
        if ndim == 0 {
            self.done = true;
            if self.buf_size == 0 {
                let e = crate::err!(Type, "reduce() of empty iterable with no initial value");
                return Some(Err(e));
            }
            self.failed = true;
            return Some(Ok(vec![]));
        }
        let running = self.block();
        let slices = self.next.slices();
        let (range, next) = (&self.range, &mut self.next);
        next.start[running] = next.stop[running];
        for i in (1..ndim).rev() {
            if next.start[i] >= range.stop[i] {
                next.start[i] = range.start[i];
                next.start[i - 1] = next.start[i - 1].saturating_add(range.step[i - 1]);
            }
        }
        self.done = next.start[0] >= range.stop[0];
        Some(Ok(slices))
    }
}

/// See [`Arrayterator::blocks`].
#[derive(Debug)]
pub struct Blocks {
    var: NdArray,
    slices: BlockSlices,
}

impl Iterator for Blocks {
    type Item = Result<NdArray>;
    fn next(&mut self) -> Option<Result<NdArray>> {
        Some(self.slices.next()?.and_then(|slices| part(&self.var, slices)))
    }
}
