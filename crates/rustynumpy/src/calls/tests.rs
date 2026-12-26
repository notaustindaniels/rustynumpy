//! Calls the functions with arrays of all dtypes, shapes and memory layouts.
//!
//! The results are only read, not checked: this is about memory that the engine must not touch
//! and bytes that it forgets to write. Miri and the address sanitizer notice both. Without them,
//! the assertions of the engine, and whether the functions succeed often enough for this to be of
//! any use.
//!
//! ```text
//! COUNT=20000 cargo test -p rustynumpy --lib calls
//! ONLY=interp FIRST=17 COUNT=1 cargo test -p rustynumpy --lib calls
//! COUNT=20 cargo +nightly miri test -p rustynumpy --lib calls
//! ```

use super::*;
use crate::args::{IntoIndex, Slice};
use crate::{ArrayLike, ArrayViewMut};
use engine::compiled::BitOrder;
use engine::datetime::busday::Weekmask;
use engine::ufunc::registry;
use std::collections::BTreeMap;

type Test = fn(&mut Rng) -> Result<()>;

/// Each function, with random arguments.
const TESTS: &[(&str, Test)] = &[
    ("copy", |rng| {
        let dtype = rng.dtype();
        let dtype = rng.option(dtype);
        look(&copy(&rng.array(), dtype.as_ref(), rng.order())?)
    }),
    ("adapt", |rng| adapt(&rng.array(), &rng.dtype()).map(drop)),
    ("assign", |rng| {
        let value = rng.array();
        rng.change(|to, rng| assign(to, &rng.operand(&value)))
    }),
    ("copy_to", |rng| {
        let (value, mask) = (rng.array(), rng.array());
        let mask = rng.option(mask);
        rng.change(|to, rng| copy_to(to, &rng.operand(&value), rng.casting(), mask.as_ref()))
    }),
    ("copy_as_flat", |rng| {
        let value = rng.array();
        rng.change(|to, rng| copy_as_flat(to, &value, rng.order()))
    }),
    ("get", |rng| {
        let array = rng.array();
        look(&get(&array, &rng.index(&array))?)
    }),
    ("set_index", |rng| {
        let value = rng.array();
        rng.change(|to, rng| {
            let index = rng.index(&to.view());
            set_index(to, &index, &rng.operand(&value))
        })
    }),
    ("take", |rng| {
        let (array, indices) = (rng.array(), rng.indices());
        look(&take(&array, &indices, rng.axis(), rng.clip_mode())?)
    }),
    ("put", |rng| {
        let (indices, values) = (rng.indices(), rng.array());
        rng.change(|to, rng| put(to, &indices, &rng.operand(&values), rng.clip_mode()))
    }),
    ("putmask", |rng| {
        let (mask, values) = (rng.array(), rng.array());
        rng.change(|to, rng| {
            let same = rng.mask(&to.view());
            let mask = if rng.one_in(3) { &mask } else { &same };
            putmask(to, mask, &rng.operand(&values))
        })
    }),
    ("place", |rng| {
        let (mask, values) = (rng.array(), rng.array());
        rng.change(|to, rng| {
            let same = rng.mask(&to.view());
            let mask = if rng.one_in(3) { &mask } else { &same };
            place(to, mask, &rng.operand(&values))
        })
    }),
    ("repeat", |rng| {
        let repeats = if rng.one_in(3) {
            rng.array()
        } else {
            rng.indices()
        };
        look(&repeat(&rng.array(), &repeats, rng.axis())?)
    }),
    ("compress", |rng| {
        look(&compress(&rng.array(), &rng.array(), rng.axis())?)
    }),
    ("choose", |rng| {
        let choices: Vec<_> = (0..rng.below(4)).map(|_| rng.array()).collect();
        look(&choose(&rng.indices(), &choices, rng.clip_mode())?)
    }),
    ("nonzero", |rng| {
        nonzero(&rng.array())?.iter().try_for_each(look)
    }),
    ("ravel_multi_index", |rng| {
        let indices: Vec<_> = (0..rng.below(4)).map(|_| rng.indices()).collect();
        let dims: Vec<isize> = (0..indices.len()).map(|_| rng.between(0, 6)).collect();
        let modes = [rng.clip_mode(), rng.clip_mode()];
        let count = rng.between(1, 2) as usize;
        look(&ravel_multi_index(
            &indices,
            &dims,
            &modes[..count],
            rng.order(),
        )?)
    }),
    ("unravel_index", |rng| {
        let shape: Vec<isize> = (0..rng.below(4)).map(|_| rng.between(0, 6)).collect();
        let order = rng.order();
        unravel_index(&rng.indices(), &shape, order)?
            .iter()
            .try_for_each(look)
    }),
    ("diagonal", |rng| {
        let offset = rng.between(-3, 3);
        look(&diagonal(
            &rng.array(),
            offset,
            rng.between(-3, 2),
            rng.between(-3, 2),
        )?)
    }),
    ("reshape", |rng| {
        let array = rng.array();
        let shape = rng.shape_for(&array);
        let copy = rng.pick(&[CopyMode::IfNeeded, CopyMode::Always, CopyMode::Never]);
        look(&reshape(&array, &shape, rng.order(), copy)?)
    }),
    ("ravel", |rng| look(&ravel(&rng.array(), rng.order())?)),
    ("flatten", |rng| look(&flatten(&rng.array(), rng.order())?)),
    ("transpose", |rng| {
        let axes: Vec<isize> = (0..rng.below(4)).map(|_| rng.between(-3, 2)).collect();
        look(&transpose(&rng.array(), rng.option(&axes[..]))?)
    }),
    ("swap_axes", |rng| {
        look(&swap_axes(
            &rng.array(),
            rng.between(-3, 2),
            rng.between(-3, 2),
        )?)
    }),
    ("matrix_transpose", |rng| {
        look(&matrix_transpose(&rng.array())?)
    }),
    ("squeeze", |rng| {
        let axes: Vec<isize> = (0..rng.below(3)).map(|_| rng.between(-3, 2)).collect();
        look(&squeeze(&rng.array(), rng.option(&axes[..]))?)
    }),
    ("broadcast_to", |rng| {
        let array = rng.array();
        let mut shape: Vec<isize> = (0..rng.below(2)).map(|_| rng.between(0, 3)).collect();
        shape.extend(
            array
                .raw()
                .shape
                .iter()
                .map(|&n| if n == 1 { 3 } else { n }),
        );
        look(&broadcast_to(&array, &shape)?)
    }),
    ("as_strided", |rng| {
        let array = rng.array();
        let shape: Vec<isize> = (0..rng.below(4)).map(|_| rng.between(0, 4)).collect();
        let size = array.raw().itemsize() as isize;
        let strides: Vec<isize> = shape.iter().map(|_| rng.between(-2, 3) * size).collect();
        look(&as_strided(&array, &shape, &strides)?)
    }),
    ("view_as", |rng| look(&view_as(&rng.array(), &rng.dtype())?)),
    ("concatenate", |rng| {
        let array = rng.array();
        let others: Vec<_> = (0..rng.below(3)).map(|_| rng.similar(&array)).collect();
        let mut operands: Vec<_> = others.iter().map(|other| rng.operand(other)).collect();
        operands.insert(0, Operand::Borrowed(&array));
        let dtype = rng.dtype();
        let dtype = rng.option(dtype);
        look(&concatenate(
            &operands,
            rng.axis(),
            dtype.as_ref(),
            rng.casting(),
        )?)
    }),
    ("ufunc", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        let operands: Vec<_> = arrays.iter().map(|array| rng.operand(array)).collect();
        super::ufunc(ufunc, &operands)?.iter().try_for_each(look)
    }),
    ("ufunc_one", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        if ufunc.nout != 1 {
            return Ok(());
        }
        let mut operands: Vec<_> = arrays
            .into_iter()
            .map(|array| rng.owned_operand(array))
            .collect();
        look(&ufunc_one(ufunc, &mut operands)?)
    }),
    ("ufunc_with", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        let operands: Vec<_> = arrays.iter().map(|array| rng.operand(array)).collect();
        ufunc_with(ufunc, &operands, &rng.call())?
            .iter()
            .try_for_each(look)
    }),
    ("ufunc_into", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        let operands: Vec<_> = arrays.iter().map(|array| rng.operand(array)).collect();
        let mut target = rng.array().into_owned();
        let mut others: Vec<Array> = (1..ufunc.nout).map(|_| target.clone()).collect();
        let mut targets = vec![target.elements_mut()?];
        for other in &mut others {
            targets.push(other.elements_mut()?);
        }
        let options = rng.call();
        ufunc_into(ufunc, &operands, &mut targets, &options)?;
        look(&target)
    }),
    ("update", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        if ufunc.nout != 1 {
            return Ok(());
        }
        let options = rng.call();
        rng.change(|to, rng| {
            let others: Vec<_> = arrays[1..].iter().map(|array| rng.operand(array)).collect();
            update(ufunc, to, &others, &options)
        })
    }),
    ("reduce", |rng| {
        let ufunc = rng.binary_ufunc();
        let options = rng.reduce();
        look(&reduce(ufunc, &rng.array(), &options)?)
    }),
    ("reduce_into", |rng| {
        let (ufunc, options, array) = (rng.binary_ufunc(), rng.reduce(), rng.array());
        let like = reduce(ufunc, &array, &options)?;
        let mut target = rng.similar(&like).into_owned();
        reduce_into(ufunc, &array, &mut *target.elements_mut()?, &options)?;
        look(&target)
    }),
    ("accumulate", |rng| {
        let (ufunc, dtype) = (rng.binary_ufunc(), rng.dtype());
        let dtype = if rng.one_in(3) { Some(&dtype) } else { None };
        look(&accumulate(ufunc, &rng.array(), rng.between(-2, 2), dtype)?)
    }),
    ("reduceat", |rng| {
        let ufunc = rng.binary_ufunc();
        let indices: Vec<isize> = (0..rng.below(5)).map(|_| rng.between(0, 3)).collect();
        look(&reduceat(
            ufunc,
            &rng.array(),
            &indices,
            rng.between(-2, 2),
            None,
        )?)
    }),
    ("at", |rng| {
        let (ufunc, other) = (rng.binary_ufunc(), rng.array());
        rng.change(|to, rng| {
            let index = rng.index(&to.view());
            at(ufunc, to, &index, Some(&rng.operand(&other)))
        })
    }),
    ("at with one operand", |rng| {
        let ufunc = registry::get(rng.pick(&["negative", "sqrt", "logical_not", "sign"])).unwrap();
        rng.change(|to, rng| {
            let index = rng.index(&to.view());
            at(ufunc, to, &index, None)
        })
    }),
    ("sort", |rng| {
        let options = rng.sort();
        rng.change(|to, rng| sort(to, rng.between(-2, 2), &options))
    }),
    ("argsort", |rng| {
        let options = rng.sort();
        look(&argsort(&rng.array(), rng.axis(), &options)?)
    }),
    ("partition", |rng| {
        let kth = rng.indices();
        rng.change(|to, rng| partition(to, &kth, rng.between(-2, 2)))
    }),
    ("argpartition", |rng| {
        look(&argpartition(&rng.array(), &rng.indices(), rng.axis())?)
    }),
    ("lexsort", |rng| {
        let array = rng.array();
        let mut keys: Vec<_> = (0..rng.below(3)).map(|_| rng.similar(&array)).collect();
        keys.push(array);
        look(&lexsort(&keys, rng.between(-2, 2))?)
    }),
    ("searchsorted", |rng| {
        let array = rng.vector();
        let sorter = match rng.one_in(2) {
            true => Some(argsort(&array, Some(0), &rng.sort())?.0),
            false if rng.one_in(3) => Some(rng.indices()),
            false => None,
        };
        let side = rng.pick(&[SearchSide::Left, SearchSide::Right]);
        look(&searchsorted(&array, &rng.array(), side, sorter.as_ref())?)
    }),
    ("argmax", |rng| {
        look(&argmax(&rng.array(), rng.axis(), rng.one_in(2))?)
    }),
    ("argmin", |rng| {
        look(&argmin(&rng.array(), rng.axis(), rng.one_in(2))?)
    }),
    ("count_nonzero", |rng| count_nonzero(&rng.array()).map(drop)),
    ("unique_hash", |rng| {
        let array = rng.array();
        unique_hash(&array, rng.one_in(2))?.map_or(Ok(()), |unique| look(&unique))
    }),
    ("where_", |rng| {
        let x = rng.array();
        let (condition, y) = (rng.similar(&x), rng.similar(&x));
        look(&where_(&condition, &rng.operand(&x), &rng.operand(&y))?)
    }),
    ("dot", |rng| {
        let (a, b) = rng.matrices();
        look(&dot(&a, &b)?)
    }),
    ("inner", |rng| {
        let a = rng.array();
        look(&inner(&a, &rng.similar(&a))?)
    }),
    ("vdot", |rng| {
        let a = rng.array();
        look(&vdot(&a, &rng.similar(&a))?)
    }),
    ("correlate", |rng| {
        let modes = [
            CorrelateMode::Valid,
            CorrelateMode::Same,
            CorrelateMode::Full,
        ];
        look(&correlate(&rng.vector(), &rng.vector(), rng.pick(&modes))?)
    }),
    ("einsum", |rng| {
        const SUBSCRIPTS: [&str; 14] = [
            "i,i->",
            "ij,jk",
            "ij,jk->ik",
            "ii",
            "ii->i",
            "ij->ji",
            "...i,...i",
            "i,j",
            "i,ij->j",
            "ijk->",
            "...ij->...i",
            "ij,ij->i",
            "i->",
            "ij,ij,ij->",
        ];
        let subscripts = rng.pick(&SUBSCRIPTS);
        let inputs = subscripts.split("->").next().unwrap().split(',');
        let (a, b) = rng.matrices();
        let operands: Vec<ArrayView<'_>> = inputs
            .enumerate()
            .map(|(i, axes)| {
                let array = if i == 1 { &b } else { &a };
                let vector = axes.len() == 1 && array.ndim() > 1;
                let part = get(
                    array,
                    &if vector {
                        0.into_index()
                    } else {
                        (..).into_index()
                    },
                );
                part.unwrap_or(array.clone())
            })
            .collect();
        let dtype = rng.dtype();
        let dtype = if rng.one_in(4) { Some(&dtype) } else { None };
        look(&einsum(
            subscripts,
            &operands,
            dtype,
            rng.order(),
            rng.casting(),
        )?)
    }),
    ("bincount", |rng| {
        let values = rng.indices();
        let weights = rng.similar(&values);
        look(&bincount(
            &values,
            rng.option(&weights),
            rng.between(-1, 12),
        )?)
    }),
    ("monotonicity", |rng| monotonicity(&rng.vector()).map(drop)),
    ("packbits", |rng| {
        let order = rng.pick(&[BitOrder::Big, BitOrder::Little]);
        look(&packbits(&rng.array(), rng.axis(), order)?)
    }),
    ("unpackbits", |rng| {
        let order = rng.pick(&[BitOrder::Big, BitOrder::Little]);
        let count = rng.between(-9, 70);
        let array = rng.array();
        let array = if rng.one_in(6) {
            array
        } else {
            copy(&array, Some(&crate::uint8), Order::Keep)?.0
        };
        look(&unpackbits(&array, rng.axis(), rng.option(count), order)?)
    }),
    ("interp", |rng| {
        let xp = rng.vector();
        let fp = rng.similar(&xp);
        let left = rng.option(1.5);
        match fp.dtype().kind() {
            crate::Kind::Complex => {
                let left = left.map(crate::complex128::from);
                look(&interp(&rng.array(), &xp, &fp, left, None)?)
            }
            _ => look(&interp(&rng.array(), &xp, &fp, left, None)?),
        }
    }),
    ("arange", |rng| {
        let limits = [rng.between(-9, 9) as f64, rng.between(-9, 9) as f64];
        let step = rng.pick(&[1.0, -1.0, 0.5, -2.5, 0.0, f64::NAN]);
        look(&arange(limits[0], limits[1], step, &rng.dtype())?)
    }),
    ("from_text", |rng| {
        let text = rng.pick(&[
            "1 2 3",
            "1.5,2,nan",
            "True False",
            "2024-01-01 2024-01-02",
            "1,,2",
            "",
        ]);
        let count = rng.below(5);
        let separator = rng.pick(&[" ", ",", ", "]);
        look(&from_text(
            text.as_bytes(),
            &rng.dtype(),
            rng.option(count),
            separator,
        )?)
    }),
    ("array_equal", |rng| {
        let a = rng.array();
        let b = rng.similar(&a);
        array_equal(&rng.operand(&a), &rng.operand(&b)).map(drop)
    }),
    ("equal", |rng| {
        let a = rng.array();
        let b = if rng.one_in(3) {
            rng.array()
        } else {
            rng.similar(&a)
        };
        look(&equal(&rng.operand(&a), &rng.operand(&b), rng.one_in(2))?)
    }),
    ("strings", |rng| {
        let array = rng.array();
        if array.dtype().kind() == crate::Kind::String {
            strings(&array);
        }
        Ok(())
    }),
    ("time_scalar", |rng| {
        let kind = rng.pick(&[TimeKind::Datetime, TimeKind::Timedelta]);
        let value = match rng.below(4) {
            0 => rng.array(),
            1 => crate::array(rng.pick(&["2024-02-29", "2024-02-29T12:30", "NaT", "today", "x"]))
                .into(),
            2 => {
                let dtype = dtype(rng.pick(&["M8[s]", "m8[D]", ">M8[D]", "i4"])).unwrap();
                rng.of(&dtype, &[])
            }
            _ => crate::array(5).into(),
        };
        let unit = DatetimeMeta::new(engine::dtype::DatetimeUnit::Second, 25);
        look(&time_scalar(&value, rng.option(unit), kind)?)
    }),
    ("date_range", |rng| {
        let dtype = dtype(rng.pick(&["M8[D]", "M8[s]", "m8[h]", "i8", "M8"])).unwrap();
        let mut number = |max| copy(&crate::array(rng.between(-9, max)), Some(&dtype), Order::C);
        let (start, stop) = (number(5)?, number(30)?);
        let step = crate::array(rng.pick(&[1, 2, -1, 0]));
        look(&date_range(rng.option(&start), &stop, rng.option(&step))?)
    }),
    ("busday_offset", |rng| {
        let roll = rng.pick(&[Roll::Following, Roll::Preceding, Roll::Nat, Roll::Raise]);
        let dates = rng.dates();
        let offsets = if rng.one_in(3) {
            rng.similar(&dates)
        } else {
            rng.indices()
        };
        look(&busday_offset(&dates, &offsets, roll, &rng.calendar())?)
    }),
    ("busday_count", |rng| {
        let dates = rng.dates();
        let ends = if rng.one_in(3) {
            rng.similar(&dates)
        } else {
            rng.dates()
        };
        look(&busday_count(&dates, &ends, &rng.calendar())?)
    }),
    ("is_busday", |rng| {
        look(&is_busday(&rng.dates(), &rng.calendar())?)
    }),
    ("holidays", |rng| holidays(&rng.dates()).map(drop)),
    ("datetime_as_string", |rng| {
        let unit = rng.pick(&["auto", "D", "s", "us", "Y", "x"]);
        let timezone = rng.pick(&["naive", "UTC"]);
        let (dates, casting) = (rng.dates(), rng.casting());
        look(&datetime_as_string(
            &dates,
            rng.option(unit),
            timezone,
            casting,
        )?)
    }),
];

struct Rng(u64);

const DTYPES: [&str; 30] = [
    "?",
    "i1",
    "u1",
    "i2",
    "u2",
    "i4",
    "u4",
    "i8",
    "u8",
    "f2",
    "f4",
    "f8",
    "c8",
    "c16",
    "g",
    "S3",
    "U2",
    "V3",
    "V8",
    "M8[s]",
    "m8[D]",
    "T",
    ">i4",
    ">f8",
    ">U3",
    ">M8[D]",
    "i4,f8",
    "i1, (2,)f8, S3",
    "S",
    "M8",
];

/// Dtypes for which most functions do something.
const NUMBERS: [&str; 8] = ["i8", "f8", "?", "i4", "f4", ">f8", "c16", "u1"];

impl Rng {
    fn new(seed: u64) -> Rng {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
        (0..4).for_each(|_| drop(rng.next()));
        rng
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 16
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn between(&mut self, low: isize, high: isize) -> isize {
        low + self.below((high - low + 1) as usize) as isize
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Clone>(&mut self, list: &[T]) -> T {
        list[self.below(list.len())].clone()
    }

    fn option<T>(&mut self, value: T) -> Option<T> {
        self.one_in(2).then_some(value)
    }

    fn axis(&mut self) -> Option<isize> {
        let axis = self.between(-2, 2);
        self.option(axis)
    }

    fn order(&mut self) -> Order {
        self.pick(&[Order::C, Order::F, Order::Any, Order::Keep])
    }

    fn clip_mode(&mut self) -> ClipMode {
        self.pick(&[ClipMode::Raise, ClipMode::Wrap, ClipMode::Clip])
    }

    fn casting(&mut self) -> Casting {
        self.pick(&[
            Casting::Unsafe,
            Casting::SameKind,
            Casting::Safe,
            Casting::Unsafe,
        ])
    }

    fn sort(&mut self) -> Sort {
        Sort::new()
            .stable(self.one_in(2))
            .descending(self.one_in(3))
    }

    fn dtype(&mut self) -> DType {
        let name = if self.one_in(2) {
            self.pick(&NUMBERS)
        } else {
            self.pick(&DTYPES)
        };
        dtype(name).unwrap()
    }

    /// An array with elements of the dtype, whose layout is like those that indexing gives.
    fn of(&mut self, dtype: &DType, shape: &[usize]) -> ArrayView<'static> {
        let size: usize = shape.iter().product();
        let numbers: Vec<f64> = match self.below(3) {
            0 => (0..size).map(|i| i as f64).collect(),
            1 => (0..size).map(|_| self.between(-3, 9) as f64).collect(),
            _ => (0..size).map(|_| self.pick(&[0.0, 1.0, 2.0])).collect(),
        };
        let numbers = crate::array(numbers)
            .reshape(shape.to_vec())
            .unwrap()
            .into_owned();
        // Raw data and dtypes with fields cannot be converted from numbers in every case.
        let values = numbers.astype(dtype);
        let values = values.unwrap_or_else(|_| crate::zeros(shape.to_vec(), dtype).unwrap());
        let dtype = values.dtype();
        let mut values: ArrayView<'static> = values.into();
        if dtype.kind() != crate::Kind::String && self.one_in(4) {
            // Behind a single byte, therefore not aligned.
            let record = crate::dtype([("x", crate::int8), ("y", dtype.clone())]).unwrap();
            let mut records = crate::zeros(shape.to_vec(), record).unwrap();
            records.field_mut("y").unwrap().assign(&values).unwrap();
            values = records.field("y").unwrap().into();
        }
        for axis in 0..values.ndim() {
            let part = match self.below(6) {
                0 => Slice::from(..).step(2),
                1 => Slice::from(..).step(-1),
                2 => Slice::from(1..),
                _ => continue,
            };
            values = get(&values, &crate::args::along(axis, part)).unwrap();
        }
        if self.one_in(5) {
            values = transpose(&values, None).unwrap();
        }
        if self.one_in(8) {
            let mut shape = values.raw().shape.clone();
            shape.insert(0, 2);
            values = broadcast_to(&values, &shape).unwrap();
        }
        values
    }

    fn array(&mut self) -> ArrayView<'static> {
        let shape: Vec<usize> = (0..self.below(4))
            .map(|_| self.pick(&[0, 1, 2, 3, 3, 4, 9]))
            .collect();
        let dtype = self.dtype();
        self.of(&dtype, &shape)
    }

    fn vector(&mut self) -> ArrayView<'static> {
        let (len, dtype) = (self.pick(&[0, 1, 3, 4, 20]), self.dtype());
        let vector = self.of(&dtype, &[len]);
        if vector.ndim() == 1 {
            vector
        } else {
            get(&vector, &0.into_index()).unwrap()
        }
    }

    /// Two matrices that can be multiplied, or a vector instead of one of them.
    fn matrices(&mut self) -> (ArrayView<'static>, ArrayView<'static>) {
        let (n, k, m) = (self.below(4), self.below(5), self.below(4));
        let left: &[usize] = if self.one_in(3) { &[k] } else { &[n, k] };
        let right: &[usize] = if self.one_in(3) { &[k] } else { &[k, m] };
        let mut matrix = |shape: &[usize]| {
            let dtype = self.dtype();
            let base = self.of(&dtype, shape);
            // The layout may have changed the shape.
            match base.shape() == shape {
                true => base,
                false => crate::zeros(shape.to_vec(), &dtype).unwrap().into(),
            }
        };
        (matrix(left), matrix(right))
    }

    /// Mostly integers that are valid indices.
    fn indices(&mut self) -> ArrayView<'static> {
        if self.one_in(6) {
            return self.array();
        }
        let dtype = dtype(self.pick(&["i8", "i8", "i4", "u1", ">i2"])).unwrap();
        let shape: Vec<usize> = (0..self.below(3)).map(|_| self.pick(&[0, 1, 3])).collect();
        self.of(&dtype, &shape)
    }

    /// An array with the same shape, and mostly the same dtype.
    fn similar(&mut self, array: &ArrayView<'_>) -> ArrayView<'static> {
        let dtype = if self.one_in(2) {
            self.dtype()
        } else {
            array.dtype()
        };
        let shape = array.shape().to_vec();
        match self.of(&dtype, &shape) {
            other if other.shape() == shape => other,
            _ => crate::zeros(shape, dtype).unwrap().into(),
        }
    }

    /// Booleans in the shape of the array.
    fn mask(&mut self, array: &ArrayView<'_>) -> Array {
        let shape = array.shape().to_vec();
        match self.of(&crate::bool_, &shape) {
            mask if mask.shape() == shape => mask.into_owned(),
            _ => crate::ones(shape, crate::bool_).unwrap(),
        }
    }

    fn dates(&mut self) -> ArrayView<'static> {
        if self.one_in(6) {
            return self.array();
        }
        let dtype = dtype(self.pick(&["M8[D]", "M8[D]", ">M8[D]", "M8[s]", "M8[Y]"])).unwrap();
        let shape: Vec<usize> = (0..self.below(3)).map(|_| self.pick(&[0, 1, 3])).collect();
        self.of(&dtype, &shape)
    }

    fn calendar(&mut self) -> BusdayCalendar {
        let mask: Weekmask = self.pick(&[
            [true, true, true, true, true, false, false],
            [false, true, false, false, false, false, false],
        ]);
        BusdayCalendar::new(mask, vec![3, 1, 17]).unwrap()
    }

    fn shape_for(&mut self, array: &ArrayView<'_>) -> Vec<isize> {
        let size = array.size() as isize;
        match self.below(4) {
            0 => vec![size],
            1 => vec![-1, 1],
            2 => array.raw().shape.iter().rev().copied().collect(),
            _ => vec![self.between(0, 3), -1],
        }
    }

    fn index(&mut self, array: &ArrayView<'_>) -> Index<'static> {
        let count = self.below(array.ndim() + 1);
        let mut items: Vec<Item<'static>> = (0..count)
            .map(|_| match self.below(6) {
                0 | 1 => Item::Integer(self.between(-2, 2)),
                2 => Item::NewAxis,
                _ => {
                    let step = self.pick(&[1, 2, -1, -2, isize::MAX, isize::MIN]);
                    let start = self.between(-4, 4);
                    Item::Slice(Slice::from(start..).step(step))
                }
            })
            .collect();
        match self.below(4) {
            0 => items.push(Item::from(self.mask(array))),
            1 => items.push(Item::from(self.indices().into_owned())),
            2 => items.push(Item::Ellipsis),
            _ => {}
        }
        items.into_index()
    }

    fn operand<'a>(&mut self, array: &'a ArrayView<'a>) -> Operand<'a> {
        match self.below(6) {
            0 => Operand::Number(self.pick(&[
                Number::Int(2),
                Number::Float(0.5),
                Number::Int(300),
                Number::Complex(crate::complex128::new(1.0, -1.0)),
            ])),
            1 => Operand::View(array.clone()),
            _ => Operand::Borrowed(array),
        }
    }

    fn owned_operand(&mut self, array: ArrayView<'static>) -> Operand<'static> {
        match self.below(6) {
            0 => Operand::Number(Number::Int(2)),
            1 | 2 => Operand::Owned(array.into_owned().0),
            _ => Operand::View(array),
        }
    }

    /// A ufunc, and as many arrays as it takes.
    fn ufunc(&mut self) -> (&'static Ufunc, Vec<ArrayView<'static>>) {
        let mut all: Vec<_> = registry::all().collect();
        all.sort_by_key(|(name, _)| *name);
        let (_, ufunc) = self.pick(&all);
        if ufunc.signature.is_some() {
            let (a, b) = self.matrices();
            let arrays = [a, b].into_iter().cycle().take(ufunc.nin).collect();
            return (ufunc, arrays);
        }
        let first = self.array();
        let others = (1..ufunc.nin)
            .map(|_| self.similar(&first))
            .collect::<Vec<_>>();
        (ufunc, std::iter::once(first).chain(others).collect())
    }

    fn binary_ufunc(&mut self) -> &'static Ufunc {
        let name = self.pick(&[
            "add",
            "multiply",
            "maximum",
            "minimum",
            "logical_or",
            "logical_and",
            "subtract",
            "bitwise_xor",
            "fmax",
            "hypot",
            "equal",
            "logaddexp",
            "power",
            "gcd",
        ]);
        registry::get(name).unwrap()
    }

    fn call(&mut self) -> Call {
        let mut call = Call::new();
        if self.one_in(3) {
            let array = self.array();
            call = call.where_(self.mask(&array));
        }
        if self.one_in(4) {
            call = call.dtype(self.dtype());
        }
        if self.one_in(3) {
            call = call.casting(crate::Casting::Unsafe);
        }
        if self.one_in(4) {
            call = call.order(crate::Order::F);
        }
        call
    }

    fn reduce(&mut self) -> Reduce {
        let mut options = match self.axis() {
            Some(axis) => Reduce::new().axis(axis),
            None => Reduce::new(),
        };
        if self.one_in(4) {
            let array = self.array();
            options = options.where_(self.mask(&array)).initial(1);
        }
        if self.one_in(4) {
            options = options.dtype(self.dtype());
        }
        options.keepdims(self.one_in(3))
    }

    /// Calls the function with elements that are borrowed for changes, and reads the whole array
    /// that they belong to afterwards.
    fn change(&mut self, f: impl FnOnce(&mut Elements<'_>, &mut Rng) -> Result<()>) -> Result<()> {
        let mut array = self.array().into_owned();
        let result = if array.dtype().kind() != crate::Kind::String && self.one_in(4) {
            let record = crate::dtype([("x", crate::int8), ("y", array.dtype())]).unwrap();
            let mut records = crate::zeros(array.shape().to_vec(), record).unwrap();
            let result = f(&mut records.field_mut("y").unwrap(), self);
            look(&records)?;
            result
        } else {
            let index: Vec<Item<'static>> = (0..array.ndim())
                .map(|_| Item::Slice(Slice::from(..).step(self.pick(&[1, 1, 1, 2, -1]))))
                .collect();
            let mut part: ArrayViewMut<'_> = array.slice_mut(index).unwrap();
            let result = f(&mut part, self);
            look(&array)?;
            result
        };
        result
    }
}

/// Reads all bytes of an array, and its elements.
fn look(array: &impl ArrayLike) -> Result<()> {
    let array = array.asarray();
    let copy = copy(&array, None, Order::C)?;
    let sum = as_bytes(&copy).map(|bytes| bytes.iter().map(|&byte| u64::from(byte)).sum::<u64>());
    std::hint::black_box((sum, format!("{array:?}")));
    Ok(())
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |text| text.parse().unwrap())
}

#[test]
fn random_arguments() {
    let only = std::env::var("ONLY").ok();
    let first = setting("FIRST", 0);
    let count = setting("COUNT", if cfg!(miri) { 5 } else { 300 });
    let mut successes = BTreeMap::new();
    let quiet = crate::ErrState::all(crate::ErrMode::Ignore);
    for (name, test) in TESTS {
        if only.as_ref().is_some_and(|only| only != name) {
            continue;
        }
        let mut good = 0;
        for seed in first..first + count {
            if std::env::var_os("VERBOSE").is_some() {
                println!("ONLY='{name}' FIRST={seed} COUNT=1");
            }
            let result =
                std::panic::catch_unwind(|| crate::errstate(quiet, || test(&mut Rng::new(seed))));
            match result {
                Ok(Ok(())) => good += 1,
                Ok(Err(_)) => {}
                Err(_) => panic!("ONLY='{name}' FIRST={seed} COUNT=1"),
            }
        }
        successes.insert(*name, good);
    }
    println!("successful calls out of {count}: {successes:?}");
    // Otherwise the arguments are not worth much.
    if count >= 100 {
        let useless: Vec<_> = successes
            .iter()
            .filter(|(_, good)| **good * 20 < count)
            .collect();
        assert!(useless.is_empty(), "too few calls succeed: {useless:?}");
    }
}
