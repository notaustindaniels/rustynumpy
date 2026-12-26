#![forbid(unsafe_code)]
//! Random programs: a few arrays, and a series of random operations on them, all of them from
//! the public interface. The results are not checked, only that nothing bad happens. That shows
//! best with `-Zsanitizer=address`.
//!
//! ```text
//! FIRST=0 COUNT=20000 STEPS=40 cargo test -p rustynumpy --test random_programs
//! ```
//!
//! `VERBOSE=1` prints each operation, for a program that crashes.

use np::prelude::*;
use np::ufunc::{ADD, DIVMOD, EQUAL, LOGICAL_AND, MAXIMUM, MULTIPLY, NEGATIVE, SQRT, SUBTRACT};
use np::{Call, ClipMode, CopyTo, DType, Item, Slice};
use rustynumpy as np;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
        for _ in 0..4 {
            rng.next();
        }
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

    /// Up to `max` integers.
    fn integers(&mut self, max: usize, low: isize, high: isize) -> Vec<i64> {
        let n = self.below(max + 1);
        (0..n).map(|_| self.between(low, high) as i64).collect()
    }
}

const DTYPES: [&str; 26] = [
    "?",
    "i1",
    "u1",
    "i2",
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
    // Not in structured dtypes:
    "T",
    ">i4",
    ">f8",
    "i4,f8",
    "i1, (2,)f8, S3",
    "f8",
];

fn dtype(rng: &mut Rng) -> DType {
    match rng.below(3) {
        0 => np::dtype(rng.pick(&DTYPES)).unwrap(),
        1 => np::dtype(rng.pick(&["i8", "f8", "?", "T", "i4"])).unwrap(),
        _ => {
            let mut field = || rng.pick(&DTYPES[..20]);
            np::dtype([("a", field()), ("b", field()), ("c", "i2")]).unwrap()
        }
    }
}

fn shape(rng: &mut Rng) -> Vec<usize> {
    let ndim = rng.below(4);
    (0..ndim)
        .map(|_| rng.pick(&[0, 1, 2, 2, 3, 4, 5, 9]))
        .collect()
}

/// The bound or step of a slice: mostly small, sometimes extreme.
fn bound(rng: &mut Rng) -> Option<isize> {
    match rng.below(12) {
        0..=3 => None,
        4 => Some(rng.pick(&[isize::MIN, isize::MIN + 1, isize::MAX, isize::MAX - 1])),
        _ => Some(rng.between(-6, 6)),
    }
}

fn basic_item(rng: &mut Rng) -> Item<'static> {
    match rng.below(8) {
        0 | 1 => Item::Integer(rng.between(-3, 3)),
        2 => Item::Ellipsis,
        3 => Item::NewAxis,
        _ => Item::Slice(Slice {
            start: bound(rng),
            stop: bound(rng),
            step: if rng.one_in(2) { bound(rng) } else { None },
        }),
    }
}

/// An index for `a`, which may contain an array unless it `is_basic`.
fn index(rng: &mut Rng, a: &Array, is_basic: bool) -> Vec<Item<'static>> {
    let len = rng.below(a.ndim() + 2);
    let mut items: Vec<_> = (0..len).map(|_| basic_item(rng)).collect();
    if !is_basic && rng.one_in(2) {
        let item = match rng.below(4) {
            0 => Item::from(a.not_equal(0)),
            1 => Item::from(rng.integers(4, -3, 2)),
            2 => {
                let numbers = [(); 4].map(|_| rng.between(-2, 2) as i64);
                Item::from(np::array(numbers).reshape((2, 2)).unwrap().into_owned())
            }
            _ => {
                let len = a.shape().first().copied().unwrap_or(1);
                Item::from((0..len).map(|_| rng.one_in(2)).collect::<Vec<bool>>())
            }
        };
        items.insert(rng.below(items.len() + 1), item);
    }
    items
}

fn new_array(rng: &mut Rng) -> np::Result<Array> {
    let (shape, dtype) = (shape(rng), dtype(rng));
    let size = shape.iter().product::<usize>();
    match rng.below(5) {
        0 => np::zeros(shape, dtype),
        1 => {
            let numbers: Vec<f64> = (0..size).map(|_| rng.between(-3, 9) as f64).collect();
            np::array(numbers).reshape(shape)?.astype(dtype)
        }
        2 => {
            // Some are short enough for the array itself.
            let strings = (0..size).map(|i| "é".repeat(i % 7 + 10 * (i % 2)));
            let strings: Vec<String> = strings.collect();
            np::array(strings).reshape(shape)?.astype("T")
        }
        3 => {
            let bytes: Vec<u8> = (0..size).map(|i| i as u8).collect();
            Ok(np::array(bytes).reshape(shape)?.into_owned())
        }
        _ => np::arange(size)?.reshape(shape)?.astype(dtype),
    }
}

/// Reads all elements in many ways.
fn look(a: &ArrayView<'_>) {
    let text = format!("{a:?}{a}");
    let lists = (
        a.to_vec::<f64>(),
        a.to_vec::<i64>(),
        a.to_vec::<bool>(),
        a.to_vec::<np::complex128>(),
        a.to_vec::<String>(),
    );
    let sum = a.iter::<f64>().map(Iterator::sum::<f64>);
    let numbers = a.typed::<f64>();
    let numbers = numbers.map(|view| (view.iter().sum::<f64>(), view.as_slice().map(<[_]>::len)));
    let truths = a.typed::<bool>();
    let truths = truths.map(|view| view.iter().filter(|x| **x).count());
    let bytes = a.view_as("u1").and_then(|bytes| bytes.to_vec::<u8>());
    let _ = std::hint::black_box((text, lists, sum, numbers, truths, bytes));
}

fn options(rng: &mut Rng, mask: &Array) -> Call {
    let mut call = Call::new();
    if rng.one_in(3) {
        call = call.where_(mask);
    }
    if rng.one_in(4) {
        call = call.dtype(dtype(rng));
    }
    if rng.one_in(3) {
        call = call.casting(np::Casting::Unsafe);
    }
    call
}

/// Changes all elements while there are references to each.
fn change_through_references<'a>(items: impl Iterator<Item = &'a mut f64>) {
    let mut items: Vec<_> = items.collect();
    items.reverse();
    for i in 1..items.len() {
        let (before, after) = items.split_at_mut(i);
        *after[0] += *before[i - 1];
    }
}

struct Program {
    rng: Rng,
    arrays: Vec<Array>,
    /// Parts of arrays, which must not change with them.
    views: Vec<ArrayView<'static>>,
}

impl Program {
    fn new(seed: u64) -> Program {
        let mut rng = Rng::new(seed);
        let arrays = (0..3).filter_map(|_| new_array(&mut rng).ok());
        let arrays = arrays.chain([np::arange(6).unwrap()]).collect();
        Program {
            rng,
            arrays,
            views: Vec::new(),
        }
    }

    /// One operation. It may as well fail with an error.
    fn step(&mut self) -> np::Result<()> {
        let Program { rng, arrays, views } = self;
        let (i, j) = (rng.below(arrays.len()), rng.below(arrays.len()));
        let other = match rng.below(4) {
            0 => views.last().map(|view| view.to_owned()),
            1 => {
                let index = index(rng, &arrays[i], true);
                arrays[i].get(index).ok().map(ArrayView::into_owned)
            }
            _ => None,
        };
        let other = other.unwrap_or_else(|| arrays[j].clone());
        let axis = rng.between(-2, 2);
        let a = &mut arrays[i];
        let mask = match rng.one_in(2) {
            true => a.not_equal(0),
            false => np::array(true),
        };
        // `text * number` repeats the text, up to 2^64 times. That takes all the memory there is,
        // and the system then stops other programs, too.
        let is_text = [&*a, &other]
            .iter()
            .any(|array| array.dtype().char() == 'T');
        let choice = rng.below(56);
        if std::env::var_os("VERBOSE").is_some() {
            let arrays = [&*a, &other].map(|a| (a.shape(), a.strides(), a.dtype()));
            println!("operation {choice}, axis {axis}: {arrays:?}");
        }
        let new = match choice {
            0 => new_array(rng)?,
            1 | 2 => a.get(index(rng, a, false))?.into_owned(),
            3 => {
                views.push(a.get(index(rng, a, true))?);
                return Ok(());
            }
            4 | 5 => {
                let index = index(rng, a, false);
                return match rng.below(3) {
                    0 => a.set(index, rng.between(-2, 5) as i64),
                    1 => a.set(index, &other),
                    _ => a.set(index, other),
                };
            }
            6 => return a.assign(other),
            7 | 8 => {
                let index = index(rng, a, true);
                let mut part = a.slice_mut(index)?;
                match rng.below(7) {
                    0 => part.fill(rng.between(0, 5) as f64)?,
                    1 => part.assign(&other)?,
                    2 => part += &other,
                    3 => part.sort(())?,
                    4 => part.update(.., |x| x.t().reshape(x.shape().to_vec()))?,
                    5 => NEGATIVE.update(&mut part, options(rng, &mask))?,
                    _ if is_text => {}
                    _ => MULTIPLY.update(&mut part, &other, options(rng, &mask))?,
                }
                return Ok(());
            }
            9 => a.t().into_owned(),
            10 => a.reshape(shape(rng))?.into_owned(),
            11 => a.reshape(-1)?.into_owned(),
            12 => a.swapaxes(axis, 0)?.into_owned(),
            13 => a.squeeze(())?.into_owned(),
            14 => a.ravel()?.into_owned(),
            15 => a.flatten()?,
            16 | 17 => a.view_as(dtype(rng))?.into_owned(),
            18 | 19 => a.astype(dtype(rng))?,
            20 => {
                let name = rng.pick(&["a", "b", "c", "f0", "f1"]);
                a.field(name)?.into_owned()
            }
            21 => {
                let names = rng.pick(&[["a", "c"], ["c", "a"], ["f0", "f1"], ["b", "c"]]);
                a.fields(names)?.into_owned()
            }
            22 => {
                let name = rng.pick(&["a", "b", "c", "f0", "f1"]);
                return a.field_mut(name)?.assign(&other);
            }
            23 => {
                let names = rng.pick(&[["a", "c"], ["b", "a"], ["f0", "f1"]]);
                let [mut x, mut y] = a.view_mut()?.into_fields(names)?;
                x.assign(&y)?;
                y.assign(&x)?;
                return x.set((), &other);
            }
            24 => {
                let (mut x, mut y) = a.view_mut()?.split_at(rng.below(4), axis)?;
                x.assign(&y)?;
                y += &x;
                return Ok(());
            }
            25 => {
                let mut parts: Vec<_> = a.view_mut()?.into_parts(axis)?.collect();
                if let [first, .., last] = &mut parts[..] {
                    first.assign(&*last)?;
                    std::mem::swap(first, last);
                    last.fill(1)?;
                }
                return Ok(());
            }
            26 => {
                let k = rng.between(-3, 3);
                return a.view_mut()?.into_diagonal(k)?.assign(&other);
            }
            27 => {
                if let Ok(mut view) = a.typed_mut::<f64>() {
                    change_through_references(view.iter_mut());
                }
                if let Ok(mut view) = a.typed_mut::<bool>() {
                    view.iter_mut().for_each(|x| *x = !*x);
                }
                if let Some(slice) = a.typed_mut::<i64>()?.as_slice_mut() {
                    slice.sort_unstable();
                }
                return Ok(());
            }
            28 => ADD.call((&*a, &other), options(rng, &mask))?,
            29 => ADD.call((&other, 1), options(rng, &mask))?,
            30 => return ADD.call_into((&other, a.clone()), a, options(rng, &mask)),
            31 => return SQRT.call_into(a.t(), a, options(rng, &mask)),
            32 => return SUBTRACT.update(a, other, options(rng, &mask)),
            33 => return ADD.at(a, index(rng, a, false), other),
            34 => match rng.below(4) {
                0 => ADD.reduce(&*a, np::axis(axis).where_(&mask))?,
                1 => MAXIMUM.reduce(&*a, np::axis(None).initial(3))?,
                2 => LOGICAL_AND.reduce(&*a, np::axis([0, 1]).keepdims(true))?,
                _ => ADD.reduce(&*a, np::axis(axis).dtype(dtype(rng)))?,
            },
            35 => ADD.accumulate(&*a, axis)?,
            36 => MAXIMUM.reduceat(&*a, [rng.below(3), rng.below(3), 0], axis)?,
            37 if a.size() * other.size() < 100_000 => EQUAL.outer(&*a, &other)?,
            38 => np::concatenate((&*a, &other), axis)?,
            39 => np::concatenate([a.t(), other.view(), a.view()], None)?,
            40 => np::stack([&*a, &*a, &other], axis)?,
            41 => np::sort(&*a, axis)?,
            42 => np::argsort(&*a, None)?,
            43 => {
                let found = np::nonzero(&*a)?;
                let chosen = a.get(&found)?.into_owned();
                a.set(found, 0)?;
                chosen
            }
            44 => match DIVMOD.call((&*a, &other), ())? {
                (quotient, remainder) if rng.one_in(2) => quotient - remainder,
                (_, remainder) => remainder,
            },
            45 if !is_text => std::mem::take(a) * other,
            46 => a.mean(np::axis(axis))? + a.max(())?,
            47 | 48 => {
                let places = rng.integers(4, -3, 8);
                let mode = rng.pick(&[ClipMode::Raise, ClipMode::Wrap, ClipMode::Clip]);
                let source = match rng.one_in(3) {
                    true => a.t().into_owned(),
                    false => other,
                };
                return match rng.below(6) {
                    0 => np::copyto(a, source, CopyTo::new().where_(&mask)),
                    1 => np::copyto(a, source, np::Casting::Unsafe),
                    2 => np::put(a, places, source, mode),
                    3 => np::putmask(a, mask, source),
                    4 => np::place(a, mask, source),
                    _ => np::put_along_axis(a, np::argsort(&source, 0)?, source, 0),
                };
            }
            49 => np::insert(&*a, rng.integers(3, -2, 3), &other, axis)?,
            50 => np::delete(&*a, rng.integers(3, -2, 3), axis)?,
            51 => {
                a.resize(shape(rng))?;
                return Ok(());
            }
            52 => {
                let width = [rng.between(0, 3), rng.between(0, 3)];
                let mode =
                    rng.pick(&["constant", "edge", "linear_ramp", "mean", "reflect", "wrap"]);
                np::pad(&*a, width, mode)?
            }
            53 => np::choose(a.not_equal(0), (&other, &*a), ())?,
            54 => np::block(((&*a, &other), (other.t(), a.t())))?,
            _ => {
                if let Ok(numbers) = std::mem::take(a).into_vec::<f64>() {
                    *a = np::array(numbers);
                }
                return Ok(());
            }
        };
        if new.size() < 50_000 {
            let place = rng.below(arrays.len());
            match arrays.len() < 6 {
                true => arrays.push(new),
                false => arrays[place] = new,
            }
        }
        Ok(())
    }

    /// Reads some of the arrays.
    fn look(&mut self) {
        if let Some(a) = self.arrays.last()
            && self.rng.one_in(4)
        {
            look(a);
        }
        if !self.views.is_empty() && self.rng.one_in(8) {
            look(&self.views.remove(0));
        }
    }
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |text| text.parse().unwrap())
}

/// The text of a panic.
fn message(panic: Box<dyn std::any::Any + Send>) -> String {
    match panic.downcast::<String>() {
        Ok(text) => *text,
        Err(panic) => panic.downcast_ref::<&str>().unwrap_or(&"").to_string(),
    }
}

#[test]
fn random_programs() {
    let first = setting("FIRST", 0);
    let count = setting("COUNT", if cfg!(miri) { 1 } else { 200 });
    let steps = setting("STEPS", 40);
    std::panic::set_hook(Box::new(|_| {}));
    let (mut successes, mut problems) = (0, Vec::new());
    for seed in first..first + count {
        let mut program = Program::new(seed);
        for step in 1..=steps {
            match catch_unwind(AssertUnwindSafe(|| program.step())) {
                Ok(result) => successes += u64::from(result.is_ok()),
                Err(panic) => {
                    // Operators panic with the error that a function would return.
                    let text = message(panic);
                    if !text.contains("Error: ") {
                        problems.push(format!("FIRST={seed} COUNT=1 STEPS={step}: {text}"));
                    }
                }
            }
            program.look();
        }
        program.arrays.iter().for_each(|a| look(a));
        program.views.iter().for_each(look);
    }
    // The next test of this process, if there is one, may say what goes wrong.
    drop(std::panic::take_hook());
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    // Otherwise the programs are not worth much.
    assert!(successes * 3 > count * steps, "{successes} operations");
}
