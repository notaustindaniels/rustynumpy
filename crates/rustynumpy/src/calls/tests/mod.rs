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

mod comparisons;
mod compiled;
mod copies;
mod dates;
mod indexing;
mod linalg;
mod products;
mod shapes;
mod sorting;
mod text;
mod ufuncs;

type Test = fn(&mut Rng) -> Result<()>;

/// Each function, with random arguments.
const TESTS: &[&[(&str, Test)]] = &[
    comparisons::TESTS,
    compiled::TESTS,
    copies::TESTS,
    dates::TESTS,
    indexing::TESTS,
    linalg::TESTS,
    products::TESTS,
    shapes::TESTS,
    sorting::TESTS,
    text::TESTS,
    ufuncs::TESTS,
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
/// Ufuncs that Miri can run. Others call functions like `exp`, which it does not know.
const WITHOUT_C_LIBRARY: [&str; 25] = [
    "add",
    "subtract",
    "multiply",
    "maximum",
    "minimum",
    "equal",
    "less",
    "negative",
    "absolute",
    "conjugate",
    "sign",
    "logical_and",
    "bitwise_xor",
    "left_shift",
    "isnan",
    "rint",
    "square",
    "str_len",
    "count",
    "find",
    "isalpha",
    "_strip_whitespace",
    "matmul",
    "vecdot",
    "gcd",
];

const NUMBERS: [&str; 8] = ["i8", "f8", "?", "i4", "f4", ">f8", "c16", "u1"];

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
        all.retain(|(name, _)| !cfg!(miri) || WITHOUT_C_LIBRARY.contains(name));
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
            "equal",
            "gcd",
            if cfg!(miri) { "less" } else { "hypot" },
            if cfg!(miri) { "less" } else { "logaddexp" },
            if cfg!(miri) { "less" } else { "power" },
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
    for (name, test) in TESTS.iter().copied().flatten() {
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
