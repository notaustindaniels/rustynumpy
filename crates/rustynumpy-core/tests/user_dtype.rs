//! Dtypes that are defined outside of the crate: fractions as a legacy class, and numbers with a
//! scale as a parametric class of the new kind.
//!
//! The first one is like `rational` of NumPy's module `_rational_tests`, with which the expected
//! results were found, and the second one like its `_ScaledFloatTestDType`.

use rustynumpy_core::alloc::Allocated;
use rustynumpy_core::dtype::user::{
    Cast, ElementFns, Layout, LegacyCast, LegacyClass, Resolved, SortMethod, UserClass, add_cast,
    register,
};
use rustynumpy_core::dtype::{
    ByteOrder, ByteOrderChange, DTypeClass, ItemFlags, OpType, can_cast_types, promote_types,
    result_type,
};
use rustynumpy_core::flags::{SearchSide, SortFlags};
use rustynumpy_core::select;
use rustynumpy_core::transfer::{LoopFlags, Transfer, assign_array, to_new};
use rustynumpy_core::ufunc::accumulate::{AccumulateArgs, prepare_accumulate};
use rustynumpy_core::ufunc::exec::{CallArgs, Input, prepare};
use rustynumpy_core::ufunc::reduce::{ReduceArgs, prepare_reduce};
use rustynumpy_core::ufunc::{LoopFn, Ufunc, registry};
use rustynumpy_core::{Casting, DType, Element, Error, Order, RawArray, Result, TypeNum, products};
use std::cmp::Ordering;
use std::ffi::{c_int, c_long, c_longlong};
use std::fmt::{Display, Write};
use std::sync::{Arc, LazyLock};

fn dt(text: &str) -> DType {
    DType::parse(text).unwrap()
}

fn find(name: &str) -> &'static Ufunc {
    registry::get(name).unwrap()
}

fn describe<T: Display>(result: Result<T>) -> String {
    match result {
        Ok(value) => value.to_string(),
        Err(error) => format!("{:?}Error: {}", error.kind(), error.message()),
    }
}

// --- Fractions ---

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
struct Fraction {
    n: i32,
    /// The denominator less one, so that zeroed memory is a number.
    less: i32,
}

impl Fraction {
    fn new(n: i64, d: i64) -> Fraction {
        fn gcd(a: i64, b: i64) -> i64 {
            if b == 0 { a.abs() } else { gcd(b, a % b) }
        }
        let g = gcd(n, d) * d.signum();
        Fraction {
            n: (n / g) as i32,
            less: (d / g) as i32 - 1,
        }
    }

    fn parts(self) -> (i64, i64) {
        (self.n as i64, self.less as i64 + 1)
    }

    fn compare(self, other: Fraction) -> Ordering {
        let ((a, b), (c, d)) = (self.parts(), other.parts());
        (a * d).cmp(&(c * b))
    }

    fn add(self, other: Fraction) -> Fraction {
        let ((a, b), (c, d)) = (self.parts(), other.parts());
        Fraction::new(a * d + b * c, b * d)
    }

    fn multiply(self, other: Fraction) -> Fraction {
        let ((a, b), (c, d)) = (self.parts(), other.parts());
        Fraction::new(a * c, b * d)
    }
}

impl Display for Fraction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.parts() {
            (n, 1) => write!(f, "{n}"),
            (n, d) => write!(f, "{n}/{d}"),
        }
    }
}

/// # Safety
/// There must be `n` aligned elements.
unsafe fn elements<'a, T>(data: *const u8, n: usize) -> &'a [T] {
    assert!(data.cast::<T>().is_aligned());
    // SAFETY: guaranteed by the caller.
    unsafe { std::slice::from_raw_parts(data.cast(), n) }
}

/// # Safety
/// See [`elements`].
unsafe fn compare(a: *const u8, b: *const u8) -> Ordering {
    // SAFETY: guaranteed by the caller.
    unsafe { elements::<Fraction>(a, 1)[0].compare(elements(b, 1)[0]) }
}

/// # Safety
/// See [`elements`].
unsafe fn argmax(data: *const u8, n: usize) -> usize {
    // SAFETY: guaranteed by the caller.
    let items: &[Fraction] = unsafe { elements(data, n) };
    let later = |&a: &usize, &b: &usize| items[a].compare(items[b]).then(b.cmp(&a));
    (0..n).max_by(later).unwrap()
}

/// # Safety
/// See [`elements`].
unsafe fn argmin(data: *const u8, n: usize) -> usize {
    // SAFETY: guaranteed by the caller.
    let items: &[Fraction] = unsafe { elements(data, n) };
    (0..n).min_by(|&a, &b| items[a].compare(items[b])).unwrap()
}

/// # Safety
/// There must be an element, which need not be aligned.
unsafe fn nonzero(item: *const u8) -> bool {
    // SAFETY: guaranteed by the caller.
    unsafe { item.cast::<i32>().read_unaligned() != 0 }
}

/// # Safety
/// As for [`nonzero`], but the element has to be writable.
unsafe fn swap(item: *mut u8) {
    let parts = item.cast::<[i32; 2]>();
    // SAFETY: guaranteed by the caller.
    unsafe { parts.write_unaligned(parts.read_unaligned().map(i32::swap_bytes)) };
}

/// # Safety
/// See [`DotFn`](rustynumpy_core::loops::DotFn).
unsafe fn dot(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) -> Result<()> {
    let mut sum = Fraction::new(0, 1);
    for i in 0..n as isize {
        // SAFETY: guaranteed by the caller.
        let (a, b) = unsafe {
            (
                a.offset(i * sa).cast::<Fraction>().read(),
                b.offset(i * sb).cast::<Fraction>().read(),
            )
        };
        sum = sum.add(a.multiply(b));
    }
    // SAFETY: as above.
    unsafe { out.cast::<Fraction>().write(sum) };
    Ok(())
}

const FUNCTIONS: ElementFns = ElementFns {
    compare: Some(compare),
    nonzero: Some(nonzero),
    argmax: Some(argmax),
    argmin: Some(argmin),
    dot: Some(dot),
    fill: None,
    swap: Some(swap),
};

/// # Safety
/// See [`CastFn`](rustynumpy_core::dtype::user::CastFn).
unsafe fn from_integers<T: Copy + Into<i64>>(from: *const u8, to: *mut u8, n: usize) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    for (i, &value) in unsafe { elements::<T>(from, n) }.iter().enumerate() {
        let value = i32::try_from(value.into())
            .map_err(|_| Error::overflow("overflow in rational arithmetic"))?;
        // SAFETY: as above.
        unsafe {
            to.cast::<Fraction>()
                .add(i)
                .write(Fraction { n: value, less: 0 })
        };
    }
    Ok(())
}

/// # Safety
/// See [`CastFn`](rustynumpy_core::dtype::user::CastFn).
unsafe fn to_floats(from: *const u8, to: *mut u8, n: usize) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    for (i, value) in unsafe { elements::<Fraction>(from, n) }.iter().enumerate() {
        let (n, d) = value.parts();
        // SAFETY: as above.
        unsafe { to.cast::<f64>().add(i).write(n as f64 / d as f64) };
    }
    Ok(())
}

/// # Safety
/// See [`CastFn`](rustynumpy_core::dtype::user::CastFn).
unsafe fn to_integers(from: *const u8, to: *mut u8, n: usize) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    for (i, value) in unsafe { elements::<Fraction>(from, n) }.iter().enumerate() {
        let (n, d) = value.parts();
        // SAFETY: as above.
        unsafe { to.cast::<i64>().add(i).write(n / d) };
    }
    Ok(())
}

/// # Safety
/// See [`Kernel`](rustynumpy_core::ufunc::Kernel).
unsafe fn binary<T>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    f: fn(Fraction, Fraction) -> T,
) {
    for i in 0..dims[0] {
        let [a, b, out] = [0, 1, 2].map(|k| args[k].wrapping_offset(i * steps[k]));
        // SAFETY: guaranteed by the caller.
        unsafe {
            let result = f(elements(a, 1)[0], elements(b, 1)[0]);
            out.cast::<T>().write(result);
        }
    }
}

/// # Safety
/// See [`Kernel`](rustynumpy_core::ufunc::Kernel).
unsafe fn add_loop(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: guaranteed by the caller.
    unsafe { binary(args, dims, steps, Fraction::add) }
}

/// # Safety
/// See [`Kernel`](rustynumpy_core::ufunc::Kernel).
unsafe fn multiply_loop(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: guaranteed by the caller.
    unsafe { binary(args, dims, steps, Fraction::multiply) }
}

/// # Safety
/// See [`Kernel`](rustynumpy_core::ufunc::Kernel).
unsafe fn maximum_loop(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let max = |a: Fraction, b: Fraction| if a.compare(b).is_lt() { b } else { a };
    // SAFETY: guaranteed by the caller.
    unsafe { binary(args, dims, steps, max) }
}

/// # Safety
/// See [`Kernel`](rustynumpy_core::ufunc::Kernel).
unsafe fn less_loop(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: guaranteed by the caller.
    unsafe { binary(args, dims, steps, |a, b| a.compare(b).is_lt()) }
}

static FRACTION: LazyLock<TypeNum> = LazyLock::new(|| {
    let layout = Layout {
        byteorder: ByteOrder::Native,
        flags: ItemFlags::NEEDS_PYAPI | ItemFlags::USE_GETITEM | ItemFlags::USE_SETITEM,
        ..Layout::of::<Fraction>()
    };
    // SAFETY: all functions work for any bits, and only use the elements they are given.
    unsafe {
        let class = LegacyClass::new("fraction", b'V', b'r', FUNCTIONS);
        let num = register(class, layout).unwrap();
        let from = |other: TypeNum, func| {
            add_cast(other, num, LegacyCast::new(other, num, func, true)).unwrap();
        };
        from(TypeNum::Byte, from_integers::<i8>);
        from(TypeNum::Short, from_integers::<i16>);
        from(TypeNum::Int, from_integers::<c_int>);
        from(TypeNum::Long, from_integers::<c_long>);
        from(TypeNum::LongLong, from_integers::<c_longlong>);
        let to = |other: TypeNum, func, is_safe| {
            add_cast(num, other, LegacyCast::new(num, other, func, is_safe)).unwrap();
        };
        to(TypeNum::Double, to_floats, true);
        to(TypeNum::INT64, to_integers, false);

        let add = |name: &str, types: &[TypeNum], kernel| {
            let result = find(name).register_loop(num, types, LoopFn::Kernel(kernel), None);
            result.unwrap();
        };
        add("add", &[num; 3], add_loop);
        add("multiply", &[num; 3], multiply_loop);
        add("maximum", &[num; 3], maximum_loop);
        add("less", &[num, num, TypeNum::Bool], less_loop);
        num
    }
});

fn fraction() -> DType {
    (*FRACTION).into()
}

const VALUES: [(i64, i64); 5] = [(1, 2), (-3, 4), (5, 1), (0, 1), (2, 3)];

/// The numbers from above.
fn fractions() -> Allocated {
    let array = Allocated::zeros(&[5], fraction(), Order::C).unwrap();
    for (i, (n, d)) in VALUES.into_iter().enumerate() {
        // SAFETY: there is room for five elements.
        unsafe {
            array
                .raw()
                .data
                .cast::<Fraction>()
                .add(i)
                .write(Fraction::new(n, d))
        };
    }
    array
}

/// `np.arange(n, dtype=dtype)`
fn arange(n: isize, dtype: &str) -> Allocated {
    let values: Vec<i64> = (0..n as i64).collect();
    let source = borrow(&values);
    // SAFETY: the array is alive.
    unsafe { to_new(&source, &dt(dtype), Order::C).unwrap() }
}

fn borrow<T: Element>(values: &[T]) -> RawArray {
    let data = values.as_ptr().cast_mut().cast();
    RawArray::contiguous(data, &[values.len() as isize], DType::of::<T>(), false)
}

/// The same numbers in the opposite byte order and one byte after an aligned address.
fn unusual(array: &RawArray) -> (RawArray, Vec<u128>) {
    let mut memory = vec![0; array.nbytes() / 16 + 2];
    let data = memory.as_mut_ptr().cast::<u8>().wrapping_add(1);
    let dtype = array.dtype.new_byteorder(ByteOrderChange::Swap);
    let copy = RawArray::contiguous(data, &array.shape, dtype, true);
    // SAFETY: both arrays are alive.
    unsafe { assign_array(&copy, array, None, Casting::Equiv).unwrap() };
    (copy, memory)
}

/// The dtype and the elements.
fn show(array: &RawArray) -> String {
    fn list<T: Display + Copy>(array: &RawArray) -> String {
        // SAFETY: only used for the elements of this type of a new array.
        let items = unsafe { elements::<T>(array.data, array.size()) };
        items.iter().fold(String::new(), |mut text, item| {
            write!(text, " {item}").unwrap();
            text
        })
    }
    // SAFETY: the array is alive.
    let array = unsafe { to_new(array, &array.dtype.to_native(), Order::C).unwrap() };
    let array = array.raw();
    let items = match array.dtype.num() {
        num if num == *FRACTION => list::<Fraction>(array),
        num if num == *SCALED => list::<f64>(array),
        TypeNum::Bool => list::<bool>(array),
        TypeNum::Double => list::<f64>(array),
        TypeNum::INT64 => list::<i64>(array),
        other => panic!("cannot show {other:?}"),
    };
    format!("{}{items}", array.dtype)
}

fn call(name: &str, inputs: &[Input<'_>]) -> String {
    let args = CallArgs::new(inputs);
    // SAFETY: the arrays are alive.
    let result = prepare(find(name), &args).and_then(|call| unsafe { call.run() });
    describe(result.map(|outputs| show(outputs[0].as_ref().unwrap().raw())))
}

fn reduce(name: &str, array: &RawArray) -> String {
    let args = ReduceArgs::new(array);
    // SAFETY: the array is alive.
    let result = prepare_reduce(find(name), &args).and_then(|call| unsafe { call.run() });
    describe(result.map(|out| show(out.unwrap().raw())))
}

#[test]
fn a_legacy_dtype_describes_itself() {
    let dtype = fraction();
    let swapped = dtype.new_byteorder(ByteOrderChange::Swap);
    let texts = |dtype: &DType| {
        [
            dtype.typestr(),
            dtype.to_string(),
            format!("{dtype:?}"),
            dtype.name(),
        ]
    };
    assert_eq!(
        texts(&dtype),
        ["<V8", "fraction", "dtype(fraction)", "fraction"]
    );
    assert_eq!(
        texts(&swapped),
        [">V8", ">V8", "dtype(fraction)", "fraction"]
    );
    assert_eq!((dtype.itemsize(), dtype.alignment()), (8, 4));
    assert_eq!((dtype.kind(), dtype.char()), (b'V', b'r'));
    assert!(dtype.num().number() >= 256);
    assert_eq!(TypeNum::from_number(dtype.num().number()), Some(*FRACTION));
    assert!(dtype != swapped && dtype == swapped.to_native());
    assert!(dtype != dt("V8") && dt("V8") != dtype);
    assert!(!dtype.num().is_number() && !dtype.num().is_flexible());

    let fields = [("a", dtype), ("b", dt("i4"))];
    let record = DType::structured(fields, false).unwrap();
    assert_eq!(record.to_string(), "[('a', fraction), ('b', '<i4')]");
}

#[test]
fn legacy_dtypes_are_promoted_by_safe_casts() {
    let dtype = &fraction();
    let promote = |other: &str| {
        let other = dt(other);
        let results = [promote_types(dtype, &other), promote_types(&other, dtype)];
        let [a, b] = results.map(|result| result.map_or("none".into(), |d| d.to_string()));
        assert_eq!(a, b);
        a
    };
    for same in ["i1", "i2", "i4", "i8", "q"] {
        assert_eq!(promote(same), "fraction", "{same}");
    }
    assert_eq!([promote("f8"), promote("O")], ["float64", "object"]);
    for none in [
        "u1", "u8", "f4", "F", "D", "S5", "U5", "V8", "M8[s]", "m8[s]", "T",
    ] {
        assert_eq!(promote(none), "none", "{none}");
    }
    assert_eq!(
        describe(promote_types(dtype, &dt("u1"))),
        "DTypePromotionError: The DTypes <class 'numpy.dtype[fraction]'> and <class \
         'numpy.dtypes.UInt8DType'> do not have a common DType. For example they cannot be stored \
         in a single array unless the dtype is `object`."
    );
    let with = |others: &[&str]| {
        let mut dtypes = vec![dtype.clone()];
        dtypes.extend(others.iter().map(|other| dt(other)));
        let ops: Vec<_> = dtypes.into_iter().map(OpType::Concrete).collect();
        describe(result_type(&ops))
    };
    assert_eq!(with(&["i4", "i8"]), "fraction");
    assert_eq!(with(&["i4", "f8"]), "float64");
}

#[test]
fn casts_of_a_legacy_dtype() {
    const LEVELS: [Casting; 5] = [
        Casting::No,
        Casting::Equiv,
        Casting::Safe,
        Casting::SameKind,
        Casting::Unsafe,
    ];
    /// The first level that allows the cast.
    fn level(from: &DType, to: &DType) -> Option<Casting> {
        LEVELS
            .into_iter()
            .find(|&level| can_cast_types(from, to, level))
    }
    let dtype = &fraction();
    let swapped = &dtype.new_byteorder(ByteOrderChange::Swap);
    let levels = |other: &str| (level(dtype, &dt(other)), level(&dt(other), dtype));
    assert_eq!(levels("i8"), (Some(Casting::Unsafe), Some(Casting::Safe)));
    assert_eq!(levels("i4"), (None, Some(Casting::Safe)));
    assert_eq!(levels("f8"), (Some(Casting::Safe), None));
    assert_eq!(levels(">f8"), (Some(Casting::Safe), None));
    assert_eq!(levels("V8"), (Some(Casting::Safe), Some(Casting::Unsafe)));
    assert_eq!(levels("V4"), (Some(Casting::Unsafe), Some(Casting::Unsafe)));
    assert_eq!(levels("O"), (Some(Casting::Safe), Some(Casting::Unsafe)));
    for none in ["u8", "f4", "D", "S5", "U5", "M8[s]", "T"] {
        assert_eq!(levels(none), (None, None), "{none}");
    }
    // The two are not the same, but NumPy does not look that closely.
    assert_eq!(level(dtype, swapped), Some(Casting::No));
    assert_eq!(level(swapped, swapped), Some(Casting::No));
    assert_eq!(level(swapped, &dt("f8")), Some(Casting::Safe));

    // More elements than fit into one block, in all orders and alignments.
    let numbers = arange(1000, "i8");
    let numbers = numbers.raw();
    let cast = |array: &RawArray, dtype: &DType| {
        // SAFETY: the arrays are alive.
        unsafe { to_new(array, dtype, Order::C).unwrap() }
    };
    let expected = show(cast(numbers, dtype).raw());
    let (odd, _memory) = unusual(numbers);
    for from in [numbers, &odd] {
        for to in [dtype, swapped] {
            let result = cast(from, to);
            assert_eq!(show(result.raw()), expected);
            let (odd, _memory) = unusual(result.raw());
            for array in [result.raw(), &odd] {
                assert_eq!(show(cast(array, &dt("i8")).raw()), show(numbers));
                let floats = cast(array, &dt(">f8"));
                assert_eq!(show(floats.raw()), show(cast(numbers, &dt("f8")).raw()));
            }
        }
    }
    let values = fractions();
    assert_eq!(show(cast(values.raw(), &dt("i8")).raw()), "int64 0 0 5 0 0");

    let fail = |from: &RawArray, to: &DType| {
        // SAFETY: as above.
        describe(unsafe { to_new(from, to, Order::C) }.map(|_| "a result"))
    };
    let large = [1_i64, i64::MAX];
    assert_eq!(
        fail(&borrow(&large), dtype),
        "OverflowError: overflow in rational arithmetic"
    );
    assert_eq!(
        fail(values.raw(), &dt("V8")),
        "ValueError: No cast function available."
    );
}

#[test]
fn ufuncs_use_the_loops_of_a_legacy_dtype() {
    let values = fractions();
    let values = values.raw();
    let with = |name: &str, dtype: &str| {
        let numbers = arange(5, dtype);
        call(name, &[values.into(), numbers.raw().into()])
    };
    assert_eq!(
        call("add", &[values.into(), values.into()]),
        "fraction 1 -3/2 10 0 4/3"
    );
    assert_eq!(with("add", "i8"), "fraction 1/2 1/4 7 3 14/3");
    assert_eq!(with("add", ">i2"), "fraction 1/2 1/4 7 3 14/3");
    assert_eq!(with("less", "i4"), "bool false true false true true");
    // Both are cast to numbers that they have in common.
    assert_eq!(
        with("multiply", "f8"),
        "float64 0 -0.75 10 0 2.6666666666666665"
    );
    assert_eq!(with("multiply", "u8"), with("multiply", "f8"));

    let (odd, _memory) = unusual(values);
    assert_eq!(
        call("add", &[(&odd).into(), values.into()]),
        "fraction 1 -3/2 10 0 4/3"
    );
    assert_eq!(
        call("bitwise_and", &[values.into(), values.into()]),
        "TypeError: ufunc 'bitwise_and' not supported for the input types, and the inputs could \
         not be safely coerced to any supported types according to the casting rule ''safe''"
    );

    let with_signature = |signature: &[Option<TypeNum>], casting| {
        let numbers = arange(5, "f8");
        let inputs = [values.into(), numbers.raw().into()];
        let class = |num: &Option<TypeNum>| num.map(DTypeClass::Num);
        let args = CallArgs {
            signature: &signature.iter().map(class).collect::<Vec<_>>(),
            casting,
            ..CallArgs::new(&inputs)
        };
        // SAFETY: the arrays are alive.
        let result = prepare(find("add"), &args).and_then(|call| unsafe { call.run() });
        describe(result.map(|outputs| show(outputs[0].as_ref().unwrap().raw())))
    };
    let own = Some(*FRACTION);
    assert_eq!(
        with_signature(&[None, None, own], Casting::Unsafe),
        "TypeError: found a user loop for ufunc 'add' matching the type-tuple, but the inputs \
         and/or outputs could not be cast according to the casting rule"
    );
    let double = Some(TypeNum::Double);
    assert_eq!(
        with_signature(&[double; 3], Casting::SameKind),
        "float64 0.5 0.25 7 3 4.666666666666667"
    );
}

#[test]
fn reductions_of_a_legacy_dtype() {
    let values = fractions();
    let empty = Allocated::zeros(&[0], fraction(), Order::C).unwrap();
    assert_eq!(reduce("add", values.raw()), "fraction 65/12");
    assert_eq!(reduce("add", empty.raw()), "fraction 0");
    assert_eq!(reduce("multiply", empty.raw()), "fraction 1");
    assert_eq!(reduce("maximum", values.raw()), "fraction 5");
    assert_eq!(
        reduce("maximum", empty.raw()),
        "ValueError: zero-size array to reduction operation maximum which has no identity"
    );
    let (odd, _memory) = unusual(values.raw());
    assert_eq!(reduce("add", &odd), "fraction 65/12");

    let args = AccumulateArgs::new(values.raw());
    // SAFETY: the array is alive.
    let sums = unsafe {
        prepare_accumulate(find("add"), &args)
            .unwrap()
            .run()
            .unwrap()
    };
    assert_eq!(
        show(sums.unwrap().raw()),
        "fraction 1/2 -1/4 19/4 19/4 65/12"
    );
}

#[test]
fn sorting_and_searching_fractions() {
    let values = fractions();
    let (odd, _memory) = unusual(values.raw());
    for array in [values.raw(), &odd] {
        // SAFETY: the arrays are alive.
        unsafe {
            let sorted = to_new(array, &array.dtype, Order::C).unwrap();
            select::sort(sorted.raw(), -1, SortFlags::NONE).unwrap();
            assert_eq!(show(sorted.raw()), "fraction -3/4 0 1/2 2/3 5");
            let order = select::argsort(array, Some(-1), SortFlags::STABLE).unwrap();
            assert_eq!(show(order.raw()), "int64 1 3 0 4 2");
            assert_eq!(
                describe(select::sort(sorted.raw(), -1, SortFlags::DESCENDING).map(|()| "")),
                "TypeError: no current sort function meets the requirements"
            );
            let order = select::lexsort(&[array], -1).unwrap();
            assert_eq!(show(order.raw()), "int64 1 3 0 4 2");
            let kth = [2_i64];
            let order = select::argpartition(array, &borrow(&kth), Some(0)).unwrap();
            assert_eq!(elements::<i64>(order.raw().data, 5)[2], 0);

            let keys = arange(3, "i8");
            let found = select::searchsorted(sorted.raw(), keys.raw(), SearchSide::Left, None);
            assert_eq!(show(found.unwrap().raw()), "int64 1 4 4");
            let largest = select::argmax(array, None, None, false).unwrap().unwrap();
            let smallest = select::argmin(array, None, None, false).unwrap().unwrap();
            assert_eq!(show(largest.raw()), "int64 2");
            assert_eq!(show(smallest.raw()), "int64 1");
            assert_eq!(select::count_nonzero(array).unwrap(), 4);
        }
    }
    // SAFETY: as above.
    unsafe {
        let product = products::dot(values.raw(), values.raw()).unwrap();
        assert_eq!(show(product.raw()), "fraction 3781/144");
        let numbers = to_new(arange(5, "i4").raw(), &fraction(), Order::C).unwrap();
        let product = products::dot(values.raw(), numbers.raw()).unwrap();
        assert_eq!(show(product.raw()), "fraction 143/12");
    }
}

#[test]
fn structs_with_fractions() {
    // The fractions are neither aligned nor in native byte order.
    let swapped = fraction().new_byteorder(ByteOrderChange::Swap);
    let record = DType::structured([("a", dt("i1")), ("b", swapped)], false).unwrap();
    let rows = Allocated::zeros(&[5], record.clone(), Order::C).unwrap();
    let field = RawArray::new(
        rows.raw().data.wrapping_add(1),
        &[5],
        &[record.itemsize() as isize],
        record.fields().unwrap()[1].dtype.clone(),
        true,
    );
    // SAFETY: the arrays are alive.
    unsafe {
        assign_array(&field, fractions().raw(), None, Casting::Equiv).unwrap();
        let order = select::argsort(rows.raw(), Some(0), SortFlags::NONE).unwrap();
        assert_eq!(show(order.raw()), "int64 1 3 0 4 2");
        assert_eq!(select::count_nonzero(rows.raw()).unwrap(), 4);
        select::sort(rows.raw(), 0, SortFlags::NONE).unwrap();
    }
    assert_eq!(show(&field), "fraction -3/4 0 1/2 2/3 5");
}

#[test]
fn a_legacy_class_without_functions() {
    let class = LegacyClass::new("bare", b'V', b'x', ElementFns::default());
    // SAFETY: there are no functions.
    let num = unsafe { register(class, Layout::of::<u16>()).unwrap() };
    let array = Allocated::zeros(&[3], num.into(), Order::C).unwrap();
    let array = array.raw();
    let not_ordered = "TypeError: data type not ordered";
    let no_compare = "TypeError: type does not have compare function";
    let no_match = "TypeError: compare not supported for type";
    fn message<T>(result: Result<T>) -> String {
        describe(result.map(|_| "a result"))
    }
    // SAFETY: the arrays are alive.
    unsafe {
        assert_eq!(message(select::sort(array, 0, SortFlags::NONE)), no_compare);
        assert_eq!(
            message(select::sort(array, 0, SortFlags::DESCENDING)),
            no_compare
        );
        assert_eq!(
            message(select::argsort(array, None, SortFlags::NONE)),
            no_compare
        );
        assert_eq!(
            message(select::argmax(array, None, None, false)),
            not_ordered
        );
        let kth = [1_i64];
        assert_eq!(
            message(select::partition(array, &borrow(&kth), 0)),
            no_compare
        );
        let found = select::searchsorted(array, array, SearchSide::Left, None);
        assert_eq!(message(found), no_match);
        let number = arange(3, "i8");
        assert_eq!(
            message(select::lexsort(&[number.raw(), array], 0)),
            "TypeError: item 1 type does not have compare function"
        );
        assert_eq!(
            message(products::dot(array, array)),
            "ValueError: dot not available for this type"
        );
        // Elements are true if any bit is set.
        array.data.cast::<u16>().add(1).write(256);
        assert_eq!(select::count_nonzero(array).unwrap(), 1);
    }
    assert_eq!(
        message(array.dtype.check_swappable()),
        "TypeError: dtype bare does not implement copyswap"
    );

    // Structs can be compared as long as the fields before decide.
    let record = DType::structured([("a", dt("u2")), ("b", num.into())], false).unwrap();
    let rows = Allocated::zeros(&[2], record, Order::C).unwrap();
    let no_order = "TypeError: dtype bare does not support comparison";
    // SAFETY: as above.
    unsafe {
        assert_eq!(
            message(select::sort(rows.raw(), 0, SortFlags::NONE)),
            no_order
        );
        rows.raw().data.cast::<u16>().write(7);
        select::sort(rows.raw(), 0, SortFlags::NONE).unwrap();
        assert_eq!(elements::<u16>(rows.raw().data, 4), [0, 0, 7, 0]);
    }
}

#[test]
fn what_cannot_be_registered() {
    let register = |itemsize, alignment, flags, byteorder| {
        let layout = Layout {
            itemsize,
            alignment,
            byteorder,
            flags,
            params: None,
        };
        let class = LegacyClass::new("odd", b'V', b'o', ElementFns::default());
        // SAFETY: there are no functions.
        describe(unsafe { register(class, layout) }.map(|_| "a type"))
    };
    let none = (ItemFlags::NONE, ByteOrder::NotApplicable);
    assert_eq!(
        register(0, 1, none.0, none.1),
        "ValueError: cannot register a flexible data-type"
    );
    for (itemsize, alignment) in [(8, 3), (32, 32), (6, 4), (4, 0)] {
        let message = register(itemsize, alignment, none.0, none.1);
        assert!(
            message.starts_with("ValueError: cannot register"),
            "{message}"
        );
    }
    assert!(register(8, 8, ItemFlags::REFCOUNT, none.1).starts_with("NotImplementedError"));
    assert_eq!(
        register(8, 8, none.0, ByteOrder::Native),
        "ValueError: a required array function is missing."
    );

    let cast = |from, to| {
        let cast = LegacyCast::new(from, to, to_floats, true);
        // SAFETY: this fails.
        describe(unsafe { add_cast(from, to, cast) }.map(|()| "a cast"))
    };
    let own = *FRACTION;
    assert_eq!(
        cast(own, TypeNum::Double),
        "RuntimeError: A cast was already added for <class 'numpy.dtype[fraction]'> -> <class \
         'numpy.dtypes.Float64DType'>. (method: legacy_cast)"
    );
    assert!(cast(own, TypeNum::Object).starts_with("RuntimeError"));
    assert!(cast(TypeNum::INT64, TypeNum::Double).starts_with("ValueError"));

    let add = |main, types: &[TypeNum]| {
        let func = LoopFn::Kernel(add_loop);
        // SAFETY: this fails.
        describe(unsafe { find("add").register_loop(main, types, func, None) }.map(|()| "a loop"))
    };
    let unknown = "TypeError: unknown user-defined type";
    assert_eq!(add(TypeNum::Double, &[TypeNum::Double; 3]), unknown);
    assert_eq!(add(*SCALED, &[*SCALED; 3]), unknown);
}

// --- Numbers with a scale ---

/// The memory has a `f64`, and the value is that times the scale of the dtype.
struct Scaled;

fn scale(dtype: &DType) -> f64 {
    let params = dtype.user_params().unwrap();
    *params.downcast_ref::<f64>().unwrap()
}

fn scaled(scale: f64) -> DType {
    DType::from(*SCALED).with_user_params(Arc::new(scale))
}

impl UserClass for Scaled {
    fn name(&self) -> &str {
        "test.Scaled"
    }

    fn is_parametric(&self) -> bool {
        true
    }

    fn is_numeric(&self) -> bool {
        true
    }

    fn common_dtype(&self, own: TypeNum, other: DTypeClass) -> Option<DTypeClass> {
        (other == DTypeClass::Num(TypeNum::Double)).then_some(DTypeClass::Num(own))
    }

    fn common_instance(&self, a: &DType, b: &DType) -> Result<DType> {
        Ok(if scale(a) >= scale(b) { a } else { b }.clone())
    }

    fn describe(&self, dtype: &DType) -> String {
        format!("Scaled({:?})", scale(dtype))
    }

    fn sort(&self) -> Option<&dyn SortMethod> {
        Some(&Descending)
    }
}

/// Always sorts the largest first, to be seen to be used.
struct Descending;

impl SortMethod for Descending {
    fn check(&self, flags: SortFlags) -> Result<()> {
        match flags == SortFlags::NONE {
            true => Ok(()),
            false => Err(Error::runtime("unsupported sort kind")),
        }
    }

    unsafe fn sort(&self, _: &DType, _: SortFlags, data: *mut u8, n: usize) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let items = unsafe { std::slice::from_raw_parts_mut(data.cast::<f64>(), n) };
        items.sort_by(|a, b| b.total_cmp(a));
        Ok(())
    }

    unsafe fn argsort(
        &self,
        _: &DType,
        _: SortFlags,
        data: *const u8,
        indices: &mut [isize],
    ) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let items: &[f64] = unsafe { elements(data, indices.len()) };
        indices.sort_by(|&a, &b| items[b as usize].total_cmp(&items[a as usize]));
        Ok(())
    }
}

/// Between two scales.
struct Rescale;

struct Multiply(f64);

impl Transfer for Multiply {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        for i in 0..n as isize {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let value = src.offset(i * ss).cast::<f64>().read_unaligned();
                let dst = dst.offset(i * ds).cast::<f64>();
                dst.write_unaligned(value * self.0);
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::UNALIGNED_OK
    }
}

impl Cast for Rescale {
    fn casting(&self) -> Casting {
        Casting::SameKind
    }

    fn resolve(&self, from: &DType, to: Option<&DType>) -> Result<Resolved> {
        let to = to.unwrap_or(from);
        let (safety, view_offset) = match (scale(from), scale(to)) {
            (a, b) if a == b => (Casting::No, Some(0)),
            (a, b) if a == -b => (Casting::Equiv, None),
            _ => (Casting::SameKind, None),
        };
        Ok(Resolved {
            from: from.clone(),
            to: to.clone(),
            safety,
            view_offset,
        })
    }

    fn transfer(&self, from: &DType, to: &DType) -> Result<Box<dyn Transfer>> {
        Ok(Box::new(Multiply(scale(from) / scale(to))))
    }
}

/// From and to `f64`: the instance with scale 1 is the same.
struct Same {
    to: TypeNum,
}

impl Cast for Same {
    fn casting(&self) -> Casting {
        Casting::SameKind
    }

    fn resolve(&self, from: &DType, _: Option<&DType>) -> Result<Resolved> {
        Ok(Resolved {
            from: from.num().into(),
            to: self.to.into(),
            safety: Casting::No,
            view_offset: Some(0),
        })
    }

    fn transfer(&self, _: &DType, _: &DType) -> Result<Box<dyn Transfer>> {
        Ok(Box::new(Multiply(1.0)))
    }
}

static SCALED: LazyLock<TypeNum> = LazyLock::new(|| {
    let layout = Layout {
        params: Some(Arc::new(1.0)),
        ..Layout::of::<f64>()
    };
    // SAFETY: the casts and the sort work for any bits, and offsets of 0 are right for numbers
    // that are the same.
    unsafe {
        let num = register(Scaled, layout).unwrap();
        add_cast(num, num, Rescale).unwrap();
        let double = TypeNum::Double;
        add_cast(num, double, Same { to: double }).unwrap();
        add_cast(double, num, Same { to: num }).unwrap();
        num
    }
});

#[test]
fn a_parametric_dtype() {
    let (one, two, minus) = (scaled(1.0), scaled(2.0), scaled(-2.0));
    let texts = [
        two.typestr(),
        two.to_string(),
        format!("{two:?}"),
        two.name(),
    ];
    assert_eq!(
        texts,
        ["Scaled(2.0)", "Scaled(2.0)", "Scaled(2.0)", "Scaled64"]
    );
    assert_eq!((two.kind(), two.char(), two.num().number()), (b'V', 0, -1));
    assert_eq!(TypeNum::from_number(-1), None);

    let promote = |a: &DType, b: &DType| describe(promote_types(a, b));
    assert_eq!(promote(&one, &two), "Scaled(2.0)");
    assert_eq!(promote(&minus, &one), "Scaled(1.0)");
    assert_eq!(promote(&two, &dt("f8")), "Scaled(2.0)");
    assert_eq!(promote(&dt("f8"), &minus), "Scaled(1.0)");
    assert!(promote(&dt("f4"), &one).starts_with("DTypePromotionError"));
    assert!(promote(&dt("i8"), &one).starts_with("DTypePromotionError"));

    let can = |a: &DType, b: &DType, casting| can_cast_types(a, b, casting);
    assert!(can(&two, &scaled(2.0), Casting::No));
    assert!(!can(&two, &minus, Casting::No) && can(&two, &minus, Casting::Equiv));
    assert!(!can(&one, &two, Casting::Safe) && can(&one, &two, Casting::SameKind));
    assert!(can(&one, &dt("f8"), Casting::No));
    assert!(!can(&one, &dt(">f8"), Casting::No) && can(&one, &dt(">f8"), Casting::Equiv));
    assert!(!can(&two, &dt("f8"), Casting::Safe) && can(&two, &dt("f8"), Casting::SameKind));
    assert!(!can(&one, &dt("i8"), Casting::Unsafe));
}

#[test]
fn casts_between_scales() {
    let numbers = [1.0, 2.0, 3.0, 4.0];
    let two = &scaled(2.0);
    // SAFETY: the arrays are alive.
    unsafe {
        let doubled = to_new(&borrow(&numbers), two, Order::C).unwrap();
        assert_eq!(show(doubled.raw()), "Scaled(2.0) 0.5 1 1.5 2");
        let back = to_new(doubled.raw(), &dt("f8"), Order::C).unwrap();
        assert_eq!(show(back.raw()), "float64 1 2 3 4");
        // This takes a second step for the byte order.
        let swapped = to_new(doubled.raw(), &dt(">f8"), Order::C).unwrap();
        assert_eq!(show(swapped.raw()), "float64 1 2 3 4");
        let again = to_new(swapped.raw(), two, Order::C).unwrap();
        assert_eq!(show(again.raw()), "Scaled(2.0) 0.5 1 1.5 2");
    }
}

#[test]
fn a_class_that_sorts_itself() {
    let array = Allocated::zeros(&[2, 3], scaled(2.0), Order::C).unwrap();
    let array = array.raw();
    // SAFETY: the array is alive and has six elements.
    unsafe {
        array
            .data
            .cast::<[f64; 6]>()
            .write([1.0, 3.0, 2.0, 5.0, 4.0, 6.0]);
        let order = select::argsort(array, Some(1), SortFlags::NONE).unwrap();
        assert_eq!(show(order.raw()), "int64 1 2 0 2 0 1");
        select::sort(array, 1, SortFlags::NONE).unwrap();
        assert_eq!(show(array), "Scaled(2.0) 3 2 1 6 5 4");
        let result = select::sort(array, 0, SortFlags::STABLE);
        assert_eq!(
            describe(result.map(|()| "")),
            "RuntimeError: unsupported sort kind"
        );
        select::sort(array, 0, SortFlags::NONE).unwrap();
        assert_eq!(show(array), "Scaled(2.0) 6 5 4 3 2 1");
    }
}

#[test]
fn ufuncs_know_nothing_about_new_classes() {
    let array = Allocated::zeros(&[3], scaled(2.0), Order::C).unwrap();
    let array = array.raw();
    let message = call("subtract", &[array.into(), array.into()]);
    assert!(
        message.starts_with(
            "UFuncError: ufunc 'subtract' did not contain a loop with signature matching types"
        ),
        "{message}"
    );
}
