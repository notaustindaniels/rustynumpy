//! Whole calls of the string ufuncs. The expected values are those of NumPy 2.5.3.

use crate::alloc::Allocated;
use crate::dtype::{DType, DTypeClass, TypeNum, cast_to_class};
use crate::error::Result;
use crate::flags::Order;
use crate::object::HostObject;
use crate::raw::RawArray;
use crate::transfer::to_new;
use crate::ufunc::accumulate::{AccumulateArgs, prepare_accumulate};
use crate::ufunc::dispatch::{OperandType, find_method};
use crate::ufunc::{LoopRequest, registry};
use crate::vstring::{self, Missing, VStringInfo};

/// The separator in these texts, where `~` is a missing string.
const NEXT: char = '|';

/// Strings with the same parameters as those of `StringDType(na_object=…)`.
fn strings(missing: Missing) -> DType {
    DType::vstring(VStringInfo::without_host(missing, true))
}

/// An object that is neither a string nor like NaN.
fn other() -> Missing {
    let object = std::ptr::dangling_mut();
    // SAFETY: nobody looks at the object, as there is no host.
    Missing::Other(unsafe { HostObject::from_owned(object) })
}

/// An array of `StringDType`.
pub(super) fn t(missing: Missing, items: &str) -> Allocated {
    let items: Vec<&str> = items.split(NEXT).collect();
    let array = Allocated::zeros(&[items.len() as isize], strings(missing), Order::C).unwrap();
    for (i, &item) in items.iter().enumerate() {
        let item = (item != "~").then_some(item);
        // SAFETY: the array has this element.
        unsafe { vstring::set(array.raw().data.add(i * vstring::ITEMSIZE), item) }.unwrap();
    }
    array
}

/// An array without missing strings.
fn plain(items: &str) -> Allocated {
    t(Missing::None, items)
}

/// An array of any dtype, given the elements as text.
pub(super) fn fixed(dtype: &str, items: &str) -> Allocated {
    let dtype: DType = dtype.parse().unwrap();
    // SAFETY: the array has valid elements.
    unsafe { to_new(plain(items).raw(), &dtype, Order::C) }.unwrap()
}

fn ints(values: &[i64]) -> Allocated {
    let shape = [values.len() as isize];
    let array = RawArray::contiguous(
        values.as_ptr().cast_mut().cast(),
        &shape,
        DType::of::<i64>(),
        false,
    );
    // SAFETY: the array describes the values.
    unsafe { to_new(&array, &DType::of::<i64>(), Order::C) }.unwrap()
}

/// The elements of any array as text.
pub(super) fn show(array: &RawArray) -> String {
    let texts;
    let array = if array.dtype.num() == TypeNum::VString {
        array
    } else {
        // SAFETY: the array has valid elements.
        texts = unsafe { to_new(array, &strings(Missing::None), Order::C) }.unwrap();
        texts.raw()
    };
    let items: Vec<&str> = (0..array.size())
        // SAFETY: the array has this element.
        .map(|i| unsafe { vstring::get(array.data.add(i * vstring::ITEMSIZE)) }.unwrap_or("~"))
        .collect();
    items.join(&NEXT.to_string())
}

/// Finds the loop of a ufunc, casts the inputs, and calls it.
fn outputs(name: &str, inputs: &[&Allocated], outs: &[&str]) -> Result<Vec<Allocated>> {
    let ufunc = registry::get(name).unwrap();
    let outs: Vec<DType> = outs.iter().map(|dtype| dtype.parse().unwrap()).collect();
    let mut given: Vec<Option<DType>> = inputs
        .iter()
        .map(|array| Some(array.raw().dtype.clone()))
        .chain(outs.into_iter().map(Some))
        .collect();
    given.resize(ufunc.nargs(), None);
    let operands: Vec<_> = given
        .iter()
        .map(|dtype| dtype.as_ref().map(OperandType::new))
        .collect();
    let method = find_method(ufunc, &operands, &mut vec![None; ufunc.nargs()], false)?;
    for (dtype, class) in given.iter_mut().zip(&method.classes) {
        let DTypeClass::Num(num) = *class else {
            unreachable!("the loops have concrete dtypes")
        };
        if let Some(dtype) = dtype {
            *dtype = cast_to_class(dtype, num)?;
        }
    }
    let dtypes = (method.resolve)(method, &given)?.dtypes;
    let n = inputs.iter().map(|input| input.raw().size()).max().unwrap();
    let mut casts = Vec::new();
    for (input, dtype) in inputs.iter().zip(&dtypes) {
        let raw = input.raw();
        // SAFETY: the arrays have valid elements.
        casts.push(
            (raw.dtype != *dtype)
                .then(|| unsafe { to_new(raw, dtype, Order::C) })
                .transpose()?,
        );
    }
    let mut results = Vec::new();
    for dtype in &dtypes[inputs.len()..] {
        results.push(Allocated::zeros(&[n as isize], dtype.clone(), Order::C)?);
    }
    let arrays: Vec<&RawArray> = inputs
        .iter()
        .zip(&casts)
        .map(|(input, cast)| cast.as_ref().unwrap_or(input).raw())
        .chain(results.iter().map(Allocated::raw))
        .collect();
    let args: Vec<*mut u8> = arrays.iter().map(|array| array.data).collect();
    let steps: Vec<isize> = arrays
        .iter()
        .map(|array| match array.size() {
            1 if n > 1 => 0,
            _ => array.strides[0],
        })
        .collect();
    let known: Vec<_> = steps.iter().copied().map(Some).collect();
    let request = LoopRequest {
        dtypes: &dtypes,
        aligned: true,
        steps: &known,
    };
    let bound = (method.bind)(method, &request)?;
    // SAFETY: the operands are arrays with `n` elements, or one with a step of 0.
    unsafe { bound.call(method, &dtypes, &args, &[n as isize], &steps)? };
    Ok(results)
}

/// The dtypes and elements of the outputs, or the error.
fn call(name: &str, inputs: &[&Allocated], outs: &[&str]) -> String {
    match outputs(name, inputs, outs) {
        Ok(outputs) => outputs
            .iter()
            .map(|output| {
                let raw = output.raw();
                match raw.dtype.num() {
                    TypeNum::VString => show(raw),
                    TypeNum::String | TypeNum::Unicode => {
                        format!("{} {}", &raw.dtype.typestr()[1..], show(raw))
                    }
                    _ => show(raw),
                }
            })
            .collect::<Vec<_>>()
            .join(" / "),
        Err(error) => format!("{:?}: {}", error.kind(), error.message()),
    }
}

#[test]
fn fixed_width_functions() {
    let (s, u) = (|items| fixed("S9", items), |items| fixed("U9", items));
    let max = i64::MAX;
    let check = |name: &str, inputs: &[&Allocated], outs: &[&str], expected: &str| {
        assert_eq!(call(name, inputs, outs), expected, "{name}");
    };
    check("str_len", &[&u("aé||a\0b\0")], &[], "2|0|3");
    check(
        "equal",
        &[&s("a|b|b\0"), &s("a\0\0|c|b")],
        &[],
        "True|False|True",
    );
    check(
        "less",
        &[&u("a|é|b"), &u("ab|z|b")],
        &[],
        "True|False|False",
    );
    check(
        "istitle",
        &[&u("Ab Cd|AB||1Ab")],
        &[],
        "True|False|False|True",
    );
    check("isdecimal", &[&u("12|²|१")], &[], "True|False|True");
    check("isdigit", &[&u("12|²|१")], &[], "True|True|True");
    check("isnumeric", &[&u("½|²|x")], &[], "True|True|False");
    let (start, end) = (ints(&[3, -1]), ints(&[max]));
    check(
        "find",
        &[&u("abcabc|ééa"), &u("c|a"), &start, &end],
        &[],
        "5|2",
    );
    let (zero, nine) = (ints(&[0]), ints(&[9]));
    let (start, end) = (ints(&[-100]), ints(&[-1]));
    check("find", &[&s("abcabc"), &s("bc"), &start, &end], &[], "1");
    check(
        "index",
        &[&s("abc"), &s("x"), &zero, &nine],
        &[],
        "Value: substring not found",
    );
    check("count", &[&u("abc|"), &u("|"), &zero, &nine], &[], "4|1");
    let (start, end) = (ints(&[1]), ints(&[3]));
    check(
        "startswith",
        &[&s("abc|bc"), &s("bc"), &start, &end],
        &[],
        "True|False",
    );
    check(
        "_expandtabs_length",
        &[&s("a\tb\n\tc"), &ints(&[4])],
        &[],
        "11",
    );

    check("_strip_whitespace", &[&u(" a\u{3000}|\t")], &[], "U9 a|");
    check("_rstrip_chars", &[&s("abba|aa"), &s("a")], &[], "S9 abb|");
    let one = ints(&[1]);
    check(
        "_replace",
        &[&u("aXbX"), &u("X"), &u("--"), &one],
        &["U6"],
        "U6 a--bX",
    );
    check(
        "_replace",
        &[&s("ab"), &s(""), &s("-"), &ints(&[3])],
        &["S6"],
        "S6 -a-b-",
    );
    check(
        "_expandtabs",
        &[&s("a\tb\n\tc"), &ints(&[4])],
        &["S12"],
        "S12 a   b\n    c",
    );
    let widths = ints(&[5, 4]);
    check(
        "_center",
        &[&u("ab|é"), &widths, &u("*")],
        &["U5"],
        "U5 **ab*|*é**",
    );
    check(
        "_ljust",
        &[&u("ab|é"), &widths, &u("*")],
        &["U5"],
        "U5 ab***|é***",
    );
    check(
        "_zfill",
        &[&u("+1|-é|5"), &ints(&[4])],
        &["U4"],
        "U4 +001|-00é|0005",
    );
    let (positions, outs) = (ints(&[1, -1]), ["U3", "U1", "U3"]);
    let inputs = [&u("a-b|ab"), &u("-"), &positions];
    check(
        "_partition_index",
        &inputs,
        &outs,
        "U3 a|ab / U1 -| / U3 b|",
    );
    check(
        "_rpartition_index",
        &inputs,
        &outs,
        "U3 a| / U1 -| / U3 b|ab",
    );
    let slice = [ints(&[1, max]), ints(&[max, i64::MIN]), ints(&[2, -1])];
    let [start, stop, step] = &slice;
    check(
        "_slice",
        &[&u("abcdef|xy"), start, stop, step],
        &[],
        "U9 bdf|yx",
    );
}

#[test]
fn fixed_width_results_need_a_size() {
    let (s, u) = (fixed("S2", "ab"), fixed("U3", "aé"));
    assert_eq!(call("add", &[&s, &fixed("S3", "xyz")], &[]), "S5 abxyz");
    assert_eq!(call("add", &[&u, &u], &[]), "U6 aéaé");
    // The method always calculates the size, whatever is given.
    assert_eq!(call("add", &[&u, &u], &["U1"]), "U6 aéaé");
    let huge = Allocated::zeros(&[0], DType::unicode(300_000_000), Order::C).unwrap();
    assert_eq!(
        call("add", &[&huge, &huge], &[]),
        "Type: addition result string of length 2400000000 is too large to store inside array."
    );

    let (one, width) = (ints(&[1]), ints(&[5]));
    let version = "Use the version in numpy.strings without it.";
    let cases: [(&str, &[&Allocated], String); 6] = [
        ("_replace", &[&u, &u, &u, &one], "Value: out kwarg should be given".into()),
        (
            "_expandtabs",
            &[&u, &one],
            "Type: The 'out' kwarg is necessary. Use numpy.strings.expandtabs without it.".into(),
        ),
        ("_center", &[&u, &width, &u], format!("Type: The 'out' kwarg is necessary. {version}")),
        (
            "_zfill",
            &[&u, &width],
            "Type: The 'out' kwarg is necessary. Use numpy.strings.zfill without it.".into(),
        ),
        (
            "_partition_index",
            &[&u, &u, &one],
            "Type: The 'templated_string__partition_index' ufunc requires the 'out' keyword to be \
             set. The python wrapper in numpy.strings can be used without the out keyword."
                .into(),
        ),
        (
            "_rpartition_index",
            &[&s, &s, &one],
            "Type: The 'templated_string__rpartition_index' ufunc requires the 'out' keyword to be \
             set. The python wrapper in numpy.strings can be used without the out keyword."
                .into(),
        ),
    ];
    for (name, inputs, expected) in cases {
        assert_eq!(call(name, inputs, &[]), expected);
    }
    assert_eq!(
        call("_slice", &[&u, &one, &one, &one], &["U3"]),
        "Type: The 'templated_string__slice' ufunc does not currently support the 'out' keyword"
    );
    assert_eq!(
        call("_center", &[&s, &width, &fixed("U1", "é")], &["S5"]),
        "Value: non-ascii fill character is not allowed when buffer is ascii"
    );
    assert_eq!(
        call("_slice", &[&u, &one, &one, &ints(&[0])], &[]),
        "Value: slice step cannot be zero"
    );
}

/// Calls with the array `a|~`, or `a|` if nothing can be missing.
#[test]
fn missing_values() {
    const STR_LEN: &str = "Value: The length of a null string is undefined";
    const FIND: &str = "Value: 'find' not supported for null values that are not strings.";
    const STRIP: &str = "Value: Can only strip null values that are strings or NaN-like values";
    const COMPARE: &str = "Value: Cannot compare null that is not a nan-like value";
    const REPLACE: &str = "Value: Null values are not supported as search patterns or replacement \
                           strings for replace";
    const EXPAND: &str = "Value: Null values are not supported arguments for expandtabs";
    const PARTITION: &str = "Value: Null values are not supported in _partition";
    const SLICE: &str = "Type: Cannot slice null string";
    // The operands are `x` for the array, `a` for that string, and numbers. The
    // results are those without missing values, and for missing values like NaN, "xx"
    // and others.
    #[rustfmt::skip]
    let cases: [(&str, &str, [&str; 4]); 20] = [
        ("equal", "x a", ["True|False"; 4]),
        ("less_equal", "x a", ["True|True", "True|False", "True|False",
            "Value: 'less_equal' not supported for null values that are not nan-like or strings."]),
        ("isnan", "x", ["False|False", "False|True", "False|False", "False|False"]),
        ("isalpha", "x", ["True|False", "True|False", "True|True",
            "Value: Cannot use the isalpha function with a null that is not a nan-like value"]),
        ("str_len", "x", ["1|0", STR_LEN, "1|2", STR_LEN]),
        ("add", "x a", ["aa|a", "aa|~", "aa|xxa",
            "Value: Cannot add null that is not a nan-like value"]),
        ("multiply", "x 2", ["aa|", "aa|~", "aa|xxxx",
            "Type: Cannot multiply null that is not a nan-like value"]),
        ("minimum", "x a", ["a|", "a|a", "a|a", COMPARE]),
        ("maximum", "x a", ["a|a", "a|~", "a|~", COMPARE]),
        ("find", "x a 0 9", ["0|-1", FIND, "0|-1", FIND]),
        ("startswith", "x a 0 9", ["True|False", "True|False", "True|False",
            "Value: 'startswith' not supported for null values that are not nan-like or strings."]),
        ("_strip_whitespace", "x", ["a|", "a|~", "a|xx", STRIP]),
        ("_strip_chars", "x a", ["|", "|~", "|xx", STRIP]),
        ("_strip_chars", "a x", ["|a",
            "Value: Cannot use a null string that is not a string as the _strip_chars delimiter",
            "|a", STRIP]),
        ("_replace", "a x a 1", ["a|aa", REPLACE, "a|a", REPLACE]),
        ("_expandtabs", "x 4", ["a|", EXPAND, "a|xx", EXPAND]),
        ("_center", "x 4 a", ["aaaa|aaaa", "aaaa|~", "aaaa|axxa",
            "Value: Cannot _center null that is not a nan-like value"]),
        ("_zfill", "x 4", ["000a|0000", "000a|~", "000a|00xx",
            "Type: Cannot zfill null string that is not a nan-like value"]),
        ("_partition", "x a", ["| / a| / |", PARTITION, "|xx / a| / |", PARTITION]),
        ("_slice", "x 0 1 1", ["a|", SLICE, SLICE, SLICE]),
    ];
    for (name, operands, expected) in cases {
        let kinds: [fn() -> Missing; 4] = [
            || Missing::None,
            Missing::nan,
            || Missing::string("xx"),
            other,
        ];
        for (missing, expected) in kinds.into_iter().zip(expected) {
            let items = if matches!(missing(), Missing::None) {
                "a|"
            } else {
                "a|~"
            };
            let operands: Vec<Allocated> = operands
                .split(' ')
                .map(|operand| match operand {
                    "x" => t(missing(), items),
                    "a" => t(missing(), "a"),
                    number => ints(&[number.parse().unwrap()]),
                })
                .collect();
            let operands: Vec<&Allocated> = operands.iter().collect();
            assert_eq!(call(name, &operands, &[]), expected, "{name}");
        }
    }
}

/// Replaces the first output by one of the inputs.
fn in_place(name: &str, inputs: &[&Allocated], out: usize) -> String {
    let ufunc = registry::get(name).unwrap();
    let dtypes: Vec<DType> = inputs
        .iter()
        .chain([&inputs[out]])
        .map(|array| array.raw().dtype.clone())
        .collect();
    let classes: Vec<_> = dtypes
        .iter()
        .map(|dtype| DTypeClass::Num(dtype.num()))
        .collect();
    let method = ufunc.method_for(&classes).unwrap();
    let mut args: Vec<*mut u8> = inputs.iter().map(|array| array.raw().data).collect();
    let mut steps: Vec<isize> = inputs.iter().map(|array| array.raw().strides[0]).collect();
    args.push(args[out]);
    steps.push(steps[out]);
    let request = LoopRequest {
        dtypes: &dtypes,
        aligned: true,
        steps: &steps.iter().copied().map(Some).collect::<Vec<_>>(),
    };
    let bound = (method.bind)(method, &request).unwrap();
    let n = inputs[0].raw().size() as isize;
    // SAFETY: all arrays have `n` elements of these dtypes.
    unsafe { bound.call(method, &dtypes, &args, &[n], &steps) }.unwrap();
    show(inputs[out].raw())
}

#[test]
fn outputs_can_be_inputs() {
    let long = "a string that needs memory";
    let texts = || plain(&format!("ab|{long}"));
    let sums = |second: &str| format!("ab{second}|{long}{second}");
    assert_eq!(in_place("add", &[&texts(), &plain("c|c")], 0), sums("c"));
    assert_eq!(in_place("add", &[&texts(), &plain("c|c")], 1), sums("c"));
    let twice = texts();
    assert_eq!(
        in_place("add", &[&twice, &twice], 1),
        format!("abab|{long}{long}")
    );
    let two = ints(&[2, 1]);
    assert_eq!(
        in_place("multiply", &[&two, &texts()], 1),
        format!("abab|{long}")
    );
    let everything = || [plain("aba|aXbX"), plain("a|X"), plain("cc|")];
    for out in 0..3 {
        let [s, old, new] = &everything();
        let count = ints(&[-1, 1]);
        assert_eq!(
            in_place("_replace", &[s, old, new, &count], out),
            "ccbcc|abX"
        );
    }
    let (width, fill) = (ints(&[4, 28]), plain("*|é"));
    let expected = format!("*ab*|é{long}é");
    assert_eq!(in_place("_center", &[&texts(), &width, &fill], 0), expected);
    assert_eq!(in_place("_center", &[&texts(), &width, &fill], 2), expected);
    for name in ["_strip_chars", "_lstrip_chars"] {
        assert_eq!(in_place(name, &[&plain("aab|a"), &plain("a|b")], 1), "b|a");
    }
    // Equal strings stay where they are, even if only one of them is missing.
    let (missing, empty) = (|| t(Missing::string(""), "~"), || plain(""));
    assert_eq!(in_place("minimum", &[&missing(), &empty()], 0), "~");
    assert_eq!(in_place("minimum", &[&missing(), &empty()], 1), "");
    assert_eq!(call("minimum", &[&missing(), &empty()], &[]), "");
    assert_eq!(call("maximum", &[&missing(), &empty()], &[]), "~");
}

/// `ufunc.reduce` for an array that is not empty.
fn reduce(name: &str, array: &Allocated) -> String {
    let ufunc = registry::get(name).unwrap();
    let array = array.raw();
    let operand = Some(OperandType::new(&array.dtype));
    let method = find_method(ufunc, &[None, operand, None], &mut [None; 3], true).unwrap();
    let given = [None, Some(array.dtype.clone()), None];
    let dtypes = (method.resolve)(method, &given).unwrap().dtypes;
    let out = Allocated::zeros(&[1], dtypes[0].clone(), Order::C).unwrap();
    let (out, step) = (out.raw(), array.strides[0]);
    // SAFETY: the array has at least one element. The loop is called for the others.
    let result = unsafe {
        vstring::store(out.data, vstring::duplicate(array.data).unwrap());
        let args = [out.data, array.data.wrapping_offset(step), out.data];
        let steps = [Some(0), Some(step), Some(0)];
        let request = LoopRequest {
            dtypes: &dtypes,
            aligned: true,
            steps: &steps,
        };
        let bound = (method.bind)(method, &request).unwrap();
        bound.call(
            method,
            &dtypes,
            &args,
            &[array.size() as isize - 1],
            &[0, step, 0],
        )
    };
    match result {
        Ok(()) => show(out),
        Err(error) => format!("{:?}: {}", error.kind(), error.message()),
    }
}

#[test]
fn reductions() {
    let items = "a|bc|~|d|e|~|f";
    let text = || Missing::string("xx");
    assert_eq!(reduce("add", &t(text(), items)), "abcxxdexxf");
    assert_eq!(reduce("add", &t(text(), "~|b|~|d|e|~|f")), "xxbxxdexxf");
    assert_eq!(reduce("add", &t(Missing::nan(), items)), "~");
    assert_eq!(
        reduce("add", &t(other(), items)),
        "Value: Cannot add null that is not a nan-like value"
    );
    assert_eq!(
        reduce("add", &plain("one|two||three|four|and so on|.")),
        "onetwothreefourand so on."
    );
    assert_eq!(reduce("maximum", &plain("b|é|a")), "é");
    assert_eq!(reduce("minimum", &t(Missing::nan(), "b|~|a")), "a");
    assert_eq!(reduce("maximum", &t(Missing::nan(), "b|~|a")), "~");
    let ufunc = registry::get("add").unwrap();
    let vstring = DTypeClass::Num(TypeNum::VString);
    let method = ufunc.method_for(&[vstring; 3]).unwrap();
    // There is no identity, and the order matters.
    let mut out = [0_u8; 16];
    let dtypes = vec![strings(Missing::None); 3];
    // SAFETY: the output is an element of the dtype.
    let started = unsafe { (method.initial)(method, ufunc, &dtypes, true, out.as_mut_ptr()) };
    assert!(!started.unwrap() && !method.flags.contains(crate::ufunc::LoopFlags::REORDERABLE));
}

#[test]
fn variable_width_functions() {
    let check = |name: &str, inputs: &[&Allocated], expected: &str| {
        assert_eq!(call(name, inputs, &[]), expected, "{name}");
    };
    let dash = plain("-");
    check(
        "_partition",
        &[&plain("a-b|ab|-"), &dash],
        "a|ab| / -||- / b||",
    );
    check(
        "_rpartition",
        &[&plain("a-b-c|ab|-"), &dash],
        "a-b|| / -||- / c|ab|",
    );
    check(
        "_partition",
        &[&plain("a"), &plain("")],
        "Value: empty separator",
    );
    let (start, stop, step) = (ints(&[-1]), ints(&[i64::MIN]), ints(&[-2, -1]));
    check(
        "_slice",
        &[&plain("aé日😀|xy"), &start, &stop, &step],
        "😀é|yx",
    );
    let zero = ints(&[0]);
    let missing = t(Missing::nan(), "~");
    check(
        "_slice",
        &[&missing, &zero, &zero, &zero],
        "Value: slice step cannot be zero",
    );
    check(
        "index",
        &[&plain("ab"), &plain("c"), &zero, &ints(&[9])],
        "Value: substring not found",
    );

    check("multiply", &[&plain("ab|"), &ints(&[-1, 5])], "|");
    let huge = ints(&[i64::MAX]);
    check(
        "multiply",
        &[&huge, &plain("ab")],
        "Overflow: Overflow encountered in string multiply",
    );
    check("multiply", &[&huge, &plain("")], "");
    check(
        "_zfill",
        &[&plain("ab"), &huge],
        "Memory: Failed to allocate string in zfill",
    );
    check(
        "_center",
        &[&plain("ab"), &huge, &plain("é")],
        "Overflow: Overflow encountered in _center",
    );
    check(
        "_center",
        &[&plain("ab"), &ints(&[4]), &plain("xy")],
        "xabx",
    );

    // The missing value of either, if they go together.
    let nan = t(Missing::nan(), "a|~");
    check("add", &[&nan, &plain("b")], "ab|~");
    let strict = DType::vstring(VStringInfo::without_host(Missing::None, false));
    // SAFETY: the array has valid elements.
    let strict = unsafe { to_new(plain("b").raw(), &strict, Order::C) }.unwrap();
    let sum = &outputs("add", &[&nan, &strict], &[]).unwrap()[0];
    let expected = VStringInfo::without_host(Missing::nan(), false);
    assert_eq!(sum.raw().dtype, DType::vstring(expected));
    check(
        "equal",
        &[&nan, &t(Missing::string("x"), "~")],
        "Type: Cannot find a compatible null string value for null strings 'nan' and ''x''",
    );
}

/// The dtypes of the loop for operands of these dtypes, or `-` if there is none.
fn chosen(name: &str, inputs: &str) -> String {
    let ufunc = registry::get(name).unwrap();
    let dtypes: Vec<DType> = inputs
        .bytes()
        .map(|c| match c {
            b'T' => DType::builtin(TypeNum::VString),
            b'l' => DType::builtin(TypeNum::INT64),
            b'L' => DType::builtin(TypeNum::UINT64),
            c => DType::builtin(TypeNum::from_char(c).unwrap()),
        })
        .collect();
    let mut operands: Vec<_> = dtypes
        .iter()
        .map(|dtype| Some(OperandType::new(dtype)))
        .collect();
    operands.resize(ufunc.nargs(), None);
    match find_method(ufunc, &operands, &mut vec![None; ufunc.nargs()], false) {
        Ok(method) => method
            .classes
            .iter()
            .map(|class| match class {
                DTypeClass::Num(TypeNum::VString) => 'T',
                DTypeClass::Num(TypeNum::INT64) => 'l',
                DTypeClass::Num(TypeNum::UINT64) => 'L',
                class => class.default_num().char() as char,
            })
            .collect(),
        Err(_) => "-".to_string(),
    }
}

#[test]
fn loops_for_mixed_operands() {
    // Found with `ufunc.resolve_dtypes`.
    let cases = "
        add TU TTT, add UT TTT, add TS -, add TO -, add UU UUU, add SS SSS, add US -,
        equal TU TT?, equal UT TT?, equal TS -, equal TO OO?, less OT OO?, equal UU UU?, equal US -,
        minimum TT TTT, minimum TU -, maximum UU -,
        multiply Tb TlT, multiply bT lTT, multiply TL TLT, multiply Td -, multiply TU -,
        multiply Ub UlU, multiply lS lSS,
        _strip_chars TU TTT, _strip_chars UT TTT, _strip_chars TS -, _strip_chars UU UUU,
        _zfill Tb TlT, _zfill TL -, _zfill UL UlU, _partition TT TTTTT, _partition TU -,
        isnan T T?, isnan U -, isalpha S S?, isdecimal S -, str_len O -,
        find TUbb TTlll, find UTll TTlll, find TSll -, find UUdd UUlll, find TTbL TTlll,
        startswith UTbb TTll?, startswith SSbb SSll?,
        _replace TUUb TTTlT, _replace UTUb TTTlT, _replace UUTb TTTlT, _replace TTUb TTTlT,
        _replace UUUb UUUlU, _replace SUTb -,
        _center TbU TlTT, _center UbT TlTT, _center TbS TlTT, _center SbU SlSS, _center UbS UlUU,
        _slice Tbbb TlllT, _slice Ubbb UlllU, _slice TLLL TlllT,
        _expandtabs_length Ub Ull, _expandtabs_length Tb -, _partition_index SSb SSlSSS";
    for case in cases.split(',') {
        let [name, inputs, expected] = case.split_whitespace().collect::<Vec<_>>()[..] else {
            panic!("{case}")
        };
        assert_eq!(chosen(name, inputs), expected, "{case}");
    }
}

#[test]
fn accumulate_into_another_dtype() {
    // The first element is converted like in a cast, not copied.
    let array = t(Missing::string("nä"), "~|b|~");
    let out = plain("x|x|x");
    let args = AccumulateArgs {
        out: Some(out.raw()),
        ..AccumulateArgs::new(array.raw())
    };
    let prepared = prepare_accumulate(registry::get("add").unwrap(), &args).unwrap();
    // SAFETY: the arrays are valid.
    assert!(unsafe { prepared.run() }.unwrap().is_none());
    assert_eq!(show(out.raw()), "nä|näb|näbnä");
}
