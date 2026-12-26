//! The golden harness on random arrays, lists, indices and objects
//! (tools/golden/gen_testkit_random.py), and on records damaged at random places, which
//! it has to notice.

use rustynumpy_core::args::{Dims, Strides};
use rustynumpy_core::{DType, NdArray, Result, TypeNum};
use rustynumpy_testkit::elements::{leaves, offsets};
use rustynumpy_testkit::raw::{Value as Json, base64, records};
use rustynumpy_testkit::{Arg, Case, Outcome, Replay, Value, adapt, golden, unknown};

/// Set all fields of all elements to zero, but not the padding between them.
fn clear(a: &NdArray) {
    let leaves = leaves(a.dtype());
    for offset in offsets(a.shape(), a.strides()) {
        for leaf in &leaves {
            let p = a.data_ptr().wrapping_offset(offset).wrapping_add(leaf.offset);
            // SAFETY: a field of an element of `a`, which holds no references.
            unsafe { p.write_bytes(0, leaf.dtype.itemsize()) };
        }
    }
}

fn first(a: &NdArray) -> NdArray {
    // SAFETY: the recorded arrays have a first element.
    unsafe { a.view_raw(a.data_ptr(), a.dtype().clone(), Dims::new(), Strides::new()) }
}

/// Does reading the argument fail?
fn refuses<'a, T>(case: &'a Case, get: fn(Arg<'a>) -> T) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(get(case.arg(0))))).is_err()
}

fn answer(case: &Case) -> Result<Outcome> {
    Ok(match case.op() {
        "identity" => case.arg(0).value(),
        "clear" => {
            clear(&case.arg(1).array());
            case.arg(0).array().into()
        }
        "first" => first(&case.arg(0).array()).into(),
        "asarray" => case.arg(0).array_like().into(),
        "not_numbers" if refuses(case, Arg::array_like) => Value::None,
        "index" => case.arg(0).array().i(case.arg(1).index())?.into(),
        "index_array" => match &case.arg(0).index()[..] {
            [rustynumpy_core::Index::Array(a)] => a.into(),
            // A tuple is one entry per element, unless it is nested.
            [rustynumpy_core::Index::Int(i), rustynumpy_core::Index::Int(j)] => {
                NdArray::from_vec(vec![*i as i64, *j as i64]).into()
            }
            [rustynumpy_core::Index::Fields(names)] => {
                let name: Vec<u32> = names[0].chars().map(u32::from).collect();
                let a = NdArray::from_scalar(&rustynumpy_core::Scalar::Str(name));
                a.view_layout(0, Dims::from_slice(&[1]), Strides::from_slice(&[4]))?.into()
            }
            other => panic!("unexpected index {other:?}"),
        },
        "dtype" => case.arg(0).dtype().into(),
        "no_dtype" if refuses(case, Arg::dtype) => Value::None,
        "float" => case.arg(0).f64().into(),
        "no_float" if refuses(case, Arg::f64) => Value::None,
        "not_numbers" | "no_dtype" | "no_float" => panic!("accepted"),
        other => return unknown(other),
    })
}

/// Results that share memory with the arguments, as far as the answers above do.
fn has_layout(case: &Case) -> bool {
    matches!(case.op(), "identity" | "index")
}

#[test]
fn random_cases() {
    golden!("selftest_random").layout_if(has_layout).run(answer);
}

// --- damaged records ----------------------------------------------------------

/// Reproducible random numbers (xorshift).
struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn encoded(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let digit = |group: &[u8], i: usize| {
        let bits =
            group.iter().fold(0u32, |acc, &b| acc << 8 | b as u32) << (8 * (3 - group.len()));
        if i > group.len() { '=' } else { DIGITS[(bits >> (18 - 6 * i) & 63) as usize] as char }
    };
    bytes.chunks(3).flat_map(|group| (0..4).map(move |i| digit(group, i))).collect()
}

/// Flip a bit of the bytes in `x` and tell which byte; `None` if there are none.
fn flip(x: &mut Json, random: &mut Random) -> Option<usize> {
    let mut bytes = base64(x.as_str()?);
    if bytes.is_empty() {
        return None;
    }
    let at = random.below(bytes.len());
    bytes[at] ^= 1 << random.below(8);
    *x = encoded(&bytes).into();
    Some(at)
}

fn passes(record: &Json) -> bool {
    Replay::from_records("damaged", vec![record.clone()])
        .layout_if(has_layout)
        .report(answer)
        .is_ok()
}

/// May the harness overlook a change of byte `at` of an element of `dtype`?
fn insignificant(dtype: &DType, at: usize) -> bool {
    // Padding, a number that may be a NaN before and after the change, or the place of a
    // reference, whose target is recorded elsewhere.
    !leaves(dtype)
        .iter()
        .filter(|leaf| (leaf.offset..leaf.offset + leaf.dtype.itemsize()).contains(&at))
        .any(|leaf| {
            let num = leaf.dtype.num();
            !(num.is_float() || num.is_complex() || leaf.dtype.is_refcounted())
        })
}

#[test]
fn damaged_results_are_noticed() {
    let mut random = Random(42);
    let mut noticed = [0; 4];
    for record in records(env!("CARGO_MANIFEST_DIR"), "selftest_random") {
        if record["ok"].get("a").is_none() || record["op"] == "index_array" {
            continue;
        }
        assert!(passes(&record));
        // One bit of the elements.
        let mut wrong = record.clone();
        let dtype = adapt::decode_dtype(&wrong["ok"]["a"]["d"]).unwrap();
        if let Some(at) = flip(&mut wrong["ok"]["a"]["x"], &mut random) {
            let significant = !insignificant(&dtype, at % dtype.itemsize());
            assert!(!passes(&wrong) || !significant, "byte {at} of {record}");
            noticed[0] += significant as usize;
        }
        // The shape: one more axis of length one.
        let mut wrong = record.clone();
        wrong["ok"]["a"]["sh"].as_array_mut().unwrap().push(1.into());
        assert!(!passes(&wrong), "{record}");
        if has_layout_op(&record) {
            // Strides, also of empty arrays.
            let mut wrong = record.clone();
            if let Some(strides) = wrong["ok"]["a"].get_mut("st").and_then(Json::as_array_mut) {
                let i = random.below(strides.len());
                strides[i] = (strides[i].as_i64().unwrap() + 1).into();
                assert!(!passes(&wrong), "{record}");
                noticed[1] += 1;
            }
            // The place in the memory of the argument.
            let mut wrong = record.clone();
            if let Some(place) = wrong["ok"]["a"].get_mut("in") {
                place[1] = (place[1].as_i64().unwrap() + 1).into();
                assert!(!passes(&wrong), "{record}");
                wrong["ok"]["a"].as_object_mut().unwrap().remove("in");
                assert!(!passes(&wrong), "{record}");
                noticed[2] += 1;
            }
        }
    }
    for record in records(env!("CARGO_MANIFEST_DIR"), "selftest_random") {
        // One bit of the memory behind the arguments, gaps included.
        let mut wrong = record.clone();
        let simple = |i: usize| {
            let dtype = adapt::decode_dtype(&record["args"][i]["a"]["d"]).unwrap();
            let num = dtype.num();
            !(num.is_float() || num.is_complex() || num == TypeNum::Void && dtype.ext().is_some())
        };
        if let Some(x) = wrong.pointer_mut("/after/0/x")
            && simple(0)
            && simple(1)
            && flip(x, &mut random).is_some()
        {
            assert!(!passes(&wrong), "{record}");
            noticed[3] += 1;
        }
    }
    assert!(noticed.iter().all(|&n| n > 30), "too few cases: {noticed:?}");
}

fn has_layout_op(record: &Json) -> bool {
    record["op"] == "identity" || record["op"] == "index"
}

/// Blocks and dtypes that contradict themselves would lead to invalid references.
#[test]
fn impossible_memory_is_refused() {
    let problem = |array: &str, block: &str| {
        let text =
            format!(r#"{{"op":"identity","args":[{{"a":{array}}}],"bufs":[{block}],"ok":null}}"#);
        let r = Replay::from_records("forged", vec![text.parse().unwrap()]).report(answer);
        r.failures[0].problems[0].clone()
    };
    let numbers = r#"{"d":"l","sh":[1],"buf":0,"own":true}"#;
    let fine = r#"{"x":"AAAAAAAAAAA=","own":["l",[1],[8]]}"#;
    assert!(!problem(numbers, fine).contains("invalid golden value"));
    let vstring = r#"{"vstring":{"coerce":true}}"#;
    for block in [
        // Numbers in the place of references, and other numbers of elements.
        r#"{"x":"AQAAAAAAAAA=","own":["O",[1],[8]]}"#,
        r#"{"d":"O","n":1,"objs":[1],"own":["l",[1],[8]]}"#,
        r#"{"d":"O","n":1,"objs":[1],"own":["O",[2],[8]]}"#,
        r#"{"d":"O","n":1,"objs":[1,2]}"#,
        r#"{"d":"O","n":1,"objs":[1],"mis":8}"#,
        r#"{"x":"AAAAAAAAAAA=","mis":18446744073709551615}"#,
        &format!(r#"{{"d":{vstring},"n":1,"strs":["a","b"]}}"#),
        &format!(r#"{{"d":{vstring},"n":2,"strs":["a"]}}"#),
    ] {
        let m = problem(numbers, block);
        assert!(m.contains("invalid golden value"), "{block}: {m}");
    }
    let strides = r#"{"x":"AAAAAAAAAAA=","own":["l",[1],[8,8]]}"#;
    assert!(problem(numbers, strides).contains("one stride per axis"));
    for (fields, size, align) in [
        (r#"["a",null,"l",0]"#, 7, 8),
        (r#"["a",null,"l",18446744073709551615]"#, 8, 8),
        (r#"["a",null,"l",0]"#, 8, 3),
        (r#"["a",null,"l",0]"#, 8, 0),
        (r#"["a",null,"O",0],["b",null,"i",4]"#, 8, 8),
    ] {
        let dtype =
            format!(r#"{{"fields":[{fields}],"size":{size},"align":{align},"aligned":false}}"#);
        let array = format!(r#"{{"d":{dtype},"sh":[1],"buf":0}}"#);
        let m = problem(&array, fine);
        assert!(m.contains("invalid dtype record"), "{fields}: {m}");
    }
}

/// A forged record must not lead to views of memory they have no right to.
#[test]
fn impossible_arrays_are_refused() {
    let refused = |array: &str, block: &str| {
        let text =
            format!(r#"{{"op":"identity","args":[{{"a":{array}}}],"bufs":[{block}],"ok":null}}"#);
        let r = Replay::from_records("forged", vec![text.parse().unwrap()]).report(answer);
        r.failures[0].problems[0].contains("array outside of its memory block")
    };
    let bytes = r#"{"x":"AAAAAAAAAAAAAAAAAAAAAA=="}"#;
    assert!(!refused(r#"{"d":"l","sh":[2],"buf":0}"#, bytes));
    assert!(!refused(r#"{"d":"l","sh":[2],"st":[-8],"off":8,"buf":0}"#, bytes));
    assert!(!refused(r#"{"d":"l","sh":[2,0],"buf":0,"off":16}"#, bytes));
    for array in [
        r#"{"d":"l","sh":[3],"buf":0}"#,
        r#"{"d":"l","sh":[2],"off":1,"buf":0}"#,
        r#"{"d":"l","sh":[2],"st":[-8],"buf":0}"#,
        r#"{"d":"l","sh":[1],"off":-8,"buf":0}"#,
        r#"{"d":"l","sh":[2,2],"st":[8],"buf":0}"#,
        r#"{"d":"l","sh":[4611686018427387904,2],"st":[2,2],"buf":0}"#,
        r#"{"d":"b","sh":[2],"st":[9223372036854775807],"buf":0}"#,
        r#"{"d":"b","sh":[3,3],"st":[9223372036854775807,9223372036854775807],"buf":0}"#,
        r#"{"d":"l","sh":[4611686018427387904,0],"buf":0}"#,
        r#"{"d":"b","sh":[4294967296,4294967296],"st":[0,0],"buf":0}"#,
        // Numbers are no references, and the other way round.
        r#"{"d":"O","sh":[2],"buf":0}"#,
        r#"{"d":{"vstring":{"coerce":true}},"sh":[1],"buf":0}"#,
    ] {
        assert!(refused(array, bytes), "{array}");
    }
    let objects = r#"{"d":"O","n":2,"objs":[1,"x"]}"#;
    assert!(!refused(r#"{"d":"O","sh":[2],"st":[-8],"off":8,"buf":0}"#, objects));
    for array in [
        r#"{"d":"l","sh":[2],"buf":0}"#,
        r#"{"d":"O","sh":[1],"off":4,"buf":0}"#,
        r#"{"d":"O","sh":[3],"st":[4],"buf":0}"#,
        r#"{"d":{"vstring":{"coerce":true}},"sh":[1],"buf":0}"#,
    ] {
        assert!(refused(array, objects), "{array}");
    }
    let mixed = r#"{"d":{"fields":[["a",null,"i",0],["b",null,"O",8]],"size":16,"align":8,"aligned":true},"n":2,"objs":[1,"x"]}"#;
    assert!(!refused(r#"{"d":"O","sh":[2],"st":[16],"off":8,"buf":0}"#, mixed));
    assert!(!refused(r#"{"d":"i","sh":[2],"st":[16],"buf":0}"#, mixed));
    assert!(refused(r#"{"d":"i","sh":[4],"st":[8],"buf":0}"#, mixed));
    assert!(refused(r#"{"d":"O","sh":[2],"st":[8],"off":8,"buf":0}"#, mixed));
    let strings = r#"{"d":{"vstring":{"coerce":true}},"n":2,"strs":["a","b"]}"#;
    assert!(!refused(r#"{"d":{"vstring":{"coerce":true}},"sh":[2],"buf":0}"#, strings));
    assert!(refused(r#"{"d":{"vstring":{"coerce":true}},"sh":[2],"st":[8],"buf":0}"#, strings));
    assert!(refused(r#"{"d":"B","sh":[32],"buf":0}"#, strings));
}

/// Tests with a comparison of their own only get arrays of numbers. Arrays of objects are left
/// out, also those without elements, which have no recorded bytes like the empty arrays of numbers.
#[test]
fn expected_arrays_have_no_objects() {
    let (mut numbers, mut objects) = (0, 0);
    let report = golden!("selftest_random").filter("identity").report(|case| {
        let result = case.arg(0).value();
        if let Value::Array(a) = &result {
            let expected = case.expected_arrays();
            if a.dtype().is_refcounted() {
                assert!(expected.is_empty());
                objects += usize::from(a.size() == 0);
            } else {
                assert_eq!(expected[0].shape(), a.shape());
                numbers += 1;
            }
        }
        Ok(result)
    });
    assert!(report.failures.is_empty());
    assert!(numbers > 0 && objects > 0);
}
