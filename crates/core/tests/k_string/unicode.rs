use rustynumpy_core::strings::unicode::*;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

const SIZE: u32 = 0x11_0000;
const A: u32 = 'A' as u32;
const SIGMA: u32 = 0x3a3;
const FINAL_SIGMA: u32 = 0x3c2;

fn ints(v: &Value) -> impl Iterator<Item = i64> + '_ {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap())
}

fn codes(v: &Value) -> Vec<u32> {
    ints(v).map(|x| x as u32).collect()
}

#[test]
fn every_character() {
    let mut check = Checker::new("characters");
    let (mut classes, mut maps) = (0, 0);
    for case in golden_records!("string_unicode") {
        if let Some(name) = case["class"].as_str() {
            classes += 1;
            let class: fn(u32) -> bool = match name {
                "isalpha" => is_alpha,
                "isalnum" => is_alnum,
                "isdigit" => is_digit,
                "isdecimal" => is_decimal,
                "isnumeric" => is_numeric,
                "isspace" => is_space,
                "islower" => is_lower,
                "isupper" => is_upper,
                "istitle" => is_title,
                "final sigma after A" => |c| lower(&[A, c, SIGMA]).last() == Some(&FINAL_SIGMA),
                "final sigma alone" => |c| lower(&[c, SIGMA]).last() == Some(&FINAL_SIGMA),
                "final sigma before" => |c| lower(&[A, SIGMA, c])[1] == FINAL_SIGMA,
                "continues word" => |c| title(&[c, A]).last() == Some(&('a' as u32)),
                _ => panic!("unknown class {name}"),
            };
            let mut expected = vec![false; SIZE as usize];
            let runs: Vec<_> = ints(&case["runs"]).map(|x| x as usize).collect();
            for run in runs.chunks(2) {
                expected[run[0]..run[0] + run[1]].fill(true);
            }
            for c in 0..SIZE {
                check.check(class(c) == expected[c as usize], || format!("{name} U+{c:04X}"));
            }
        } else {
            maps += 1;
            let name = case["map"].as_str().unwrap();
            let map: fn(u32) -> Mapping = match name {
                "upper" => to_upper,
                "lower" => to_lower,
                "title" => to_title,
                "casefold" => to_casefold,
                "swapcase" => |c| swapcase(&[c]).into(),
                "capitalize" => |c| capitalize(&[c]).into(),
                _ => panic!("unknown mapping {name}"),
            };
            let mut code = 0;
            let mut changed = ints(&case["keys"])
                .zip(case["values"].as_array().unwrap())
                .map(|(step, value)| {
                    code += step;
                    let mapped: Vec<_> = ints(value).map(|delta| (code + delta) as u32).collect();
                    (code as u32, mapped)
                })
                .peekable();
            for c in 0..SIZE {
                let expected = changed.next_if(|e| e.0 == c).map_or(vec![c], |e| e.1);
                let got = map(c);
                check.check(got[..] == expected[..], || format!("{name} U+{c:04X}: {got:X?}"));
            }
            assert!(changed.next().is_none());
        }
    }
    assert_eq!((classes, maps), (13, 6));
    check.finish();
}

#[test]
fn values_beyond_unicode_have_no_class() {
    let classes = [
        is_alpha, is_alnum, is_digit, is_decimal, is_numeric, is_space, is_lower, is_upper,
        is_title,
    ];
    for c in [SIZE, SIZE + 'a' as u32, 0x7fff_ffff, u32::MAX] {
        assert!(classes.iter().all(|class| !class(c)));
        for map in [to_upper, to_lower, to_title, to_casefold] {
            assert_eq!(map(c)[..], [c]);
        }
    }
}

#[test]
fn whole_strings() {
    let mut check = Checker::new("case of strings");
    for case in golden_records!("string_case") {
        if let Some(text) = case.get("text") {
            let text = codes(text);
            let methods: [(&str, fn(&[u32]) -> Vec<u32>); 6] = [
                ("upper", upper),
                ("lower", lower),
                ("swapcase", swapcase),
                ("capitalize", capitalize),
                ("title", title),
                ("casefold", casefold),
            ];
            for (name, method) in methods {
                let got = method(&text);
                check.check(got == codes(&case[name]), || format!("{name} {text:X?}: {got:X?}"));
            }
            check.check(istitle(&text) == case["istitle"], || format!("istitle {text:X?}"));
        } else {
            let text = raw::bytes(&case["bytes"]);
            let methods: [(&str, fn(&[u8]) -> Vec<u8>); 5] = [
                ("upper", bytes_upper),
                ("lower", bytes_lower),
                ("swapcase", bytes_swapcase),
                ("capitalize", bytes_capitalize),
                ("title", bytes_title),
            ];
            for (name, method) in methods {
                let got = method(&text);
                check.check(got == raw::bytes(&case[name]), || {
                    format!("bytes.{name} {:?}", text.escape_ascii().to_string())
                });
            }
            check.check(bytes_istitle(&text) == case["istitle"], || format!("istitle {text:X?}"));
        }
    }
    check.finish();
}
