//! Reads the tables of `tools/golden/gen_type_resolvers.py`. The parent module provides the
//! library as `lib` and the user dtype as `rational()`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use super::lib::args::Casting;
use super::lib::dtype::{ByteOrder, DType, DateTimeMeta, DateTimeUnit, ExtKind, Field, TypeNum};
use super::lib::error::Error;
use super::lib::ufunc::UFunc;
use rustynumpy_testkit::raw::{Checker, Value, records};

/// Operand of a query: a dtype, whether it is a plain number, or nothing.
pub type Op = Option<(DType, bool)>;

fn unit_name(unit: DateTimeUnit) -> String {
    use DateTimeUnit::*;
    match unit {
        Y | M | W | D => format!("{unit:?}"),
        Min => "m".to_owned(),
        _ => format!("{unit:?}").to_lowercase(),
    }
}

fn unit(text: &str) -> DateTimeMeta {
    use DateTimeUnit::*;
    let Some(text) = text.strip_prefix('[') else { return DateTimeMeta::GENERIC };
    let text = text.strip_suffix(']').unwrap();
    let digits = text.find(|c: char| !c.is_ascii_digit()).unwrap();
    let units = [Y, M, W, D, H, Min, S, Ms, Us, Ns, Ps, Fs, As];
    let base = *units.iter().find(|&&u| unit_name(u) == text[digits..]).unwrap();
    DateTimeMeta::new(base, text[..digits].parse().unwrap_or(1))
}

/// Inverse of [`code`]. A dtype with metadata always is the same object: it matters
/// whether the operands share it.
pub fn dtype(text: &str) -> DType {
    if text == "r" {
        return super::rational();
    }
    thread_local!(static SHARED: RefCell<HashMap<String, DType>> = RefCell::default());
    if let Some(plain) = text.strip_suffix('#') {
        let new = || dtype(plain).with_metadata(Some(Arc::new(1)));
        return SHARED.with_borrow_mut(|d| d.entry(text.to_owned()).or_insert_with(new).clone());
    }
    if let Some(native) = text.strip_prefix('>') {
        return dtype(native).with_byteorder(ByteOrder::Swapped);
    }
    let (first, rest) = text.split_at(1);
    match first {
        "S" => DType::bytes(rest.parse().unwrap_or(0)),
        "U" => DType::str_(rest.parse().unwrap_or(0)),
        "V" => DType::void(rest.parse().unwrap_or(0)),
        "m" => DType::timedelta(unit(rest)),
        "M" => DType::datetime(unit(rest)),
        "{" => {
            let (fields, size) = rest.split_once('}').unwrap();
            let field = |text: &str| {
                let (name, text) = text.split_once(':').unwrap();
                let (format, offset) = text.split_once('@').unwrap();
                let offset = offset.parse().unwrap();
                Field { name: name.into(), title: None, dtype: dtype(format), offset }
            };
            let fields = fields.split(',').map(field).collect();
            // SAFETY: NumPy laid out these fields, and none of them is an object.
            unsafe { DType::struct_unchecked(fields, size.parse().unwrap(), 1, false) }
        }
        _ => DType::builtin(TypeNum::from_char(first.chars().next().unwrap()).unwrap()),
    }
}

/// Text form with everything the comparison is about; see the generator.
fn code(d: &DType) -> String {
    let c = d.char();
    let text = match d.num() {
        TypeNum::Unicode => format!("U{}", d.itemsize() / 4),
        TypeNum::DateTime | TypeNum::TimeDelta => {
            let meta = d.datetime_meta();
            let num = if meta.num == 1 { String::new() } else { meta.num.to_string() };
            match meta.base {
                DateTimeUnit::Generic => c.to_string(),
                base => format!("{c}[{num}{}]", unit_name(base)),
            }
        }
        TypeNum::String | TypeNum::Void => match d.ext_kind() {
            ExtKind::Struct { fields, .. } => {
                let field = |f: &Field| format!("{}:{}@{}", f.name, code(&f.dtype), f.offset);
                let fields: Vec<String> = fields.iter().map(field).collect();
                format!("{{{}}}{}", fields.join(","), d.itemsize())
            }
            _ => format!("{c}{}", d.itemsize()),
        },
        _ => c.to_string(),
    };
    let order = if d.byteorder() == ByteOrder::Swapped { ">" } else { "" };
    format!("{order}{text}{}", if d.metadata().is_some() { "#" } else { "" })
}

fn operand(text: &str) -> Op {
    match text {
        "-" => None,
        "int" => Some((DType::I64, true)),
        "float" => Some((DType::F64, true)),
        "complex" => Some((DType::C128, true)),
        _ => Some((dtype(text), false)),
    }
}

/// Fill in the names of the ufunc and of dtypes.
fn expand(template: &str, ufunc: &str) -> String {
    let text = template.replace("{u}", ufunc);
    let mut parts = text.split("<<");
    let mut out = parts.next().unwrap().to_owned();
    for part in parts {
        let (code, rest) = part.split_once(">>").unwrap();
        out += &format!("{:?}{rest}", dtype(code));
    }
    out
}

fn error(e: &Error) -> String {
    let cause = e
        .cause()
        .map_or(String::new(), |c| format!("|{}: {}", c.kind().python_name(), c.message()));
    format!("!{}: {}{cause}", e.kind().python_name(), e.message())
}

/// Which casts have a say in the outcome of a case?
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Casts {
    /// Between numbers, or none at all.
    Numbers,
    /// From or to strings, `void` or structures.
    Strings,
    Objects,
    /// Even if there are other ones, too, except for objects.
    DateTimes,
    DateTimesAndObjects,
}

/// One element of a record.
pub struct Case<'a> {
    pub ufunc: &'a UFunc,
    pub casting: Casting,
    pub names: Vec<&'a str>,
    pub ops: Vec<Op>,
    /// The operands are those of a reduction.
    pub reduction: bool,
    pub signature: &'a [Option<&'a str>],
    /// Dtypes, or `!` and an error.
    pub expected: &'a str,
}

/// Call `check` for every case of a golden file.
pub fn replay<'a>(topic: &str, find: impl Fn(&str) -> &'a UFunc, mut check: impl FnMut(&Case)) {
    let texts = |v: &Value| -> Vec<String> {
        v.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect()
    };
    let records = records(env!("CARGO_MANIFEST_DIR"), topic);
    let outcomes = texts(&records[0]["outcomes"]);
    for r in &records[1..] {
        let signature: Vec<Option<&str>> =
            r["s"].as_array().map_or(vec![], |s| s.iter().map(Value::as_str).collect());
        let lists = texts(&r["ops"]);
        let lists: Vec<Vec<(&str, Op)>> =
            lists.iter().map(|l| l.split(' ').map(|t| (t, operand(t))).collect()).collect();
        let results = r["r"].as_array().unwrap();
        assert_eq!(results.len(), lists.iter().map(Vec::len).product::<usize>());
        for (i, result) in results.iter().enumerate() {
            let mut rest = i;
            let mut ops: Vec<&(&str, Op)> = vec![];
            for list in lists.iter().rev() {
                ops.push(&list[rest % list.len()]);
                rest /= list.len();
            }
            ops.reverse();
            check(&Case {
                ufunc: find(r["u"].as_str().unwrap()),
                casting: r["c"].as_str().unwrap().parse().unwrap(),
                names: ops.iter().map(|o| o.0).collect(),
                ops: ops.iter().map(|o| o.1.clone()).collect(),
                reduction: r["reduction"] == true,
                signature: &signature,
                expected: &outcomes[result.as_u64().unwrap() as usize],
            });
        }
    }
}

impl Case<'_> {
    /// The casts a resolver asks for.
    pub fn casts(&self) -> Casts {
        // These errors come before any question about casts.
        let early = ["!_UFuncBinary", "!DTypePromotion", "!_UFuncNoLoop"];
        if early.iter().any(|e| self.expected.starts_with(e)) {
            return Casts::Numbers;
        }
        self.kinds()
    }

    /// The casts that can matter anywhere in a call.
    pub fn kinds(&self) -> Casts {
        // Only the row `mq->m` has a `q`.
        if self.ufunc.name() == "divide" && self.signature.contains(&Some("q")) {
            return match self.names.contains(&"O") {
                true => Casts::DateTimesAndObjects,
                false => Casts::DateTimes,
            };
        }
        let result = if self.expected.starts_with('!') { "" } else { self.expected };
        let signature = self.signature.iter().flatten();
        let texts = self.names.iter().chain(signature).copied().chain(result.split(' '));
        let casts = texts.map(|text| match text.trim_start_matches('>').chars().next() {
            _ if matches!(text, "int" | "float" | "complex") => Casts::Numbers,
            _ if text.contains(":m[") => Casts::DateTimes, // a field
            Some('S' | 'U' | 'V' | '{') => Casts::Strings,
            Some('O') => Casts::Objects,
            Some('m' | 'M') => Casts::DateTimes,
            _ => Casts::Numbers,
        });
        let casts: Vec<Casts> = casts.collect();
        match casts.iter().max().unwrap() {
            Casts::DateTimes if casts.contains(&Casts::Objects) => Casts::DateTimesAndObjects,
            most => *most,
        }
    }

    pub fn check(&self, c: &mut Checker, got: Result<impl IntoIterator<Item = DType>, Error>) {
        let expected = expand(self.expected, self.ufunc.name());
        let got = match got {
            Ok(dtypes) => dtypes.into_iter().map(|d| code(&d)).collect::<Vec<_>>().join(" "),
            Err(e) => error(&e),
        };
        c.check(got == expected, || {
            format!(
                "{}({}) casting={} signature={:?}{}\n    expected {expected}\n    got      {got}",
                self.ufunc.name(),
                self.names.join(", "),
                self.casting,
                self.signature,
                if self.reduction { " reduction" } else { "" }
            )
        });
    }

    pub fn dtypes(&self) -> Vec<Option<DType>> {
        self.ops.iter().map(|o| o.as_ref().map(|o| o.0.clone())).collect()
    }

    pub fn weak(&self) -> Vec<bool> {
        self.ops.iter().map(|o| o.as_ref().is_some_and(|o| o.1)).collect()
    }
}
