//! Runs a golden file against the port.

use std::any::Any;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Once;

use rustynumpy_core::Result;
use rustynumpy_core::error::{Detail, Error};
use serde_json::Value as Json;

use crate::adapt;
use crate::case::Case;
use crate::compare::{Rules, check_arguments, check_result, show, show_expected};
use crate::decode::decode_text;
use crate::elements::Tol;
use crate::raw;
use crate::value::{Outcome, Value};

/// Mismatches printed in full in a report.
const SHOWN: usize = 20;

/// The error [`unknown`] returns.
#[derive(Debug)]
struct UnknownOp(String);
impl fmt::Display for UnknownOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the test does not know the op {:?}", self.0)
    }
}
impl std::error::Error for UnknownOp {}

/// For the last arm of the `match` on `case.op()`: makes the test fail, saying which op
/// it does not handle.
pub fn unknown(op: &str) -> Result<Outcome> {
    Err(Error::foreign(UnknownOp(op.to_owned())))
}

/// One case that did not behave as recorded.
#[derive(Clone, Debug)]
pub struct Failure {
    /// Position in the golden file.
    pub index: usize,
    pub op: String,
    /// The call, abbreviated.
    pub call: String,
    /// All differences found.
    pub problems: Vec<String>,
}

/// Outcome of a replay.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub topic: String,
    /// Number of replayed cases by op.
    pub ran: BTreeMap<String, usize>,
    pub failures: Vec<Failure>,
    /// Ops without an implementation in the test, with the number of cases.
    pub unknown: BTreeMap<String, usize>,
    /// Remarks that are not failures.
    pub notes: Vec<String>,
}

impl Report {
    /// Number of cases that were replayed.
    pub fn count(&self) -> usize {
        self.ran.values().sum()
    }
    /// Did something run, and all of it as recorded?
    pub fn is_ok(&self) -> bool {
        self.count() > 0 && self.failures.is_empty() && self.unknown.is_empty()
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Report { topic, failures, unknown, .. } = self;
        let total = self.count() + unknown.values().sum::<usize>();
        for note in &self.notes {
            writeln!(f, "{topic}: {note}")?;
        }
        if total == 0 {
            return write!(f, "{topic}: no case ran");
        }
        if self.is_ok() {
            return write!(f, "{topic}: {total} cases passed");
        }
        for (op, n) in unknown {
            writeln!(f, "{topic}: the test does not handle op {op:?} ({n} cases)")?;
        }
        if failures.is_empty() {
            return Ok(());
        }
        let mut by_op = BTreeMap::<&str, usize>::new();
        for failure in failures {
            *by_op.entry(&failure.op).or_default() += 1;
        }
        let by_op: Vec<String> =
            by_op.iter().map(|(op, n)| format!("{op} {n}/{}", self.ran[*op])).collect();
        let summary = by_op.join(", ");
        writeln!(f, "{topic}: {} of {total} cases failed ({summary})", failures.len())?;
        for failure in failures.iter().take(SHOWN) {
            writeln!(f, "  #{} {}", failure.index, failure.call)?;
            for problem in &failure.problems {
                writeln!(f, "      {}", problem.replace('\n', "\n      "))?;
            }
        }
        if failures.len() > SHOWN {
            writeln!(f, "  ... and {} more", failures.len() - SHOWN)?;
        }
        write!(f, "  debug one with GOLDEN_CASE=<number>, some with GOLDEN_FILTER=<part of op>")
    }
}

/// A golden file and how to compare its cases. Create it with `golden!("topic")`.
pub struct Replay<'a> {
    topic: String,
    records: Vec<Json>,
    filter: Option<String>,
    only: Option<usize>,
    tolerance: Box<dyn Fn(&Case) -> Tol + 'a>,
    layout: Box<dyn Fn(&Case) -> bool + 'a>,
    ignored: BTreeMap<String, String>,
}

impl<'a> Replay<'a> {
    /// Read `tests/golden/<topic>.jsonl.gz` below `manifest_dir`, and the environment
    /// variables `GOLDEN_FILTER` and `GOLDEN_CASE`.
    pub fn new(manifest_dir: &str, topic: &str) -> Replay<'a> {
        let mut replay = Self::from_records(topic, raw::records(manifest_dir, topic));
        replay.filter = std::env::var("GOLDEN_FILTER").ok().filter(|s| !s.is_empty());
        replay.only = std::env::var("GOLDEN_CASE").ok().filter(|s| !s.is_empty()).map(|n| {
            n.parse().unwrap_or_else(|_| panic!("GOLDEN_CASE={n} is not the number of a case"))
        });
        replay
    }

    /// Replay records that were read (and possibly changed) by other means.
    pub fn from_records(topic: &str, records: Vec<Json>) -> Replay<'a> {
        Replay {
            topic: topic.to_owned(),
            records,
            filter: None,
            only: None,
            tolerance: Box::new(|_| Tol::Exact),
            layout: Box::new(|_| false),
            ignored: BTreeMap::new(),
        }
    }

    /// Only run ops whose name contains `part`, like `GOLDEN_FILTER`.
    pub fn filter(mut self, part: &str) -> Self {
        self.filter = Some(part.to_owned());
        self
    }

    /// Only run case number `index` and describe it completely, like `GOLDEN_CASE`.
    pub fn only(mut self, index: usize) -> Self {
        self.only = Some(index);
        self
    }

    /// Allow all floating point results to be `n` ULPs off. Say why in a comment.
    pub fn ulp(self, n: u64) -> Self {
        self.tolerance(move |_| Tol::Ulp(n))
    }

    /// Choose the tolerance per case:
    /// `.tolerance(|case| match case.op() { "sin" => Tol::Ulp(1), _ => Tol::Exact })`.
    pub fn tolerance(mut self, f: impl Fn(&Case) -> Tol + 'a) -> Self {
        self.tolerance = Box::new(f);
        self
    }

    /// Also compare the memory layout of array results: strides, the writeable flag, and
    /// whether (and where) they are views of an argument.
    pub fn layout(self) -> Self {
        self.layout_if(|_| true)
    }

    /// [`Replay::layout`] for the cases `f` selects.
    pub fn layout_if(mut self, f: impl Fn(&Case) -> bool + 'a) -> Self {
        self.layout = Box::new(f);
        self
    }

    /// Compare only the type of exceptions raised by `op`, not the message. The reason
    /// is printed with the results.
    pub fn ignore_message(mut self, op: &str, reason: &str) -> Self {
        assert!(!reason.trim().is_empty(), "ignore_message({op:?}) needs a reason");
        self.ignored.insert(op.to_owned(), reason.to_owned());
        self
    }

    /// Call `f` for every case; panic with a report if anything differs, if an op is
    /// unknown or if no case ran.
    pub fn run(self, f: impl FnMut(&Case) -> Result<Outcome>) {
        let report = self.report(f);
        if !report.is_ok() {
            panic!("\n{report}\n");
        }
        println!("{report}");
    }

    /// Like [`Replay::run`], returning the report instead of judging it.
    pub fn report(self, mut f: impl FnMut(&Case) -> Result<Outcome>) -> Report {
        install_panic_hook();
        adapt::install_warnings_handler();
        let mut report = Report { topic: self.topic.clone(), ..Report::default() };
        for op in self.ignored.keys() {
            if !self.records.iter().any(|r| r["op"] == op.as_str()) {
                report.notes.push(format!("ignore_message({op:?}) matches no recorded op"));
            }
        }
        let mut ignored = BTreeMap::<String, usize>::new();
        for (index, record) in self.records.iter().enumerate() {
            let case = Case::new(&self.topic, index, record.clone());
            let skip = |part: &String| !case.op().contains(part.as_str());
            if self.only.is_some_and(|n| n != index) || self.filter.as_ref().is_some_and(skip) {
                continue;
            }
            let op = case.op().to_owned();
            let run = replay(&case, &mut f);
            if let Ran::Unknown = run {
                *report.unknown.entry(op).or_default() += 1;
                continue;
            }
            *report.ran.entry(op.clone()).or_default() += 1;
            let mut problems = self.judge(&case, &run, &mut ignored);
            if self.only.is_some() {
                let details = describe(&case, &run);
                println!("{} #{index}\n{details}", self.topic);
                if !problems.is_empty() {
                    problems.push(details);
                }
            }
            if !problems.is_empty() {
                report.failures.push(Failure { index, op, call: show_call(&case, 6), problems });
            }
        }
        for (op, n) in ignored {
            report.notes.push(format!("{n} messages of {op} differ: {}", self.ignored[&op]));
        }
        if report.count() == 0 && report.unknown.is_empty() {
            let part = |name: &str, v: Option<String>| v.map(|v| format!("no case has {name}{v}"));
            report.notes.extend(part("number ", self.only.map(|n| n.to_string())));
            report.notes.extend(part("an op containing ", self.filter));
        }
        report
    }

    /// Everything that differs from the record.
    fn judge(&self, case: &Case, run: &Ran, ignored: &mut BTreeMap<String, usize>) -> Vec<String> {
        let mut problems = Vec::new();
        let tol = (self.tolerance)(case);
        let rules = Rules { tol, layout: (self.layout)(case) };
        let (outcome, warnings) = match run {
            Ran::Panicked(message) => return vec![format!("panicked: {message}")],
            Ran::Unknown => return problems,
            Ran::Finished { outcome, warnings } => (outcome, warnings),
        };
        match (case.record.get("err"), case.record.get("ok"), outcome) {
            (Some(e), _, Err(actual)) => {
                let name = e[0].as_str().unwrap_or("?");
                let message = decode_text(&e[1]).unwrap_or_else(|e| e);
                let kind_ok = adapt::canonical_error_name(name) == adapt::error_name(actual);
                let message_ok = message == actual.message();
                if kind_ok && !message_ok && self.ignored.contains_key(case.op()) {
                    *ignored.entry(case.op().to_owned()).or_default() += 1;
                } else if !kind_ok || !message_ok {
                    problems.push(format!("expected {name}: {message}\n     got {actual:?}"));
                }
            }
            (Some(e), _, Ok(actual)) => {
                let message = decode_text(&e[1]).unwrap_or_else(|e| e);
                let name = e[0].as_str().unwrap_or("?");
                let got = show(actual, 6);
                problems.push(format!("expected {name}: {message}\n     got {got}"));
            }
            (None, Some(e), Err(actual)) => {
                problems.push(format!("expected {}\n     got {actual:?}", show_expected(e, 6)));
            }
            (None, Some(e), Ok(actual)) => {
                problems.extend(check_result(case, e, actual, rules).err());
            }
            (None, None, _) => problems.push("the record has no outcome".to_owned()),
        }
        problems.extend(check_arguments(case, tol).err());

        let expected: Vec<(String, String)> = case
            .record
            .get("warn")
            .and_then(Json::as_array)
            .into_iter()
            .flatten()
            .map(|w| {
                let category = w[0].as_str().unwrap_or("?").to_owned();
                (category, decode_text(&w[1]).unwrap_or_else(|e| e))
            })
            .collect();
        if expected != *warnings {
            problems.push(format!(
                "expected {}\n     got {}",
                show_warnings(&expected),
                show_warnings(warnings)
            ));
        }
        let unused = case.unused();
        if !unused.is_empty() {
            problems.push(format!(
                "the test never looked at argument {} (use it, or call case.ignore_arg)",
                unused.join(", ")
            ));
        }
        problems
    }
}

fn show_warnings(list: &[(String, String)]) -> String {
    if list.is_empty() {
        return "no warnings".to_owned();
    }
    let list: Vec<String> = list.iter().map(|(c, m)| format!("{c}: {m}")).collect();
    format!("warnings [{}]", list.join("; "))
}

/// What the closure of the test did.
enum Ran {
    Finished { outcome: Result<Outcome>, warnings: Vec<(String, String)> },
    Unknown,
    Panicked(String),
}

fn replay(case: &Case, f: &mut impl FnMut(&Case) -> Result<Outcome>) -> Ran {
    adapt::begin_warnings();
    PANIC.set(Some(String::new()));
    // The closure only gets shared access to `case`, and a panic ends this case.
    let outcome = catch_unwind(AssertUnwindSafe(|| f(case)));
    let message = PANIC.take().unwrap_or_default();
    let warnings = adapt::end_warnings();
    match outcome {
        Ok(Err(e)) if matches!(e.detail(), Detail::Foreign(e) if e.is::<UnknownOp>()) => {
            Ran::Unknown
        }
        Ok(outcome) => Ran::Finished { outcome, warnings },
        Err(payload) if message.is_empty() => resume_unwind(payload),
        Err(_) => Ran::Panicked(message),
    }
}

thread_local! {
    /// While a case runs, panic messages go here instead of to standard error.
    static PANIC: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn install_panic_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let payload: &dyn Any = info.payload();
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| "a value that is not a message".to_owned());
            let place = info.location().map_or(String::new(), |l| format!(" ({l})"));
            let caught = PANIC.with_borrow_mut(|slot| match slot {
                Some(text) => {
                    *text = format!("{message}{place}");
                    true
                }
                None => false,
            });
            if !caught {
                previous(info);
            }
        }));
    });
}

/// `op(array, 2.0, axis=1)` with the arguments as they were before the call.
fn show_call(case: &Case, limit: usize) -> String {
    let case = case.fresh();
    let text = |json: &Json| match case.memory.value(json) {
        Ok(v) => show(&v, limit),
        Err(e) => format!("<{e}>"),
    };
    let args = case.args_json().iter().map(&text);
    let kwargs = case.kwargs_json().map(|(k, v)| format!("{k}={}", text(v)));
    format!("{}({})", case.op(), args.chain(kwargs).collect::<Vec<_>>().join(", "))
}

/// Everything there is to know about a case.
fn describe(case: &Case, run: &Ran) -> String {
    const ALL: usize = 1000;
    let mut out = format!("call:     {}\n", show_call(case, ALL));
    let record = &case.record;
    out += &match (record.get("err"), record.get("ok")) {
        (Some(e), _) => {
            let message = decode_text(&e[1]).unwrap_or_else(|e| e);
            format!("expected: {}: {message}\n", e[0].as_str().unwrap_or("?"))
        }
        (_, Some(e)) => format!("expected: {}\n", show_expected(e, ALL)),
        _ => String::new(),
    };
    if let Some(w) = record.get("warn") {
        out += &format!("expected warnings: {w}\n");
    }
    out += &match run {
        Ran::Finished { outcome: Ok(v), .. } => format!("got:      {}\n", show(v, ALL)),
        Ran::Finished { outcome: Err(e), .. } => format!("got:      {e:?}\n"),
        Ran::Panicked(message) => format!("panicked: {message}\n"),
        Ran::Unknown => "the test does not handle this op\n".to_owned(),
    };
    if let Ran::Finished { warnings, .. } = run
        && !warnings.is_empty()
    {
        out += &format!("got {}\n", show_warnings(warnings));
    }
    if record.get("after").is_some() {
        let after: Vec<String> =
            case.args_json().iter().filter_map(|a| shown_array(case, a)).collect();
        let named =
            case.kwargs_json().filter_map(|(k, a)| Some(format!("{k}={}", shown_array(case, a)?)));
        let after: Vec<String> = after.into_iter().chain(named).collect();
        out += &format!("arrays after the call: {}\n", after.join(", "));
    }
    out
}

fn shown_array(case: &Case, json: &Json) -> Option<String> {
    json.get("a")?;
    let value: Value = case.memory.value(json).ok()?;
    Some(show(&value, 1000))
}
