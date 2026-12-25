use std::cell::RefCell;
use std::time::{SystemTime, UNIX_EPOCH};

use rustynumpy_core::datetime::calendar::DateTimeFields;
use rustynumpy_core::datetime::iso::*;
use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{Casting, ErrorKind, err};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use crate::*;

thread_local! {
    static CAUGHT: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` and return the categories of the warnings it issued.
fn catch_warnings<T>(f: impl FnOnce() -> T) -> (T, Vec<Value>) {
    fn handler(category: Category, _: &str) -> Result<()> {
        CAUGHT.with(|c| c.borrow_mut().push(category.python_name().into()));
        Ok(())
    }
    // Every test installs the same handler, so it does not matter which one is first.
    warnings::set_handler(Some(handler));
    CAUGHT.take();
    let result = f();
    (result, CAUGHT.take())
}

fn parsed_value(p: &ParsedDateTime, with_date: bool) -> Value {
    let fields =
        if with_date { list(field_values(&p.fields).map(Value::from)) } else { Value::Null };
    list([fields, p.best_unit.as_str().into(), i64::from(p.special).into()])
}

#[test]
fn parse() {
    let mut c = Checker::new("datetime_iso_parse");
    for r in golden_records!("datetime_iso_parse") {
        let kind = text(&r["f"]);
        let (got, caught) = match kind {
            "parse" | "clock" => {
                let bytes = if kind == "parse" {
                    raw::bytes(&r["t"])
                } else {
                    text(&r["t"]).as_bytes().to_vec()
                };
                let mut caught = Vec::new();
                let mut warn = |category: Category, message: &str| {
                    caught.push(list([category.python_name().into(), message.into()]));
                    Ok(())
                };
                let (u, rule) = (unit(&r["u"]), casting(&r["c"]));
                let got = parse_iso_8601_datetime_with(&bytes, u, rule, &mut warn);
                if let Ok(p) = &got {
                    c.check(p.has_timezone == !caught.is_empty(), || format!("{r}: has_timezone"));
                }
                (got.map(|p| parsed_value(&p, kind == "parse")), caught)
            }
            "datetime64" | "timedelta64" => {
                let f =
                    if kind == "datetime64" { datetime_from_string } else { timedelta_from_string };
                catch_warnings(|| {
                    f(text(&r["t"]).as_bytes(), optional_meta(&r["u"]), Casting::SameKind)
                        .map(typed_value)
                })
            }
            "codepoints" => catch_warnings(|| {
                let codepoints = raw::vec::<u32>(&r["t"]);
                let seconds = DateTimeMeta::new(DateTimeUnit::S, 1);
                parse_iso_8601_codepoints(&codepoints, Some(seconds.base), Casting::SameKind)
                    .and_then(|p| p.fields.to_value(seconds))
                    .map(Value::from)
            }),
            "combine" => {
                let strings = r["t"].as_array().unwrap();
                let got = strings.iter().try_fold(DateTimeMeta::GENERIC, |m, s| {
                    combine_string_metadata(m, text(s).as_bytes())
                });
                c.check(agrees(&r, &got.map(meta_value)), || format!("{r}"));
                continue;
            }
            other => panic!("unknown record {other}"),
        };
        c.check(agrees(&r, &got), || format!("{r}: {got:?}"));
        c.check(r["w"] == Value::Array(caught.clone()), || format!("{r}: warnings {caught:?}"));
    }
    c.finish();
}

#[test]
fn warnings_can_stop_parsing() {
    let mut refuse = |_: Category, m: &str| Err(err!(Warning, "{m}"));
    let mut parse = |t: &[u8]| parse_iso_8601_datetime_with(t, None, Casting::Unsafe, &mut refuse);
    // The offset is wrong as well, but the warning comes first.
    let e = parse(b"2000-01-01T00+99").unwrap_err();
    assert_eq!((e.kind(), &*e.message()), (ErrorKind::Warning, TIMEZONE_WARNING));
    assert!(parse(b"2000-01-01T00").is_ok());
}

fn unix_time() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64
}

#[test]
fn now_and_today() {
    let parse = |t: &[u8]| parse_iso_8601_datetime(t, None, Casting::SameKind).unwrap().fields;
    let seconds = DateTimeMeta::new(DateTimeUnit::S, 1);

    let before = unix_time();
    let now = parse(b"now").to_value(seconds).unwrap();
    assert!((before..=unix_time()).contains(&now));

    // The local day differs from the UTC day by at most one.
    let today = parse(b"today");
    assert!((today.days() - unix_time().div_euclid(86400)).abs() <= 1);
    assert_eq!(today, DateTimeFields::date(today.year, today.month, today.day));
}

#[test]
fn local_datetime_as_string() {
    let parse = |timezone: &[u8]| {
        let (unit, rule) = (DateTimeUnit::S, Casting::SameKind);
        IsoOptions::for_datetime_as_string(unit, Some(b"auto"), Some(timezone), rule).unwrap()
    };
    let local = IsoOptions {
        local: true,
        utc: false,
        unit: None,
        tzoffset: None,
        casting: Casting::SameKind,
    };
    assert_eq!(parse(b"local"), local);
    assert_eq!(parse(b"UTC"), IsoOptions { local: false, utc: true, ..local });
}

fn options(r: &Value, rule: Casting) -> IsoOptions {
    let o = &r["o"];
    IsoOptions {
        local: o[0] == 1,
        utc: o[1] == 1,
        unit: unit(&o[2]),
        tzoffset: Some(int(&o[3]) as i32),
        casting: rule,
    }
}

/// Format into `size` bytes: the text and whether a NUL follows it.
fn write(size: usize, fields: &DateTimeFields, options: &IsoOptions) -> Result<Value> {
    let mut out = vec![b'#'; size];
    let len = write_iso_8601_datetime(fields, &mut out, options)?;
    let end = out.iter().position(|&b| b == 0);
    assert_eq!(end.unwrap_or(size), len);
    assert!(out[len..].iter().skip(1).all(|&b| b == b'#'), "bytes after the text have changed");
    Ok(list([String::from_utf8(out[..len].to_vec()).unwrap().into(), end.is_some().into()]))
}

#[test]
fn format() {
    let mut c = Checker::new("datetime_iso_format");
    for r in golden_records!("datetime_iso_format") {
        let got = match text(&r["f"]) {
            "strlen" => {
                let u = unit(&r["u"]);
                Ok(list([false, true].map(|local| iso_8601_strlen(local, u).into())))
            }
            "make" => {
                let (fields, options) = (to_fields(&ints(&r["a"])), options(&r, casting(&r["c"])));
                let written = write(MAX_ISO_8601_STRLEN, &fields, &options);
                let made = make_iso_8601_datetime(&fields, &options);
                if let Ok(v) = &written {
                    c.check(v[0] == made.unwrap().as_str(), || format!("{r}: make"));
                }
                written
            }
            "make_short" => {
                let fields = to_fields(&ints(&r["a"]));
                write(int(&r["n"]) as usize, &fields, &options(&r, Casting::Unsafe))
            }
            "as_string" => {
                let base = unit(&r["base"]).unwrap();
                let argument = |key: &str| r[key].as_str().map(str::as_bytes);
                let rule = casting(&r["c"]);
                IsoOptions::for_datetime_as_string(base, argument("u"), argument("tz"), rule)
                    .and_then(|options| {
                        let meta = DateTimeMeta::new(base, 1);
                        let fields = DateTimeFields::from_value(int(&r["v"]), meta)?;
                        make_iso_8601_datetime(&fields, &options)
                    })
                    .map(Value::from)
            }
            "local" => continue, // see below
            other => panic!("unknown record {other}"),
        };
        c.check(agrees(&r, &got), || format!("{r}: {got:?}"));
    }
    c.finish();
}

/// The C library reads the time zone of a process once, so each zone gets a process:
/// this test starts its own executable again with `TZ` set.
#[cfg(unix)]
#[test]
fn local_time() {
    const CHILD: &str = "K_DATETIME_ZONE";
    let records = golden_records!("datetime_iso_format");
    let records = records.iter().filter(|r| r["f"] == "local");
    if let Ok(zone) = std::env::var(CHILD) {
        let mut c = Checker::new("local time");
        for r in records.filter(|r| r["tz"] == zone.as_str()) {
            let fields = to_fields(&ints(&r["a"]));
            let options = options(r, casting(&r["c"]));
            let got = write(MAX_ISO_8601_STRLEN, &fields, &options);
            c.check(agrees(r, &got), || format!("{r}: {got:?}"));
            // -1 and nothing both mean the zone of the system.
            let same =
                write(MAX_ISO_8601_STRLEN, &fields, &IsoOptions { tzoffset: None, ..options });
            c.check(agrees(r, &same), || format!("{r}: {same:?}"));
        }
        // POSIX counts the offset to the west: "ABC24" is a day behind.
        let offset = match zone.as_str() {
            "UTC0" => 0,
            "ABC24" => -86400,
            "IST-5:30" => 19800,
            _ => return c.finish(),
        };
        let day = || (unix_time() + offset).div_euclid(86400);
        let before = day();
        let today = parse_iso_8601_datetime(b"today", None, Casting::No).unwrap().fields.days();
        c.check((before..=day()).contains(&today), || format!("{zone}: today is {today}"));
        return c.finish();
    }
    let mut zones: Vec<&str> = records.map(|r| text(&r["tz"])).collect();
    zones.dedup();
    assert!(zones.len() > 5);
    for zone in zones {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "iso::local_time"])
            .env("TZ", zone)
            .env(CHILD, zone)
            .output()
            .unwrap();
        let shown = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && shown.contains("1 passed"), "{zone}: {shown}");
    }
}
