//! Overflow and other cases far from everyday dates.

use rustynumpy_core::Casting;
use rustynumpy_core::datetime::busday::*;
use rustynumpy_core::datetime::calendar::*;
use rustynumpy_core::datetime::iso::{IsoOptions, make_iso_8601_datetime};
use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use crate::*;

#[test]
fn limits() {
    let mut c = Checker::new("datetime_limits");
    for r in golden_records!("datetime_limits") {
        match text(&r["f"]) {
            "from_fields" => {
                let fields = raw::vec::<i64>(&r["fields"]);
                for (f, e) in fields.chunks(9).zip(raw::vec::<i64>(&r["r"])) {
                    let got = to_fields(f).to_value(meta(&r["meta"])).unwrap();
                    c.check(got == e, || format!("{f:?} {}: {got}, not {e}", r["meta"]));
                }
            }
            "weeks" => {
                let [day, week] =
                    [DateTimeUnit::D, DateTimeUnit::W].map(|u| DateTimeMeta::new(u, 1));
                let values = raw::vec::<i64>(&r["v"]);
                for (v, e) in values.into_iter().zip(raw::vec::<i64>(&r["r"])) {
                    let got = cast_datetime_to_datetime(day, week, v).unwrap();
                    c.check(got == e, || format!("weeks of {v}: {got}, not {e}"));
                }
            }
            "far_offset" => {
                let date = ints(&r["a"]);
                let fields = DateTimeFields::from_datetime(
                    date[0],
                    date[1] as i32,
                    date[2] as i32,
                    7,
                    8,
                    9,
                    0,
                );
                let options = IsoOptions {
                    local: true,
                    utc: false,
                    unit: Some(DateTimeUnit::Min),
                    tzoffset: Some(int(&r["o"]) as i32),
                    casting: Casting::Unsafe,
                };
                let got = make_iso_8601_datetime(&fields.unwrap(), &options).unwrap();
                let expected: String = raw::bytes(&r["r"]).into_iter().map(char::from).collect();
                c.check(got == expected, || format!("{r}: {got:?}, not {expected:?}"));
            }
            "parse" => {
                let got = DateTimeMeta::parse(&raw::bytes(&r["t"])).map(meta_value);
                c.check(agrees(&r, &got), || format!("{r}: {got:?}"));
            }
            "busday" => check_busday(&mut c, &r),
            other => panic!("unknown record {other}"),
        }
    }
    c.finish();
}

fn check_busday(c: &mut Checker, r: &Value) {
    let mask: Vec<bool> =
        r["mask"].as_array().unwrap().iter().map(|b| b.as_bool().unwrap()).collect();
    let mask = weekmask_from_slice(&mask).unwrap();
    let cal = BusDayCalendar::new(mask, raw::vec(&r["holidays"])).unwrap();
    let begin = raw::vec::<i64>(&r["begin"]);
    let offsets = raw::vec::<i64>(&r["offsets"]);
    for (&date, open) in begin.iter().zip(raw::vec::<bool>(&r["open"])) {
        c.check(cal.is_business_day(date) == open, || format!("{mask:?} {date} open: {open}"));
    }
    for name in ["nat", "following", "preceding", "modifiedfollowing", "modifiedpreceding"] {
        let roll = name.parse().unwrap();
        let mut expected = raw::vec::<i64>(&r[name]).into_iter();
        for &date in &begin {
            for &offset in &offsets {
                let (got, e) = (cal.offset(date, offset, roll).unwrap(), expected.next().unwrap());
                let what = || format!("{mask:?} {date} by {offset} {name}: {got}, not {e}");
                c.check(got == e, what);
            }
        }
    }
    let pairs = raw::vec::<i64>(&r["pairs"]);
    for (p, e) in pairs.chunks(2).zip(raw::vec::<i64>(&r["count"])) {
        let got = cal.count(p[0], p[1]).unwrap();
        c.check(got == e, || format!("{mask:?} count {p:?}: {got}, not {e}"));
    }
}
