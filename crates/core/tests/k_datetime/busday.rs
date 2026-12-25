use rustynumpy_core::datetime::busday::*;
use rustynumpy_core::datetime::calendar::NAT;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use crate::*;

const ROLLS: [&str; 8] = [
    "raise",
    "nat",
    "forward",
    "following",
    "backward",
    "preceding",
    "modifiedfollowing",
    "modifiedpreceding",
];

fn mask_value(mask: WeekMask) -> Value {
    list(mask.map(Value::from))
}

fn bools(v: &Value) -> Vec<bool> {
    v.as_array().unwrap().iter().map(|b| b.as_bool().unwrap()).collect()
}

#[test]
fn business_days() {
    let mut c = Checker::new("datetime_busday");
    let default = BusDayCalendar::default();
    let empty = BusDayCalendar::from_parts([false; 7], vec![]);
    for r in golden_records!("datetime_busday") {
        let got = match text(&r["f"]) {
            "mask" => parse_weekmask(text(&r["t"]).as_bytes()).map(mask_value),
            "mask_list" => weekmask_from_slice(&bools(&r["m"])).map(mask_value),
            "new" => BusDayCalendar::new(parse_weekmask(text(&r["m"]).as_bytes()).unwrap(), vec![])
                .map(|_| Value::Null),
            "zero_mask" => match text(&r["k"]) {
                "offset" => empty.offset(0, 1, BusDayRoll::Nat),
                "count" => empty.count(0, 5),
                _ => empty.check_weekmask().map(|()| 0),
            }
            .map(Value::from),
            "rollname" => text(&r["t"])
                .parse()
                .and_then(|roll| default.offset(15045, 0, roll))
                .map(Value::from),
            "offset1" => {
                let roll = text(&r["roll"]).parse().unwrap();
                default.offset(int(&r["d"]), int(&r["o"]), roll).map(Value::from)
            }
            "count1" => default.count(int(&r["a"]), int(&r["b"])).map(Value::from),
            "year" => {
                let holidays = raw::vec(&r["holidays"]);
                let cal = BusDayCalendar::new(DEFAULT_WEEKMASK, holidays).unwrap();
                let (start, i) = (int(&r["start"]), int(&r["i"]));
                let count = cal.count(start, start + i).unwrap();
                c.check(r["count"] == count, || format!("{r}: count {count}"));
                cal.offset(start, i, BusDayRoll::Raise).map(Value::from)
            }
            "calendar" => {
                check_calendar(&mut c, &r);
                continue;
            }
            other => panic!("unknown record {other}"),
        };
        c.check(agrees(&r, &got), || format!("{r}: {got:?}"));
    }
    c.finish();
}

fn check_calendar(c: &mut Checker, r: &Value) {
    let mask = weekmask_from_slice(&bools(&r["mask"])).unwrap();
    let cal = BusDayCalendar::new(mask, raw::vec(&r["holidays"])).unwrap();
    c.check(cal.holidays() == raw::vec::<i64>(&r["normal"]), || "normalised holidays");
    c.check(cal.weekmask() == &mask, || "mask");
    let days = mask.iter().filter(|&&b| b).count();
    c.check(cal.busdays_in_weekmask() == days, || "days in mask");

    let begin = raw::vec::<i64>(&r["begin"]);
    let end = raw::vec::<i64>(&r["end"]);
    let offsets = raw::vec::<i64>(&r["offsets"]);
    let open = raw::vec::<bool>(&r["is_busday"]);
    let count = raw::vec::<i64>(&r["count"]);
    for (i, &date) in begin.iter().enumerate() {
        c.check(cal.is_business_day(date) == open[i], || format!("{date} open: {}", open[i]));
        if i > 0 {
            let got = cal.count(date, end[i]).unwrap();
            c.check(got == count[i - 1], || format!("count {date} {}: {got}", end[i]));
        }
    }
    for name in ROLLS {
        let roll: BusDayRoll = name.parse().unwrap();
        let rolled = raw::vec::<i64>(&r[format!("roll_{name}")]);
        let moved = raw::vec::<i64>(&r[format!("offset_{name}")]);
        for (i, &date) in begin.iter().enumerate() {
            if roll == BusDayRoll::Raise && !open[i] {
                let e = cal.roll(date, roll).unwrap_err();
                let expected = if date == NAT {
                    "NaT input in busday_offset"
                } else {
                    "Non-business day date in busday_offset"
                };
                c.check(e.message() == expected, || format!("{date} {name}: {e:?}"));
                continue;
            }
            let got = cal.roll(date, roll).unwrap();
            c.check(got == rolled[i], || format!("roll {date} {name}: {got}, not {}", rolled[i]));
            let got = cal.offset(date, offsets[i], roll).unwrap();
            c.check(got == moved[i], || {
                format!("offset {date} by {} {name}: {got}, not {}", offsets[i], moved[i])
            });
        }
    }
}

/// Dates near the limits of the type must not panic or loop forever.
#[test]
fn extreme_dates() {
    let cal = BusDayCalendar::new(DEFAULT_WEEKMASK, vec![i64::MAX, i64::MIN + 1]).unwrap();
    let values = [i64::MIN, i64::MIN + 1, i64::MIN + 5, -1, 0, i64::MAX - 5, i64::MAX];
    for date in values {
        for other in values {
            for roll in ROLLS {
                let _ = cal.offset(date, other, roll.parse().unwrap());
            }
            let _ = cal.count(date, other);
        }
        cal.is_business_day(date);
    }
}
