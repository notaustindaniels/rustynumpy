use rustynumpy_core::datetime::calendar::*;
use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit};
use rustynumpy_core::{Casting, Error, ErrorKind, TypeNum};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use crate::*;

#[test]
fn values_and_fields() {
    let mut c = Checker::new("datetime_fields");
    for r in golden_records!("datetime_fields") {
        match text(&r["f"]) {
            "to_fields" => {
                let m = meta(&r["meta"]);
                let expected = raw::vec::<i64>(&r["r"]);
                let ok = raw::vec::<bool>(&r["ok"]);
                let back = raw::vec::<i64>(&r["back"]);
                for (i, v) in raw::vec::<i64>(&r["v"]).into_iter().enumerate() {
                    let got = DateTimeFields::from_value(v, m);
                    let good = match &got {
                        Ok(f) => ok[i] && field_values(f) == expected[9 * i..9 * i + 9],
                        Err(e) => {
                            !ok[i]
                                && r["e"][0] == e.kind().python_name()
                                && r["e"][1] == *e.message()
                        }
                    };
                    c.check(good, || format!("{v} {m:?}: {got:?}"));
                    if let Ok(f) = got {
                        let got = f.to_value(m).unwrap();
                        c.check(got == back[i], || format!("{v} {m:?} back: {got}"));
                    }
                }
            }
            "to_fields1" => {
                let got = DateTimeFields::from_value(int(&r["v"]), meta(&r["meta"]))
                    .map(|f| list(field_values(&f).map(Value::from)));
                c.check(agrees(&r, &got), || format!("{r}: {got:?}"));
            }
            "from_fields1" => {
                let fields = to_fields(&ints(&r["fields"]));
                let got = fields.to_value(meta(&r["meta"])).map(Value::from);
                c.check(agrees(&r, &got), || format!("{r}: {got:?}"));
            }
            "civil" => {
                let expected = raw::vec::<i64>(&r["r"]);
                for (i, days) in raw::vec::<i64>(&r["days"]).into_iter().enumerate() {
                    let (y, m, d) = civil_from_days(days);
                    let got = [y, m.into(), d.into()];
                    c.check(got == expected[3 * i..3 * i + 3], || format!("day {days}: {got:?}"));
                    c.check(days_to_month_number(days) == m, || "month");
                    c.check(days_from_civil(y, m, d) == days, || format!("day {days} back"));
                }
            }
            "days" => {
                let fields = raw::vec::<i64>(&r["fields"]);
                let days = raw::vec::<i64>(&r["days"]);
                let minutes = raw::vec::<i64>(&r["minutes"]);
                let leap = raw::vec::<bool>(&r["leap"]);
                for (i, f) in fields.chunks(9).enumerate() {
                    let f = to_fields(f);
                    let good = f.days() == days[i]
                        && f.minutes() == minutes[i]
                        && is_leapyear(f.year) == leap[i];
                    c.check(good, || format!("{f:?}: {} {}", f.days(), f.minutes()));
                }
            }
            "from_fields" => {
                let fields = raw::vec::<i64>(&r["fields"]);
                for (m, expected) in r["r"].as_object().unwrap() {
                    let m = DateTimeMeta::parse(m.as_bytes()).unwrap();
                    for (f, e) in fields.chunks(9).zip(raw::vec::<i64>(expected)) {
                        let got = to_fields(f).to_value(m).unwrap();
                        c.check(got == e, || format!("{f:?} {m:?}: {got}, not {e}"));
                    }
                }
            }
            other => panic!("unknown record {other}"),
        }
    }
    c.finish();
}

fn flags(all: impl IntoIterator<Item = bool>) -> String {
    all.into_iter().map(|f| if f { '1' } else { '0' }).collect()
}

#[test]
fn metadata() {
    let mut c = Checker::new("datetime_meta");
    for r in golden_records!("datetime_meta") {
        let (a, b) = (r.get("a").map(|v| v as &Value), r.get("b"));
        let got = match text(&r["f"]) {
            "parse" => DateTimeMeta::parse(&raw::bytes(&r["t"])).map(meta_value),
            "parse_metastr" => DateTimeMeta::parse_metastr(&raw::bytes(&r["t"])).map(meta_value),
            "tuple" => {
                let name = text(&r["u"]).as_bytes();
                DateTimeMeta::from_tuple(name, int(&r["num"]), int(&r["den"])).map(meta_value)
            }
            "metastr" => {
                let m = meta(&r["meta"]);
                let scalar = format!("np.datetime64('NaT','{}')", m.metastr(true));
                c.check(r["repr"] == scalar.as_str(), || format!("{r}: {scalar}"));
                Ok(m.metastr(false).into())
            }
            "typestr" => parse_datetime_typestr(text(&r["t"]).as_bytes()).map(|dt| {
                let kind = if dt.num() == TypeNum::DateTime { "M" } else { "m" };
                let m = dt.datetime_meta();
                list([kind.into(), m.base.as_str().into(), m.num.into()])
            }),
            "odd_gcd" => {
                metadata_gcd(meta(a.unwrap()), meta(b.unwrap()), false, false).map(meta_value)
            }
            "check" => {
                let (a, b, rule) = (meta(a.unwrap()), meta(b.unwrap()), casting(&r["c"]));
                let name = "NumPy timedelta64 scalar";
                match text(&r["k"]) {
                    "datetime" => check_datetime64_metadata_cast(name, a, b, rule),
                    _ => check_timedelta64_metadata_cast(name, a, b, rule),
                }
                .map(|()| Value::Null)
            }
            "units" => {
                let (a, b) = (unit(a.unwrap()).unwrap(), unit(b.unwrap()).unwrap());
                let datetime = CASTINGS.map(|k| can_cast_datetime64_units(a, b, k));
                let timedelta = CASTINGS.map(|k| can_cast_timedelta64_units(a, b, k));
                Ok(flags(datetime.into_iter().chain(timedelta)).into())
            }
            "pair" => {
                check_pair(&mut c, &r, meta(a.unwrap()), meta(b.unwrap()));
                continue;
            }
            other => panic!("unknown record {other}"),
        };
        c.check(agrees(&r, &got), || format!("{r}: {got:?}"));
    }
    c.finish();
}

fn check_pair(c: &mut Checker, r: &Value, a: DateTimeMeta, b: DateTimeMeta) {
    let factor = conversion_factor(a, b).map(|(n, d)| list([n.into(), d.into()]));
    c.check(agrees(&r["factor"], &factor), || format!("{r}: {factor:?}"));
    let strict = [(false, false), (false, true), (true, false), (true, true)];
    for (i, (s1, s2)) in strict.into_iter().enumerate() {
        let gcd = metadata_gcd(a, b, s1, s2).map(meta_value);
        c.check(agrees(&r["gcd"][i], &gcd), || format!("{r}: {s1} {s2} {gcd:?}"));
    }
    let divides = flags([false, true].map(|s| metadata_divides(a, b, s)));
    c.check(r["divides"] == divides.as_str(), || format!("{r}: divides {divides}"));
    let datetime = CASTINGS.map(|k| can_cast_datetime64_metadata(a, b, k));
    let timedelta = CASTINGS.map(|k| can_cast_timedelta64_metadata(a, b, k));
    let cast = flags(datetime.into_iter().chain(timedelta));
    c.check(r["cast"] == cast.as_str(), || format!("{r}: cast {cast}"));
    for (i, (is_timedelta, same_order)) in
        [(false, true), (false, false), (true, true), (true, false)].into_iter().enumerate()
    {
        let (level, view) = time_cast_level(a, b, is_timedelta, same_order);
        let number = CASTINGS.iter().position(|&k| k == level).unwrap();
        let got = list([number.into(), view.into()]);
        c.check(r["levels"][i] == got, || format!("{r}: level {i} {got}"));
    }
}

#[test]
fn promotion() {
    let day = DateTimeMeta::new(DateTimeUnit::D, 1);
    let year = DateTimeMeta::new(DateTimeUnit::Y, 1);
    let dt = promote_datetime_types((year, false), (day, false)).unwrap();
    assert_eq!((dt.num(), dt.datetime_meta()), (TypeNum::DateTime, day));
    let dt = promote_datetime_types((day, true), (day, false)).unwrap();
    assert_eq!((dt.num(), dt.datetime_meta()), (TypeNum::DateTime, day));
    let dt = promote_datetime_types((day, true), (day, true)).unwrap();
    assert_eq!((dt.num(), dt.datetime_meta()), (TypeNum::TimeDelta, day));
    // np.promote_types('m8[Y]', 'M8[D]') and the other way round
    let e = promote_datetime_types((year, true), (day, false)).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Type);
    assert!(promote_datetime_types((day, true), (year, false)).is_ok());
}

/// NumPy crashes for these; they must be harmless errors here.
#[test]
fn zero_multipliers_and_divisors() {
    let zero = DateTimeMeta::parse(b"[0s]").unwrap();
    let ms = DateTimeMeta::new(DateTimeUnit::Ms, 1);
    assert_eq!(DateTimeMeta::parse(b"[s/0]").unwrap_err().kind(), ErrorKind::Value);
    assert_eq!(DateTimeMeta::parse(b"[W/0]").unwrap_err().kind(), ErrorKind::Value);
    for (a, b) in [(zero, ms), (ms, zero)] {
        assert_eq!(conversion_factor(a, b).unwrap_err().kind(), ErrorKind::Value);
        assert_eq!(cast_timedelta_to_timedelta(a, b, 5).unwrap_err().kind(), ErrorKind::Value);
        for is_timedelta in [false, true] {
            assert!(TimeCast::new(a, b, is_timedelta).is_err());
            time_cast_level(a, b, is_timedelta, true);
        }
        metadata_divides(a, b, true);
        cast_datetime_to_datetime(a, b, 5).unwrap();
    }
    assert_eq!(cast_datetime_to_datetime(zero, ms, 5).unwrap(), 0);
    let negative = DateTimeMeta::new(DateTimeUnit::S, i32::MIN);
    for v in [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX] {
        for (a, b) in [(negative, ms), (ms, negative)] {
            let _ = cast_timedelta_to_timedelta(a, b, v);
            let _ = cast_datetime_to_datetime(a, b, v);
        }
    }
}

#[test]
fn casts() {
    let mut c = Checker::new("datetime_cast");
    for r in golden_records!("datetime_cast") {
        let (src, dst) = (meta(&r["src"]), meta(&r["dst"]));
        let is_timedelta = r["k"] == "timedelta";
        let expected = raw::vec::<i64>(&r["r"]);
        let array_cast = TimeCast::new(src, dst, is_timedelta);
        for (i, v) in raw::vec::<i64>(&r["v"]).into_iter().enumerate() {
            let scalar = if is_timedelta {
                cast_timedelta_to_timedelta(src, dst, v)
            } else {
                cast_datetime_to_datetime(src, dst, v)
            };
            let whole = match &array_cast {
                Ok(cast) => cast.apply(v),
                Err(e) => Err(Error::new(e.kind(), e.message())),
            };
            for (j, got) in [scalar, whole].iter().enumerate() {
                let good = match (got, int(&r["which"][i][j])) {
                    (Ok(got), -1) => *got == expected[2 * i + j],
                    (Err(e), n @ 0..) => {
                        let expected = &r["errors"][n as usize];
                        expected[0] == e.kind().python_name() && expected[1] == *e.message()
                    }
                    _ => false,
                };
                c.check(good, || format!("{} {src:?}->{dst:?} {v} [{j}]: {got:?}", r["k"]));
            }
        }
    }
    c.finish();
}

#[test]
fn python_values() {
    let mut c = Checker::new("datetime_python");
    for r in golden_records!("datetime_python") {
        let args: Vec<i64> = r["a"].as_array().map_or(vec![], |_| ints(&r["a"]));
        let small = |i: usize| args[i] as i32;
        let got = match text(&r["f"]) {
            "item" if r["k"] == "M8" => {
                datetime_item(int(&r["v"]), meta(&r["meta"])).map(|item| match item {
                    DateTimeItem::None => Value::Null,
                    DateTimeItem::Int(v) => v.into(),
                    DateTimeItem::Date(f) => {
                        list(["date".into(), f.year.into(), f.month.into(), f.day.into()])
                    }
                    DateTimeItem::DateTime(f) => {
                        let mut v = vec![Value::from("datetime")];
                        v.extend(field_values(&f)[..7].iter().map(|&x| Value::from(x)));
                        v.into()
                    }
                })
            }
            "item" => timedelta_item(int(&r["v"]), meta(&r["meta"])).map(|item| match item {
                TimeDeltaItem::None => Value::Null,
                TimeDeltaItem::Int(v) => v.into(),
                TimeDeltaItem::Delta(f) => {
                    list(["delta".into(), f.day.into(), f.sec.into(), f.us.into()])
                }
            }),
            "parts" => TimeDeltaFields::from_value(int(&r["v"]), meta(&r["meta"])).map(|f| {
                list([f.day.into(), f.sec.into(), f.us.into(), f.ps.into(), f.as_.into()])
            }),
            "date" => {
                DateTimeFields::from_date(args[0], small(1), small(2)).map(|f| f.days().into())
            }
            "datetime" => DateTimeFields::from_datetime(
                args[0],
                small(1),
                small(2),
                small(3),
                small(4),
                small(5),
                small(6),
            )
            .and_then(|f| f.to_value(DateTimeMeta::new(DateTimeUnit::Us, 1)))
            .map(Value::from),
            "delta" => timedelta_from_parts(
                args[0],
                small(1),
                small(2),
                optional_meta(&r["meta"]),
                Casting::SameKind,
            )
            .map(typed_value),
            "arange" => datetime_arange_length(args[0], args[1], args[2]).map(Value::from),
            "add_minutes" => {
                let mut f = to_fields(&args);
                f.add_minutes(int(&r["m"]) as i32);
                let date = format!("{:04}-{:02}-{:02}", f.year, f.month, f.day);
                let time = format!("T{:02}:{:02}:{:02}", f.hour, f.min, f.sec);
                let expected = &text(&r["r"])[..19];
                c.check(expected == date + &time, || format!("{r}: {f:?}"));
                let mut g = to_fields(&args);
                g.add_seconds(60 * int(&r["m"]) as i32);
                c.check(f == g, || format!("{r}: add_seconds {g:?}"));
                continue;
            }
            other => panic!("unknown record {other}"),
        };
        c.check(agrees(&r, &got), || format!("{r}: {got:?}"));
    }
    c.finish();
}

#[test]
fn timedelta_without_fixed_length() {
    for base in [DateTimeUnit::Y, DateTimeUnit::M, DateTimeUnit::Generic] {
        let e = TimeDeltaFields::from_value(1, DateTimeMeta::new(base, 1)).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Runtime);
        assert_eq!(e.message(), "NumPy timedelta metadata is corrupted with invalid base unit");
    }
}
