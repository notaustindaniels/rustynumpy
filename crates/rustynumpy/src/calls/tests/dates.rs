use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("time_scalar", |rng| {
        let kind = rng.pick(&[TimeKind::Datetime, TimeKind::Timedelta]);
        let value = match rng.below(4) {
            0 => rng.array(),
            1 => crate::array(rng.pick(&["2024-02-29", "2024-02-29T12:30", "NaT", "today", "x"]))
                .into(),
            2 => {
                let dtype = dtype(rng.pick(&["M8[s]", "m8[D]", ">M8[D]", "i4"])).unwrap();
                rng.of(&dtype, &[])
            }
            _ => crate::array(5).into(),
        };
        let unit = DatetimeMeta::new(engine::dtype::DatetimeUnit::Second, 25);
        look(&time_scalar(&value, rng.option(unit), kind)?)
    }),
    ("date_range", |rng| {
        let dtype = dtype(rng.pick(&["M8[D]", "M8[s]", "m8[h]", "i8", "M8"])).unwrap();
        let mut number = |max| copy(&crate::array(rng.between(-9, max)), Some(&dtype), Order::C);
        let (start, stop) = (number(5)?, number(30)?);
        let step = crate::array(rng.pick(&[1, 2, -1, 0]));
        look(&date_range(rng.option(&start), &stop, rng.option(&step))?)
    }),
    ("busday_offset", |rng| {
        let roll = rng.pick(&[Roll::Following, Roll::Preceding, Roll::Nat, Roll::Raise]);
        let dates = rng.dates();
        let offsets = if rng.one_in(3) {
            rng.similar(&dates)
        } else {
            rng.indices()
        };
        look(&busday_offset(&dates, &offsets, roll, &rng.calendar())?)
    }),
    ("busday_count", |rng| {
        let dates = rng.dates();
        let ends = if rng.one_in(3) {
            rng.similar(&dates)
        } else {
            rng.dates()
        };
        look(&busday_count(&dates, &ends, &rng.calendar())?)
    }),
    ("is_busday", |rng| {
        look(&is_busday(&rng.dates(), &rng.calendar())?)
    }),
    ("holidays", |rng| holidays(&rng.dates()).map(drop)),
    ("datetime_as_string", |rng| {
        let unit = rng.pick(&["auto", "D", "s", "us", "Y", "x"]);
        let timezone = rng.pick(&["naive", "UTC"]);
        let (dates, casting) = (rng.dates(), rng.casting());
        look(&datetime_as_string(
            &dates,
            rng.option(unit),
            timezone,
            casting,
        )?)
    }),
];
