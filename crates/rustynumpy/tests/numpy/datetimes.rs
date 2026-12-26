//! Dates and business days.

use np::{BusDay, Casting, DatetimeAsString, Roll, TimeZone};
use rustynumpy as np;

#[test]
fn business_days() {
    let t = test!(business_days);
    let days = t.given("days = np.arange('2024-02-23', '2024-03-05', dtype='M8[D]')");
    let gaps = t.given("gaps = np.array(['2024-02-28', 'NaT'], 'M8[D]')");
    t.check("np.is_busday(days)", np::is_busday(&days, ()));
    t.check("np.is_busday(gaps)", np::is_busday(&gaps, ()));
    t.check(
        "np.is_busday(['2024-02-23', '2024-02-24'])",
        np::is_busday(["2024-02-23", "2024-02-24"], ()),
    );
    t.check(
        "np.is_busday('2024-02-23')",
        np::is_busday("2024-02-23", ()),
    );
    t.check("np.is_busday([])", np::is_busday([0.0; 0], ()));
    t.check(
        "np.is_busday(days, 'Sat Sun')",
        np::is_busday(&days, BusDay::new().weekmask("Sat Sun")),
    );
    t.check(
        "np.is_busday(days, [1, 1, 0, 0, 0, 0, 1])",
        np::is_busday(&days, BusDay::new().weekmask([1, 1, 0, 0, 0, 0, 1])),
    );
    t.check(
        "np.busday_count('2024-02', '2024-03')",
        np::busday_count("2024-02", "2024-03", ()),
    );
    t.check(
        "np.busday_count(days, '2024-02-28')",
        np::busday_count(&days, "2024-02-28", ()),
    );
    t.check(
        "np.busday_count('2024-02', days, holidays=['2024-02-26', '2024-02-27'])",
        np::busday_count(
            "2024-02",
            &days,
            BusDay::new().holidays(["2024-02-26", "2024-02-27"]),
        ),
    );
    t.check("np.busday_offset('2024-02-23', [-1, 0, 1, 9])", {
        np::busday_offset("2024-02-23", [-1, 0, 1, 9], ())
    });
    t.check(
        "np.busday_offset(days, 1, 'forward')",
        np::busday_offset(&days, 1, Roll::Forward),
    );
    t.check(
        "np.busday_offset(days, 0, 'backward')",
        np::busday_offset(&days, 0, Roll::Backward),
    );
    t.check(
        "np.busday_offset(days, 0, 'nat')",
        np::busday_offset(&days, 0, Roll::NaT),
    );
    let month = t.given("month = np.arange('2024-03-29', '2024-04-02', dtype='M8[D]')");
    t.check(
        "np.busday_offset(month, 0, 'modifiedfollowing')",
        np::busday_offset(&month, 0, Roll::ModifiedFollowing),
    );
    t.check(
        "np.busday_offset(month, 0, 'modifiedpreceding')",
        np::busday_offset(&month, 0, Roll::ModifiedPreceding),
    );
    t.check(
        "np.busday_offset(days, 2, roll='forward', weekmask='1111110', holidays=['2024-02-26'])",
        np::busday_offset(
            &days,
            2,
            BusDay::new()
                .roll(Roll::Forward)
                .weekmask("1111110")
                .holidays(["2024-02-26"]),
        ),
    );
    t.check(
        "np.busday_offset('2024-02-23', 1.5)",
        np::busday_offset("2024-02-23", 1.5, ()),
    );

    let calendar = np::busdaycalendar(BusDay::new().weekmask("1010100").holidays([
        "2024-02-26",
        "NaT",
        "2024-02-24",
        "2024-01-01",
    ]));
    let calendar = calendar.unwrap();
    let python =
        t.given("dates = np.array(['2024-02-26', 'NaT', '2024-02-24', '2024-01-01'], 'M8[D]')");
    assert_eq!(python.size(), 4);
    t.check(
        "np.busdaycalendar('1010100', dates).weekmask",
        calendar.weekmask(),
    );
    t.check(
        "np.busdaycalendar('1010100', dates).holidays",
        calendar.holidays(),
    );
    t.check(
        "np.busday_count('2024-02', days, busdaycal=np.busdaycalendar('1010100', dates))",
        np::busday_count("2024-02", &days, &calendar),
    );
}

#[test]
fn wrong_business_days() {
    let t = test!(wrong_business_days);
    t.fails(
        "np.busday_offset('2024-02-24', 0)",
        np::busday_offset("2024-02-24", 0, ()),
    );
    let count = |options: BusDay| np::busday_count("2024-02", "2024-03", options);
    t.fails(
        "np.busday_count('2024-02', '2024-03', weekmask='Mon Tu')",
        count(BusDay::new().weekmask("Mon Tu")),
    );
    t.fails(
        "np.busday_count('2024-02', '2024-03', weekmask='0000000')",
        count(BusDay::new().weekmask("0000000")),
    );
    t.fails(
        "np.busday_count('2024-02', '2024-03', weekmask=[1, 1])",
        count(BusDay::new().weekmask([1, 1])),
    );
    t.fails(
        "np.busday_count('2024-02', '2024-03', weekmask=5)",
        count(BusDay::new().weekmask(5)),
    );
    t.fails(
        "np.busday_count('2024-02', '2024-03', holidays='2024-02-01')",
        count(BusDay::new().holidays("2024-02-01")),
    );
    let calendar = np::busdaycalendar(()).unwrap();
    t.fails(
        "np.busday_count('2024-02', '2024-03', 'Mon', busdaycal=np.busdaycalendar())",
        count(BusDay::new().weekmask("Mon").busdaycal(calendar.clone())),
    );
    t.fails(
        "np.busday_count('2024-02', '2024-03', roll='nat')",
        count(Roll::NaT.into()),
    );
    t.fails_with(
        "np.busdaycalendar(busdaycal=np.busdaycalendar())",
        np::busdaycalendar(&calendar),
        "TypeError: busdaycalendar() got an unexpected keyword argument 'busdaycal'",
    );
    t.fails(
        "np.busday_offset(['2024-02-23', '2024-02-27'], [1, 2, 3])",
        np::busday_offset(["2024-02-23", "2024-02-27"], [1, 2, 3], ()),
    );
    let hours = t.given("hours = np.array(['2024-02-23T12'], 'M8[h]')");
    t.fails(
        "np.busday_offset(hours, 1)",
        np::busday_offset(&hours, 1, ()),
    );
}

#[test]
fn dates_as_strings() {
    let t = test!(dates_as_strings);
    let a = t.given(
        "a = np.array([['2024-02-29T12:30', '1969-01-01'], ['NaT', '2024-01-01']], 'M8[s]')",
    );
    let options = DatetimeAsString::new;
    t.check("np.datetime_as_string(a)", np::datetime_as_string(&a, ()));
    t.check(
        "np.datetime_as_string(a, 'auto')",
        np::datetime_as_string(&a, "auto"),
    );
    t.check(
        "np.datetime_as_string(a, 'D')",
        np::datetime_as_string(&a, "D"),
    );
    t.check(
        "np.datetime_as_string(a, unit='ms')",
        np::datetime_as_string(&a, options().unit("ms")),
    );
    t.check(
        "np.datetime_as_string(a, timezone='UTC')",
        np::datetime_as_string(&a, options().timezone(TimeZone::Utc)),
    );
    t.check(
        "np.array(np.datetime_as_string(a[0, 0]), 'U38')",
        np::datetime_as_string(a.get((0, 0)).unwrap(), ()),
    );
    t.check(
        "np.datetime_as_string(a[:0])",
        np::datetime_as_string(a.get(..0).unwrap(), ()),
    );
    t.fails(
        "np.datetime_as_string(a, 'D', casting='safe')",
        np::datetime_as_string(&a, options().unit("D").casting(Casting::Safe)),
    );
    t.fails(
        "np.datetime_as_string(a, 'x')",
        np::datetime_as_string(&a, "x"),
    );
    t.fails(
        "np.datetime_as_string('2024-01-01')",
        np::datetime_as_string("2024-01-01", ()),
    );
}

#[test]
fn units() {
    let t = test!(units);
    let (unit, count) = np::datetime_data("M8[25s]").unwrap();
    t.check("np.datetime_data('M8[25s]')", (unit, count as usize));
    let (unit, count) = np::datetime_data(np::dtype("m8").unwrap()).unwrap();
    t.check("np.datetime_data(np.dtype('m8'))", (unit, count as usize));
    t.fails("np.datetime_data('i4')", np::datetime_data("i4"));
}
