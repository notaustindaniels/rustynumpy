// Counts business days, and calculates with dates and times. In Python:
//
//     import numpy as np
//
//     holidays = ["2024-01-01", "2024-01-15"]
//     days = np.arange("2024-01-01", "2024-02-01", dtype="datetime64[D]")
//     work = days[np.is_busday(days, holidays=holidays)]
//     print(f"{work.size} of {days.size} days, from {work[0]} to {work.max()}")
//     print(np.busday_count("2024-01-01", "2025-01-01", holidays=holidays))
//
//     months = np.arange("2024-02", "2024-06", dtype="datetime64[M]")
//     print("last business days:", np.busday_offset(months, -1, roll="forward"))
//     weekdays = (days.astype(int) + 3) % 7
//     print("from Monday to Sunday:", np.bincount(weekdays))
//
//     pause = np.datetime64("2024-03-01") - np.datetime64("2023-12-25")
//     print(pause, "are", pause.astype("timedelta64[h]"))
//     times = np.datetime64("2024-01-01T00:00") + np.arange(0, 300, 90)
//     print(np.datetime_as_string(times), times.dtype)

use np::{BusDay, Roll};
use rustynumpy as np;

fn main() -> np::Result<()> {
    let holidays = ["2024-01-01", "2024-01-15"];
    let (start, end) = (
        np::datetime64("2024-01-01", ())?,
        np::datetime64("2024-02-01", ())?,
    );
    let days = np::arange((&start, &end))?;
    let options = BusDay::new().holidays(holidays);
    let work = days.get(np::is_busday(&days, options.clone())?)?;
    let (first, last) = (work.get(0)?, work.max(())?);
    println!(
        "{} of {} days, from {first} to {last}",
        work.size(),
        days.size()
    );
    println!("{}", np::busday_count("2024-01-01", "2025-01-01", options)?);

    let (start, end) = (
        np::datetime64("2024-02", ())?,
        np::datetime64("2024-06", ())?,
    );
    let months = np::arange((&start, &end))?;
    println!(
        "last business days: {}",
        np::busday_offset(&months, -1, Roll::Forward)?
    );
    let weekdays = (days.astype(np::int64)? + 3) % 7;
    println!("from Monday to Sunday: {}", np::bincount(&weekdays, ())?);

    let pause = np::datetime64("2024-03-01", ())? - np::datetime64("2023-12-25", ())?;
    println!("{pause} are {}", pause.astype("timedelta64[h]")?);
    let times = np::datetime64("2024-01-01T00:00", ())? + np::arange((0, 300, 90))?;
    println!("{} {}", np::datetime_as_string(&times, ())?, times.dtype());
    Ok(())
}
