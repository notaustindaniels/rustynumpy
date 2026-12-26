// Reads tables from text, and writes one. In Python:
//
//     import io
//     import numpy as np
//
//     csv = """station,date,temperature,rain
//     A1,2024-01-01,3.5,0.0
//     A1,2024-01-02,4.0,1.2
//     B7,2024-01-01,-1.5,0.4
//     B7,2024-01-02,0.5,7.9
//     """
//     columns = [("station", "U4"), ("date", "M8[D]"), ("temperature", "f8"), ("rain", "f4")]
//     table = np.loadtxt(io.StringIO(csv), delimiter=",", skiprows=1, dtype=columns)
//     print(table[table["station"] == "B7"])
//     print("until", table["date"].max(), "mean", table["temperature"].mean())
//
//     # Another reader fills gaps.
//     gaps = np.genfromtxt(io.StringIO("a,b\n1,\n3,4"), delimiter=",", names=True, filling_values=-1)
//     print(gaps["b"])
//
//     both = np.column_stack([table["temperature"], table["rain"]])
//     out = io.StringIO()
//     np.savetxt(out, both, fmt=["%.1f", "%.2f"], delimiter=";", header="temperature;rain", comments="")
//     print(out.getvalue())

use np::{GenFromTxt, LoadTxt, SaveTxt};
use rustynumpy as np;

const CSV: &str = "\
station,date,temperature,rain
A1,2024-01-01,3.5,0.0
A1,2024-01-02,4.0,1.2
B7,2024-01-01,-1.5,0.4
B7,2024-01-02,0.5,7.9
";

fn main() -> np::Result<()> {
    let columns = [
        ("station", "U4"),
        ("date", "M8[D]"),
        ("temperature", "f8"),
        ("rain", "f4"),
    ];
    let options = LoadTxt::new().delimiter(",").skiprows(1).dtype(columns);
    let table = np::loadtxt(CSV.as_bytes(), options)?;
    println!("{}", table.get(table.field("station")?.equal("B7"))?);
    let (dates, temperature) = (table.field("date")?, table.field("temperature")?);
    println!("until {} mean {}", dates.max(())?, temperature.mean(())?);

    // Another reader fills gaps.
    let options = GenFromTxt::new()
        .delimiter(",")
        .names(true)
        .filling_values(-1);
    let gaps = np::genfromtxt("a,b\n1,\n3,4".as_bytes(), options)?;
    println!("{}", gaps.field("b")?);

    let both = np::column_stack((&temperature, table.field("rain")?))?;
    let mut out = Vec::new();
    let options = SaveTxt::new().fmt(["%.1f", "%.2f"]).delimiter(";");
    np::savetxt(
        &mut out,
        &both,
        options.header("temperature;rain").comments(""),
    )?;
    println!("{}", String::from_utf8_lossy(&out));
    Ok(())
}
