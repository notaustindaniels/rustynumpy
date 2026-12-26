// Cleans up a list of names, all of them at once. In Python:
//
//     import numpy as np
//
//     raw = np.array(["  Alice SMITH ", "bob jones", "", "N/A", "carol  o'neil"])
//     names = np.strings.strip(raw)
//     names = names[~np.isin(names, ["", "N/A"])]
//     names = np.strings.title(np.strings.replace(names, "  ", " "))
//     print(names, names.dtype)
//
//     first, _, last = np.strings.partition(names, " ")
//     short = np.strings.slice(first, 1) + ". " + last
//     print(short, np.strings.str_len(short))
//     print(names[np.strings.startswith(names, "A") | (np.strings.find(names, "Jo") >= 0)])
//     print("id-" + np.strings.zfill(np.arange(8, 12).astype(str), 3))

use np::strings;
use rustynumpy as np;

fn main() -> np::Result<()> {
    let raw = np::array(["  Alice SMITH ", "bob jones", "", "N/A", "carol  o'neil"]);
    let names = strings::strip(&raw, ())?;
    let names = names.get(!np::isin(&names, ["", "N/A"], ())?)?;
    let names = strings::title(strings::replace(&names, "  ", " ", ())?)?;
    println!("{names} {}", names.dtype());

    let parts = strings::partition(&names, " ")?;
    let short = strings::slice(&parts.before, 1)? + ". " + &parts.after;
    println!("{short} {}", strings::str_len(&short)?);
    let is_selected =
        strings::startswith(&names, "A", ())? | strings::find(&names, "Jo", ())?.greater_equal(0);
    println!("{}", names.get(is_selected)?);
    let numbers = np::arange(8..12)?.astype(np::str_)?;
    println!("{}", np::add("id-", strings::zfill(numbers, 3)?)?);
    Ok(())
}
