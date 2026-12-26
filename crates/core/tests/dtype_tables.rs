//! Tables of safe casts and promotions against NumPy.

use rustynumpy_core::dtype::{TypeNum, can_cast_types, promote_type_nums};
use rustynumpy_testkit::raw::{Checker, records};

#[test]
fn tables_match_numpy() {
    let num = |v: Option<&str>| v.and_then(|c| TypeNum::from_char(c.chars().next()?));
    let mut c = Checker::new("dtype_tables");
    for r in records(env!("CARGO_MANIFEST_DIR"), "dtype_tables") {
        let from = num(r["from"].as_str()).unwrap();
        let to = num(r["to"].as_str()).unwrap();
        c.check(can_cast_types(from, to) == r["safe"], || format!("can_cast({from:?}, {to:?})"));
        let p = promote_type_nums(from, to);
        c.check(p == num(r["promoted"].as_str()), || {
            format!("promote_type_nums({from:?}, {to:?}) = {p:?}, not {}", r["promoted"])
        });
    }
    c.finish();
}
