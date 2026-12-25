use rustynumpy_math::real::{self, Integer};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Raw, Value};

fn check<T: Integer + Raw>(c: &mut Checker, record: &Value) {
    let (x, y) = (raw::vec::<T>(&record["x"]), raw::vec::<T>(&record["y"]));
    let two: [(&str, fn(T, T) -> T); 4] = [
        ("gcd", real::gcd),
        ("lcm", real::lcm),
        ("lshift", real::lshift),
        ("rshift", real::rshift),
    ];
    for (name, f) in two {
        for ((&a, &b), e) in x.iter().zip(&y).zip(raw::vec::<T>(&record[name])) {
            let r = f(a, b);
            c.check(r == e, || format!("{name}({a:?}, {b:?}) = {r:?}, NumPy {e:?} ({})", T::CODE));
        }
    }
    for (&a, e) in x.iter().zip(raw::vec::<u8>(&record["popcount"])) {
        let r = real::popcount(a);
        c.check(r == e, || format!("popcount({a:?}) = {r}, NumPy {e} ({})", T::CODE));
    }
}

#[test]
fn integer_functions() {
    let mut c = Checker::new("integer functions");
    for record in &golden_records!("math_integer") {
        match record["t"].as_str().unwrap() {
            "i1" => check::<i8>(&mut c, record),
            "u1" => check::<u8>(&mut c, record),
            "i2" => check::<i16>(&mut c, record),
            "u2" => check::<u16>(&mut c, record),
            "i4" => check::<i32>(&mut c, record),
            "u4" => check::<u32>(&mut c, record),
            "i8" => check::<i64>(&mut c, record),
            "u8" => check::<u64>(&mut c, record),
            t => panic!("unknown type {t}"),
        }
    }
    c.finish();
}
