mod scenario;
use rustynumpy_testkit::Value;
fn text(v: &Value) -> String {
    match v {
        Value::Str(s) => s.iter().map(|&c| char::from_u32(c).unwrap_or('?')).collect(),
        _ => "?".into(),
    }
}
#[test]
fn fuzz() {
    let dir = std::env::var("FZ").unwrap();
    let topic = std::env::var("TOPIC").unwrap();
    let errors = std::cell::RefCell::new(Vec::new());
    let r = rustynumpy_testkit::Replay::new(&dir, &topic).report(|case| {
        errors.borrow_mut().push(Vec::new());
        let _ = std::fs::write(format!("{dir}/last"), errors.borrow().len().to_string());
        let out = scenario::run((0..case.num_args()).map(|i| case.arg(i)).collect());
        if let Value::List(steps) = &out {
            for (i, s) in steps.iter().enumerate() {
                if let Value::Tuple(p) = s
                    && let Value::Tuple(e) = &p[0]
                    && let [Value::Str(a), n, m] = &e[..]
                    && a.len() == 5
                    && a[0] == 101
                {
                    errors.borrow_mut().last_mut().unwrap().push(format!("{i} {} {}", text(n), text(m)));
                }
            }
        }
        Ok(out)
    });
    println!("cases {} failures {}", r.count(), r.failures.len());
    for f in &r.failures {
        println!("#{}", f.index);
        for p in &f.problems {
            println!("    {}", p.chars().take(1500).collect::<String>().replace('\n', "\n    "));
        }
        for e in &errors.borrow()[f.index] {
            println!("    E {e}");
        }
    }
}
