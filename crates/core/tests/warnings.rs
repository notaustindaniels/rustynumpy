//! `warnings::record`

use std::sync::Mutex;

use rustynumpy_core::warnings::{Category, record, set_handler, warn};
use rustynumpy_core::{Result, bail};

static HANDLED: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn handler(_: Category, message: &str) -> Result<()> {
    if message == "fatal" {
        bail!(Warning, "{message}");
    }
    HANDLED.lock().unwrap().push(message.to_owned());
    Ok(())
}

#[test]
fn recorders_nest() {
    let texts = |all: Vec<rustynumpy_core::warnings::Warning>| {
        all.into_iter().map(|w| w.message).collect::<Vec<_>>()
    };
    let previous = set_handler(Some(handler));
    let (inner, outer) = record(Some(Category::Runtime), || {
        warn(Category::Runtime, "1").unwrap();
        let ((), inner) = record(Some(Category::User), || {
            // Subclasses count, and the others go outwards.
            warn(Category::VisibleDeprecation, "2").unwrap();
            warn(Category::Complex, "3").unwrap();
            warn(Category::Deprecation, "4").unwrap();
            assert_eq!(warn(Category::Deprecation, "fatal").unwrap_err().to_string(), "fatal");
        });
        warn(Category::Rank, "5").unwrap();
        inner
    });
    assert_eq!(texts(inner), ["2"]);
    assert_eq!(texts(outer), ["1", "3", "5"]);
    assert_eq!(*HANDLED.lock().unwrap(), ["4"]);

    // A panic removes its recorder only.
    let ((), all) = record(None, || {
        let panics = || record(None, || panic!("expected")).0;
        assert!(std::panic::catch_unwind(panics).is_err());
        warn(Category::Syntax, "6").unwrap();
    });
    assert_eq!(texts(all), ["6"]);

    // Those of other threads are not caught.
    let ((), all) = record(None, || {
        std::thread::spawn(|| warn(Category::User, "7").unwrap()).join().unwrap();
    });
    assert!(all.is_empty());
    assert_eq!(*HANDLED.lock().unwrap(), ["4", "7"]);
    set_handler(previous);
}
