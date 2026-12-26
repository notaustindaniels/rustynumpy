//! Runs the programs in `examples/`. They must print the same as the Python programs in the
//! comments at their top.

use crate::harness::printed;
use std::cell::RefCell;

thread_local!(static OUTPUT: RefCell<String> = const { RefCell::new(String::new()) });

/// Collects what the programs print, instead of the macro of the standard library.
macro_rules! println {
    ($($argument:tt)*) => {{
        let line = format!($($argument)*);
        super::OUTPUT.with_borrow_mut(|output| {
            output.push_str(&line);
            output.push('\n');
        })
    }};
}

fn compare(name: &str, main: fn() -> rustynumpy::Result<()>) {
    OUTPUT.take();
    main().unwrap();
    let (actual, expected) = (OUTPUT.take(), printed(name));
    let is_same = actual.lines().eq(expected.lines());
    assert!(is_same, "\n{actual}\ninstead of\n\n{expected}");
}

macro_rules! examples {
    ($($name:ident)*) => {
        $(mod $name {
            include!(concat!("../../examples/", stringify!($name), ".rs"));

            #[test]
            fn prints_the_same() {
                super::compare(stringify!($name), main);
            }
        })*

        const NAMES: &[&str] = &[$(stringify!($name)),*];
    };
}

examples! {
    archive
    attention
    calendar
    cleaning
    confusion_matrix
    cross_entropy
    edges
    game_of_life
    group_by
    heat
    histogram
    kmeans
    lorenz
    mandelbrot
    monte_carlo
    moving_average
    names
    nearest_neighbours
    noise_filter
    principal_components
    quadratic_program
    ranking
    records
    regression
    weather
}

#[test]
fn all_programs_are_tested() {
    let folder = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/examples")).unwrap();
    let mut names: Vec<String> = folder
        .map(|file| file.unwrap().path())
        .map(|path| path.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, NAMES);
}
