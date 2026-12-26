use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("array_equal", |rng| {
        let a = rng.array();
        let b = rng.similar(&a);
        array_equal(&rng.operand(&a), &rng.operand(&b)).map(drop)
    }),
    ("equal", |rng| {
        let a = rng.array();
        let b = if rng.one_in(3) {
            rng.array()
        } else {
            rng.similar(&a)
        };
        look(&equal(&rng.operand(&a), &rng.operand(&b), rng.one_in(2))?)
    }),
];
