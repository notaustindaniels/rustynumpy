use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("copy", |rng| {
        let dtype = rng.dtype();
        let dtype = rng.option(dtype);
        look(&copy(&rng.array(), dtype.as_ref(), rng.order())?)
    }),
    ("adapt", |rng| adapt(&rng.array(), &rng.dtype()).map(drop)),
    ("assign", |rng| {
        let value = rng.array();
        rng.change(|to, rng| assign(to, &rng.operand(&value)))
    }),
    ("copy_to", |rng| {
        let (value, mask) = (rng.array(), rng.array());
        let mask = rng.option(mask);
        rng.change(|to, rng| copy_to(to, &rng.operand(&value), rng.casting(), mask.as_ref()))
    }),
    ("copy_as_flat", |rng| {
        let value = rng.array();
        rng.change(|to, rng| copy_as_flat(to, &value, rng.order()))
    }),
    ("swap_bytes", |rng| rng.change(|to, _| swap_bytes(to))),
];
