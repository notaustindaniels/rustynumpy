use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("bincount", |rng| {
        let values = rng.indices();
        let weights = rng.similar(&values);
        look(&bincount(
            &values,
            rng.option(&weights),
            rng.between(-1, 12),
        )?)
    }),
    ("monotonicity", |rng| monotonicity(&rng.vector()).map(drop)),
    ("packbits", |rng| {
        let order = rng.pick(&[BitOrder::Big, BitOrder::Little]);
        look(&packbits(&rng.array(), rng.axis(), order)?)
    }),
    ("unpackbits", |rng| {
        let order = rng.pick(&[BitOrder::Big, BitOrder::Little]);
        let count = rng.between(-9, 70);
        let array = rng.array();
        let array = if rng.one_in(6) {
            array
        } else {
            copy(&array, Some(&crate::uint8), Order::Keep)?.0
        };
        look(&unpackbits(&array, rng.axis(), rng.option(count), order)?)
    }),
    ("interp", |rng| {
        let xp = rng.vector();
        let fp = rng.similar(&xp);
        let left = rng.option(1.5);
        match fp.dtype().kind() {
            crate::Kind::Complex => {
                let left = left.map(crate::complex128::from);
                look(&interp(&rng.array(), &xp, &fp, left, None)?)
            }
            _ => look(&interp(&rng.array(), &xp, &fp, left, None)?),
        }
    }),
];
