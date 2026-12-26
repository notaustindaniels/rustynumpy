use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("sort", |rng| {
        let options = rng.sort();
        rng.change(|to, rng| sort(to, rng.between(-2, 2), &options))
    }),
    ("argsort", |rng| {
        let options = rng.sort();
        look(&argsort(&rng.array(), rng.axis(), &options)?)
    }),
    ("partition", |rng| {
        let kth = rng.indices();
        rng.change(|to, rng| partition(to, &kth, rng.between(-2, 2)))
    }),
    ("argpartition", |rng| {
        look(&argpartition(&rng.array(), &rng.indices(), rng.axis())?)
    }),
    ("lexsort", |rng| {
        let array = rng.array();
        let mut keys: Vec<_> = (0..rng.below(3)).map(|_| rng.similar(&array)).collect();
        keys.push(array);
        look(&lexsort(&keys, rng.between(-2, 2))?)
    }),
    ("searchsorted", |rng| {
        let array = rng.vector();
        let sorter = match rng.one_in(2) {
            true => Some(argsort(&array, Some(0), &rng.sort())?.0),
            false if rng.one_in(3) => Some(rng.indices()),
            false => None,
        };
        let side = rng.pick(&[SearchSide::Left, SearchSide::Right]);
        look(&searchsorted(&array, &rng.array(), side, sorter.as_ref())?)
    }),
    ("argmax", |rng| {
        look(&argmax(&rng.array(), rng.axis(), rng.one_in(2))?)
    }),
    ("argmin", |rng| {
        look(&argmin(&rng.array(), rng.axis(), rng.one_in(2))?)
    }),
    ("count_nonzero", |rng| count_nonzero(&rng.array()).map(drop)),
    ("unique_hash", |rng| {
        let array = rng.array();
        unique_hash(&array, rng.one_in(2))?.map_or(Ok(()), |unique| look(&unique))
    }),
    ("where_", |rng| {
        let x = rng.array();
        let (condition, y) = (rng.similar(&x), rng.similar(&x));
        look(&where_(&condition, &rng.operand(&x), &rng.operand(&y))?)
    }),
];
