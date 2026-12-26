use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("get", |rng| {
        let array = rng.array();
        look(&get(&array, &rng.index(&array))?)
    }),
    ("set_index", |rng| {
        let value = rng.array();
        rng.change(|to, rng| {
            let index = rng.index(&to.view());
            set_index(to, &index, &rng.operand(&value))
        })
    }),
    ("take", |rng| {
        let (array, indices) = (rng.array(), rng.indices());
        look(&take(&array, &indices, rng.axis(), rng.clip_mode())?)
    }),
    ("put", |rng| {
        let (indices, values) = (rng.indices(), rng.array());
        rng.change(|to, rng| put(to, &indices, &rng.operand(&values), rng.clip_mode()))
    }),
    ("putmask", |rng| {
        let (mask, values) = (rng.array(), rng.array());
        rng.change(|to, rng| {
            let same = rng.mask(&to.view());
            let mask = if rng.one_in(3) { &mask } else { &same };
            putmask(to, mask, &rng.operand(&values))
        })
    }),
    ("place", |rng| {
        let (mask, values) = (rng.array(), rng.array());
        rng.change(|to, rng| {
            let same = rng.mask(&to.view());
            let mask = if rng.one_in(3) { &mask } else { &same };
            place(to, mask, &rng.operand(&values))
        })
    }),
    ("repeat", |rng| {
        let repeats = if rng.one_in(3) {
            rng.array()
        } else {
            rng.indices()
        };
        look(&repeat(&rng.array(), &repeats, rng.axis())?)
    }),
    ("compress", |rng| {
        look(&compress(&rng.array(), &rng.array(), rng.axis())?)
    }),
    ("choose", |rng| {
        let choices: Vec<_> = (0..rng.below(4)).map(|_| rng.array()).collect();
        let choices: Vec<_> = choices.iter().map(|choice| rng.operand(choice)).collect();
        look(&choose(&rng.indices(), &choices, rng.clip_mode())?)
    }),
    ("nonzero", |rng| {
        nonzero(&rng.array())?.iter().try_for_each(look)
    }),
    ("ravel_multi_index", |rng| {
        let indices: Vec<_> = (0..rng.below(4)).map(|_| rng.indices()).collect();
        let dims: Vec<isize> = (0..indices.len()).map(|_| rng.between(0, 6)).collect();
        let modes = [rng.clip_mode(), rng.clip_mode()];
        let count = rng.between(1, 2) as usize;
        look(&ravel_multi_index(
            &indices,
            &dims,
            &modes[..count],
            rng.order(),
        )?)
    }),
    ("unravel_index", |rng| {
        let shape: Vec<isize> = (0..rng.below(4)).map(|_| rng.between(0, 6)).collect();
        let order = rng.order();
        unravel_index(&rng.indices(), &shape, order)?
            .iter()
            .try_for_each(look)
    }),
    ("diagonal", |rng| {
        let offset = rng.between(-3, 3);
        look(&diagonal(
            &rng.array(),
            offset,
            rng.between(-3, 2),
            rng.between(-3, 2),
        )?)
    }),
];
