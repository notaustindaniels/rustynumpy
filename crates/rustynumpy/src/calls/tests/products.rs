use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("dot", |rng| {
        let (a, b) = rng.matrices();
        look(&dot(&a, &b)?)
    }),
    ("inner", |rng| {
        let a = rng.array();
        look(&inner(&a, &rng.similar(&a))?)
    }),
    ("vdot", |rng| {
        let a = rng.array();
        look(&vdot(&a, &rng.similar(&a))?)
    }),
    ("correlate", |rng| {
        let modes = [
            CorrelateMode::Valid,
            CorrelateMode::Same,
            CorrelateMode::Full,
        ];
        look(&correlate(&rng.vector(), &rng.vector(), rng.pick(&modes))?)
    }),
    ("einsum", |rng| {
        const SUBSCRIPTS: [&str; 14] = [
            "i,i->",
            "ij,jk",
            "ij,jk->ik",
            "ii",
            "ii->i",
            "ij->ji",
            "...i,...i",
            "i,j",
            "i,ij->j",
            "ijk->",
            "...ij->...i",
            "ij,ij->i",
            "i->",
            "ij,ij,ij->",
        ];
        let subscripts = rng.pick(&SUBSCRIPTS);
        let inputs = subscripts.split("->").next().unwrap().split(',');
        let (a, b) = rng.matrices();
        let operands: Vec<ArrayView<'_>> = inputs
            .enumerate()
            .map(|(i, axes)| {
                let array = if i == 1 { &b } else { &a };
                let vector = axes.len() == 1 && array.ndim() > 1;
                let part = get(
                    array,
                    &if vector {
                        0.into_index()
                    } else {
                        (..).into_index()
                    },
                );
                part.unwrap_or(array.clone())
            })
            .collect();
        let dtype = rng.dtype();
        let dtype = if rng.one_in(4) { Some(&dtype) } else { None };
        look(&einsum(
            subscripts,
            &operands,
            dtype,
            rng.order(),
            rng.casting(),
        )?)
    }),
];
