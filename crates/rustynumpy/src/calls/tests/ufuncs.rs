use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("min_scalar_type", |rng| {
        min_scalar_type(&rng.array()).map(drop)
    }),
    ("ufunc", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        let operands: Vec<_> = arrays.iter().map(|array| rng.operand(array)).collect();
        super::ufunc(ufunc, &operands)?.iter().try_for_each(look)
    }),
    ("ufunc_one", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        if ufunc.nout != 1 {
            return Ok(());
        }
        let mut operands: Vec<_> = arrays
            .into_iter()
            .map(|array| rng.owned_operand(array))
            .collect();
        look(&ufunc_one(ufunc, &mut operands)?)
    }),
    ("ufunc_with", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        let operands: Vec<_> = arrays.iter().map(|array| rng.operand(array)).collect();
        ufunc_with(ufunc, &operands, &rng.call())?
            .iter()
            .try_for_each(look)
    }),
    ("ufunc_into", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        let operands: Vec<_> = arrays.iter().map(|array| rng.operand(array)).collect();
        let mut target = rng.array().into_owned();
        let mut others: Vec<Array> = (1..ufunc.nout).map(|_| target.clone()).collect();
        let mut targets = vec![target.elements_mut()?];
        for other in &mut others {
            targets.push(other.elements_mut()?);
        }
        let options = rng.call();
        ufunc_into(ufunc, &operands, &mut targets, &options)?;
        look(&target)
    }),
    ("update", |rng| {
        let (ufunc, arrays) = rng.ufunc();
        if ufunc.nout != 1 {
            return Ok(());
        }
        let options = rng.call();
        rng.change(|to, rng| {
            let others: Vec<_> = arrays[1..].iter().map(|array| rng.operand(array)).collect();
            update(ufunc, to, &others, &options)
        })
    }),
    ("reduce", |rng| {
        let ufunc = rng.binary_ufunc();
        let options = rng.reduce();
        look(&reduce(ufunc, &rng.array(), &options)?)
    }),
    ("reduce_into", |rng| {
        let (ufunc, options, array) = (rng.binary_ufunc(), rng.reduce(), rng.array());
        let like = reduce(ufunc, &array, &options)?;
        let mut target = rng.similar(&like).into_owned();
        reduce_into(ufunc, &array, &mut *target.elements_mut()?, &options)?;
        look(&target)
    }),
    ("accumulate", |rng| {
        let (ufunc, dtype) = (rng.binary_ufunc(), rng.dtype());
        let dtype = if rng.one_in(3) { Some(&dtype) } else { None };
        look(&accumulate(ufunc, &rng.array(), rng.between(-2, 2), dtype)?)
    }),
    ("reduceat", |rng| {
        let ufunc = rng.binary_ufunc();
        let indices: Vec<isize> = (0..rng.below(5)).map(|_| rng.between(0, 3)).collect();
        look(&reduceat(
            ufunc,
            &rng.array(),
            &indices,
            rng.between(-2, 2),
            None,
        )?)
    }),
    ("at", |rng| {
        let (ufunc, other) = (rng.binary_ufunc(), rng.array());
        rng.change(|to, rng| {
            let index = rng.index(&to.view());
            at(ufunc, to, &index, Some(&rng.operand(&other)))
        })
    }),
    ("at with one operand", |rng| {
        let ufunc = registry::get(rng.pick(&["negative", "sqrt", "logical_not", "sign"])).unwrap();
        rng.change(|to, rng| {
            let index = rng.index(&to.view());
            at(ufunc, to, &index, None)
        })
    }),
];
