use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("reshape", |rng| {
        let array = rng.array();
        let shape = rng.shape_for(&array);
        let copy = rng.pick(&[CopyMode::IfNeeded, CopyMode::Always, CopyMode::Never]);
        look(&reshape(&array, &shape, rng.order(), copy)?)
    }),
    ("ravel", |rng| look(&ravel(&rng.array(), rng.order())?)),
    ("flatten", |rng| look(&flatten(&rng.array(), rng.order())?)),
    ("transpose", |rng| {
        let axes: Vec<isize> = (0..rng.below(4)).map(|_| rng.between(-3, 2)).collect();
        look(&transpose(&rng.array(), rng.option(&axes[..]))?)
    }),
    ("swap_axes", |rng| {
        look(&swap_axes(
            &rng.array(),
            rng.between(-3, 2),
            rng.between(-3, 2),
        )?)
    }),
    ("matrix_transpose", |rng| {
        look(&matrix_transpose(&rng.array())?)
    }),
    ("squeeze", |rng| {
        let axes: Vec<isize> = (0..rng.below(3)).map(|_| rng.between(-3, 2)).collect();
        look(&squeeze(&rng.array(), rng.option(&axes[..]))?)
    }),
    ("broadcast_to", |rng| {
        let array = rng.array();
        let mut shape: Vec<isize> = (0..rng.below(2)).map(|_| rng.between(0, 3)).collect();
        shape.extend(
            array
                .raw()
                .shape
                .iter()
                .map(|&n| if n == 1 { 3 } else { n }),
        );
        look(&broadcast_to(&array, &shape)?)
    }),
    ("as_strided", |rng| {
        let array = rng.array();
        let shape: Vec<isize> = (0..rng.below(4)).map(|_| rng.between(0, 4)).collect();
        let size = array.raw().itemsize() as isize;
        let strides: Vec<isize> = shape.iter().map(|_| rng.between(-2, 3) * size).collect();
        look(&as_strided(&array, &shape, &strides)?)
    }),
    ("view_as", |rng| look(&view_as(&rng.array(), &rng.dtype())?)),
    ("concatenate", |rng| {
        let array = rng.array();
        let others: Vec<_> = (0..rng.below(3)).map(|_| rng.similar(&array)).collect();
        let mut operands: Vec<_> = others.iter().map(|other| rng.operand(other)).collect();
        operands.insert(0, Operand::Borrowed(&array));
        let dtype = rng.dtype();
        let dtype = rng.option(dtype);
        look(&concatenate(
            &operands,
            rng.axis(),
            dtype.as_ref(),
            rng.casting(),
        )?)
    }),
];
