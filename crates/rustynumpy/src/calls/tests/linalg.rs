use super::*;

/// Mostly a stack of square matrices, or a single one.
fn matrix(rng: &mut Rng) -> ArrayView<'static> {
    if rng.one_in(8) {
        return rng.array();
    }
    let n = rng.below(5);
    let m = if rng.one_in(3) { rng.below(5) } else { n };
    let stack = rng.below(3);
    let shapes: [&[usize]; 3] = [&[m, n], &[m, n], &[stack, m, n]];
    let (shape, dtype) = (rng.pick(&shapes), rng.dtype());
    rng.of(&dtype, shape)
}

pub const TESTS: &[(&str, Test)] = &[
    ("matrix_ufunc", |rng| {
        const FUNCTIONS: [(&str, &str); 24] = [
            ("det", "d->d"),
            ("det", "D->D"),
            ("slogdet", "d->dd"),
            ("slogdet", "D->Dd"),
            ("inv", "d->d"),
            ("inv", "F->F"),
            ("solve1", "dd->d"),
            ("solve1", "DD->D"),
            ("solve", "dd->d"),
            ("solve", "DD->D"),
            ("cholesky_lo", "d->d"),
            ("cholesky_up", "D->D"),
            ("eig", "d->DD"),
            ("eigvals", "D->D"),
            ("eigh_lo", "d->dd"),
            ("eigh_up", "D->dD"),
            ("eigvalsh_lo", "D->d"),
            ("svd", "d->d"),
            ("svd_f", "d->ddd"),
            ("svd_s", "D->DdD"),
            ("lstsq", "ddd->ddid"),
            ("lstsq", "DDd->Ddid"),
            ("qr_reduced", "dd->d"),
            ("qr_complete", "DD->D"),
        ];
        let (name, types) = rng.pick(&FUNCTIONS);
        let a = matrix(rng);
        let shape = a.shape().to_vec();
        let other = match (name, &shape[..]) {
            ("solve1", [.., n]) => &[*n][..],
            ("solve" | "lstsq", [.., m, _]) => &[*m, 2],
            ("qr_reduced" | "qr_complete", [.., m, n]) => &[*m.min(n)],
            _ => &[],
        };
        let dtype = rng.dtype();
        let (b, rcond) = (rng.of(&dtype, other), crate::array(1e-10));
        let operands: &[&ArrayView<'_>] = match types.split("->").next().unwrap().len() {
            1 => &[&a],
            2 => &[&a, &b],
            _ => &[&a, &b, &rcond],
        };
        matrix_ufunc(name, operands, types)?
            .iter()
            .try_for_each(look)
    }),
    ("qr_raw", |rng| {
        let (factors, scalars) = qr_raw(&matrix(rng), rng.one_in(2))?;
        look(&factors)?;
        look(&scalars)
    }),
];
