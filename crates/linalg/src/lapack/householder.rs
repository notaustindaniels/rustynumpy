//! Householder reflectors and orthogonal factors
//! (`f2c_{s,d,c,z}_lapack.c`: `?larfg`, `?larf`, `?larfx`, `?larft`, `?larfb`,
//! `?geqr2`, `?geqrf`, `?gelq2`, `?gelqf`, `?org2r`/`?ung2r`, `?orgqr`/`?ungqr`,
//! `?orgl2`/`?ungl2`, `?orglq`/`?unglq`, `?orm2r`/`?unm2r`, `?ormqr`/`?unmqr`,
//! `?orml2`/`?unml2`, `?ormlq`/`?unmlq`, `?orm2l`/`?unm2l`, `?ormql`/`?unmql`; from
//! LAPACK itself `?org2l`/`?ung2l`, `?orgql`/`?ungql`).
//!
//! A reflector is `H = I - tau * v * v^H`. For complex types it is unitary but not
//! Hermitian, so `H^H`, which has `conj(tau)`, is a different matrix.
//!
//! LAPACK has a copy of each algorithm for reflectors stored in rows and for
//! reflectors in reverse order. Here all of them are brought to one form, see
//! `Reflectors`: rows are the columns of the transposed view with an implied
//! conjugation, and the reverse order becomes the usual one if rows and columns
//! are counted backwards.

use rustynumpy_math::blas::{self, BlasScalar, Diag, Mat, RealScalar, Side, Trans, Uplo, Vector};

pub use super::util::Direct;
use super::util::{block, conjugate, eps, ilalr, ladiv, lapy2, lapy3, safmin, space};

/// How the vectors of several reflectors are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreV {
    /// `v(i)` is column `i` (`'C'`).
    Columnwise,
    /// `conj(v(i))` is row `i` (`'R'`).
    Rowwise,
}

/// Compute a reflector `H` with `H^H * [alpha; x] = [beta; 0]` and a real `beta`.
/// `x` is overwritten with `v(1:)`, where `v(0) = 1`. Returns `(beta, tau)`.
///
/// `tau` is zero, and so `H` the unit matrix, if `x` is zero and `alpha` real.
/// Otherwise `beta` has the opposite sign of `real(alpha)`, and
/// `1 <= real(tau) <= 2`.
pub unsafe fn larfg<T: BlasScalar>(alpha: T, x: Vector<T>) -> (T, T) {
    let one = T::Real::ONE;
    let mut xnorm = x.nrm2();
    let (mut alphr, mut alphi) = (alpha.real(), alpha.imag());
    if xnorm == T::Real::ZERO && alphi == T::Real::ZERO {
        return (alpha, T::ZERO);
    }
    let length = |alphr: T::Real, alphi: T::Real, xnorm: T::Real| {
        let norm = if T::IS_COMPLEX { lapy3(alphr, alphi, xnorm) } else { lapy2(alphr, xnorm) };
        -norm.copysign(alphr)
    };
    let mut beta = length(alphr, alphi, xnorm);
    // Below this, beta may be inaccurate and its reciprocal overflow.
    let small = safmin::<T::Real>() / eps();
    let mut rescaled = 0;
    if beta.abs() < small {
        let large = one / small;
        while beta.abs() < small {
            rescaled += 1;
            x.scal_real(large);
            beta *= large;
            alphi *= large;
            alphr *= large;
        }
        xnorm = x.nrm2();
        beta = length(alphr, alphi, xnorm);
    }
    let tau = T::from_parts((beta - alphr) / beta, -alphi / beta);
    x.scal(ladiv(T::ONE, T::from_parts(alphr - beta, alphi)));
    for _ in 0..rescaled {
        beta *= small;
    }
    (T::from_real(beta), tau)
}

/// `c = H * c` (`Side::Left`) or `c = c * H` with the reflector `H` given by `v`
/// and `tau`. All elements of `v` are read, also the first one (or, for
/// [`Direct::Backward`] storage, the last one), which must be 1.
///
/// For `H^H` pass `tau.conj()`. A zero `tau` means the unit matrix.
pub unsafe fn larf<T: BlasScalar>(side: Side, v: Vector<T>, tau: T, c: Mat<T>, work: &mut Vec<T>) {
    match side {
        Side::Left => reflect(c.t(), v, true, tau, work),
        Side::Right => reflect(c, v, false, tau, work),
    }
}

/// `e = e * (I - tau * w * w^H)`, where `w` is `v` or its conjugate.
///
/// The transpose of `H * c` is `c^T * (I - tau * conj(v) * v^T)`, so this serves
/// for both sides.
unsafe fn reflect<T: BlasScalar>(e: Mat<T>, v: Vector<T>, conj: bool, tau: T, work: &mut Vec<T>) {
    if tau == T::ZERO {
        return;
    }
    // Skip zeros at the end of the vector and rows of zeros at the end of the
    // matrix.
    let mut len = v.len();
    while len > 0 && v.at(len - 1) == T::ZERO {
        len -= 1;
    }
    let e = e.sub(0, 0, e.rows(), len);
    let rows = ilalr(e);
    if len == 0 || rows == 0 {
        return;
    }
    let (rs, cs) = (e.rs(), e.cs());
    let y = space(work, rows);
    let (one, zero) = (T::ONE, T::ZERO);
    blas::gemv_conj(false, rows, len, one, e.ptr(), rs, cs, conj, v.ptr(), v.inc(), zero, y, 1);
    blas::ger(rows, len, -tau, y, 1, v.ptr(), v.inc(), !conj, e.ptr(), rs, cs);
}

/// Largest reflector [`larfx`] applies without calling BLAS.
const LARFX: usize = 10;

/// Like [`larf`], faster for reflectors of up to 10 elements, and without
/// looking for zeros in those.
pub unsafe fn larfx<T: BlasScalar>(side: Side, v: Vector<T>, tau: T, c: Mat<T>, work: &mut Vec<T>) {
    let n = v.len();
    if tau == T::ZERO || n == 0 {
        return;
    }
    if n > LARFX {
        return larf(side, v, tau, c, work);
    }
    // As in `reflect`.
    let (e, conj) = match side {
        Side::Left => (c.t(), true),
        Side::Right => (c, false),
    };
    assert_eq!(e.cols(), n, "larfx: the reflector does not fit");
    if n == 1 {
        let t = T::ONE - tau * v.at(0) * v.at(0).conj();
        for i in 0..e.rows() {
            e.set(i, 0, t * e.at(i, 0));
        }
        return;
    }
    let (mut w, mut t) = ([T::ZERO; LARFX], [T::ZERO; LARFX]);
    for j in 0..n {
        w[j] = v.at(j).conj_if(conj);
        t[j] = tau * w[j].conj();
    }
    for i in 0..e.rows() {
        let row = e.row(i);
        let mut sum = w[0] * row.at(0);
        for j in 1..n {
            sum += w[j] * row.at(j);
        }
        for j in 0..n {
            row.set(j, row.at(j) - sum * t[j]);
        }
    }
}

/// From this many reflectors, rows or columns on [`Reflectors::apply`] does without
/// triangular products.
const DENSE: usize = 8;

/// The vectors of `k` reflectors in the form all block algorithms work on.
///
/// `w`, conjugated if `conj`, is `n` by `k`. Column `i` holds `v(i)`, whose first `i`
/// elements are 0 and whose element `i` is 1; those are not stored. The product
/// is `H(1) * H(2) * .. * H(k)`.
#[derive(Clone, Copy)]
struct Reflectors<T> {
    w: Mat<T>,
    conj: bool,
}

/// Count rows and columns from the end.
fn flipped<T: Copy>(a: Mat<T>) -> Mat<T> {
    if a.is_empty() {
        return a;
    }
    Mat::new(a.at_ptr(a.rows() - 1, a.cols() - 1), a.rows(), a.cols(), -a.rs(), -a.cs())
}

/// Count columns from the end.
fn flipped_cols<T: Copy>(a: Mat<T>) -> Mat<T> {
    if a.is_empty() {
        return a;
    }
    Mat::new(a.at_ptr(0, a.cols() - 1), a.rows(), a.cols(), a.rs(), -a.cs())
}

/// A slice as a vector that is only read.
fn read<T: Copy>(x: &[T]) -> Vector<T> {
    Vector::new(x.as_ptr().cast_mut(), x.len(), 1)
}

impl<T: BlasScalar> Reflectors<T> {
    fn new(direct: Direct, storev: StoreV, v: Mat<T>) -> Self {
        let (w, conj) = match storev {
            StoreV::Columnwise => (v, false),
            StoreV::Rowwise => (v.t(), T::IS_COMPLEX),
        };
        let w = if direct == Direct::Backward { flipped(w) } else { w };
        debug_assert!(w.cols() <= w.rows(), "more reflectors than elements");
        Reflectors { w, conj }
    }

    /// The reflectors `i` to `i + ib`, without their leading zeros.
    fn block(self, i: usize, ib: usize) -> Self {
        Reflectors { w: self.w.sub(i, i, self.w.rows() - i, ib), ..self }
    }

    /// Compute the upper triangular `t` with
    /// `H(1) * .. * H(k) = I - W * T * W^H`.
    unsafe fn triangular_factor(self, tau: Vector<T>, t: Mat<T>) {
        let Reflectors { w, conj } = self;
        let k = w.cols();
        let (w1, w2) = w.split_rows(k);
        // T = W2^H * W2 without the diagonal. The transposed triangle is used for
        // conj(W), whose product is the conjugated one.
        let (target, uplo) = if conj { (t.t(), Uplo::Lower) } else { (t, Uplo::Upper) };
        if k > 1 {
            target.herk(uplo, Trans::ConjTrans, T::Real::ONE, w2, T::Real::ZERO);
        }
        for i in 0..k {
            let tau = tau.at(i);
            let col = t.col(i);
            if tau == T::ZERO {
                col.sub(0, i + 1).fill(T::ZERO);
                continue;
            }
            // t[..i, i] = -tau * W[i.., ..i]^H * W[i.., i], where W[i, i] = 1.
            for j in 0..i {
                let mut sum = col.at(j) + w1.at(i, j).conj_if(!conj);
                for l in i + 1..k {
                    sum += w1.at(l, j).conj_if(!conj) * w1.at(l, i).conj_if(conj);
                }
                col.set(j, -tau * sum);
            }
            let leading = t.sub(0, 0, i, i);
            col.sub(0, i).trmv(Uplo::Upper, Trans::No, Diag::NonUnit, leading);
            col.set(i, tau);
        }
    }

    /// `e = e * (I - W * op(T) * W^H)`
    unsafe fn apply(self, t: Mat<T>, op: Trans, e: Mat<T>, work: &mut Vec<T>) {
        let Reflectors { w, conj } = self;
        let (m, n, k) = (e.rows(), w.rows(), w.cols());
        assert_eq!(e.cols(), n, "the reflectors do not fit");
        if m == 0 || k == 0 {
            return;
        }
        let one = T::ONE;
        if k >= DENSE && m >= DENSE {
            return self.apply_dense(t, op, e, work);
        }
        let (w1, w2) = w.split_rows(k);
        let (e1, e2) = e.split_cols(k);
        let y = Mat::col_major(space(work, m * k), m, k, m);
        // Y = E * W
        y.copy_from(e1);
        let plain = if conj { Trans::Conj } else { Trans::No };
        y.trmm(Side::Right, Uplo::Lower, plain, Diag::Unit, one, w1);
        let w2_op = w2.op(plain);
        y.gemm(one, e2, w2_op, one);
        // Y = Y * op(T)
        y.trmm(Side::Right, Uplo::Upper, op, Diag::NonUnit, one, t);
        // E = E - Y * W^H
        let adjoint = plain_adjoint(plain);
        e2.gemm(-one, y, w2.op(adjoint), one);
        y.trmm(Side::Right, Uplo::Lower, adjoint, Diag::Unit, one, w1);
        subtract(e1, y);
    }

    /// [`Reflectors::apply`] with the zeros and ones of the triangles written out. The
    /// products have more operations, but `gemm` is so much faster than `trmm` with
    /// a small triangle that this pays off.
    unsafe fn apply_dense(self, t: Mat<T>, op: Trans, e: Mat<T>, work: &mut Vec<T>) {
        let Reflectors { w, conj } = self;
        let (m, n, k) = (e.rows(), w.rows(), w.cols());
        let (one, zero) = (T::ONE, T::ZERO);
        let p = space(work, k * (n + k + 2 * m));
        let full_w = Mat::col_major(p, n, k, n);
        let full_t = Mat::col_major(p.add(n * k), k, k, k);
        let y = Mat::col_major(p.add((n + k) * k), m, k, m);
        let z = Mat::col_major(p.add((n + k + m) * k), m, k, m);
        for j in 0..k {
            let col = full_w.col(j);
            col.sub(0, j).fill(zero);
            col.set(j, one);
            col.from(j + 1).copy_from(w.col(j).from(j + 1));
            let col = full_t.col(j);
            col.sub(0, j + 1).copy_from(t.col(j).sub(0, j + 1));
            col.from(j + 1).fill(zero);
        }
        let plain = if conj { Trans::Conj } else { Trans::No };
        y.gemm(one, e, full_w.op(plain), zero);
        z.gemm(one, y, full_t.op(op), zero);
        e.gemm(-one, z, full_w.op(plain_adjoint(plain)), one);
    }

    /// `c = Q * c`, `Q^H * c`, `c * Q` or `c * Q^H` with
    /// `Q = H(1) * .. * H(k)`. For `Direct::Backward` the caller has flipped the
    /// reflectors, and this flips the matrix.
    unsafe fn multiply(
        self,
        tau: Vector<T>,
        side: Side,
        adjoint: bool,
        direct: Direct,
        c: Mat<T>,
        blocked: bool,
    ) {
        let k = self.w.cols();
        // From the left it is (H * c)^T = c^T * (I - conj(W) * T^T * W^T).
        let (e, conj) = match side {
            Side::Left => (c.t(), !self.conj && T::IS_COMPLEX),
            Side::Right => (c, self.conj),
        };
        assert_eq!(e.cols(), self.w.rows(), "the reflectors do not fit");
        if e.is_empty() || k == 0 {
            return;
        }
        let e = if direct == Direct::Backward { flipped_cols(e) } else { e };
        let this = Reflectors { w: self.w, conj };
        let op = block_op(side, adjoint);
        // Whether the first reflector is the first one to be applied.
        let forward = (side == Side::Right) != adjoint;
        let mut work = Vec::new();
        let nb = block::ORM;
        if !blocked || nb >= k {
            let mut v = vec![T::ZERO; self.w.rows()];
            let mut one = |i: usize| {
                let e = e.from(0, i);
                let v = &mut v[..e.cols()];
                v[0] = T::ONE;
                let x = Vector::from_slice(v);
                x.from(1).copy_from(this.w.col(i).from(i + 1));
                reflect(e, x, conj, tau.at(i).conj_if(adjoint), &mut work);
            };
            if forward {
                (0..k).for_each(&mut one);
            } else {
                (0..k).rev().for_each(&mut one);
            }
            return;
        }
        let mut t = vec![T::ZERO; nb * nb];
        let mut one = |i: usize| {
            let i = i * nb;
            let ib = nb.min(k - i);
            let t = Mat::from_slice(&mut t, ib, ib, nb);
            // The factor of the reflectors as they are; `op` accounts for the
            // transposition.
            self.block(i, ib).triangular_factor(tau.sub(i, ib), t);
            this.block(i, ib).apply(t, op, e.from(0, i), &mut work);
        };
        let blocks = k.div_ceil(nb);
        if forward {
            (0..blocks).for_each(&mut one);
        } else {
            (0..blocks).rev().for_each(&mut one);
        }
    }
}

/// The adjoint of a matrix that is used as `op`, which does not transpose.
fn plain_adjoint(op: Trans) -> Trans {
    if op == Trans::Conj { Trans::Trans } else { Trans::ConjTrans }
}

/// What happens to `T` when a block reflector is applied through
/// [`Reflectors::apply`], which multiplies from the right.
fn block_op(side: Side, adjoint: bool) -> Trans {
    match (side, adjoint) {
        (Side::Right, false) => Trans::No,
        (Side::Right, true) => Trans::ConjTrans,
        (Side::Left, false) => Trans::Trans,
        (Side::Left, true) => Trans::Conj,
    }
}

/// `a = a - b`
unsafe fn subtract<T: BlasScalar>(a: Mat<T>, b: Mat<T>) {
    let (a, b) =
        if a.cs().unsigned_abs() < a.rs().unsigned_abs() { (a.t(), b.t()) } else { (a, b) };
    for j in 0..a.cols() {
        let (x, y) = (a.col(j), b.col(j));
        if x.inc() == 1 {
            for i in 0..x.len() {
                *x.ptr().add(i) -= y.at(i);
            }
        } else {
            for i in 0..x.len() {
                x.set(i, x.at(i) - y.at(i));
            }
        }
    }
}

/// Whether `trans` asks for the adjoint of an orthogonal matrix.
fn is_adjoint<T: BlasScalar>(trans: Trans) -> bool {
    match trans {
        Trans::No => false,
        Trans::ConjTrans => true,
        Trans::Trans if !T::IS_COMPLEX => true,
        _ => panic!("orthogonal factors need Trans::No or Trans::ConjTrans"),
    }
}

/// Compute the triangular factor `t` of a block reflector:
/// `H = I - V * T * V^H`, where `V` has the vectors in its columns.
///
/// `v` is `n` by `k` ([`StoreV::Columnwise`]) or `k` by `n`; its elements that are
/// known to be 0 or 1 are not read. `t` is `k` by `k`, upper triangular for
/// [`Direct::Forward`] and lower triangular for [`Direct::Backward`]; its other
/// triangle is not touched.
pub unsafe fn larft<T: BlasScalar>(
    direct: Direct,
    storev: StoreV,
    v: Mat<T>,
    tau: &[T],
    t: Mat<T>,
) {
    let h = Reflectors::new(direct, storev, v);
    let k = h.w.cols();
    assert!(tau.len() == k && t.order() == k, "larft: sizes do not fit together");
    let (tau, t) = match direct {
        Direct::Forward => (read(tau), t),
        Direct::Backward => (read(tau).reversed(), flipped(t)),
    };
    h.triangular_factor(tau, t);
}

/// Apply a block reflector or its adjoint: `c = op(H) * c` (`Side::Left`) or
/// `c = c * op(H)`, with `v` and `t` as in [`larft`].
pub unsafe fn larfb<T: BlasScalar>(
    side: Side,
    trans: Trans,
    direct: Direct,
    storev: StoreV,
    v: Mat<T>,
    t: Mat<T>,
    c: Mat<T>,
    work: &mut Vec<T>,
) {
    let mut h = Reflectors::new(direct, storev, v);
    let op = block_op(side, is_adjoint::<T>(trans));
    let mut e = c;
    if side == Side::Left {
        e = c.t();
        h.conj = !h.conj && T::IS_COMPLEX;
    }
    let mut t = t;
    if direct == Direct::Backward {
        (e, t) = (flipped_cols(e), flipped(t));
    }
    h.apply(t, op, e, work);
}

/// QR factorisation `a = Q * R` without blocks. `a` receives `R` in its upper
/// triangle (or trapezoid) and the vectors of the reflectors below it;
/// `Q = H(1) * .. * H(k)` with `k = min(m, n)`, the length of `tau`.
pub unsafe fn geqr2<T: BlasScalar>(a: Mat<T>, tau: &mut [T], work: &mut Vec<T>) {
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    assert_eq!(tau.len(), k, "geqr2: length of tau");
    for i in 0..k {
        let x = a.col(i).from(i);
        let (beta, t) = larfg(x.at(0), x.from(1));
        tau[i] = t;
        if i + 1 < n {
            x.set(0, T::ONE);
            larf(Side::Left, x, t.conj(), a.from(i, i + 1), work);
        }
        x.set(0, beta);
    }
}

/// Columns that [`qr_panel`] eliminates one by one.
const QR_LEAF: usize = 8;

/// [`geqr2`] for up to [`block::QRF`] columns, by halves: this replaces most products
/// of matrices and vectors by faster ones of two matrices.
unsafe fn qr_panel<T: BlasScalar>(a: Mat<T>, tau: &mut [T], work: &mut Vec<T>) {
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    if k <= QR_LEAF {
        return geqr2(a, tau, work);
    }
    let k1 = (k / 2).next_multiple_of(QR_LEAF).min(k - 1);
    let (left, right) = a.split_cols(k1);
    let (tau1, tau2) = tau.split_at_mut(k1);
    qr_panel(left, tau1, work);
    let mut t = [T::ZERO; block::QRF * block::QRF];
    let t = Mat::from_slice(&mut t, k1, k1, k1);
    let (direct, storev) = (Direct::Forward, StoreV::Columnwise);
    larft(direct, storev, left, tau1, t);
    larfb(Side::Left, Trans::ConjTrans, direct, storev, left, t, right, work);
    qr_panel(right.from(k1, 0), tau2, work);
}

/// QR factorisation `a = Q * R`; see [`geqr2`] for the results.
pub unsafe fn geqrf<T: BlasScalar>(a: Mat<T>, tau: &mut [T]) {
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    assert_eq!(tau.len(), k, "geqrf: length of tau");
    let nb = block::QRF;
    let mut work = Vec::new();
    let mut i = 0;
    if k > block::QRF_CROSSOVER {
        let mut t = vec![T::ZERO; nb * nb];
        while i + block::QRF_CROSSOVER < k {
            let ib = nb.min(k - i);
            let panel = a.sub(i, i, m - i, ib);
            let tau = &mut tau[i..i + ib];
            qr_panel(panel, tau, &mut work);
            if i + ib < n {
                let t = Mat::from_slice(&mut t, ib, ib, nb);
                let (direct, storev) = (Direct::Forward, StoreV::Columnwise);
                larft(direct, storev, panel, tau, t);
                let rest = a.from(i, i + ib);
                larfb(Side::Left, Trans::ConjTrans, direct, storev, panel, t, rest, &mut work);
            }
            i += ib;
        }
    }
    geqr2(a.from(i, i), &mut tau[i..], &mut work);
}

/// LQ factorisation `a = L * Q` without blocks. `a` receives `L` in its lower
/// triangle (or trapezoid) and the conjugated vectors of the reflectors in the
/// rows to the right; `Q = H(k)^H * .. * H(1)^H` with `k = min(m, n)`, the length
/// of `tau`.
pub unsafe fn gelq2<T: BlasScalar>(a: Mat<T>, tau: &mut [T], work: &mut Vec<T>) {
    // The QR factorisation of the adjoint.
    conjugate(a);
    geqr2(a.t(), tau, work);
    conjugate(a);
}

/// LQ factorisation `a = L * Q`; see [`gelq2`] for the results.
pub unsafe fn gelqf<T: BlasScalar>(a: Mat<T>, tau: &mut [T]) {
    conjugate(a);
    geqrf(a.t(), tau);
    conjugate(a);
}

/// Overwrite `a`, whose first `k` columns hold the reflectors of [`geqrf`], with
/// the first `n` columns of `Q`, without blocks. `k` is the length of `tau`;
/// `m >= n >= k`.
pub unsafe fn org2r<T: BlasScalar>(a: Mat<T>, tau: &[T], work: &mut Vec<T>) {
    check_generate(a, tau.len());
    generate_unblocked(a, read(tau), work);
}

/// Overwrite `a` with the first `n` columns of `Q`; see [`org2r`].
pub unsafe fn orgqr<T: BlasScalar>(a: Mat<T>, tau: &[T]) {
    check_generate(a, tau.len());
    generate(a, read(tau));
}

/// Overwrite `a`, whose first `k` rows hold the reflectors of [`gelqf`], with the
/// first `m` rows of `Q`, without blocks. `k` is the length of `tau`;
/// `n >= m >= k`.
pub unsafe fn orgl2<T: BlasScalar>(a: Mat<T>, tau: &[T], work: &mut Vec<T>) {
    check_generate(a.t(), tau.len());
    conjugate(a);
    generate_unblocked(a.t(), read(tau), work);
    conjugate(a);
}

/// Overwrite `a` with the first `m` rows of `Q`; see [`orgl2`].
pub unsafe fn orglq<T: BlasScalar>(a: Mat<T>, tau: &[T]) {
    check_generate(a.t(), tau.len());
    conjugate(a);
    generate(a.t(), read(tau));
    conjugate(a);
}

/// Overwrite `a`, whose last `k` columns hold the reflectors of a QL
/// factorisation (or of `sytrd` with an upper triangle), with the last `n` columns
/// of `Q = H(k) * .. * H(1)`, without blocks. `k` is the length of `tau`;
/// `m >= n >= k`.
pub unsafe fn org2l<T: BlasScalar>(a: Mat<T>, tau: &[T], work: &mut Vec<T>) {
    check_generate(a, tau.len());
    generate_unblocked(flipped(a), read(tau).reversed(), work);
}

/// Overwrite `a` with the last `n` columns of `Q`; see [`org2l`].
pub unsafe fn orgql<T: BlasScalar>(a: Mat<T>, tau: &[T]) {
    check_generate(a, tau.len());
    generate(flipped(a), read(tau).reversed());
}

fn check_generate<T: Copy>(a: Mat<T>, k: usize) {
    assert!(a.rows() >= a.cols() && a.cols() >= k, "no such orthogonal factor");
}

unsafe fn generate_unblocked<T: BlasScalar>(a: Mat<T>, tau: Vector<T>, work: &mut Vec<T>) {
    let (m, n, k) = (a.rows(), a.cols(), tau.len());
    a.from(0, k).fill(T::ZERO, T::ZERO);
    a.diag().from(k).fill(T::ONE);
    for i in (0..k).rev() {
        let x = a.col(i).from(i);
        let tau = tau.at(i);
        if i + 1 < n {
            x.set(0, T::ONE);
            larf(Side::Left, x, tau, a.from(i, i + 1), work);
        }
        if i + 1 < m {
            x.from(1).scal(-tau);
        }
        x.set(0, T::ONE - tau);
        a.col(i).sub(0, i).fill(T::ZERO);
    }
}

unsafe fn generate<T: BlasScalar>(a: Mat<T>, tau: Vector<T>) {
    let (m, n, k) = (a.rows(), a.cols(), tau.len());
    let nb = block::ORG;
    let mut work = Vec::new();
    if k <= block::ORG_CROSSOVER {
        return generate_unblocked(a, tau, &mut work);
    }
    // The last or only block is done without blocks.
    let ki = (k - block::ORG_CROSSOVER - 1) / nb * nb;
    let kk = k.min(ki + nb);
    a.sub(0, kk, kk, n - kk).fill(T::ZERO, T::ZERO);
    if kk < n {
        generate_unblocked(a.from(kk, kk), tau.from(kk), &mut work);
    }
    let mut t = vec![T::ZERO; nb * nb];
    for i in (0..kk).step_by(nb).rev() {
        let ib = nb.min(k - i);
        let panel = a.sub(i, i, m - i, ib);
        if i + ib < n {
            let t = Mat::from_slice(&mut t, ib, ib, nb);
            let h = Reflectors { w: panel, conj: false };
            h.triangular_factor(tau.sub(i, ib), t);
            // From the left without transposition.
            let h = Reflectors { conj: T::IS_COMPLEX, ..h };
            h.apply(t, block_op(Side::Left, false), a.from(i, i + ib).t(), &mut work);
        }
        generate_unblocked(panel, tau.sub(i, ib), &mut work);
        a.sub(0, i, i, ib).fill(T::ZERO, T::ZERO);
    }
}

/// Multiply `c` by the `Q` of [`geqrf`]: `Q * c`, `Q^H * c` (`Side::Left`), `c * Q` or
/// `c * Q^H`. The reflectors are in the first `k` columns of `a`, where `k` is the
/// length of `tau`; `Q` has as many rows as `a`.
pub unsafe fn ormqr<T: BlasScalar>(side: Side, trans: Trans, a: Mat<T>, tau: &[T], c: Mat<T>) {
    multiply_qr(side, trans, a, tau, c, true)
}

/// [`ormqr`] without blocks.
pub unsafe fn orm2r<T: BlasScalar>(side: Side, trans: Trans, a: Mat<T>, tau: &[T], c: Mat<T>) {
    multiply_qr(side, trans, a, tau, c, false)
}

unsafe fn multiply_qr<T: BlasScalar>(
    side: Side,
    trans: Trans,
    a: Mat<T>,
    tau: &[T],
    c: Mat<T>,
    blocked: bool,
) {
    let adjoint = is_adjoint::<T>(trans);
    let direct = Direct::Forward;
    let h = Reflectors::new(direct, StoreV::Columnwise, a.sub(0, 0, a.rows(), tau.len()));
    h.multiply(read(tau), side, adjoint, direct, c, blocked)
}

/// Multiply `c` by the `Q` of [`gelqf`]: `Q * c`, `Q^H * c` (`Side::Left`), `c * Q` or
/// `c * Q^H`. The reflectors are in the first `k` rows of `a`, where `k` is the
/// length of `tau`; `Q` has as many rows as `a` has columns.
pub unsafe fn ormlq<T: BlasScalar>(side: Side, trans: Trans, a: Mat<T>, tau: &[T], c: Mat<T>) {
    multiply_lq(side, trans, a, tau, c, true)
}

/// [`ormlq`] without blocks.
pub unsafe fn orml2<T: BlasScalar>(side: Side, trans: Trans, a: Mat<T>, tau: &[T], c: Mat<T>) {
    multiply_lq(side, trans, a, tau, c, false)
}

unsafe fn multiply_lq<T: BlasScalar>(
    side: Side,
    trans: Trans,
    a: Mat<T>,
    tau: &[T],
    c: Mat<T>,
    blocked: bool,
) {
    // Q = H(k)^H * .. * H(1)^H is the adjoint of the product of the reflectors.
    let adjoint = !is_adjoint::<T>(trans);
    let direct = Direct::Forward;
    let h = Reflectors::new(direct, StoreV::Rowwise, a.sub(0, 0, tau.len(), a.cols()));
    h.multiply(read(tau), side, adjoint, direct, c, blocked)
}

/// Multiply `c` by the `Q` of a QL factorisation: `Q * c`, `Q^H * c` (`Side::Left`),
/// `c * Q` or `c * Q^H`, where `Q = H(k) * .. * H(1)`. The reflectors are in the `k`
/// columns of `a`, as [`org2l`] has them in its last ones; `k` is the length of
/// `tau`, and `Q` has as many rows as `a`.
pub unsafe fn ormql<T: BlasScalar>(side: Side, trans: Trans, a: Mat<T>, tau: &[T], c: Mat<T>) {
    multiply_ql(side, trans, a, tau, c, true)
}

/// [`ormql`] without blocks.
pub unsafe fn orm2l<T: BlasScalar>(side: Side, trans: Trans, a: Mat<T>, tau: &[T], c: Mat<T>) {
    multiply_ql(side, trans, a, tau, c, false)
}

unsafe fn multiply_ql<T: BlasScalar>(
    side: Side,
    trans: Trans,
    a: Mat<T>,
    tau: &[T],
    c: Mat<T>,
    blocked: bool,
) {
    let adjoint = is_adjoint::<T>(trans);
    let direct = Direct::Backward;
    let h = Reflectors::new(direct, StoreV::Columnwise, a.sub(0, 0, a.rows(), tau.len()));
    h.multiply(read(tau).reversed(), side, adjoint, direct, c, blocked)
}
