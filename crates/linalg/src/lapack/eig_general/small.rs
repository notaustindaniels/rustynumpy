//! Problems of order 1 and 2 (`f2c_{s,d}_lapack.c`: `?lanv2`, `?laln2`, `?lasy2`).

use rustynumpy_math::blas::RealScalar;

use crate::lapack::util::{base, eps, ladiv_parts, lapy2, prec, real, safmin};

fn max<R: RealScalar>(a: R, b: R) -> R {
    RealScalar::max(a, b)
}
fn min<R: RealScalar>(a: R, b: R) -> R {
    RealScalar::min(a, b)
}

/// The Schur form of a real 2 by 2 matrix, see [`lanv2`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Schur2<R> {
    /// The rows `[[aa, bb], [cc, dd]]`. Either `cc` is zero, or `aa == dd` and `bb` and `cc`
    /// have opposite signs, which means conjugate eigenvalues.
    pub t: [[R; 2]; 2],
    /// Real and imaginary part of the first eigenvalue. If the imaginary part is
    /// not zero, it is positive.
    pub rt1: (R, R),
    /// Real and imaginary part of the second eigenvalue.
    pub rt2: (R, R),
    /// Cosine of the rotation.
    pub cs: R,
    /// Sine of the rotation.
    pub sn: R,
}

/// The Schur factorisation of a real matrix that is not symmetric:
///
/// ```text
/// [ a  b ]   [ cs -sn ] [ aa  bb ] [  cs  sn ]
/// [ c  d ] = [ sn  cs ] [ cc  dd ] [ -sn  cs ]
/// ```
pub fn lanv2<R: RealScalar>(a: R, b: R, c: R, d: R) -> Schur2<R> {
    let (zero, one, half) = (R::ZERO, R::ONE, real::<R>(0.5));
    let sign = |v: R| one.copysign(v);
    let (mut a, mut b, mut c, mut d) = (a, b, c, d);
    let (mut cs, mut sn) = (one, zero);
    if c == zero {
        // Nothing to do.
    } else if b == zero {
        // Exchange rows and columns.
        (cs, sn) = (zero, one);
        (a, b, c, d) = (d, -c, zero, a);
    } else if a - d == zero && sign(b) != sign(c) {
        // Conjugate eigenvalues in the right form.
    } else {
        let mut temp = a - d;
        let mut p = half * temp;
        let bcmax = max(b.abs(), c.abs());
        let bcmis = min(b.abs(), c.abs()) * sign(b) * sign(c);
        let mut scale = max(p.abs(), bcmax);
        let mut z = p / scale * p + bcmax / scale * bcmis;
        // If `z` is of the order of the rounding errors, whether the eigenvalues
        // are real is decided later.
        if z >= real::<R>(4.0) * prec() {
            z = p + (scale.sqrt() * z.sqrt()).copysign(p);
            a = d + z;
            d -= bcmax / z * bcmis;
            let tau = lapy2(c, z);
            cs = z / tau;
            sn = c / tau;
            b -= c;
            c = zero;
        } else {
            // Conjugate or almost equal eigenvalues: make the diagonal elements
            // equal.
            let mut sigma = b + c;
            let (small, large) = safe_squares::<R>();
            for _ in 0..=20 {
                scale = max(temp.abs(), sigma.abs());
                let factor = if scale >= large {
                    small
                } else if scale <= small {
                    large
                } else {
                    break;
                };
                sigma *= factor;
                temp *= factor;
            }
            p = half * temp;
            let tau = lapy2(sigma, temp);
            cs = (half * (one + sigma.abs() / tau)).sqrt();
            sn = -(p / (tau * cs)) * sign(sigma);
            let (aa, bb) = (a * cs + b * sn, -a * sn + b * cs);
            let (cc, dd) = (c * cs + d * sn, -c * sn + d * cs);
            (a, b) = (aa * cs + cc * sn, bb * cs + dd * sn);
            (c, d) = (-aa * sn + cc * cs, -bb * sn + dd * cs);
            temp = half * (a + d);
            (a, d) = (temp, temp);
            if c != zero {
                if b == zero {
                    // Exchange rows and columns.
                    (b, c) = (-c, zero);
                    (cs, sn) = (-sn, cs);
                } else if sign(b) == sign(c) {
                    // Real eigenvalues.
                    let (sab, sac) = (b.abs().sqrt(), c.abs().sqrt());
                    p = (sab * sac).copysign(c);
                    let tau = one / (b + c).abs().sqrt();
                    (a, d) = (temp + p, temp - p);
                    b -= c;
                    c = zero;
                    let (cs1, sn1) = (sab * tau, sac * tau);
                    (cs, sn) = (cs * cs1 - sn * sn1, cs * sn1 + sn * cs1);
                }
            }
        }
    }
    let im = if c == zero { zero } else { b.abs().sqrt() * c.abs().sqrt() };
    let im2 = if c == zero { zero } else { -im };
    Schur2 { t: [[a, b], [c, d]], rt1: (a, im), rt2: (d, im2), cs, sn }
}

/// A power of two whose square is about the smallest number relative to the
/// rounding unit, and its reciprocal: between them squares are safe.
fn safe_squares<R: RealScalar>() -> (R, R) {
    let exponent = (safmin::<R>() / eps()).ln() / base::<R>().ln() / real(2.0);
    let small = base::<R>().powi(exponent.trunc().to_f64() as i32);
    (small, R::ONE / small)
}

/// Solution of [`laln2`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ln2<R> {
    /// `x[0]` is the real and `x[1]` the imaginary part.
    pub x: [[R; 2]; 2],
    /// Factor of the right-hand side, at most 1, that avoids overflow.
    pub scale: R,
    /// Largest `|re| + |im|` in `x`.
    pub xnorm: R,
    /// True if the matrix was perturbed because it was nearly singular.
    pub perturbed: bool,
}

/// Solve `(op(a) - (wr + wi i) I) * x = scale * b` for a real matrix `a`, given by columns,
/// of the order `na`, 1 or 2; `op` is the transposition if `trans`. The real case is
/// chosen with `complex == false`; it ignores `wi` and `b[1]`.
///
/// Pivots below `smin` are replaced by it. LAPACK's factors `ca`, `d1` and `d2` are
/// always 1.
///
/// # Panics
///
/// If `na` is neither 1 nor 2.
pub fn laln2<R: RealScalar>(
    trans: bool,
    na: usize,
    complex: bool,
    smin: R,
    a: [R; 4],
    b: [[R; 2]; 2],
    wr: R,
    wi: R,
) -> Ln2<R> {
    assert!(na == 1 || na == 2, "laln2: the order must be 1 or 2");
    let (zero, one) = (R::ZERO, R::ONE);
    let smlnum = real::<R>(2.0) * safmin();
    let bignum = one / smlnum;
    let smini = max(smin, smlnum);
    let mut out = Ln2 { x: [[zero; 2]; 2], scale: one, xnorm: zero, perturbed: false };
    if na == 1 {
        let mut csr = a[0] - wr;
        let mut csi = if complex { -wi } else { zero };
        let mut cnorm = csr.abs() + csi.abs();
        if cnorm < smini {
            (csr, csi, cnorm) = (smini, zero, smini);
            out.perturbed = true;
        }
        let bnorm = if complex { b[0][0].abs() + b[1][0].abs() } else { b[0][0].abs() };
        if cnorm < one && bnorm > one && bnorm > bignum * cnorm {
            out.scale = one / bnorm;
        }
        if complex {
            let (re, im) = ladiv_parts(out.scale * b[0][0], out.scale * b[1][0], csr, csi);
            (out.x[0][0], out.x[1][0]) = (re, im);
            out.xnorm = re.abs() + im.abs();
        } else {
            out.x[0][0] = b[0][0] * out.scale / csr;
            out.xnorm = out.x[0][0].abs();
        }
        return out;
    }
    let (c21, c12) = if trans { (a[2], a[1]) } else { (a[1], a[2]) };
    let cr = [a[0] - wr, c21, c12, a[3] - wr];
    let ci = if complex { [-wi, zero, zero, -wi] } else { [zero; 4] };
    // Complete pivoting.
    let mut cmax = zero;
    let mut pivot = None;
    for j in 0..4 {
        let size = cr[j].abs() + ci[j].abs();
        if size > cmax {
            cmax = size;
            pivot = Some(j);
        }
    }
    let part = |i: usize| if complex { b[0][i].abs() + b[1][i].abs() } else { b[0][i].abs() };
    let Some(pivot) = pivot.filter(|_| cmax >= smini) else {
        let bnorm = max(part(0), part(1));
        if smini < one && bnorm > one && bnorm > bignum * smini {
            out.scale = one / bnorm;
        }
        let temp = out.scale / smini;
        for (x, b) in out.x.iter_mut().zip(b).take(1 + usize::from(complex)) {
            *x = [temp * b[0], temp * b[1]];
        }
        out.xnorm = temp * bnorm;
        out.perturbed = true;
        return out;
    };
    // Where the other elements are for each pivot, and what is exchanged.
    const ORDER: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [3, 0, 1], [2, 1, 0]];
    let (exchange_rows, exchange_cols) = (pivot % 2 == 1, pivot >= 2);
    let [i21, i12, i22] = ORDER[pivot];
    let (first, second) = if exchange_rows { (1, 0) } else { (0, 1) };
    let (mut xr, mut xi);
    if complex {
        let (ur11, ui11, cr21, ci21) = (cr[pivot], ci[pivot], cr[i21], ci[i21]);
        let (ur12, ui12, cr22, ci22) = (cr[i12], ci[i12], cr[i22], ci[i22]);
        let (ur11r, ui11r, lr21, li21, ur12s, ui12s, mut ur22, mut ui22);
        if pivot == 0 || pivot == 3 {
            // The elements off the diagonal are real.
            if ur11.abs() > ui11.abs() {
                let temp = ui11 / ur11;
                ur11r = one / (ur11 * (one + temp * temp));
                ui11r = -temp * ur11r;
            } else {
                let temp = ur11 / ui11;
                ui11r = -one / (ui11 * (one + temp * temp));
                ur11r = -temp * ui11r;
            }
            (lr21, li21) = (cr21 * ur11r, cr21 * ui11r);
            (ur12s, ui12s) = (ur12 * ur11r, ur12 * ui11r);
            (ur22, ui22) = (cr22 - ur12 * lr21, ci22 - ur12 * li21);
        } else {
            // The elements on the diagonal are real.
            (ur11r, ui11r) = (one / ur11, zero);
            (lr21, li21) = (cr21 * ur11r, ci21 * ur11r);
            (ur12s, ui12s) = (ur12 * ur11r, ui12 * ur11r);
            ur22 = cr22 - ur12 * lr21 + ui12 * li21;
            ui22 = -ur12 * li21 - ui12 * lr21;
        }
        let u22abs = ur22.abs() + ui22.abs();
        if u22abs < smini {
            (ur22, ui22) = (smini, zero);
            out.perturbed = true;
        }
        let (mut br1, mut bi1) = (b[0][first], b[1][first]);
        let (mut br2, mut bi2) = (b[0][second], b[1][second]);
        br2 = br2 - lr21 * br1 + li21 * bi1;
        bi2 = bi2 - li21 * br1 - lr21 * bi1;
        let bbnd = max(
            (br1.abs() + bi1.abs()) * (u22abs * (ur11r.abs() + ui11r.abs())),
            br2.abs() + bi2.abs(),
        );
        if bbnd > one && u22abs < one && bbnd >= bignum * u22abs {
            let s = one / bbnd;
            out.scale = s;
            (br1, bi1, br2, bi2) = (s * br1, s * bi1, s * br2, s * bi2);
        }
        let (xr2, xi2) = ladiv_parts(br2, bi2, ur22, ui22);
        xr = [ur11r * br1 - ui11r * bi1 - ur12s * xr2 + ui12s * xi2, xr2];
        xi = [ui11r * br1 + ur11r * bi1 - ui12s * xr2 - ur12s * xi2, xi2];
    } else {
        let (ur11, cr21, ur12, cr22) = (cr[pivot], cr[i21], cr[i12], cr[i22]);
        let ur11r = one / ur11;
        let lr21 = ur11r * cr21;
        let mut ur22 = cr22 - ur12 * lr21;
        if ur22.abs() < smini {
            ur22 = smini;
            out.perturbed = true;
        }
        let br1 = b[0][first];
        let br2 = b[0][second] - lr21 * br1;
        let bbnd = max((br1 * (ur22 * ur11r)).abs(), br2.abs());
        if bbnd > one && ur22.abs() < one && bbnd >= bignum * ur22.abs() {
            out.scale = one / bbnd;
        }
        let xr2 = br2 * out.scale / ur22;
        xr = [out.scale * br1 * ur11r - xr2 * (ur11r * ur12), xr2];
        xi = [zero; 2];
    }
    out.xnorm = max(xr[0].abs() + xi[0].abs(), xr[1].abs() + xi[1].abs());
    if exchange_cols {
        (xr, xi) = ([xr[1], xr[0]], [xi[1], xi[0]]);
    }
    out.x = [xr, xi];
    // Scale once more if the norm of the matrix times that of x overflows.
    if out.xnorm > one && cmax > one && out.xnorm > bignum / cmax {
        let temp = cmax / bignum;
        for v in out.x.iter_mut().flatten() {
            *v = temp * *v;
        }
        out.xnorm = temp * out.xnorm;
        out.scale = temp * out.scale;
    }
    out
}

/// Solve `tl * x - x * tr = scale * b` for the `n1` by `n2` matrix `x`, where `n1` and `n2`
/// are 1 or 2. All matrices are stored as rows of 2 elements. Returns
/// `(x, scale, xnorm, perturbed)`: `scale` is at most 1 and avoids overflow, `xnorm` is the
/// largest row sum of `x`, and the last one tells that the matrices have almost
/// equal eigenvalues and were perturbed.
///
/// LAPACK can also transpose the matrices and add the products; nothing uses that.
///
/// # Panics
///
/// If `n1` or `n2` is neither 1 nor 2.
pub fn lasy2<R: RealScalar>(
    n1: usize,
    n2: usize,
    tl: [[R; 2]; 2],
    tr: [[R; 2]; 2],
    b: [[R; 2]; 2],
) -> ([[R; 2]; 2], R, R, bool) {
    let (zero, one) = (R::ZERO, R::ONE);
    let smlnum = safmin::<R>() / prec();
    let largest = |m: [[R; 2]; 2]| m.iter().flatten().fold(zero, |a, v| max(a, v.abs()));
    let mut x = [[zero; 2]; 2];
    let mut perturbed = false;
    match (n1, n2) {
        (1, 1) => {
            let mut tau = tl[0][0] - tr[0][0];
            let mut bet = tau.abs();
            if bet <= smlnum {
                (tau, bet) = (smlnum, smlnum);
                perturbed = true;
            }
            let gam = b[0][0].abs();
            let scale = if smlnum * gam > bet { one / gam } else { one };
            x[0][0] = b[0][0] * scale / tau;
            (x, scale, x[0][0].abs(), perturbed)
        }
        (2, 2) => lasy2_square(tl, tr, b),
        (1, 2) | (2, 1) => {
            // One system of two equations, with the matrix by columns.
            let wide = n1 == 1;
            let (single, square) = if wide { (tl[0][0], tr) } else { (tr[0][0], tl) };
            let smin = max(prec::<R>() * max(single.abs(), largest(square)), smlnum);
            let (tmp, mut btmp) = if wide {
                let tmp = [single - tr[0][0], -tr[0][1], -tr[1][0], single - tr[1][1]];
                (tmp, [b[0][0], b[0][1]])
            } else {
                let tmp = [tl[0][0] - single, tl[1][0], tl[0][1], tl[1][1] - single];
                (tmp, [b[0][0], b[1][0]])
            };
            let mut pivot = 0;
            for j in 1..4 {
                if tmp[j].abs() > tmp[pivot].abs() {
                    pivot = j;
                }
            }
            let mut u11 = tmp[pivot];
            if u11.abs() <= smin {
                u11 = smin;
                perturbed = true;
            }
            let u12 = tmp[[2, 3, 0, 1][pivot]];
            let l21 = tmp[[1, 0, 3, 2][pivot]] / u11;
            let mut u22 = tmp[3 - pivot] - u12 * l21;
            if u22.abs() <= smin {
                u22 = smin;
                perturbed = true;
            }
            btmp = if pivot % 2 == 1 {
                [btmp[1], btmp[0] - l21 * btmp[1]]
            } else {
                [btmp[0], btmp[1] - l21 * btmp[0]]
            };
            let mut scale = one;
            let bound = real::<R>(2.0) * smlnum;
            if bound * btmp[1].abs() > u22.abs() || bound * btmp[0].abs() > u11.abs() {
                scale = real::<R>(0.5) / max(btmp[0].abs(), btmp[1].abs());
                btmp = [btmp[0] * scale, btmp[1] * scale];
            }
            let x2 = btmp[1] / u22;
            let mut y = [btmp[0] / u11 - u12 / u11 * x2, x2];
            if pivot >= 2 {
                y = [y[1], y[0]];
            }
            x[0][0] = y[0];
            let xnorm = if wide {
                x[0][1] = y[1];
                y[0].abs() + y[1].abs()
            } else {
                x[1][0] = y[1];
                max(y[0].abs(), y[1].abs())
            };
            (x, scale, xnorm, perturbed)
        }
        _ => panic!("lasy2: the orders must be 1 or 2"),
    }
}

/// [`lasy2`] for matrices of order 2: a system of 4 equations for
/// `[x11, x21, x12, x22]`.
fn lasy2_square<R: RealScalar>(
    tl: [[R; 2]; 2],
    tr: [[R; 2]; 2],
    b: [[R; 2]; 2],
) -> ([[R; 2]; 2], R, R, bool) {
    let (zero, one) = (R::ZERO, R::ONE);
    let smlnum = safmin::<R>() / prec();
    let largest = tl.iter().chain(&tr).flatten().fold(zero, |a, v| max(a, v.abs()));
    let smin = max(prec::<R>() * largest, smlnum);
    let mut m = [
        [tl[0][0] - tr[0][0], tl[0][1], -tr[1][0], zero],
        [tl[1][0], tl[1][1] - tr[0][0], zero, -tr[1][0]],
        [-tr[0][1], zero, tl[0][0] - tr[1][1], tl[0][1]],
        [zero, -tr[0][1], tl[1][0], tl[1][1] - tr[1][1]],
    ];
    let mut y = [b[0][0], b[1][0], b[0][1], b[1][1]];
    let mut perturbed = false;
    let mut jpiv = [0; 3];
    for i in 0..3 {
        // The last one of the largest elements, as in LAPACK.
        let (mut xmax, mut ipsv, mut jpsv) = (zero, i, i);
        for (ip, row) in m.iter().enumerate().skip(i) {
            for (jp, v) in row.iter().enumerate().skip(i) {
                if v.abs() >= xmax {
                    (xmax, ipsv, jpsv) = (v.abs(), ip, jp);
                }
            }
        }
        m.swap(ipsv, i);
        y.swap(ipsv, i);
        for row in &mut m {
            row.swap(jpsv, i);
        }
        jpiv[i] = jpsv;
        if m[i][i].abs() < smin {
            m[i][i] = smin;
            perturbed = true;
        }
        for j in i + 1..4 {
            m[j][i] /= m[i][i];
            y[j] -= m[j][i] * y[i];
            for k in i + 1..4 {
                m[j][k] -= m[j][i] * m[i][k];
            }
        }
    }
    if m[3][3].abs() < smin {
        m[3][3] = smin;
        perturbed = true;
    }
    let mut scale = one;
    let bound = real::<R>(8.0) * smlnum;
    if (0..4).any(|i| bound * y[i].abs() > m[i][i].abs()) {
        scale = real::<R>(0.125) / y.iter().fold(zero, |a, v| max(a, v.abs()));
        y = y.map(|v| v * scale);
    }
    let mut x = [zero; 4];
    for k in (0..4).rev() {
        let temp = one / m[k][k];
        x[k] = y[k] * temp;
        for j in k + 1..4 {
            x[k] -= temp * m[k][j] * x[j];
        }
    }
    for i in (0..3).rev() {
        x.swap(i, jpiv[i]);
    }
    let xnorm = max(x[0].abs() + x[2].abs(), x[1].abs() + x[3].abs());
    ([[x[0], x[2]], [x[1], x[3]]], scale, xnorm, perturbed)
}
