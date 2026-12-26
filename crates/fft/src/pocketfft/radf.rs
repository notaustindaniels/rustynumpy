//! Real forward butterflies: `radf2`, `radf3`, `radf4`, `radf5` and `radfg` of
//! `fft/pocketfft/pocketfft_hdronly.h`.
//!
//! Input `cc[a, b, c]` has the shape `(ido, l1, ip)`, output `ch[a, b, c]` the shape
//! `(ido, ip, l1)`, first index fastest. Safety contract of all functions: both slices have
//! `ido * l1 * ip` elements, `ido` is odd or `ip` is even, and `wa` has at least
//! `(ip - 1) * (ido - 1)` elements.

use super::cube::{Index, Source, Target, factors};
use super::num::{Columns, Real, Value, pm};
use super::radix::{TURN3, TURN5};

/// `cc[.., k, x] * conj(w)` for the complex columns that start at `i - 1` and their twiddle
/// factors `w` (`MULPM`).
#[inline(always)]
unsafe fn twiddled<W: Columns<T, V>, V: Value<T>, T: Real>(
    wa: &[T],
    cc: Source<'_, V>,
    ido: usize,
    (i, k, x): Index,
) -> (W, W) {
    let (c, d) = factors::<T, V, W>(wa, i - 2 + (x - 1) * (ido - 1));
    let (e, f) = cc.columns::<T, W>((i - 1, k, x));
    (e.times(c) + f.times(d), f.times(c) - e.times(d))
}

/// Store sums at `ch[i - 1.., to, k]` and differences, in descending order, at
/// `ch[ic - 1.., mirrored, k]`. `re` and `im` are the operands for the real and imaginary parts.
#[inline(always)]
unsafe fn put<W: Columns<T, V>, V: Value<T>, T: Real>(
    ch: &mut Target<'_, V>,
    k: usize,
    (i, to): (usize, usize),
    (ic, mirrored): (usize, usize),
    re: (W, W),
    im: (W, W),
) {
    let ((r1, r2), (i1, i2)) = (pm(re.0, re.1), pm(im.0, im.1));
    ch.set_columns::<T, W>((i - 1, to, k), r1, i1);
    ch.set_columns_reversed::<T, W>((ic - 1, mirrored, k), r2, i2);
}

/// The part of a real butterfly that all columns but the first (and the middle one, if `ido` is
/// even) have in common.
pub(super) trait RealButterfly {
    /// Handle the complex columns that start with the elements `i - 1` and `i` of block `k`.
    ///
    /// # Safety
    /// The columns must be inside the slices, which have the lengths given above.
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        block: (usize, usize),
    );
}

/// Apply a butterfly to these columns of all blocks.
#[inline(always)]
pub(super) unsafe fn all_columns<B: RealButterfly, W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: Source<'_, V>,
    ch: &mut Target<'_, V>,
    wa: &[T],
) {
    for k in 0..l1 {
        let mut i = 2;
        while i + 2 * (W::COUNT - 1) < ido {
            B::columns::<W, V, T>(ido, cc, ch, wa, (i, k));
            i += 2 * W::COUNT;
        }
        while i < ido {
            B::columns::<V, V, T>(ido, cc, ch, wa, (i, k));
            i += 2;
        }
    }
}

struct Radf2;

impl RealButterfly for Radf2 {
    #[inline(always)]
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        (i, k): (usize, usize),
    ) {
        let ic = ido - i;
        let (cr, ci) = cc.columns::<T, W>((i - 1, k, 0));
        let (tr2, ti2) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 1));
        put::<W, V, T>(ch, k, (i, 0), (ic, 1), (cr, tr2), (ti2, ci));
    }
}

#[inline(always)]
pub(super) unsafe fn radf2<W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: &[V],
    ch: &mut [V],
    wa: &[T],
) {
    let (cc, mut ch) = (Source::new(cc, ido, l1), Target::new(ch, ido, 2));
    for k in 0..l1 {
        let (a, b) = pm(cc.at(0, k, 0), cc.at(0, k, 1));
        ch.set(0, 0, k, a);
        ch.set(ido - 1, 1, k, b);
    }
    if ido & 1 == 0 {
        for k in 0..l1 {
            ch.set(0, 1, k, -cc.at(ido - 1, k, 1));
            ch.set(ido - 1, 0, k, cc.at(ido - 1, k, 0));
        }
    }
    all_columns::<Radf2, W, V, T>(ido, l1, cc, &mut ch, wa);
}

/// `(a + b, i (b - a))` for complex `a` and `b` (`POCKETFFT_REARRANGE`).
#[inline(always)]
fn rearrange<V: Value<T>, T: Real>(rx: V, ix: V, ry: V, iy: V) -> (V, V, V, V) {
    (rx + ry, ix + iy, ix - iy, ry - rx)
}

struct Radf3;

impl RealButterfly for Radf3 {
    #[inline(always)]
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        (i, k): (usize, usize),
    ) {
        let ic = ido - i;
        let (taur, taui) = (T::of(TURN3[0].0), T::of(TURN3[0].1));
        let (dr2, di2) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 1));
        let (dr3, di3) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 2));
        let (dr2, di2, dr3, di3) = rearrange(dr2, di2, dr3, di3);
        let (cr, ci) = cc.columns::<T, W>((i - 1, k, 0));
        ch.set_columns::<T, W>((i - 1, 0, k), cr + dr2, ci + di2);
        let (tr2, ti2) = (cr + dr2 * taur, ci + di2 * taur);
        let (tr3, ti3) = (dr3 * taui, di3 * taui);
        put::<W, V, T>(ch, k, (i, 2), (ic, 1), (tr2, tr3), (ti3, ti2));
    }
}

#[inline(always)]
pub(super) unsafe fn radf3<W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: &[V],
    ch: &mut [V],
    wa: &[T],
) {
    let (taur, taui) = (T::of(TURN3[0].0), T::of(TURN3[0].1));
    let (cc, mut ch) = (Source::new(cc, ido, l1), Target::new(ch, ido, 3));
    for k in 0..l1 {
        let (c0, c1, c2) = (cc.at(0, k, 0), cc.at(0, k, 1), cc.at(0, k, 2));
        let cr2 = c1 + c2;
        ch.set(0, 0, k, c0 + cr2);
        ch.set(0, 2, k, (c2 - c1) * taui);
        ch.set(ido - 1, 1, k, c0 + cr2 * taur);
    }
    all_columns::<Radf3, W, V, T>(ido, l1, cc, &mut ch, wa);
}

struct Radf4;

impl RealButterfly for Radf4 {
    #[inline(always)]
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        (i, k): (usize, usize),
    ) {
        let ic = ido - i;
        let (cr, ci) = cc.columns::<T, W>((i - 1, k, 0));
        let (cr2, ci2) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 1));
        let (cr3, ci3) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 2));
        let (cr4, ci4) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 3));
        let (tr1, tr4) = pm(cr4, cr2);
        let (ti1, ti4) = pm(ci2, ci4);
        let (tr2, tr3) = pm(cr, cr3);
        let (ti2, ti3) = pm(ci, ci3);
        put::<W, V, T>(ch, k, (i, 0), (ic, 3), (tr2, tr1), (ti1, ti2));
        put::<W, V, T>(ch, k, (i, 2), (ic, 1), (tr3, ti4), (tr4, ti3));
    }
}

#[inline(always)]
pub(super) unsafe fn radf4<W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: &[V],
    ch: &mut [V],
    wa: &[T],
) {
    let hsqt2 = T::of(std::f64::consts::FRAC_1_SQRT_2);
    let (cc, mut ch) = (Source::new(cc, ido, l1), Target::new(ch, ido, 4));
    for k in 0..l1 {
        let (tr1, a) = pm(cc.at(0, k, 3), cc.at(0, k, 1));
        ch.set(0, 2, k, a);
        let (tr2, a) = pm(cc.at(0, k, 0), cc.at(0, k, 2));
        ch.set(ido - 1, 1, k, a);
        let (a, b) = pm(tr2, tr1);
        ch.set(0, 0, k, a);
        ch.set(ido - 1, 3, k, b);
    }
    if ido & 1 == 0 {
        for k in 0..l1 {
            let (c1, c3) = (cc.at(ido - 1, k, 1), cc.at(ido - 1, k, 3));
            let ti1 = (c1 + c3) * -hsqt2;
            let tr1 = (c1 - c3) * hsqt2;
            let (a, b) = pm(cc.at(ido - 1, k, 0), tr1);
            ch.set(ido - 1, 0, k, a);
            ch.set(ido - 1, 2, k, b);
            let (a, b) = pm(ti1, cc.at(ido - 1, k, 2));
            ch.set(0, 3, k, a);
            ch.set(0, 1, k, b);
        }
    }
    all_columns::<Radf4, W, V, T>(ido, l1, cc, &mut ch, wa);
}

struct Radf5;

impl RealButterfly for Radf5 {
    #[inline(always)]
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        (i, k): (usize, usize),
    ) {
        let ic = ido - i;
        let (tr11, ti11) = (T::of(TURN5[0].0), T::of(TURN5[0].1));
        let (tr12, ti12) = (T::of(TURN5[1].0), T::of(TURN5[1].1));
        let (dr2, di2) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 1));
        let (dr3, di3) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 2));
        let (dr4, di4) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 3));
        let (dr5, di5) = twiddled::<W, V, T>(wa, cc, ido, (i, k, 4));
        let (dr2, di2, dr5, di5) = rearrange(dr2, di2, dr5, di5);
        let (dr3, di3, dr4, di4) = rearrange(dr3, di3, dr4, di4);
        let (cr, ci) = cc.columns::<T, W>((i - 1, k, 0));
        ch.set_columns::<T, W>((i - 1, 0, k), cr + dr2 + dr3, ci + di2 + di3);
        let tr2 = cr + dr2 * tr11 + dr3 * tr12;
        let ti2 = ci + di2 * tr11 + di3 * tr12;
        let tr3 = cr + dr2 * tr12 + dr3 * tr11;
        let ti3 = ci + di2 * tr12 + di3 * tr11;
        let tr5 = dr5 * ti11 + dr4 * ti12;
        let ti5 = di5 * ti11 + di4 * ti12;
        let tr4 = dr5 * ti12 - dr4 * ti11;
        let ti4 = di5 * ti12 - di4 * ti11;
        put::<W, V, T>(ch, k, (i, 2), (ic, 1), (tr2, tr5), (ti5, ti2));
        put::<W, V, T>(ch, k, (i, 4), (ic, 3), (tr3, tr4), (ti4, ti3));
    }
}

#[inline(always)]
pub(super) unsafe fn radf5<W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: &[V],
    ch: &mut [V],
    wa: &[T],
) {
    let (tr11, ti11) = (T::of(TURN5[0].0), T::of(TURN5[0].1));
    let (tr12, ti12) = (T::of(TURN5[1].0), T::of(TURN5[1].1));
    let (cc, mut ch) = (Source::new(cc, ido, l1), Target::new(ch, ido, 5));
    for k in 0..l1 {
        let c0 = cc.at(0, k, 0);
        let (cr2, ci5) = pm(cc.at(0, k, 4), cc.at(0, k, 1));
        let (cr3, ci4) = pm(cc.at(0, k, 3), cc.at(0, k, 2));
        ch.set(0, 0, k, c0 + cr2 + cr3);
        ch.set(ido - 1, 1, k, c0 + cr2 * tr11 + cr3 * tr12);
        ch.set(0, 2, k, ci5 * ti11 + ci4 * ti12);
        ch.set(ido - 1, 3, k, c0 + cr2 * tr12 + cr3 * tr11);
        ch.set(0, 4, k, ci5 * ti12 - ci4 * ti11);
    }
    all_columns::<Radf5, W, V, T>(ido, l1, cc, &mut ch, wa);
}

/// Any odd factor `ip > 5`. `roots` holds the `ip`-th roots of unity as `ip` pairs. The
/// result is left in `cc`.
#[inline(always)]
pub(super) fn radfg<V: Value<T>, T: Real>(
    ido: usize,
    ip: usize,
    l1: usize,
    cc: &mut [V],
    ch: &mut [V],
    wa: &[T],
    roots: &[T],
) {
    let ipph = ip.div_ceil(2);
    let idl1 = ido * l1;
    assert!(ip >= 5 && cc.len() == ip * idl1 && ch.len() == ip * idl1);
    assert!(roots.len() == 2 * ip);

    if ido > 1 {
        for j in 1..ipph {
            let jc = ip - j;
            let w1 = &wa[(j - 1) * (ido - 1)..][..ido - 1];
            let w2 = &wa[(jc - 1) * (ido - 1)..][..ido - 1];
            let (low, high) = cc.split_at_mut(idl1 * jc);
            for k in 0..l1 {
                let a = &mut low[ido * (k + l1 * j)..][..ido];
                let b = &mut high[ido * k..][..ido];
                for m in 0..(ido - 1) / 2 {
                    let i = 2 * m + 1;
                    let (t1, t2, t3, t4) = (a[i], a[i + 1], b[i], b[i + 1]);
                    let x1 = t1 * w1[i - 1] + t2 * w1[i];
                    let x2 = t2 * w1[i - 1] - t1 * w1[i];
                    let x3 = t3 * w2[i - 1] + t4 * w2[i];
                    let x4 = t4 * w2[i - 1] - t3 * w2[i];
                    (a[i], b[i + 1]) = pm(x3, x1);
                    (a[i + 1], b[i]) = pm(x2, x4);
                }
            }
        }
    }
    for j in 1..ipph {
        let jc = ip - j;
        for k in 0..l1 {
            let (a, b) = (cc[ido * (k + l1 * jc)], cc[ido * (k + l1 * j)]);
            cc[ido * (k + l1 * jc)] = a - b;
            cc[ido * (k + l1 * j)] = a + b;
        }
    }

    combine(ip, idl1, cc, ch, roots);
    ch[..idl1].copy_from_slice(&cc[..idl1]);
    for j in 1..ipph {
        let (sum, term) = (&mut ch[..idl1], &cc[idl1 * j..][..idl1]);
        for ik in 0..idl1 {
            sum[ik] = sum[ik] + term[ik];
        }
    }

    for k in 0..l1 {
        cc[ido * ip * k..][..ido].copy_from_slice(&ch[ido * k..][..ido]);
    }
    for j in 1..ipph {
        let (jc, j2) = (ip - j, 2 * j - 1);
        for k in 0..l1 {
            cc[ido - 1 + ido * (j2 + ip * k)] = ch[ido * (k + l1 * j)];
            cc[ido * (j2 + 1 + ip * k)] = ch[ido * (k + l1 * jc)];
        }
    }
    if ido == 1 {
        return;
    }
    for j in 1..ipph {
        let (jc, j2) = (ip - j, 2 * j - 1);
        for k in 0..l1 {
            let (low, high) = cc[ido * (j2 + ip * k)..][..2 * ido].split_at_mut(ido);
            let a = &ch[ido * (k + l1 * j)..][..ido];
            let b = &ch[ido * (k + l1 * jc)..][..ido];
            for m in 0..(ido - 1) / 2 {
                let i = 2 * m + 1;
                let ic = ido - 2 - i;
                (high[i], low[ic]) = pm(a[i], b[i]);
                high[i + 1] = a[i + 1] + b[i + 1];
                low[ic + 1] = b[i + 1] - a[i + 1];
            }
        }
    }
}

/// The matrix product at the heart of the generic real butterflies: columns 1.. of `to` are
/// cosine sums of the first half of the columns of `from` and sine sums of the second half.
#[inline(always)]
pub(super) fn combine<V: Value<T>, T: Real>(
    ip: usize,
    idl1: usize,
    from: &[V],
    to: &mut [V],
    roots: &[T],
) {
    let ipph = ip.div_ceil(2);
    let column = |j: usize| &from[idl1 * j..][..idl1];
    for l in 1..ipph {
        let lc = ip - l;
        let (low, high) = to.split_at_mut(idl1 * lc);
        let (even, odd) = (&mut low[idl1 * l..][..idl1], &mut high[..idl1]);
        {
            let (ar1, ai1) = (roots[2 * l], roots[2 * l + 1]);
            let (ar2, ai2) = (roots[4 * l], roots[4 * l + 1]);
            let (h0, h1, h2) = (column(0), column(1), column(2));
            let (g1, g2) = (column(ip - 1), column(ip - 2));
            for ik in 0..idl1 {
                even[ik] = h0[ik] + h1[ik] * ar1 + h2[ik] * ar2;
                odd[ik] = g1[ik] * ai1 + g2[ik] * ai2;
            }
        }
        let mut iang = 2 * l;
        let mut next = || {
            iang += l;
            if iang >= ip {
                iang -= ip;
            }
            (roots[2 * iang], roots[2 * iang + 1])
        };
        let mut j = 3;
        while j + 3 < ipph {
            let ((ar1, ai1), (ar2, ai2)) = (next(), next());
            let ((ar3, ai3), (ar4, ai4)) = (next(), next());
            let (h1, h2) = (column(j), column(j + 1));
            let (h3, h4) = (column(j + 2), column(j + 3));
            let jc = ip - j;
            let (g1, g2) = (column(jc), column(jc - 1));
            let (g3, g4) = (column(jc - 2), column(jc - 3));
            for ik in 0..idl1 {
                even[ik] = even[ik] + (h1[ik] * ar1 + h2[ik] * ar2 + h3[ik] * ar3 + h4[ik] * ar4);
                odd[ik] = odd[ik] + (g1[ik] * ai1 + g2[ik] * ai2 + g3[ik] * ai3 + g4[ik] * ai4);
            }
            j += 4;
        }
        while j + 1 < ipph {
            let ((ar1, ai1), (ar2, ai2)) = (next(), next());
            let (h1, h2) = (column(j), column(j + 1));
            let (g1, g2) = (column(ip - j), column(ip - j - 1));
            for ik in 0..idl1 {
                even[ik] = even[ik] + (h1[ik] * ar1 + h2[ik] * ar2);
                odd[ik] = odd[ik] + (g1[ik] * ai1 + g2[ik] * ai2);
            }
            j += 2;
        }
        if j < ipph {
            let (ar, ai) = next();
            let (h, g) = (column(j), column(ip - j));
            for ik in 0..idl1 {
                even[ik] = even[ik] + h[ik] * ar;
                odd[ik] = odd[ik] + g[ik] * ai;
            }
        }
    }
}
