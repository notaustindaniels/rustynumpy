//! Real backward butterflies: `radb2`, `radb3`, `radb4`, `radb5` and `radbg` of
//! `fft/pocketfft/pocketfft_hdronly.h`.
//!
//! Input `cc[a, b, c]` has the shape `(ido, ip, l1)`, output `ch[a, b, c]` the shape
//! `(ido, l1, ip)`, first index fastest. The safety contract is that of the forward
//! butterflies.

use super::cube::{Index, Source, Target, factors};
use super::num::{Columns, Real, Value, pm};
use super::radf::{RealButterfly, all_columns, combine};
use super::radix::{TURN3, TURN5};

/// Store `(r + i im) * w` in the columns `ch[i - 1.., k, x]` with their twiddle factors `w`.
#[inline(always)]
unsafe fn put<W: Columns<T, V>, V: Value<T>, T: Real>(
    ch: &mut Target<'_, V>,
    wa: &[T],
    ido: usize,
    (i, k, x): Index,
    r: W,
    im: W,
) {
    let (c, d) = factors::<T, V, W>(wa, i - 2 + (x - 1) * (ido - 1));
    let re = r.times(c) - im.times(d);
    let im = im.times(c) + r.times(d);
    ch.set_columns::<T, W>((i - 1, k, x), re, im);
}

struct Radb2;

impl RealButterfly for Radb2 {
    #[inline(always)]
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        (i, k): (usize, usize),
    ) {
        let ic = ido - i;
        let (r0, i0) = cc.columns::<T, W>((i - 1, 0, k));
        let (r1, i1) = cc.columns_reversed::<T, W>((ic - 1, 1, k));
        let (a, tr2) = pm(r0, r1);
        let (ti2, b) = pm(i0, i1);
        ch.set_columns::<T, W>((i - 1, k, 0), a, b);
        put::<W, V, T>(ch, wa, ido, (i, k, 1), tr2, ti2);
    }
}

#[inline(always)]
pub(super) unsafe fn radb2<W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: &[V],
    ch: &mut [V],
    wa: &[T],
) {
    let two = T::of(2.0);
    let (cc, mut ch) = (Source::new(cc, ido, 2), Target::new(ch, ido, l1));
    for k in 0..l1 {
        let (a, b) = pm(cc.at(0, 0, k), cc.at(ido - 1, 1, k));
        ch.set(0, k, 0, a);
        ch.set(0, k, 1, b);
    }
    if ido & 1 == 0 {
        for k in 0..l1 {
            ch.set(ido - 1, k, 0, cc.at(ido - 1, 0, k) * two);
            ch.set(ido - 1, k, 1, cc.at(0, 1, k) * -two);
        }
    }
    all_columns::<Radb2, W, V, T>(ido, l1, cc, &mut ch, wa);
}

struct Radb3;

impl RealButterfly for Radb3 {
    #[inline(always)]
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        (i, k): (usize, usize),
    ) {
        let ic = ido - i;
        let (r0, i0) = cc.columns::<T, W>((i - 1, 0, k));
        let (r1, i1) = cc.columns_reversed::<T, W>((ic - 1, 1, k));
        let (r2, i2) = cc.columns::<T, W>((i - 1, 2, k));
        let (taur, taui) = (T::of(TURN3[0].0), T::of(TURN3[0].1));
        let (tr2, dr) = pm(r2, r1);
        let (di, ti2) = pm(i2, i1);
        let (cr2, ci2) = (r0 + tr2 * taur, i0 + ti2 * taur);
        ch.set_columns::<T, W>((i - 1, k, 0), r0 + tr2, i0 + ti2);
        let (cr3, ci3) = (dr * taui, di * taui);
        let (dr3, dr2) = pm(cr2, ci3);
        let (di2, di3) = pm(ci2, cr3);
        put::<W, V, T>(ch, wa, ido, (i, k, 1), dr2, di2);
        put::<W, V, T>(ch, wa, ido, (i, k, 2), dr3, di3);
    }
}

#[inline(always)]
pub(super) unsafe fn radb3<W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: &[V],
    ch: &mut [V],
    wa: &[T],
) {
    let (taur, taui) = (T::of(TURN3[0].0), T::of(TURN3[0].1));
    let two = T::of(2.0);
    let (cc, mut ch) = (Source::new(cc, ido, 3), Target::new(ch, ido, l1));
    for k in 0..l1 {
        let tr2 = cc.at(ido - 1, 1, k) * two;
        let cr2 = cc.at(0, 0, k) + tr2 * taur;
        ch.set(0, k, 0, cc.at(0, 0, k) + tr2);
        // Doubling the constant is exact.
        let ci3 = cc.at(0, 2, k) * (taui + taui);
        let (a, b) = pm(cr2, ci3);
        ch.set(0, k, 2, a);
        ch.set(0, k, 1, b);
    }
    all_columns::<Radb3, W, V, T>(ido, l1, cc, &mut ch, wa);
}

struct Radb4;

impl RealButterfly for Radb4 {
    #[inline(always)]
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        (i, k): (usize, usize),
    ) {
        let ic = ido - i;
        let (r0, i0) = cc.columns::<T, W>((i - 1, 0, k));
        let (r1, i1) = cc.columns_reversed::<T, W>((ic - 1, 1, k));
        let (r2, i2) = cc.columns::<T, W>((i - 1, 2, k));
        let (r3, i3) = cc.columns_reversed::<T, W>((ic - 1, 3, k));
        let (tr2, tr1) = pm(r0, r3);
        let (ti1, ti2) = pm(i0, i3);
        let (tr4, ti3) = pm(i2, i1);
        let (tr3, ti4) = pm(r2, r1);
        let (a, cr3) = pm(tr2, tr3);
        let (b, ci3) = pm(ti2, ti3);
        ch.set_columns::<T, W>((i - 1, k, 0), a, b);
        let (cr4, cr2) = pm(tr1, tr4);
        let (ci2, ci4) = pm(ti1, ti4);
        put::<W, V, T>(ch, wa, ido, (i, k, 1), cr2, ci2);
        put::<W, V, T>(ch, wa, ido, (i, k, 2), cr3, ci3);
        put::<W, V, T>(ch, wa, ido, (i, k, 3), cr4, ci4);
    }
}

#[inline(always)]
pub(super) unsafe fn radb4<W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: &[V],
    ch: &mut [V],
    wa: &[T],
) {
    let sqrt2 = T::of(std::f64::consts::SQRT_2);
    let two = T::of(2.0);
    let (cc, mut ch) = (Source::new(cc, ido, 4), Target::new(ch, ido, l1));
    for k in 0..l1 {
        let (tr2, tr1) = pm(cc.at(0, 0, k), cc.at(ido - 1, 3, k));
        let tr3 = cc.at(ido - 1, 1, k) * two;
        let tr4 = cc.at(0, 2, k) * two;
        let (a, b) = pm(tr2, tr3);
        ch.set(0, k, 0, a);
        ch.set(0, k, 2, b);
        let (a, b) = pm(tr1, tr4);
        ch.set(0, k, 3, a);
        ch.set(0, k, 1, b);
    }
    if ido & 1 == 0 {
        for k in 0..l1 {
            let (ti1, ti2) = pm(cc.at(0, 3, k), cc.at(0, 1, k));
            let (tr2, tr1) = pm(cc.at(ido - 1, 0, k), cc.at(ido - 1, 2, k));
            ch.set(ido - 1, k, 0, tr2 + tr2);
            ch.set(ido - 1, k, 1, (tr1 - ti1) * sqrt2);
            ch.set(ido - 1, k, 2, ti2 + ti2);
            ch.set(ido - 1, k, 3, (tr1 + ti1) * -sqrt2);
        }
    }
    all_columns::<Radb4, W, V, T>(ido, l1, cc, &mut ch, wa);
}

struct Radb5;

impl RealButterfly for Radb5 {
    #[inline(always)]
    unsafe fn columns<W: Columns<T, V>, V: Value<T>, T: Real>(
        ido: usize,
        cc: Source<'_, V>,
        ch: &mut Target<'_, V>,
        wa: &[T],
        (i, k): (usize, usize),
    ) {
        let ic = ido - i;
        let (r0, i0) = cc.columns::<T, W>((i - 1, 0, k));
        let (r1, i1) = cc.columns_reversed::<T, W>((ic - 1, 1, k));
        let (r2, i2) = cc.columns::<T, W>((i - 1, 2, k));
        let (r3, i3) = cc.columns_reversed::<T, W>((ic - 1, 3, k));
        let (r4, i4) = cc.columns::<T, W>((i - 1, 4, k));
        let (tr11, ti11) = (T::of(TURN5[0].0), T::of(TURN5[0].1));
        let (tr12, ti12) = (T::of(TURN5[1].0), T::of(TURN5[1].1));
        let (tr2, tr5) = pm(r2, r1);
        let (ti5, ti2) = pm(i2, i1);
        let (tr3, tr4) = pm(r4, r3);
        let (ti4, ti3) = pm(i4, i3);
        ch.set_columns::<T, W>((i - 1, k, 0), r0 + tr2 + tr3, i0 + ti2 + ti3);
        let cr2 = r0 + tr2 * tr11 + tr3 * tr12;
        let ci2 = i0 + ti2 * tr11 + ti3 * tr12;
        let cr3 = r0 + tr2 * tr12 + tr3 * tr11;
        let ci3 = i0 + ti2 * tr12 + ti3 * tr11;
        let cr5 = tr5 * ti11 + tr4 * ti12;
        let cr4 = tr5 * ti12 - tr4 * ti11;
        let ci5 = ti5 * ti11 + ti4 * ti12;
        let ci4 = ti5 * ti12 - ti4 * ti11;
        let (dr4, dr3) = pm(cr3, ci4);
        let (di3, di4) = pm(ci3, cr4);
        let (dr5, dr2) = pm(cr2, ci5);
        let (di2, di5) = pm(ci2, cr5);
        put::<W, V, T>(ch, wa, ido, (i, k, 1), dr2, di2);
        put::<W, V, T>(ch, wa, ido, (i, k, 2), dr3, di3);
        put::<W, V, T>(ch, wa, ido, (i, k, 3), dr4, di4);
        put::<W, V, T>(ch, wa, ido, (i, k, 4), dr5, di5);
    }
}

#[inline(always)]
pub(super) unsafe fn radb5<W: Columns<T, V>, V: Value<T>, T: Real>(
    ido: usize,
    l1: usize,
    cc: &[V],
    ch: &mut [V],
    wa: &[T],
) {
    let (tr11, ti11) = (T::of(TURN5[0].0), T::of(TURN5[0].1));
    let (tr12, ti12) = (T::of(TURN5[1].0), T::of(TURN5[1].1));
    let two = T::of(2.0);
    let (cc, mut ch) = (Source::new(cc, ido, 5), Target::new(ch, ido, l1));
    for k in 0..l1 {
        let (ti5, ti4) = (cc.at(0, 2, k) * two, cc.at(0, 4, k) * two);
        let (tr2, tr3) = (cc.at(ido - 1, 1, k) * two, cc.at(ido - 1, 3, k) * two);
        let c0 = cc.at(0, 0, k);
        ch.set(0, k, 0, c0 + tr2 + tr3);
        let cr2 = c0 + tr2 * tr11 + tr3 * tr12;
        let cr3 = c0 + tr2 * tr12 + tr3 * tr11;
        let ci5 = ti5 * ti11 + ti4 * ti12;
        let ci4 = ti5 * ti12 - ti4 * ti11;
        let (a, b) = pm(cr2, ci5);
        ch.set(0, k, 4, a);
        ch.set(0, k, 1, b);
        let (a, b) = pm(cr3, ci4);
        ch.set(0, k, 3, a);
        ch.set(0, k, 2, b);
    }
    all_columns::<Radb5, W, V, T>(ido, l1, cc, &mut ch, wa);
}

/// Any odd factor `ip > 5`. `roots` holds the `ip`-th roots of unity as `ip` pairs.
#[inline(always)]
pub(super) fn radbg<V: Value<T>, T: Real>(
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
    let two = T::of(2.0);
    assert!(ip >= 5 && cc.len() == ip * idl1 && ch.len() == ip * idl1);
    assert!(roots.len() == 2 * ip);

    for k in 0..l1 {
        ch[ido * k..][..ido].copy_from_slice(&cc[ido * ip * k..][..ido]);
    }
    for j in 1..ipph {
        let (jc, j2) = (ip - j, 2 * j - 1);
        for k in 0..l1 {
            ch[ido * (k + l1 * j)] = cc[ido - 1 + ido * (j2 + ip * k)] * two;
            ch[ido * (k + l1 * jc)] = cc[ido * (j2 + 1 + ip * k)] * two;
        }
    }
    if ido != 1 {
        for j in 1..ipph {
            let (jc, j2) = (ip - j, 2 * j - 1);
            let (low, high) = ch.split_at_mut(idl1 * jc);
            for k in 0..l1 {
                let (b, a) = cc[ido * (j2 + ip * k)..][..2 * ido].split_at(ido);
                let plus = &mut low[ido * (k + l1 * j)..][..ido];
                let minus = &mut high[ido * k..][..ido];
                for m in 0..(ido - 1) / 2 {
                    let i = 2 * m + 1;
                    let ic = ido - 2 - i;
                    (plus[i], minus[i]) = pm(a[i], b[ic]);
                    (minus[i + 1], plus[i + 1]) = pm(a[i + 1], b[ic + 1]);
                }
            }
        }
    }

    combine(ip, idl1, ch, cc, roots);
    {
        let (sum, terms) = ch.split_at_mut(idl1);
        for j in 1..ipph {
            let term = &terms[idl1 * (j - 1)..][..idl1];
            for ik in 0..idl1 {
                sum[ik] = sum[ik] + term[ik];
            }
        }
    }
    for j in 1..ipph {
        let (cj, cjc) = (idl1 * j, idl1 * (ip - j));
        for k in 0..l1 {
            (ch[cjc + ido * k], ch[cj + ido * k]) = pm(cc[cj + ido * k], cc[cjc + ido * k]);
        }
    }
    if ido == 1 {
        return;
    }
    for j in 1..ipph {
        let jc = ip - j;
        let (low, high) = ch.split_at_mut(idl1 * jc);
        for k in 0..l1 {
            let a = &cc[ido * (k + l1 * j)..][..ido];
            let b = &cc[ido * (k + l1 * jc)..][..ido];
            let (x, y) = (&mut low[ido * (k + l1 * j)..][..ido], &mut high[ido * k..][..ido]);
            for m in 0..(ido - 1) / 2 {
                let i = 2 * m + 1;
                (y[i], x[i]) = pm(a[i], b[i + 1]);
                (x[i + 1], y[i + 1]) = pm(a[i + 1], b[i]);
            }
        }
    }
    for j in 1..ip {
        let w = &wa[(j - 1) * (ido - 1)..][..ido - 1];
        for k in 0..l1 {
            let x = &mut ch[ido * (k + l1 * j)..][..ido];
            for m in 0..(ido - 1) / 2 {
                let i = 2 * m + 1;
                let (t1, t2) = (x[i], x[i + 1]);
                x[i] = t1 * w[i - 1] - t2 * w[i];
                x[i + 1] = t2 * w[i - 1] + t1 * w[i];
            }
        }
    }
}
