//! Complex butterflies with a fixed radix: `pass2`, `pass3`, `pass4`, `pass5`, `pass7`,
//! `pass8` and `pass11` of `fft/pocketfft/pocketfft_hdronly.h`.
//!
//! A butterfly is a short transform of `IP` values. [`pass`] applies one to every column
//! of the data and multiplies the results by the twiddle factors.

use super::cube::{Source, Target, factors};
use super::num::{Cmplx, Columns, Real, Value, parts, parts_mut, pm};

/// A transform of `IP` complex values. These are types with an inlined method rather than
/// closures because closures would not be compiled for the instruction set of their caller.
pub(super) trait Butterfly<const FWD: bool, const IP: usize> {
    fn apply<V: Value<T>, T: Real>(c: [Cmplx<V>; IP]) -> [Cmplx<V>; IP];
}

/// Columns `i..` of block `k`, at most `ido - i`.
///
/// # Safety
/// As for [`pass`]; the columns must be inside of it.
#[inline(always)]
unsafe fn columns<
    const FWD: bool,
    const IP: usize,
    B: Butterfly<FWD, IP>,
    W: Columns<T, V>,
    V: Value<T>,
    T: Real,
>(
    ido: usize,
    cc: Source<'_, V>,
    ch: &mut Target<'_, V>,
    wa: &[T],
    (i, k): (usize, usize),
) {
    // The arrays hold parts, twice as many as complex numbers.
    let zero = W::from_lanes(|_| T::ZERO);
    let mut c = [Cmplx::new(zero, zero); IP];
    for b in 0..IP {
        let (re, im) = cc.columns::<T, W>((2 * i, b, k));
        c[b] = Cmplx::new(re, im);
    }
    let out = B::apply(c);
    ch.set_columns::<T, W>((2 * i, k, 0), out[0].r, out[0].i);
    for b in 1..IP {
        let w = factors::<T, V, W>(wa, 2 * (i - 1 + (b - 1) * (ido - 1)));
        let v = out[b].twiddle_columns::<FWD, T, V>(w);
        ch.set_columns::<T, W>((2 * i, k, b), v.r, v.i);
    }
}

/// One factor of a transform: `l1` blocks of `ido` columns.
///
/// # Safety
/// `cc` and `ch` must have `ido * IP * l1` elements, `wa` at least `(IP - 1) * (ido - 1)`,
/// and `ido` must not be 0.
#[inline(always)]
pub(super) unsafe fn pass<
    const FWD: bool,
    const IP: usize,
    B: Butterfly<FWD, IP>,
    W: Columns<T, V>,
    V: Value<T>,
    T: Real,
>(
    ido: usize,
    l1: usize,
    cc: &[Cmplx<V>],
    ch: &mut [Cmplx<V>],
    wa: &[Cmplx<T>],
) {
    debug_assert!(cc.len() == ido * IP * l1 && ch.len() == cc.len());
    // The first column has no twiddle factors.
    for k in 0..l1 {
        let mut c = [cc[0]; IP];
        for b in 0..IP {
            c[b] = *cc.get_unchecked(ido * (b + IP * k));
        }
        let out = B::apply(c);
        for b in 0..IP {
            *ch.get_unchecked_mut(ido * (k + l1 * b)) = out[b];
        }
    }
    let cc = Source::new(parts(cc), 2 * ido, IP);
    let mut ch = Target::new(parts_mut(ch), 2 * ido, l1);
    let wa = parts(wa);
    for k in 0..l1 {
        let mut i = 1;
        while i + W::COUNT <= ido {
            columns::<FWD, IP, B, W, V, T>(ido, cc, &mut ch, wa, (i, k));
            i += W::COUNT;
        }
        while i < ido {
            columns::<FWD, IP, B, V, V, T>(ido, cc, &mut ch, wa, (i, k));
            i += 1;
        }
    }
}

pub(super) struct Radix2;

impl<const FWD: bool> Butterfly<FWD, 2> for Radix2 {
    #[inline(always)]
    fn apply<V: Value<T>, T: Real>(c: [Cmplx<V>; 2]) -> [Cmplx<V>; 2] {
        [c[0] + c[1], c[0] - c[1]]
    }
}

pub(super) struct Radix4;

impl<const FWD: bool> Butterfly<FWD, 4> for Radix4 {
    #[inline(always)]
    fn apply<V: Value<T>, T: Real>(c: [Cmplx<V>; 4]) -> [Cmplx<V>; 4] {
        let (t2, t1) = pm(c[0], c[2]);
        let (t3, t4) = pm(c[1], c[3]);
        let t4 = t4.rot90::<FWD>();
        [t2 + t3, t1 + t4, t2 - t3, t1 - t4]
    }
}

/// Eighth of a turn (`ROTX45`).
#[inline(always)]
fn rot45<const FWD: bool, V: Value<T>, T: Real>(a: Cmplx<V>) -> Cmplx<V> {
    let hsqt2 = T::of(std::f64::consts::FRAC_1_SQRT_2);
    if FWD {
        Cmplx::new((a.r + a.i) * hsqt2, (a.i - a.r) * hsqt2)
    } else {
        Cmplx::new((a.r - a.i) * hsqt2, (a.i + a.r) * hsqt2)
    }
}

/// Three eighths of a turn (`ROTX135`).
#[inline(always)]
fn rot135<const FWD: bool, V: Value<T>, T: Real>(a: Cmplx<V>) -> Cmplx<V> {
    let hsqt2 = T::of(std::f64::consts::FRAC_1_SQRT_2);
    if FWD {
        Cmplx::new((a.i - a.r) * hsqt2, (-a.r - a.i) * hsqt2)
    } else {
        Cmplx::new((-a.r - a.i) * hsqt2, (a.r - a.i) * hsqt2)
    }
}

pub(super) struct Radix8;

impl<const FWD: bool> Butterfly<FWD, 8> for Radix8 {
    #[inline(always)]
    fn apply<V: Value<T>, T: Real>(c: [Cmplx<V>; 8]) -> [Cmplx<V>; 8] {
        let (a1, a5) = pm(c[1], c[5]);
        let (a3, a7) = pm(c[3], c[7]);
        let (a1, a3) = pm(a1, a3);
        let a3 = a3.rot90::<FWD>();
        let (a5, a7) = pm(a5, a7.rot90::<FWD>());
        let (a5, a7) = (rot45::<FWD, V, T>(a5), rot135::<FWD, V, T>(a7));
        let (a0, a4) = pm(c[0], c[4]);
        let (a2, a6) = pm(c[2], c[6]);
        let (a0, a2) = pm(a0, a2);
        let (a4, a6) = pm(a4, a6.rot90::<FWD>());
        [a0 + a1, a4 + a5, a2 + a3, a6 + a7, a0 - a1, a4 - a5, a2 - a3, a6 - a7]
    }
}

/// `(cos, sin)` of `2 pi j / 3` for `j = 1`.
pub(super) const TURN3: [(f64, f64); 1] = [(-0.5, 0.8660254037844386467637231707529362)];
/// `(cos, sin)` of `2 pi j / 5` for `j = 1, 2`.
pub(super) const TURN5: [(f64, f64); 2] = [
    (0.3090169943749474241022934171828191, 0.9510565162951535721164393333793821),
    (-0.8090169943749474241022934171828191, 0.5877852522924731291687059546390728),
];
/// `(cos, sin)` of `2 pi j / 7` for `j = 1, 2, 3`.
const TURN7: [(f64, f64); 3] = [
    (0.6234898018587335305250048840042398, 0.7818314824680298087084445266740578),
    (-0.2225209339563144042889025644967948, 0.9749279121818236070181316829939312),
    (-0.9009688679024191262361023195074451, 0.433883739117558120475768332848359),
];
/// `(cos, sin)` of `2 pi j / 11` for `j = 1, .., 5`.
const TURN11: [(f64, f64); 5] = [
    (0.8412535328311811688618116489193677, 0.5406408174555975821076359543186917),
    (0.4154150130018864255292741492296232, 0.9096319953545183714117153830790285),
    (-0.1423148382732851404437926686163697, 0.9898214418809327323760920377767188),
    (-0.6548607339452850640569250724662936, 0.7557495743542582837740358439723444),
    (-0.9594929736144973898903680570663277, 0.2817325568414296977114179153466169),
];

/// Cosine and signed sine of `step` steps of `2 pi / ip`; the sine has the sign of the
/// exponent of the transform.
#[inline(always)]
fn turn<const FWD: bool, T: Real>(turns: &[(f64, f64)], ip: usize, step: usize) -> (T, T) {
    let step = step % ip;
    // Angles above half a turn are mirrored.
    let mirrored = 2 * step > ip;
    let (cos, sin) = turns[if mirrored { ip - step } else { step } - 1];
    (T::of(cos), T::of(if mirrored == FWD { sin } else { -sin }))
}

/// Butterfly for an odd prime `IP = 2 * H + 1` with the constants `turns`.
#[inline(always)]
fn radix_odd<const FWD: bool, const IP: usize, const H: usize, V: Value<T>, T: Real>(
    c: [Cmplx<V>; IP],
    turns: &[(f64, f64); H],
) -> [Cmplx<V>; IP] {
    // Sums and differences of the inputs j and IP - j.
    let mut sum = [c[0]; H];
    let mut diff = [c[0]; H];
    let mut out = [c[0]; IP];
    for j in 0..H {
        (sum[j], diff[j]) = pm(c[j + 1], c[IP - 1 - j]);
        out[0] = out[0] + sum[j];
    }
    for u in 1..=H {
        let (cos, sin) = turn::<FWD, T>(turns, IP, u);
        let mut a = c[0] + sum[0].scale(cos);
        let mut b = Cmplx::new(diff[0].i * sin, diff[0].r * sin);
        for j in 2..=H {
            let (cos, sin) = turn::<FWD, T>(turns, IP, u * j);
            a = a + sum[j - 1].scale(cos);
            b = b + Cmplx::new(diff[j - 1].i * sin, diff[j - 1].r * sin);
        }
        let b = Cmplx::new(-b.r, b.i);
        (out[u], out[IP - u]) = pm(a, b);
    }
    out
}

macro_rules! odd_butterfly {
    ($($name:ident, $ip:literal, $turns:ident);*) => {$(
        pub(super) struct $name;

        impl<const FWD: bool> Butterfly<FWD, $ip> for $name {
            #[inline(always)]
            fn apply<V: Value<T>, T: Real>(c: [Cmplx<V>; $ip]) -> [Cmplx<V>; $ip] {
                radix_odd::<FWD, $ip, { $ip / 2 }, V, T>(c, &$turns)
            }
        }
    )*};
}
odd_butterfly!(Radix3, 3, TURN3; Radix5, 5, TURN5; Radix7, 7, TURN7; Radix11, 11, TURN11);
