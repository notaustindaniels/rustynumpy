//! Binomial and multinomial variates (`distributions.c`, `legacy-distributions.c`).

use super::special::{min, to_i64};
use crate::BitSource;

/// Constants for one `(n, p)` pair, kept between draws: NumPy's `binomial_t`.
///
/// Reuse one value for a whole array of draws. Any sequence of parameters is fine: the
/// constants are recomputed when `n`, `p` or the family of functions (`Generator` or
/// [`legacy`](super::legacy)) changes.
#[derive(Clone, Debug, Default)]
pub struct Binomial {
    n: i64,
    p: f64,
    legacy: bool,
    setup: Setup,
}

#[derive(Clone, Copy, Debug, Default)]
enum Setup {
    #[default]
    Empty,
    Inversion(Inversion),
    Btpe(Btpe),
}

#[derive(Clone, Copy, Debug)]
struct Inversion {
    q: f64,
    /// `q**n`, the probability of 0.
    qn: f64,
    bound: i64,
}

#[derive(Clone, Copy, Debug)]
struct Btpe {
    r: f64,
    q: f64,
    m: i64,
    xm: f64,
    xl: f64,
    xr: f64,
    c: f64,
    laml: f64,
    lamr: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
}

impl Binomial {
    /// Nothing cached yet.
    pub fn new() -> Self {
        Self::default()
    }

    fn matches(&self, n: i64, p: f64, legacy: bool) -> bool {
        self.n == n && self.p == p && self.legacy == legacy
    }

    fn inversion(&mut self, n: i64, p: f64, legacy: bool) -> &Inversion {
        if !(matches!(self.setup, Setup::Inversion(_)) && self.matches(n, p, legacy)) {
            let setup = Setup::Inversion(Inversion::new(n, p, legacy));
            *self = Binomial { n, p, legacy, setup };
        }
        let Setup::Inversion(setup) = &self.setup else { unreachable!() };
        setup
    }

    fn btpe(&mut self, n: i64, p: f64, legacy: bool) -> &Btpe {
        if !(matches!(self.setup, Setup::Btpe(_)) && self.matches(n, p, legacy)) {
            *self = Binomial { n, p, legacy, setup: Setup::Btpe(Btpe::new(n, p)) };
        }
        let Setup::Btpe(setup) = &self.setup else { unreachable!() };
        setup
    }
}

/// Number of successes in `n` trials of probability `p`.
pub fn binomial<B: BitSource + ?Sized>(bits: &mut B, p: f64, n: i64, cache: &mut Binomial) -> i64 {
    if n == 0 || p == 0.0 {
        return 0;
    }
    draw::<false, B>(bits, p, n, cache)
}

/// Chooses the algorithm. `LEGACY` keeps NumPy 1.16's less accurate formulas.
pub(super) fn draw<const LEGACY: bool, B: BitSource + ?Sized>(
    bits: &mut B,
    p: f64,
    n: i64,
    cache: &mut Binomial,
) -> i64 {
    let mut small = |p: f64| {
        if p * n as f64 <= 30.0 {
            cache.inversion(n, p, LEGACY).draw(bits, n, p)
        } else {
            cache.btpe(n, p, LEGACY).draw::<LEGACY, B>(bits, n, p)
        }
    };
    if p <= 0.5 { small(p) } else { n.wrapping_sub(small(1.0 - p)) }
}

impl Inversion {
    fn new(n: i64, p: f64, legacy: bool) -> Self {
        let q = 1.0 - p;
        let log_q = if legacy { q.ln() } else { (-p).ln_1p() };
        let np = n as f64 * p;
        Inversion {
            q,
            qn: (n as f64 * log_q).exp(),
            bound: to_i64(min(n as f64, np + 10.0 * (np * q + 1.0).sqrt())),
        }
    }

    fn draw<B: BitSource + ?Sized>(&self, bits: &mut B, n: i64, p: f64) -> i64 {
        let mut x = 0i64;
        let mut px = self.qn;
        let mut u = bits.next_double();
        while u > px {
            x += 1;
            if x > self.bound {
                x = 0;
                px = self.qn;
                u = bits.next_double();
            } else {
                u -= px;
                px = (n.wrapping_sub(x).wrapping_add(1) as f64 * p * px) / (x as f64 * self.q);
            }
        }
        x
    }
}

impl Btpe {
    fn new(n: i64, p: f64) -> Self {
        let nf = n as f64;
        let r = min(p, 1.0 - p);
        let q = 1.0 - r;
        let fm = nf * r + r;
        let m = to_i64(fm.floor());
        let p1 = (2.195 * (nf * r * q).sqrt() - 4.6 * q).floor() + 0.5;
        let xm = m as f64 + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + m as f64);
        let a = (fm - xl) / (fm - xl * r);
        let laml = a * (1.0 + a / 2.0);
        let a = (xr - fm) / (xr * q);
        let lamr = a * (1.0 + a / 2.0);
        let p2 = p1 * (1.0 + 2.0 * c);
        let p3 = p2 + c / laml;
        let p4 = p3 + c / lamr;
        Btpe { r, q, m, xm, xl, xr, c, laml, lamr, p1, p2, p3, p4 }
    }

    /// Algorithm BTPE of Kachitvichyanukul and Schmeiser (1988): rejection from
    /// triangle, parallelogram and two exponential tails.
    fn draw<const LEGACY: bool, B: BitSource + ?Sized>(&self, bits: &mut B, n: i64, p: f64) -> i64 {
        let &Btpe { xm, xl, xr, c, laml, lamr, p1, p2, p3, p4, .. } = self;
        let y = loop {
            let u = bits.next_double() * p4;
            let mut v = bits.next_double();
            let y;
            if u > p1 {
                if u > p2 {
                    if u > p3 {
                        y = to_i64((xr - v.ln() / lamr).floor());
                        if y > n || v == 0.0 {
                            continue;
                        }
                        v = v * (u - p3) * lamr;
                    } else {
                        y = to_i64((xl + v.ln() / laml).floor());
                        if y < 0 || v == 0.0 {
                            continue;
                        }
                        v = v * (u - p2) * laml;
                    }
                } else {
                    let x = xl + (u - p1) / c;
                    v = v * c + 1.0 - (self.m as f64 - x + 0.5).abs() / p1;
                    if v > 1.0 {
                        continue;
                    }
                    y = to_i64(x.floor());
                }
                if self.reject::<LEGACY>(n, y, v) {
                    continue;
                }
                break y;
            } else {
                break to_i64((xm - p1 * v + u).floor());
            }
        };
        if p > 0.5 { n.wrapping_sub(y) } else { y }
    }

    /// Whether `v` exceeds the ratio of the probabilities of `y` and of the mode.
    fn reject<const LEGACY: bool>(&self, n: i64, y: i64, v: f64) -> bool {
        let &Btpe { r, q, m, xm, .. } = self;
        let nrq = n as f64 * r * q;
        let k = y.wrapping_sub(m).wrapping_abs();
        let kf = k as f64;
        if !(k > 20 && kf < nrq / 2.0 - 1.0) {
            // Few steps: multiply the recurrence out.
            let s = r / q;
            let a = s * n.wrapping_add(1) as f64;
            let mut ratio = 1.0;
            if m < y {
                for i in m + 1..=y {
                    ratio *= a / i as f64 - s;
                }
            } else if m > y {
                for i in y + 1..=m {
                    ratio /= a / i as f64 - s;
                }
            }
            return v > ratio;
        }
        // Squeeze.
        let rho = (kf / nrq) * ((kf * (kf / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5);
        let t = k.wrapping_neg().wrapping_mul(k) as f64 / (2.0 * nrq);
        let log_v = v.ln();
        if log_v < t - rho {
            return false;
        }
        if log_v > t + rho {
            return true;
        }
        // Stirling's formula.
        let (nf, mf, yf) = (n as f64, m as f64, y as f64);
        let x1 = yf + 1.0;
        let f1 = mf + 1.0;
        let z = nf + 1.0 - mf;
        let w = nf - yf + 1.0;
        let correction = |x: f64| {
            // NumPy 1.16 had two digits of the constant swapped.
            let first = if LEGACY { 13680.0 } else { 13860.0 };
            let x2 = x * x;
            (first - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2) / x / 166320.0
        };
        let base = xm * (f1 / x1).ln()
            + (n.wrapping_sub(m) as f64 + 0.5) * (z / w).ln()
            + y.wrapping_sub(m) as f64 * (w * r / (x1 * q)).ln()
            + correction(f1)
            + correction(z);
        // It also added the last two terms, as the 1988 paper does by mistake.
        let limit = if LEGACY {
            base + correction(x1) + correction(w)
        } else {
            base - correction(x1) - correction(w)
        };
        log_v > limit
    }
}

/// One multinomial variate: `n` trials with outcome probabilities `pvals`, whose last
/// entry is taken to be whatever is missing to 1. `out` receives the counts.
///
/// # Panics
/// If `out` and `pvals` differ in length.
pub fn multinomial<B: BitSource + ?Sized>(
    bits: &mut B,
    n: i64,
    out: &mut [i64],
    pvals: &[f64],
    cache: &mut Binomial,
) {
    multinomial_with(n, out, pvals, |p, n| binomial(bits, p, n, cache));
}

pub(super) fn multinomial_with(
    n: i64,
    out: &mut [i64],
    pvals: &[f64],
    mut binomial: impl FnMut(f64, i64) -> i64,
) {
    assert_eq!(out.len(), pvals.len(), "one count per probability");
    out.fill(0);
    let Some((last, counts)) = out.split_last_mut() else { return };
    let mut remaining_p = 1.0;
    let mut remaining_n = n;
    for (count, &p) in counts.iter_mut().zip(pvals) {
        *count = binomial(p / remaining_p, remaining_n);
        remaining_n = remaining_n.wrapping_sub(*count);
        if remaining_n <= 0 {
            return;
        }
        remaining_p -= p;
    }
    if remaining_n > 0 {
        *last = remaining_n;
    }
}
