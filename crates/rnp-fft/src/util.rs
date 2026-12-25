//! Transform length arithmetic: factorisation, cost model and convenient sizes.
//!
//! Ported from `struct util` in `numpy/fft/pocketfft/pocketfft_hdronly.h`.

/// `x * x <= n` without overflow.
#[inline]
fn square_le(x: usize, n: usize) -> bool {
    x.checked_mul(x).is_some_and(|sq| sq <= n)
}

/// Largest prime factor of `n`, or 1 if `n <= 1`.
pub fn largest_prime_factor(mut n: usize) -> usize {
    let mut res = 1;
    if n == 0 {
        return res;
    }
    while n & 1 == 0 {
        res = 2;
        n >>= 1;
    }
    let mut x = 3;
    while square_le(x, n) {
        while n.is_multiple_of(x) {
            res = x;
            n /= x;
        }
        x += 2;
    }
    if n > 1 { n } else { res }
}

/// Rough cost of a transform of length `n`, used to choose between a direct
/// transform and Bluestein's algorithm.
pub fn cost_guess(mut n: usize) -> f64 {
    /// Penalty for factors without a hard-coded pass.
    const LFP: f64 = 1.1;
    let ni = n;
    if n == 0 {
        return 0.0;
    }
    let mut result = 0.0;
    while n & 1 == 0 {
        result += 2.0;
        n >>= 1;
    }
    let penalised = |x: usize| if x <= 5 { x as f64 } else { LFP * x as f64 };
    let mut x = 3;
    while square_le(x, n) {
        while n.is_multiple_of(x) {
            result += penalised(x);
            n /= x;
        }
        x += 2;
    }
    if n > 1 {
        result += penalised(n);
    }
    result * ni as f64
}

/// Powers of `base` times `start` that are below `limit()`. The limit may
/// shrink while the caller iterates, exactly like the C++ loop condition.
macro_rules! for_powers {
    ($x:ident = $start:expr; $x2:ident < $limit:expr; $base:literal; $body:block) => {
        let mut $x: usize = $start;
        while $x < $limit {
            $body
            match $x.checked_mul($base) {
                Some(next) => $x = next,
                None => break,
            }
        }
    };
}

/// Improves `bestfac` with the smallest `f * 2^a * 3^b >= n`. Returns true if
/// `n` itself has that form.
#[inline]
fn refine_good_size(f: usize, n: usize, bestfac: &mut usize) -> bool {
    let mut x = f;
    while x < n {
        x *= 2;
    }
    loop {
        if x < n {
            x *= 3;
        } else if x > n {
            if x < *bestfac {
                *bestfac = x;
            }
            if x & 1 == 1 {
                return false;
            }
            x >>= 1;
        } else {
            return true;
        }
    }
}

/// Smallest product of the primes 2, 3, 5, 7 and 11 that is at least `n`.
///
/// `n` must be at most `usize::MAX / 8`, far above any allocatable length.
pub fn good_size_cmplx(n: usize) -> usize {
    if n <= 12 {
        return n;
    }
    let mut bestfac = 2 * n;
    for_powers!(f11 = 1; f11 < bestfac; 11; {
        for_powers!(f117 = f11; f117 < bestfac; 7; {
            for_powers!(f1175 = f117; f1175 < bestfac; 5; {
                if refine_good_size(f1175, n, &mut bestfac) {
                    return n;
                }
            });
        });
    });
    bestfac
}

/// Smallest product of the primes 2, 3 and 5 that is at least `n`.
///
/// `n` must be at most `usize::MAX / 8`, far above any allocatable length.
pub fn good_size_real(n: usize) -> usize {
    if n <= 6 {
        return n;
    }
    let mut bestfac = 2 * n;
    for_powers!(f5 = 1; f5 < bestfac; 5; {
        if refine_good_size(f5, n, &mut bestfac) {
            return n;
        }
    });
    bestfac
}

/// Raises `bestfound` to the largest `f * 2^a * 3^b <= n`.
#[inline]
fn refine_prev_good_size(f: usize, n: usize, bestfound: &mut usize) {
    let mut x = f;
    while x <= n / 2 {
        x *= 2;
    }
    *bestfound = (*bestfound).max(x);
    loop {
        if x <= n / 3 {
            x *= 3;
        } else if x.is_multiple_of(2) {
            x /= 2;
        } else {
            return;
        }
        *bestfound = (*bestfound).max(x);
    }
}

/// Largest product of the primes 2, 3, 5, 7 and 11 that is at most `n`.
pub fn prev_good_size_cmplx(n: usize) -> usize {
    if n <= 12 {
        return n;
    }
    let mut bestfound = 1;
    let end = n.saturating_add(1);
    for_powers!(f11 = 1; f11 < end; 11; {
        for_powers!(f117 = f11; f117 < end; 7; {
            for_powers!(f1175 = f117; f1175 < end; 5; {
                refine_prev_good_size(f1175, n, &mut bestfound);
            });
        });
    });
    bestfound
}

/// Largest product of the primes 2, 3 and 5 that is at most `n`.
pub fn prev_good_size_real(n: usize) -> usize {
    if n <= 6 {
        return n;
    }
    let mut bestfound = 1;
    let end = n.saturating_add(1);
    for_powers!(f5 = 1; f5 < end; 5; {
        refine_prev_good_size(f5, n, &mut bestfound);
    });
    bestfound
}
