//! Cost model of the planner: `util` of `fft/pocketfft/pocketfft_hdronly.h`.

/// Call `f` with every odd prime factor of `n` (with multiplicity) in ascending order, after
/// `twos` was called once per factor of two.
fn factors(mut n: usize, mut f: impl FnMut(usize)) {
    if n == 0 {
        return;
    }
    while n & 1 == 0 {
        f(2);
        n >>= 1;
    }
    let mut x = 3;
    while x <= n / x {
        while n.is_multiple_of(x) {
            f(x);
            n /= x;
        }
        x += 2;
    }
    if n > 1 {
        f(n);
    }
}

/// Largest prime factor of `n`; 1 for 0 and 1.
pub fn largest_prime_factor(n: usize) -> usize {
    let mut largest = 1;
    factors(n, |f| largest = f);
    largest
}

/// Rough operation count of a transform of length `n`.
pub fn cost_guess(n: usize) -> f64 {
    // Factors without a dedicated butterfly are more expensive.
    const PENALTY: f64 = 1.1;
    let mut result = 0.0;
    factors(n, |f| result += if f <= 5 { f as f64 } else { PENALTY * f as f64 });
    result * n as f64
}

/// Smallest `x >= n` of the form `start * 2^a * 3^b`, or `best` if that is smaller.
fn best_with_2_3(start: usize, n: usize, mut best: usize) -> usize {
    let mut x = start;
    while x < n {
        x *= 2;
    }
    loop {
        if x < n {
            x *= 3;
        } else if x > n {
            best = best.min(x);
            if x & 1 == 1 {
                return best;
            }
            x >>= 1;
        } else {
            return n;
        }
    }
}

/// Largest argument for which the searches below cannot overflow.
const MAX_GOOD_SIZE: usize = usize::MAX / 22;

/// Smallest product of powers of 2, 3, 5, 7 and 11 that is at least `n`.
///
/// Panics if `n` exceeds `usize::MAX / 22`.
pub fn good_size_cmplx(n: usize) -> usize {
    assert!(n <= MAX_GOOD_SIZE, "length is too large");
    if n <= 12 {
        return n;
    }
    let mut best = 2 * n;
    let mut f11 = 1;
    while f11 < best {
        let mut f117 = f11;
        while f117 < best {
            let mut f1175 = f117;
            while f1175 < best {
                best = best_with_2_3(f1175, n, best);
                if best == n {
                    return n;
                }
                f1175 *= 5;
            }
            f117 *= 7;
        }
        f11 *= 11;
    }
    best
}

/// Smallest product of powers of 2, 3 and 5 that is at least `n`.
///
/// Panics if `n` exceeds `usize::MAX / 22`.
pub fn good_size_real(n: usize) -> usize {
    assert!(n <= MAX_GOOD_SIZE, "length is too large");
    if n <= 6 {
        return n;
    }
    let mut best = 2 * n;
    let mut f5 = 1;
    while f5 < best {
        best = best_with_2_3(f5, n, best);
        if best == n {
            return n;
        }
        f5 *= 5;
    }
    best
}
