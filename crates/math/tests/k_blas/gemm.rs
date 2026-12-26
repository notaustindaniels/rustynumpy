//! The general matrix product.

use rustynumpy_math::blas::cpu::{self, Level};
use rustynumpy_math::blas::{BlasScalar, RealScalar, Trans, gemm};
use rustynumpy_math::c128;

use crate::support::*;

/// `gemm` on stored operands.
unsafe fn call<T: BlasScalar>(
    level: Level,
    alpha: T,
    a: &Stored<T>,
    conj_a: bool,
    b: &Stored<T>,
    conj_b: bool,
    beta: T,
    c: &mut Stored<T>,
) {
    let (m, n, k) = (c.rows, c.cols, a.cols);
    assert_eq!((a.rows, b.rows, b.cols), (m, k, n));
    let (rsc, csc) = (c.rs, c.cs);
    cpu::with_level(level, || {
        gemm(
            m,
            n,
            k,
            alpha,
            a.ptr(),
            a.rs,
            a.cs,
            conj_a,
            b.ptr(),
            b.rs,
            b.cs,
            conj_b,
            beta,
            c.ptr_mut(),
            rsc,
            csc,
        )
    });
}

/// One product of integer matrices with random layouts and options, compared
/// with the definition at every level.
fn check_shape<T: BlasScalar>(m: usize, n: usize, k: usize, rng: &mut Rng) {
    let a = Grid::<T>::ints(m, k, rng);
    let b = Grid::<T>::ints(k, n, rng);
    let (conj_a, conj_b) = (rng.below(2) == 1, rng.below(2) == 1);
    let factors = [T::ZERO, T::ONE, -T::ONE, rng.int(), T::ONE];
    let (alpha, beta) = (rng.pick(&factors[1..]), rng.pick(&factors));
    // A zero beta must hide what is in C.
    let c = if beta == T::ZERO { Grid::nan(m, n) } else { Grid::ints(m, n, rng) };
    let conj = |yes| if yes { Trans::Conj } else { Trans::No };
    let want = a.op(conj(conj_a)).times(&b.op(conj(conj_b))).combine(alpha, beta, &c);
    let layouts = [rng.pick(&LAYOUTS), rng.pick(&LAYOUTS), rng.pick(&LAYOUTS)];
    let (sa, sb) = (Stored::new(&a, layouts[0]), Stored::new(&b, layouts[1]));
    for level in levels() {
        let mut sc = Stored::new(&c, layouts[2]);
        unsafe { call(level, alpha, &sa, conj_a, &sb, conj_b, beta, &mut sc) };
        assert_same(&sc.load(), &want, || {
            format!(
                "{level:?}, {m}x{n}x{k}, {layouts:?}, conj {conj_a} {conj_b}, alpha {alpha:?}, \
                 beta {beta:?}"
            )
        });
    }
}

#[test]
fn shapes_around_the_micro_kernels() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(1);
        let rows = [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 50];
        for m in rows {
            for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 17] {
                for k in [1, 2, 5] {
                    check_shape::<T>(m, n, k, &mut rng);
                }
            }
        }
        // C with contiguous rows swaps the roles of m and n.
        for n in rows {
            check_shape::<T>(7, n, 3, &mut rng);
            check_shape::<T>(9, n, 4, &mut rng);
        }
    }
    for_each_type!(run);
}

#[test]
fn every_combination_of_layouts() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(2);
        for (m, n, k) in [(19, 9, 6), (5, 26, 3)] {
            let (a, b) = (Grid::<T>::ints(m, k, &mut rng), Grid::<T>::ints(k, n, &mut rng));
            let c = Grid::<T>::ints(m, n, &mut rng);
            let (alpha, beta) = (T::from_f64(2.0), T::from_f64(-3.0));
            let want = a.times(&b).combine(alpha, beta, &c);
            for la in LAYOUTS {
                for lb in LAYOUTS {
                    let (sa, sb) = (Stored::new(&a, la), Stored::new(&b, lb));
                    for lc in LAYOUTS {
                        let level = rng.pick(&levels());
                        let mut sc = Stored::new(&c, lc);
                        unsafe { call(level, alpha, &sa, false, &sb, false, beta, &mut sc) };
                        assert_same(&sc.load(), &want, || {
                            format!("{level:?} {la:?} {lb:?} {lc:?}")
                        });
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

#[test]
fn every_combination_of_factors_and_conjugations() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(3);
        let (m, n, k) = (18, 7, 5);
        let (a, b) = (Grid::<T>::ints(m, k, &mut rng), Grid::<T>::ints(k, n, &mut rng));
        let c = Grid::<T>::ints(m, n, &mut rng);
        let factors = [T::ZERO, T::ONE, -T::ONE, T::from_parts_f64(3.0, -2.0)];
        for level in levels() {
            for alpha in factors {
                for beta in factors {
                    for flags in 0..4 {
                        let (conj_a, conj_b) = (flags & 1 != 0, flags & 2 != 0);
                        let conj = |yes| if yes { Trans::Conj } else { Trans::No };
                        let product = a.op(conj(conj_a)).times(&b.op(conj(conj_b)));
                        let want = product.combine(alpha, beta, &c);
                        for layout in [Layout::Columns(1), Layout::Rows(2), Layout::Scattered] {
                            let (sa, sb) = (Stored::new(&a, layout), Stored::new(&b, layout));
                            let mut sc = Stored::new(&c, layout);
                            unsafe { call(level, alpha, &sa, conj_a, &sb, conj_b, beta, &mut sc) };
                            assert_same(&sc.load(), &want, || {
                                format!("{level:?} {alpha:?} {beta:?} {conj_a} {conj_b} {layout:?}")
                            });
                        }
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

trait FromParts: BlasScalar {
    fn from_parts_f64(re: f64, im: f64) -> Self {
        Self::from_parts(Self::Real::from_f64_real(re), Self::Real::from_f64_real(im))
    }
}
impl<T: BlasScalar> FromParts for T {}

#[test]
fn shapes_around_the_cache_blocks() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(4);
        // Inner products are summed in blocks of 256, 384 or 512.
        for k in [255, 256, 257, 383, 384, 385, 511, 512, 513, 800] {
            check_shape::<T>(9, 7, k, &mut rng);
            check_shape::<T>(26, 3, k, &mut rng);
        }
        // Blocks of A are 512 KiB: 128 rows for c128 up to 256 for f32 ...
        for m in [127, 128, 129, 143, 145, 167, 168, 169, 255, 257] {
            check_shape::<T>(m, 5, 390, &mut rng);
        }
        // ... and more of them if k is small.
        check_shape::<T>(6000, 3, 7, &mut rng);
        check_shape::<T>(3, 6000, 7, &mut rng);
        // B is blocked into 8 MiB: 2048 to 4096 columns.
        for n in [2047, 2049, 2736, 2737, 4095, 4097] {
            check_shape::<T>(5, n, 2, &mut rng);
        }
        for (m, n, k) in [(64, 64, 64), (65, 63, 66), (100, 101, 99), (200, 30, 70), (30, 200, 70)]
        {
            check_shape::<T>(m, n, k, &mut rng);
        }
    }
    for_each_type!(run);
}

#[test]
fn random_shapes() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(5);
        for _ in 0..400 {
            let (m, n, k) = (1 + rng.below(40), 1 + rng.below(30), 1 + rng.below(20));
            check_shape::<T>(m, n, k, &mut rng);
        }
    }
    for_each_type!(run);
}

#[test]
fn zero_strides_repeat_a_row_or_column() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(6);
        let (m, n, k) = (21, 10, 6);
        let line_a = Grid::<T>::ints(k, 1, &mut rng);
        let line_b = Grid::<T>::ints(k, 1, &mut rng);
        let single = Grid::<T>::ints(1, 1, &mut rng);
        let c = Grid::<T>::ints(m, n, &mut rng);
        // (matrix, first element, row stride, column stride)
        let a_cases = [
            (Grid::new(m, k, |_, l| line_a.at(l, 0)), &line_a, 0, 1),
            (
                Grid::new(m, k, |i, _| line_b.at(i % k, 0)).map(|_, _, _| single.at(0, 0)),
                &single,
                0,
                0,
            ),
        ];
        let b_cases = [
            (Grid::new(k, n, |l, _| line_b.at(l, 0)), &line_b, 1, 0),
            (Grid::new(k, n, |_, _| single.at(0, 0)), &single, 0, 0),
        ];
        for level in levels() {
            for (a, da, rsa, csa) in &a_cases {
                for (b, db, rsb, csb) in &b_cases {
                    for lc in [Layout::Columns(0), Layout::Rows(1), Layout::Scattered] {
                        let mut sc = Stored::new(&c, lc);
                        let (sa, sb) =
                            (Stored::with_strides(da, 1, 1), Stored::with_strides(db, 1, 1));
                        let (rsc, csc) = (sc.rs, sc.cs);
                        cpu::with_level(level, || unsafe {
                            gemm(
                                m,
                                n,
                                k,
                                T::ONE,
                                sa.ptr(),
                                *rsa,
                                *csa,
                                false,
                                sb.ptr(),
                                *rsb,
                                *csb,
                                false,
                                T::ONE,
                                sc.ptr_mut(),
                                rsc,
                                csc,
                            )
                        });
                        let want = a.times(b).combine(T::ONE, T::ONE, &c);
                        assert_same(&sc.load(), &want, || format!("{level:?} {lc:?}"));
                    }
                }
            }
        }
    }
    for_each_type!(run);
}

/// Dangling pointers are fine for operands that must not be touched.
#[test]
fn empty_dimensions_touch_nothing() {
    fn run<T: BlasScalar>() {
        let none = std::ptr::dangling::<T>().wrapping_add(1 << 20);
        let nothing = none.cast_mut();
        let one = T::ONE;
        unsafe {
            gemm(0, 5, 5, one, none, 1, 5, false, none, 1, 5, false, T::ZERO, nothing, 1, 5);
            gemm(5, 0, 5, one, none, 1, 5, false, none, 1, 5, false, T::ZERO, nothing, 1, 5);
            // An empty sum is zero, and still applies beta.
            for (alpha, k) in [(one, 0), (T::ZERO, 4)] {
                let mut c = Stored::new(&Grid::<T>::nan(3, 2), Layout::Rows(2));
                let (rs, cs) = (c.rs, c.cs);
                let p = c.ptr_mut();
                gemm(3, 2, k, alpha, none, 1, 5, false, none, 1, 5, false, T::ZERO, p, rs, cs);
                assert_same(&c.load(), &Grid::new(3, 2, |_, _| T::ZERO), || "zero beta".into());
                let start = Grid::new(3, 2, |i, j| T::from_f64((i + 3 * j) as f64));
                let mut c = Stored::new(&start, Layout::Columns(1));
                let (rs, cs) = (c.rs, c.cs);
                let two = T::from_f64(2.0);
                let p = c.ptr_mut();
                gemm(3, 2, k, alpha, none, 1, 5, false, none, 1, 5, false, two, p, rs, cs);
                assert_same(&c.load(), &start.map(|_, _, v| v + v), || "beta 2".into());
            }
        }
    }
    for_each_type!(run);
}

/// Rounding errors stay within the bound for a sum of `k` products.
#[test]
fn accuracy() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(7);
        for (m, n, k) in [(33, 14, 40), (70, 80, 90), (9, 9, 700)] {
            let (a, b) = (Grid::<T>::uniform(m, k, &mut rng), Grid::<T>::uniform(k, n, &mut rng));
            let c = Grid::<T>::uniform(m, n, &mut rng);
            let (alpha, beta) = (rng.uniform(), rng.uniform());
            // The reference is computed in double precision.
            let wide = |g: &Grid<T>| {
                Grid::<c128>::new(g.rows, g.cols, |i, j| {
                    c128::new(g.at(i, j).real().to_f64(), g.at(i, j).imag().to_f64())
                })
            };
            let up = |v: T| c128::new(v.real().to_f64(), v.imag().to_f64());
            let want = wide(&a).times(&wide(&b)).combine(up(alpha), up(beta), &wide(&c));
            for level in levels() {
                let mut sc = Stored::new(&c, Layout::Rows(0));
                let (sa, sb) = (Stored::new(&a, Layout::Rows(0)), Stored::new(&b, Layout::Rows(0)));
                unsafe { call(level, alpha, &sa, false, &sb, false, beta, &mut sc) };
                let got = wide(&sc.load());
                // Elements are sums of k terms below 1 (2 for complex types),
                // whose rounding errors behave like a random walk.
                let scale = T::Real::EPSILON.to_f64() / f64::EPSILON;
                let limit = 8.0 * k as f64 * scale;
                assert_close(&got, &want, limit, || format!("{level:?} {m}x{n}x{k}"));
            }
        }
    }
    for_each_type!(run);
}

/// Products with NaN and inf, including those with zeros, reach the result.
#[test]
fn nan_and_inf_propagate() {
    fn run<T: BlasScalar>() {
        let mut rng = Rng(8);
        for round in 0..120 {
            let (m, n, k) = (2 + rng.below(30), 2 + rng.below(12), 1 + rng.below(9));
            // Few non-zeros, so that most special values meet a zero.
            let mut sparse = |rows, cols| {
                Grid::<T>::new(
                    rows,
                    cols,
                    |_, _| if rng.below(3) == 0 { rng.int() } else { T::ZERO },
                )
            };
            let (mut a, mut b) = (sparse(m, k), sparse(k, n));
            let special = [T::Real::NAN, T::Real::INFINITY, -T::Real::INFINITY];
            let v = T::from_real(rng.pick(&special));
            if round % 2 == 0 {
                a.set(rng.below(m), rng.below(k), v);
            } else {
                b.set(rng.below(k), rng.below(n), v);
            }
            // Full complex multiplications by alpha, as in OpenBLAS.
            let want = a.times(&b).map(|_, _, v| T::ZERO + T::ONE * v);
            let layouts = [rng.pick(&LAYOUTS), rng.pick(&LAYOUTS), rng.pick(&LAYOUTS)];
            for level in levels() {
                let (sa, sb) = (Stored::new(&a, layouts[0]), Stored::new(&b, layouts[1]));
                let mut sc = Stored::new(&Grid::zeros(m, n), layouts[2]);
                unsafe { call(level, T::ONE, &sa, false, &sb, false, T::ZERO, &mut sc) };
                let what = || format!("{level:?} {m}x{n}x{k} {layouts:?} {v:?}");
                assert_same(&sc.load(), &want, what);
            }
        }
    }
    for_each_type!(run);
}

/// Parts of a vector register that hold no element must not raise flags: the
/// caller turns them into warnings.
#[cfg(target_arch = "x86_64")]
#[test]
fn no_spurious_floating_point_flags() {
    const INVALID: u32 = 1;
    const DIVIDE: u32 = 4;
    const OVERFLOW: u32 = 8;
    fn flags() -> u32 {
        let mut v = 0u32;
        unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut v) };
        v & 0x3f
    }
    fn clear() {
        let v = 0x1f80u32;
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &v) };
    }
    fn run<T: BlasScalar>() {
        let mut rng = Rng(9);
        for _ in 0..200 {
            let (m, n, k) = (1 + rng.below(30), 1 + rng.below(12), 1 + rng.below(9));
            // Infinities of one sign and positive numbers: all sums exist.
            let positive = |_, _| T::from_f64(1.5);
            let (mut a, mut b) = (Grid::<T>::new(m, k, positive), Grid::<T>::new(k, n, positive));
            a.set(rng.below(m), rng.below(k), T::from_real(T::Real::INFINITY));
            b.set(rng.below(k), rng.below(n), T::from_real(T::Real::INFINITY));
            let layouts = [rng.pick(&LAYOUTS), rng.pick(&LAYOUTS), rng.pick(&LAYOUTS)];
            let (sa, sb) = (Stored::new(&a, layouts[0]), Stored::new(&b, layouts[1]));
            for level in levels() {
                let mut sc = Stored::new(&Grid::zeros(m, n), layouts[2]);
                clear();
                unsafe { call(level, T::ONE, &sa, false, &sb, false, T::ONE, &mut sc) };
                let raised = flags() & (INVALID | DIVIDE | OVERFLOW);
                assert_eq!(raised, 0, "{level:?} {m}x{n}x{k} {layouts:?}");
            }
        }
    }
    // Complex products of inf and 1.5 + 0i contain inf * 0, which is invalid.
    run::<f32>();
    run::<f64>();
    clear();
}

impl<T: BlasScalar> Grid<T> {
    fn zeros(rows: usize, cols: usize) -> Self {
        Grid::new(rows, cols, |_, _| T::ZERO)
    }
}

/// The complex kernels multiply the sum of products by `alpha` as a complex
/// number, like OpenBLAS: this is what `numpy.matmul` returns for these.
#[test]
fn complex_infinities_as_in_openblas() {
    // np.eye(3, dtype=complex) @ b with b all ones except b[0, 0] = inf
    let eye = Grid::<c128>::new(3, 3, |i, j| c128::new((i == j) as u8 as f64, 0.0));
    let mut b = Grid::<c128>::new(3, 3, |_, _| c128::new(1.0, 0.0));
    b.set(0, 0, c128::new(f64::INFINITY, 0.0));
    for level in levels() {
        let (sa, sb) = (Stored::new(&eye, Layout::Rows(0)), Stored::new(&b, Layout::Rows(0)));
        let mut sc = Stored::new(&Grid::zeros(3, 3), Layout::Rows(0));
        let one = c128::new(1.0, 0.0);
        unsafe { call(level, one, &sa, false, &sb, false, c128::new(0.0, 0.0), &mut sc) };
        let c = sc.load();
        for i in 0..3 {
            assert!(c.at(i, 0).re.is_nan() && c.at(i, 0).im.is_nan(), "{level:?} {:?}", c.at(i, 0));
            assert_eq!(c.at(i, 1), one);
        }
    }
}
