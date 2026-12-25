use rustynumpy_math::fpe::{self, FpFlags};

const SINGLE: [FpFlags; 4] =
    [FpFlags::DIVIDE, FpFlags::OVERFLOW, FpFlags::UNDERFLOW, FpFlags::INVALID];

#[test]
fn bit_values_are_those_of_npy_math() {
    assert_eq!(SINGLE.map(FpFlags::bits), [1, 2, 4, 8]);
    assert_eq!(FpFlags::from_bits_truncate(0xff), FpFlags::ALL);
    assert_eq!(FpFlags::from_bits_truncate(0xf0), FpFlags::EMPTY);
}

#[test]
fn set_operations() {
    let both = FpFlags::DIVIDE | FpFlags::INVALID;
    assert!(both.contains(FpFlags::DIVIDE) && !both.contains(FpFlags::OVERFLOW));
    assert!(both.contains(FpFlags::EMPTY) && !FpFlags::DIVIDE.contains(both));
    assert!(both.intersects(FpFlags::INVALID | FpFlags::OVERFLOW));
    assert!(!both.intersects(FpFlags::OVERFLOW) && !both.intersects(FpFlags::EMPTY));
    assert_eq!(both.difference(FpFlags::INVALID), FpFlags::DIVIDE);
    assert!(FpFlags::EMPTY.is_empty() && FpFlags::default().is_empty() && !both.is_empty());
    let mut set = FpFlags::EMPTY;
    set |= FpFlags::OVERFLOW;
    assert_eq!(set, FpFlags::OVERFLOW);
    assert_eq!(format!("{both:?} {:?}", FpFlags::EMPTY), "DIVIDE | INVALID EMPTY");
}

#[test]
fn raise_get_take_clear() {
    fpe::clear();
    assert_eq!(fpe::get(), FpFlags::EMPTY);
    fpe::raise(FpFlags::EMPTY);
    assert_eq!(fpe::get(), FpFlags::EMPTY);
    let mut all = FpFlags::EMPTY;
    for flag in SINGLE {
        fpe::raise(flag);
        all |= flag;
        assert_eq!(fpe::get(), all);
    }
    assert_eq!(fpe::take(), FpFlags::ALL);
    assert_eq!(fpe::get(), FpFlags::EMPTY);
    fpe::raise(FpFlags::OVERFLOW);
    fpe::clear();
    assert_eq!(fpe::take(), FpFlags::EMPTY);
}

#[test]
fn with_isolates_its_flags() {
    fpe::clear();
    fpe::raise(FpFlags::OVERFLOW);
    let (value, raised) = fpe::with(|| {
        fpe::raise(FpFlags::INVALID);
        7
    });
    assert_eq!((value, raised), (7, FpFlags::INVALID));
    assert_eq!(fpe::take(), FpFlags::OVERFLOW);
}

#[test]
fn threads_do_not_share_flags() {
    fpe::clear();
    let inner = std::thread::spawn(|| {
        fpe::raise(FpFlags::DIVIDE);
        fpe::take()
    });
    assert_eq!(inner.join().unwrap(), FpFlags::DIVIDE);
    assert_eq!(fpe::take(), FpFlags::EMPTY);
}

/// The software fallback only knows `raise`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
mod hardware {
    use std::hint::black_box;

    use super::*;

    fn divide(x: &[f64], y: &[f64], out: &mut [f64]) {
        for ((x, y), out) in x.iter().zip(y).zip(out) {
            *out = x / y;
        }
    }

    #[test]
    fn arithmetic_sets_the_flags() {
        let cases = [
            (1.0, 0.0, FpFlags::DIVIDE),
            (1e300, 1e-300, FpFlags::OVERFLOW),
            (1e-300, 1e300, FpFlags::UNDERFLOW),
            (0.0, 0.0, FpFlags::INVALID),
            (f64::INFINITY, f64::INFINITY, FpFlags::INVALID),
            (1.0, 3.0, FpFlags::EMPTY),
            (f64::NAN, 0.0, FpFlags::EMPTY),
        ];
        for (x, y, expected) in cases {
            // Also in the middle of a loop that is vectorised.
            for (len, at) in [(1, 0), (37, 36), (64, 5)] {
                let (mut a, mut b, mut out) = (vec![2.0; len], vec![4.0; len], vec![0.0; len]);
                (a[at], b[at]) = (x, y);
                fpe::clear();
                divide(black_box(&a), black_box(&b), black_box(&mut out));
                assert_eq!(fpe::take(), expected, "{x} / {y}");
                assert_eq!(fpe::with(|| divide(&a, &b, &mut out)).1, expected, "{x} / {y}");
            }
        }
    }

    #[test]
    fn scalars_do_not_escape_from_with() {
        let (zero, one) = (black_box(0.0f64), black_box(1.0f64));
        let before = one / zero;
        let ((), raised) = fpe::with(|| ());
        let (q, division) = fpe::with(|| zero / zero);
        assert!(before.is_infinite() && q.is_nan());
        assert_eq!((raised, division), (FpFlags::EMPTY, FpFlags::INVALID));
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn only_the_four_exception_flags_change() {
        use std::arch::asm;
        fn mxcsr() -> u32 {
            let mut csr = 0u32;
            // SAFETY: stores four bytes.
            unsafe { asm!("stmxcsr [{}]", in(reg) &mut csr) };
            csr
        }
        // Inexact is raised first: it must survive `clear`.
        black_box(black_box(1.0f64) / black_box(3.0));
        fpe::clear();
        let start = mxcsr();
        assert_eq!(start & 0b11_1111 & !2, 0b10_0000);
        fpe::raise(FpFlags::ALL);
        assert_eq!(mxcsr(), start | 0b01_1101);
        fpe::clear();
        assert_eq!(mxcsr(), start);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn x87_errors_are_seen_and_cleared() {
        use std::arch::asm;
        let zero = black_box(0.0f64);
        fpe::clear();
        // SAFETY: 1/0 on the x87 stack, which is empty again afterwards.
        unsafe {
            asm!("fld1", "fdiv qword ptr [{}]", "fstp st(0)", in(reg) &zero,
                 out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                 out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _);
        }
        assert_eq!(fpe::take(), FpFlags::DIVIDE);
        assert_eq!(fpe::take(), FpFlags::EMPTY);
    }
}
