//! Port of `numpy/_core/tests/test_scalarprint.py`.

use rnp_format::dragon4::*;
use rnp_format::scalar::*;
use rnp_math::f16;

fn half(x: f64) -> f16 {
    f16::from_f64(x)
}

#[test]
fn str() {
    let wanted = [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (-1.0, "-1.0"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "-inf"),
        (f64::NAN, "nan"),
        (-f64::NAN, "nan"),
    ];
    for (x, wanted) in wanted {
        assert_eq!(float_str(half(x), LegacyMode::Off), wanted);
        assert_eq!(float_str(x as f32, LegacyMode::Off), wanted);
        assert_eq!(float_str(x, LegacyMode::Off), wanted);
    }
}

#[test]
fn scalar_cutoffs() {
    // Both the str and repr of np.float64 behave like Python floats.
    for (x, wanted) in [
        (1.12345678901234567890, "1.1234567890123457"),
        (0.0112345678901234567890, "0.011234567890123457"),
        // Switch from scientific output to positional and back.
        (1e-5, "1e-05"),
        (1e-4, "0.0001"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (0.1, "0.1"),
        (0.20000000000000004, "0.20000000000000004"),
    ] {
        assert_eq!(float_str(x, LegacyMode::Off), wanted);
        assert_eq!(python_float_repr(x), wanted);
        assert_eq!(
            float_repr(x, LegacyMode::Off),
            format!("np.float64({wanted})")
        );
    }
}

#[test]
fn gh_28679() {
    // The cutoff to exponent notation for half and single.
    for (x, wanted) in [
        (-0.000099, "-9.9e-05"),
        (0.0001, "0.0001"),
        (999.0, "999.0"),
        (-1000.0, "-1e+03"),
    ] {
        assert_eq!(float_str(half(x), LegacyMode::Off), wanted);
    }
    for (x, wanted) in [
        (0.000099f32, "9.9e-05"),
        (-0.000100001, "-0.000100001"),
        (999999.0, "999999.0"),
        (-1000000.0, "-1e+06"),
    ] {
        assert_eq!(float_str(x, LegacyMode::Off), wanted);
    }
}

#[test]
fn legacy_2_2_mode() {
    assert_eq!(float_str(half(65504.0), LegacyMode::V2_2), "65500.0");
    assert_eq!(float_str(1e15f32, LegacyMode::V2_2), "1000000000000000.0");
    assert_eq!(float_str(1e16f32, LegacyMode::V2_2), "1e+16");
}

/// The tests adapted from Ryan Juckett's dragon4 implementation.
#[test]
fn dragon4() {
    let default = FormatFloatOptions::default();
    let exact = |precision| FormatFloatOptions {
        unique: false,
        precision: Some(precision),
        ..default
    };
    let precision = |precision| FormatFloatOptions {
        precision: Some(precision),
        ..default
    };
    let fpos32 = |x: f32, opts| format_float_positional(x, &opts).unwrap();
    let fsci32 = |x: f32, opts| format_float_scientific(x, &opts).unwrap();
    let fpos64 = |x: f64, opts| format_float_positional(x, &opts).unwrap();
    let fsci64 = |x: f64, opts| format_float_scientific(x, &opts).unwrap();

    assert_eq!(fpos32(1.0, default), "1.");
    assert_eq!(fsci32(1.0, default), "1.e+00");
    assert_eq!(fpos32(10.234, default), "10.234");
    assert_eq!(fpos32(-10.234, default), "-10.234");
    assert_eq!(fsci32(10.234, default), "1.0234e+01");
    assert_eq!(fsci32(-10.234, default), "-1.0234e+01");
    assert_eq!(fpos32(1000.0, default), "1000.");
    assert_eq!(fpos32(1.0, precision(0)), "1.");
    assert_eq!(fsci32(1.0, precision(0)), "1.e+00");
    assert_eq!(fpos32(10.234, precision(0)), "10.");
    assert_eq!(fpos32(-10.234, precision(0)), "-10.");
    assert_eq!(fsci32(10.234, precision(0)), "1.e+01");
    assert_eq!(fsci32(-10.234, precision(0)), "-1.e+01");
    assert_eq!(fpos32(10.234, precision(2)), "10.23");
    assert_eq!(fsci32(-10.234, precision(2)), "-1.02e+01");
    for text in [
        "9.9999999999999995e-08",
        "9.8813129168249309e-324",
        "9.9999999999999694e-311",
    ] {
        assert_eq!(fsci64(text.parse().unwrap(), exact(16)), text);
    }

    // Rounding: 3.1415927410 is closest float32 to pi.
    let pi = std::f64::consts::PI;
    assert_eq!(fpos32(pi as f32, exact(10)), "3.1415927410");
    assert_eq!(fsci32(pi as f32, exact(10)), "3.1415927410e+00");
    assert_eq!(fpos64(pi, exact(10)), "3.1415926536");
    assert_eq!(fsci64(pi, exact(10)), "3.1415926536e+00");
    // 299792448 is closest float32 to 299792458.
    assert_eq!(fpos32(299792458.0, exact(5)), "299792448.00000");
    assert_eq!(fsci32(299792458.0, exact(5)), "2.99792e+08");
    assert_eq!(fpos64(299792458.0, exact(5)), "299792458.00000");
    assert_eq!(fsci64(299792458.0, exact(5)), "2.99792e+08");

    assert_eq!(fpos32(pi as f32, exact(25)), "3.1415927410125732421875000");
    assert_eq!(
        fpos64(pi, exact(50)),
        "3.14159265358979311599796346854418516159057617187500"
    );
    assert_eq!(fpos64(pi, default), "3.141592653589793");

    // The smallest number.
    assert_eq!(
        fpos32(f32::from_bits(1), exact(149)),
        "0.00000000000000000000000000000000000000000000140129846432481707092372958328991613128026\
         194187651577175706828388979108268586060148663818836212158203125"
    );

    // The largest number.  In unique mode only the integer digits necessary for
    // uniqueness are computed, the rest are 0.
    let max = f32::MAX;
    assert_eq!(
        fpos32(max, exact(0)),
        "340282346638528859811704183484516925440."
    );
    assert_eq!(
        fpos32(max, default),
        "340282350000000000000000000000000000000."
    );

    // Zero-padding vs rounding in different combinations of unique, fractional,
    // precision, min_digits.  The precision can only reduce digits, not add them, and
    // min_digits can only extend digits, not reduce them.
    let min_digits = |min_digits| FormatFloatOptions {
        min_digits: Some(min_digits),
        ..default
    };
    let total = |opts| FormatFloatOptions {
        fractional: false,
        ..opts
    };
    assert_eq!(
        fpos32(max, precision(0)),
        "340282350000000000000000000000000000000."
    );
    assert_eq!(
        fpos32(max, precision(4)),
        "340282350000000000000000000000000000000."
    );
    assert_eq!(
        fpos32(max, min_digits(0)),
        "340282346638528859811704183484516925440."
    );
    assert_eq!(
        fpos32(max, min_digits(4)),
        "340282346638528859811704183484516925440.0000"
    );
    let both = FormatFloatOptions {
        precision: Some(4),
        ..min_digits(4)
    };
    assert_eq!(
        fpos32(max, both),
        "340282346638528859811704183484516925440.0000"
    );
    assert_eq!(
        format_float_positional(max, &total(precision(0)))
            .unwrap_err()
            .to_string(),
        "precision must be greater than 0 if fractional=False"
    );
    assert_eq!(
        fpos32(max, total(precision(4))),
        "340300000000000000000000000000000000000."
    );
    assert_eq!(
        fpos32(max, total(precision(20))),
        "340282350000000000000000000000000000000."
    );
    assert_eq!(
        fpos32(max, total(min_digits(4))),
        "340282350000000000000000000000000000000."
    );
    assert_eq!(
        fpos32(max, total(min_digits(20))),
        "340282346638528859810000000000000000000."
    );
    assert_eq!(
        fpos32(max, total(min_digits(15))),
        "340282346638529000000000000000000000000."
    );
    assert_eq!(
        fpos32(max, total(exact(4))),
        "340300000000000000000000000000000000000."
    );

    // Unique rounding is preserved when precision is supplied but no extra digits need to
    // be printed (gh-18609).
    let a = -(2f64.powi(-97));
    assert_eq!(fsci64(a, default), "-6.310887241768095e-30");
    assert_eq!(fsci64(a, exact(15)), "-6.310887241768094e-30");
    assert_eq!(fsci64(a, precision(15)), "-6.310887241768095e-30");
    assert_eq!(fsci64(a, min_digits(15)), "-6.310887241768095e-30");
    let both = FormatFloatOptions {
        precision: Some(15),
        ..min_digits(15)
    };
    assert_eq!(fsci64(a, both), "-6.310887241768095e-30");
    // Adds or removes digits in unique mode with unbiased rounding.
    assert_eq!(fsci64(a, precision(14)), "-6.31088724176809e-30");
    assert_eq!(fsci64(a, min_digits(16)), "-6.3108872417680944e-30");
    assert_eq!(fsci64(a, precision(16)), "-6.310887241768095e-30");
    assert_eq!(fsci64(a, min_digits(14)), "-6.310887241768095e-30");
    // min_digits in unique mode with different rounding cases.
    assert_eq!(fsci64(1e120, min_digits(3)), "1.000e+120");
    assert_eq!(fsci64(1e100, min_digits(3)), "1.000e+100");

    // Trailing zeros.
    assert_eq!(fpos32(1.0, exact(3)), "1.000");
    assert_eq!(fpos64(1.0, exact(3)), "1.000");
    assert_eq!(fsci32(1.0, exact(3)), "1.000e+00");
    assert_eq!(fsci64(1.0, exact(3)), "1.000e+00");
    assert_eq!(fpos32(1.5, exact(3)), "1.500");
    assert_eq!(fpos64(1.5, exact(3)), "1.500");
    assert_eq!(fsci32(1.5, exact(3)), "1.500e+00");
    assert_eq!(fsci64(1.5, exact(3)), "1.500e+00");
    // gh-10713
    assert_eq!(fpos64(324.0, total(exact(5))), "324.00");
}

/// The tests that NumPy runs for all types.
fn interface<T: Dragon4Float>(new: impl Fn(f64) -> T, is_half: bool) {
    let default = FormatFloatOptions::default();
    let fpos = |x, opts: FormatFloatOptions| format_float_positional(new(x), &opts).unwrap();

    // Padding.
    let pad = FormatFloatOptions {
        pad_left: Some(4),
        pad_right: Some(4),
        ..default
    };
    assert_eq!(fpos(1.0, pad), "   1.    ");
    assert_eq!(fpos(-1.0, pad), "  -1.    ");
    assert_eq!(fpos(-10.2, pad), " -10.2   ");

    // Fixed (non-unique) mode, where trimming matters.
    let one_point_two = if is_half { "1.2002" } else { "1.2" };
    for (trim, one, more) in [
        ('k', "1.0000", if is_half { "1.2002" } else { "1.2000" }),
        ('.', "1.", one_point_two),
        ('0', "1.0", one_point_two),
        ('-', "1", one_point_two),
    ] {
        let trim = TrimMode::from_char(trim).unwrap();
        let opts = FormatFloatOptions {
            unique: false,
            precision: Some(4),
            trim,
            ..default
        };
        assert_eq!(fpos(1.0, opts), one);
        assert_eq!(fpos(1.2, opts), more);
    }
    let trim = |trim| FormatFloatOptions { trim, ..default };
    assert_eq!(fpos(1.0, trim(TrimMode::LeaveOneZero)), "1.0");
    assert_eq!(fpos(1.0, trim(TrimMode::DptZeros)), "1");
    let opts = FormatFloatOptions {
        precision: Some(1),
        ..trim(TrimMode::DptZeros)
    };
    assert_eq!(fpos(1.001, opts), "1");

    // Overflow (gh-28068).
    for pad in [100_000, i32::MAX as u32] {
        for opts in [
            FormatFloatOptions {
                unique: false,
                precision: Some(pad),
                ..default
            },
            FormatFloatOptions {
                precision: Some(2),
                pad_left: Some(pad),
                ..default
            },
            FormatFloatOptions {
                precision: Some(2),
                pad_right: Some(pad),
                ..default
            },
        ] {
            let error = format_float_positional(new(1.047), &opts).unwrap_err();
            assert_eq!(error.to_string(), "Float formatting result too large");
            assert_eq!(error.kind(), rnp_format::error::ErrorKind::RuntimeError);
        }
    }

    let fsci = |x, opts: FormatFloatOptions| format_float_scientific(new(x), &opts).unwrap();
    let opts = FormatFloatOptions {
        exp_digits: Some(5),
        ..default
    };
    assert_eq!(fsci(12.3, opts), "1.23e+00001");
    let opts = FormatFloatOptions {
        unique: false,
        precision: Some(4),
        ..default
    };
    assert_eq!(fsci(1.0, opts), "1.0000e+00");
}

#[test]
fn dragon4_interface() {
    interface(half, true);
    interface(|x| x as f32, false);
    interface(|x| x, false);
}

#[test]
fn float32_roundtrip() {
    // gh-9360
    let x = 1024.0 - 2f32.powi(-14);
    let y = 1024.0 - 2f32.powi(-13);
    let (repr_x, repr_y) = (float_str(x, LegacyMode::Off), float_str(y, LegacyMode::Off));
    assert_ne!(repr_x, repr_y);
    assert_eq!(repr_x.parse(), Ok(x));
    assert_eq!(repr_y.parse(), Ok(y));
}

/// All numbers survive the round trip through their text.
#[test]
fn roundtrip() {
    for bits in 0..=u16::MAX {
        let x = f16::from_bits(bits);
        if x.is_nan() {
            continue;
        }
        for legacy in [LegacyMode::Off, LegacyMode::V2_2] {
            let text = float_str(x, legacy);
            let (value, len) = rnp_format::parse::numpyos::ascii_strtod(text.as_bytes());
            assert_eq!(len, text.len());
            assert_eq!(f16::from_f64(value).to_bits(), bits, "{text}");
        }
    }
}

/// `test_scalar_repr_numbers` and parts of `test_scalar_repr_special` from
/// `test_arrayprint.py`.
#[test]
fn scalar_repr() {
    let (off, legacy) = (LegacyMode::Off, LegacyMode::V1_25);
    assert_eq!(int_repr(1i8, off), "np.int8(1)");
    assert_eq!(int_repr(1u64, off), "np.uint64(1)");
    assert_eq!(int_repr(1i16, legacy), "1");
    assert_eq!(float_repr(half(1.0), off), "np.float16(1.0)");
    assert_eq!(float_repr(1.0f32, off), "np.float32(1.0)");
    assert_eq!(float_repr(1.0f32, legacy), "1.0");
    assert_eq!(longdouble_repr(1.0, off), "np.longdouble('1.0')");
    assert_eq!(longdouble_repr(1.0, legacy), "1.0");
    let z = rnp_math::Complex::new(1.0, 0.0);
    assert_eq!(complex_repr(z, off), "np.complex128(1+0j)");
    assert_eq!(complex_repr(z, legacy), "(1+0j)");
    assert_eq!(clongdouble_repr(z, off), "np.clongdouble('1+0j')");
    assert_eq!(clongdouble_repr(z, legacy), "(1+0j)");
    assert_eq!(bool_repr(true, off), "np.True_");
    assert_eq!(bool_repr(true, legacy), "True");
    assert_eq!(bytes_repr(b"a", off), "np.bytes_(b'a')");
    assert_eq!(bytes_repr(b"a", legacy), "b'a'");
    assert_eq!(str_repr(&['a' as u32], off), "np.str_('a')");
    assert_eq!(str_repr(&['a' as u32], legacy), "'a'");
    assert_eq!(void_repr(b"a", off), r"np.void(b'\x61')");
    assert_eq!(void_repr(b"a", legacy), r"void(b'\x61')");
}

/// `test_legacy_mode_scalars` from `test_arrayprint.py`.
#[test]
fn legacy_mode_scalars() {
    // In legacy mode, str of floats get truncated, and complex scalars use * for
    // non-finite imaginary part.
    let x = 1.123456789123456789;
    let z = rnp_math::Complex::new(1.0, f64::NAN);
    assert_eq!(float_str(x, LegacyMode::V1_13), "1.12345678912");
    assert_eq!(complex_str(z, LegacyMode::V1_13), "(1+nan*j)");
    assert_eq!(float_str(x, LegacyMode::Off), "1.1234567891234568");
    assert_eq!(complex_str(z, LegacyMode::Off), "(1+nanj)");
}

/// `test_complex_types` and `test_complex_inf_nan` from `test_print.py`.
#[test]
fn complex_types() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for (re, im, wanted) in [
        (0.0, 0.0, "0j"),
        (0.0, 1.0, "1j"),
        (1.0, 0.0, "(1+0j)"),
        (-1.0, -1.0, "(-1-1j)"),
        (1e20, 1e20, "(1e+20+1e+20j)"),
        (-0.0, 1.0, "(-0+1j)"),
        (inf, 0.0, "(inf+0j)"),
        (0.0, inf, "infj"),
        (-inf, 0.0, "(-inf+0j)"),
        (0.0, -inf, "-infj"),
        (inf, 1.0, "(inf+1j)"),
        (1.0, inf, "(1+infj)"),
        (-inf, 1.0, "(-inf+1j)"),
        (1.0, -inf, "(1-infj)"),
        (nan, 0.0, "(nan+0j)"),
        (0.0, nan, "nanj"),
        (-nan, 0.0, "(nan+0j)"),
        (0.0, -nan, "nanj"),
        (nan, 1.0, "(nan+1j)"),
        (1.0, nan, "(1+nanj)"),
        (-nan, 1.0, "(nan+1j)"),
        (1.0, -nan, "(1+nanj)"),
    ] {
        let complex64 = rnp_math::Complex::new(re as f32, im as f32);
        assert_eq!(complex_str(complex64, LegacyMode::Off), wanted);
        assert_eq!(
            complex_str(rnp_math::Complex::new(re, im), LegacyMode::Off),
            wanted
        );
        assert_eq!(python_complex_repr(rnp_math::Complex::new(re, im)), wanted);
    }
}
