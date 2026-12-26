//! Arrays as text.

use np::{
    Array2String, ArrayRepr, FloatMode, FloatTrim, FormatFloat, Formatter, PrintOptions, Sign,
};
use rustynumpy as np;

#[test]
fn whole_arrays() {
    let t = test!(whole_arrays);
    let a = t.given("a = rng.normal(size=(3, 4))");
    t.check("np.array2string(a)", np::array2string(&a, ()));
    t.check("np.array2string(a, 40)", np::array2string(&a, 40));
    t.check("np.array_repr(a)", np::array_repr(&a, ()));
    t.check("np.array_repr(a, 40)", np::array_repr(&a, 40));
    t.check(
        "np.array_repr(a, precision=3)",
        np::array_repr(&a, ArrayRepr::new().precision(3)),
    );
    t.check(
        "np.array_str(a, 30, 2)",
        np::array_str(&a, ArrayRepr::new().max_line_width(30).precision(2)),
    );
    t.check(
        "np.array2string(a, precision=2, separator=', ', prefix='array(', suffix=')')",
        np::array2string(
            &a,
            Array2String::new()
                .precision(2)
                .separator(", ")
                .prefix("array(")
                .suffix(")"),
        ),
    );
    t.check(
        "np.array2string(a, floatmode='fixed', sign='+', precision=4)",
        np::array2string(
            &a,
            Array2String::new()
                .floatmode(FloatMode::Fixed)
                .sign(Sign::Plus)
                .precision(4),
        ),
    );
    t.check(
        "np.array2string(a, floatmode='unique', sign=' ')",
        np::array2string(
            &a,
            Array2String::new()
                .floatmode(FloatMode::Unique)
                .sign(Sign::Space),
        ),
    );
    t.check(
        "np.array2string(a / 8, floatmode='maxprec_equal')",
        np::array2string(
            &a / 8,
            Array2String::new().floatmode(FloatMode::MaxPrecEqual),
        ),
    );
    t.check(
        "np.array2string(a, threshold=5, edgeitems=1)",
        np::array2string(&a, Array2String::new().threshold(5).edgeitems(1)),
    );
    let small = t.given("small = np.array([1e-10, 1.0, np.nan, np.inf])");
    t.check("np.array_repr(small)", np::array_repr(&small, ()));
    t.check(
        "np.array_repr(small, suppress_small=True)",
        np::array_repr(&small, ArrayRepr::new().suppress_small(true)),
    );
    t.check(
        "np.array_repr(small.astype('f4'))",
        np::array_repr(small.astype("f4").unwrap(), ()),
    );
    t.check(
        "np.array_repr(small[:0])",
        np::array_repr(small.get(..0).unwrap(), ()),
    );
    t.check(
        "np.array_repr(np.zeros((2, 0)))",
        np::array_repr(np::zeros((2, 0), ()).unwrap(), ()),
    );
    t.check(
        "np.array_str(np.array(1 / 3))",
        np::array_str(1.0 / 3.0, ()),
    );
    t.check(
        "np.array2string(np.array(1 / 3))",
        np::array2string(1.0 / 3.0, ()),
    );
    t.check(
        "np.array_repr(np.array(['a', 'bc']))",
        np::array_repr(["a", "bc"], ()),
    );
    t.check(
        "np.array_repr(np.arange(2000))",
        np::array_repr(np::arange(2000).unwrap(), ()),
    );
}

#[test]
fn elements_with_formatters() {
    let t = test!(elements_with_formatters);
    let format = |formatter| Array2String::new().formatter(formatter);
    t.check(
        "np.array2string(np.arange(3), formatter={'int': lambda x: hex(x)})",
        np::array2string(
            np::arange(3).unwrap(),
            format(Formatter::new().int(|x| format!("{x:#x}"))),
        ),
    );
    let a = t.given("a = np.array([1.5, -2.25], 'f4')");
    t.check(
        "np.array2string(a, formatter={'float_kind': lambda x: '%.1f!' % x})",
        np::array2string(&a, format(Formatter::new().float(|x| format!("{x:.1}!")))),
    );
    let z = t.given("z = np.array([1.5j, -2.0])");
    t.check(
        "np.array2string(z, formatter={'complex_kind': lambda x: '%g' % x.imag})",
        np::array2string(
            &z,
            format(Formatter::new().complex(|x| format!("{}", x.im))),
        ),
    );
    let records = t.given(
        "records = np.array([(True, 'x', b'y', 5)], [('b', '?'), ('u', 'U3'), ('s', 'S2'), ('i', 'u8')])",
    );
    t.check(
        "np.array2string(records, formatter={'bool': lambda x: 'yes', 'str_kind': lambda x: '<%s>' \
         % (x if isinstance(x, str) else x.decode())})",
        np::array2string(
            &records,
            format(
                Formatter::new()
                    .bool(|x| if x { "yes" } else { "no" })
                    .str(|x| format!("<{x}>")),
            ),
        ),
    );
    let days = t.given("days = np.array(['2024-02-29', 'NaT'], 'M8[D]')");
    t.check(
        "np.array2string(days, formatter={'datetime': lambda x: 'on %s' % x})",
        np::array2string(
            &days,
            format(Formatter::new().datetime(|x| format!("on {x}"))),
        ),
    );
    let spans = t.given("spans = np.array([1, 25], 'm8[h]')");
    t.check(
        "np.array2string(spans, formatter={'timedelta': lambda x: '%dh' % x.astype(int)})",
        np::array2string(
            &spans,
            format(Formatter::new().timedelta(|x| format!("{x}h"))),
        ),
    );
    let raw = t.given("raw = np.array([b'ab', b'c'], 'V2')");
    t.check(
        "np.array2string(raw, formatter={'void': lambda x: str(x.tobytes()[0])})",
        np::array2string(&raw, format(Formatter::new().void(|x| x[0].to_string()))),
    );
    t.check(
        "np.array2string(np.array(['a'], 'T'), formatter={'numpystr': lambda x: x + '.'})",
        np::array2string(
            np::array(["a"]).astype("T").unwrap(),
            format(Formatter::new().str(|x| format!("{x}."))),
        ),
    );
    t.fails(
        "np.array2string(a, formatter={'float': lambda x: ''})",
        np::array2string(&a, format(Formatter::new().float(|_| ""))),
    );
}

#[test]
fn options_for_all_arrays() {
    let t = test!(options_for_all_arrays);
    let a = t.given("a = np.array([1e-10, 2 / 3, np.nan, np.inf])");
    let print = |a: &np::Array, options: PrintOptions| {
        np::printoptions(options, || (a.to_string(), format!("{a:?}")))
    };
    t.check("(str(a), repr(a))", print(&a, PrintOptions::new()));
    t.check(
        "(np.set_printoptions(precision=3, nanstr='-', infstr='oo', sign='+'), str(a), repr(a), \
         np.set_printoptions(precision=8, nanstr='nan', infstr='inf', sign='-'))[1:3]",
        print(
            &a,
            PrintOptions::new()
                .precision(3)
                .nanstr("-")
                .infstr("oo")
                .sign(Sign::Plus),
        ),
    );
    t.check(
        "(np.set_printoptions(suppress=True, floatmode='fixed'), str(a), repr(a), \
         np.set_printoptions(suppress=False, floatmode='maxprec'))[1:3]",
        print(
            &a,
            PrintOptions::new()
                .suppress(true)
                .floatmode(FloatMode::Fixed),
        ),
    );
    let b = t.given("b = np.arange(100).reshape(10, 10)");
    t.check(
        "(np.set_printoptions(threshold=20, edgeitems=2, linewidth=15), str(b), repr(b), \
         np.set_printoptions(threshold=1000, edgeitems=3, linewidth=75))[1:3]",
        print(
            &b,
            PrintOptions::new().threshold(20).edgeitems(2).linewidth(15),
        ),
    );
    let hex = Formatter::new().int(|x| format!("{x:x}"));
    t.check(
        "(np.set_printoptions(formatter={'int': lambda x: '%x' % x}), str(b), repr(b), \
         np.set_printoptions())[1:3]",
        print(&b, PrintOptions::new().formatter(hex.clone())),
    );

    np::printoptions(PrintOptions::new().precision(2).formatter(hex), || {
        let options = np::get_printoptions();
        assert_eq!(
            (options.precision, options.threshold),
            (Some(2), Some(1000))
        );
        assert!(options.formatter.is_some());
        // The format string is more important, and the options of functions are, too.
        assert_eq!(format!("{:.4}", np::array([2.0 / 3.0])), "[0.6667]");
        assert_eq!(
            np::array_str([2.0 / 3.0], ArrayRepr::new().precision(1)).unwrap(),
            "[0.7]"
        );
        // The formatter is only for one call, but the precision stays.
        np::printoptions((), || {
            assert_eq!(np::array([10]).to_string(), "[10]");
            assert_eq!(np::array([2.0 / 3.0]).to_string(), "[0.67]");
        });
        assert_eq!(np::array([10]).to_string(), "[a]");
        np::set_printoptions(5);
        assert_eq!(np::array([2.0 / 3.0]).to_string(), "[0.66667]");
        let other = std::thread::spawn(|| np::get_printoptions().precision);
        assert_eq!(other.join().unwrap(), Some(8));
    });
    assert_eq!(np::get_printoptions().precision, Some(8));
}

#[test]
fn single_floats() {
    let t = test!(single_floats);
    let positional = |x: f64, options: FormatFloat| np::format_float_positional(x, options);
    let scientific = |x: f64, options: FormatFloat| np::format_float_scientific(x, options);
    let options = FormatFloat::new;
    t.check(
        "np.format_float_positional(1234.5678)",
        positional(1234.5678, options()),
    );
    t.check(
        "np.format_float_positional(np.float32(0.1))",
        np::format_float_positional(0.1f32, ()),
    );
    t.check("np.format_float_positional(np.float16(0.1))", {
        let x = np::array(0.1).astype(np::float16).unwrap();
        np::format_float_positional(&x, ())
    });
    t.check(
        "np.format_float_positional(5)",
        np::format_float_positional(5, ()),
    );
    t.check(
        "np.format_float_positional(np.nan)",
        positional(f64::NAN, options()),
    );
    t.check(
        "np.format_float_positional(np.pi, 3)",
        np::format_float_positional(std::f64::consts::PI, 3),
    );
    t.check(
        "np.format_float_positional(1234.5678, 3, fractional=False)",
        positional(1234.5678, options().precision(3).fractional(false)),
    );
    t.check(
        "np.format_float_positional(0.1, 30, unique=False)",
        positional(0.1, options().precision(30).unique(false)),
    );
    t.check(
        "np.format_float_positional(1.5, sign=True, pad_left=5, pad_right=4)",
        positional(1.5, options().sign(true).pad_left(5).pad_right(4)),
    );
    t.check("np.format_float_positional(2.0, trim='k', min_digits=3)", {
        positional(2.0, options().trim(FloatTrim::Keep).min_digits(3))
    });
    t.check(
        "np.format_float_positional(2.0, 3, unique=False, trim='.')",
        positional(
            2.0,
            options().precision(3).unique(false).trim(FloatTrim::Zeros),
        ),
    );
    t.check(
        "np.format_float_positional(2.0, 3, unique=False, trim='0')",
        positional(
            2.0,
            options()
                .precision(3)
                .unique(false)
                .trim(FloatTrim::AllButOneZero),
        ),
    );
    t.check(
        "np.format_float_positional(2.0, 3, unique=False, trim='-')",
        positional(
            2.0,
            options()
                .precision(3)
                .unique(false)
                .trim(FloatTrim::ZerosAndPoint),
        ),
    );
    t.check(
        "np.format_float_scientific(1234.5678)",
        scientific(1234.5678, options()),
    );
    t.check(
        "np.format_float_scientific(np.float32(1e-5), 2)",
        np::format_float_scientific(1e-5f32, 2),
    );
    t.check(
        "np.format_float_scientific(1234.5678, exp_digits=4, pad_left=3, trim='-')",
        scientific(
            1234.5678,
            options()
                .exp_digits(4)
                .pad_left(3)
                .trim(FloatTrim::ZerosAndPoint),
        ),
    );
    t.check(
        "np.format_float_scientific(1.0, unique=False, precision=2, min_digits=1)",
        scientific(1.0, options().unique(false).precision(2).min_digits(1)),
    );
    t.fails(
        "np.format_float_positional(1.0, 2, min_digits=5)",
        positional(1.0, options().precision(2).min_digits(5)),
    );
    t.fails(
        "np.format_float_positional(1.0, 0, fractional=False)",
        positional(1.0, options().precision(0).fractional(false)),
    );
    t.fails_with(
        "np.format_float_positional(1.0, exp_digits=5)",
        positional(1.0, options().exp_digits(5)),
        "TypeError: format_float_positional() got an unexpected keyword argument 'exp_digits'",
    );
    t.fails(
        "np.format_float_scientific(1.0, pad_right=5)",
        scientific(1.0, options().pad_right(5)),
    );
    t.fails(
        "np.format_float_scientific(1.0, fractional=True)",
        scientific(1.0, options().fractional(true)),
    );
}
