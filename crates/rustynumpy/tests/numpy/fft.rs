//! `np.fft`: discrete Fourier transforms.

use np::fft::{self, Fft, Fftn, Norm};
use rustynumpy as np;

#[test]
fn one_axis() {
    let t = test!(one_axis);
    let a = t.given("a = rng.normal(size=(3, 6))");
    let z = t.given("z = a + 1j * a[::-1]");
    let f = t.given("f = a.astype('f4')");
    let i = t.given("i = rng.integers(-9, 9, size=7)");
    t.check("np.fft.fft(a)", fft::fft(&a, ()));
    t.check("np.fft.fft(z)", fft::fft(&z, ()));
    t.check("np.fft.fft(f)", fft::fft(&f, ()));
    t.check("np.fft.fft(a.astype('f2'))", {
        fft::fft(a.astype(np::float16).unwrap(), ())
    });
    t.check("np.fft.fft(z.astype('c8'), norm='ortho')", {
        fft::fft(
            z.astype(np::complex64).unwrap(),
            Fft::new().norm(Norm::Ortho),
        )
    });
    t.check("np.fft.fft(i)", fft::fft(&i, ()));
    t.check("np.fft.fft([True, False])", fft::fft([true, false], ()));
    t.check("np.fft.fft(a, 4)", fft::fft(&a, 4));
    t.check("np.fft.fft(a, 9)", fft::fft(&a, 9));
    t.check(
        "np.fft.fft(a, 5, axis=0)",
        fft::fft(&a, Fft::new().n(5).axis(0)),
    );
    t.check("np.fft.fft(a, norm='forward')", {
        fft::fft(&a, Fft::new().norm(Norm::Forward))
    });
    t.check("np.fft.fft(f, norm='forward')", {
        fft::fft(&f, Fft::new().norm(Norm::Forward))
    });
    t.check("np.fft.fft(a, norm='backward')", {
        fft::fft(&a, Fft::new().norm(Norm::Backward))
    });
    t.fails("np.fft.fft(a, 0)", fft::fft(&a, 0));
    t.fails("np.fft.fft(a, -3)", fft::fft(&a, -3));
    t.fails("np.fft.fft([])", fft::fft([0.0; 0], ()));
    t.fails("np.fft.fft(['a'])", fft::fft(["a"], ()));
    t.fails_with(
        "np.fft.fft(a, axis=2)",
        fft::fft(&a, Fft::new().axis(2)),
        "AxisError: axis 2 is out of bounds for array of dimension 2",
    );
    t.fails_with(
        "np.fft.fft(2)",
        fft::fft(2, ()),
        "AxisError: axis -1 is out of bounds for array of dimension 0",
    );
    t.check("np.fft.fft(np.ones((0, 3)))", {
        fft::fft(np::ones((0, 3), ()).unwrap(), ())
    });

    t.check("np.fft.ifft(a)", fft::ifft(&a, ()));
    t.check("np.fft.ifft(z, 5)", fft::ifft(&z, 5));
    t.check("np.fft.ifft(z, axis=0, norm='ortho')", {
        fft::ifft(&z, Fft::new().axis(0).norm(Norm::Ortho))
    });
    t.check("np.fft.ifft(z, norm='forward')", {
        fft::ifft(&z, Fft::new().norm(Norm::Forward))
    });

    t.check("np.fft.rfft(a)", fft::rfft(&a, ()));
    t.check("np.fft.rfft(i)", fft::rfft(&i, ()));
    t.check("np.fft.rfft(f, 5)", fft::rfft(&f, 5));
    t.check("np.fft.rfft(a, 1)", fft::rfft(&a, 1));
    t.check("np.fft.rfft(a, axis=0, norm='ortho')", {
        fft::rfft(&a, Fft::new().axis(0).norm(Norm::Ortho))
    });
    t.fails("np.fft.rfft(z)", fft::rfft(&z, ()));

    t.check("np.fft.irfft(z)", fft::irfft(&z, ()));
    t.check("np.fft.irfft(z.astype('c8'))", {
        fft::irfft(z.astype(np::complex64).unwrap(), ())
    });
    t.check("np.fft.irfft(z, 11)", fft::irfft(&z, 11));
    t.check("np.fft.irfft(a, 4, axis=0, norm='forward')", {
        fft::irfft(&a, Fft::new().n(4).axis(0).norm(Norm::Forward))
    });
    t.fails("np.fft.irfft([1])", fft::irfft([1], ()));

    t.check("np.fft.hfft(z)", fft::hfft(&z, ()));
    t.check("np.fft.hfft(a, 5)", fft::hfft(&a, 5));
    t.check("np.fft.hfft(z, norm='ortho')", {
        fft::hfft(&z, Fft::new().norm(Norm::Ortho))
    });
    t.check("np.fft.hfft(z, norm='forward')", {
        fft::hfft(&z, Fft::new().norm(Norm::Forward))
    });
    t.check("np.fft.ihfft(a)", fft::ihfft(&a, ()));
    t.check("np.fft.ihfft(a, 5, axis=0, norm='forward')", {
        fft::ihfft(&a, Fft::new().n(5).axis(0).norm(Norm::Forward))
    });
    t.fails("np.fft.ihfft(z)", fft::ihfft(&z, ()));
}

#[test]
fn several_axes() {
    let t = test!(several_axes);
    let a = t.given("a = rng.normal(size=(3, 4, 5))");
    let z = t.given("z = a + 1j * a[::-1]");
    let f = t.given("f = a.astype('f4')");
    let first = || Fftn::new().axes((0, 1));
    t.check("np.fft.fftn(a)", fft::fftn(&a, ()));
    t.check("np.fft.fftn(f)", fft::fftn(&f, ()));
    t.check("np.fft.fftn(z, axes=(0, 1))", fft::fftn(&z, first()));
    t.check(
        "np.fft.fftn(z, axes=(1,))",
        fft::fftn(&z, Fftn::new().axes([1])),
    );
    t.check("np.fft.fftn(z, (2, 6), axes=(0, 1))", {
        fft::fftn(&z, first().s((2, 6)))
    });
    t.check("np.fft.fftn(z, (-1, 6), axes=(0, 1))", {
        fft::fftn(&z, first().s((-1, 6)))
    });
    t.check("np.fft.fftn(z, (2, 6), axes=(2, 2))", {
        fft::fftn(&z, Fftn::new().s((2, 6)).axes((2, 2)))
    });
    t.check("np.fft.fftn(a, (2, 6))", fft::fftn(&a, (2, 6)));
    t.check("np.fft.fftn(a, norm='ortho')", {
        fft::fftn(&a, Fftn::new().norm(Norm::Ortho))
    });
    t.fails("np.fft.fftn(a, (2, 6), axes=(0,))", {
        fft::fftn(&a, Fftn::new().s((2, 6)).axes([0]))
    });
    t.fails("np.fft.fftn(a, (2, 0), axes=(0, 1))", {
        fft::fftn(&a, first().s((2, 0)))
    });
    t.fails_with(
        "np.fft.fftn(a, axes=(0, 3))",
        fft::fftn(&a, Fftn::new().axes((0, 3))),
        "AxisError: axis 3 is out of bounds for array of dimension 3",
    );
    t.check("np.fft.ifftn(z)", fft::ifftn(&z, ()));
    t.check("np.fft.ifftn(z, (2, 6), axes=(0, 1), norm='forward')", {
        fft::ifftn(&z, first().s((2, 6)).norm(Norm::Forward))
    });

    t.check("np.fft.fft2(a)", fft::fft2(&a, ()));
    t.check("np.fft.fft2(z, (6, 3))", fft::fft2(&z, (6, 3)));
    t.check("np.fft.fft2(z, axes=(0, 1))", fft::fft2(&z, first()));
    t.check("np.fft.ifft2(z)", fft::ifft2(&z, ()));
    t.check("np.fft.ifft2(z, (6, 3), norm='ortho')", {
        fft::ifft2(&z, Fftn::new().s((6, 3)).norm(Norm::Ortho))
    });
    t.fails("np.fft.fft2(a, (6,))", fft::fft2(&a, 6));

    t.check("np.fft.rfftn(a)", fft::rfftn(&a, ()));
    t.check("np.fft.rfftn(f, (6, 4), axes=(0, 1))", {
        fft::rfftn(&f, first().s((6, 4)))
    });
    t.fails("np.fft.rfftn(z)", fft::rfftn(&z, ()));
    t.check("np.fft.rfft2(a)", fft::rfft2(&a, ()));
    t.check("np.fft.rfft2(a, axes=(0, 1), norm='forward')", {
        fft::rfft2(&a, first().norm(Norm::Forward))
    });
    t.check("np.fft.rfft2(a, (2, -1))", fft::rfft2(&a, (2, -1)));

    t.check("np.fft.irfftn(z)", fft::irfftn(&z, ()));
    t.check("np.fft.irfftn(z, (3, 4, 9), axes=(0, 1, 2))", {
        fft::irfftn(&z, Fftn::new().s((3, 4, 9)).axes((0, 1, 2)))
    });
    t.check("np.fft.irfftn(z, (3, -1), axes=(0, 1))", {
        fft::irfftn(&z, first().s((3, -1)))
    });
    t.check("np.fft.irfft2(z)", fft::irfft2(&z, ()));
    t.check("np.fft.irfft2(z, (4, 9), norm='ortho')", {
        fft::irfft2(&z, Fftn::new().s((4, 9)).norm(Norm::Ortho))
    });
    t.fails("np.fft.irfftn(np.ones((2, 1)))", {
        fft::irfftn(np::ones((2, 1), ()).unwrap(), ())
    });
    t.fails_with(
        "np.fft.rfftn(2.0)",
        fft::rfftn(2.0, ()),
        "IndexError: at least 1 axis must be transformed",
    );
    t.fails_with(
        "np.fft.irfftn(2.0)",
        fft::irfftn(2.0, ()),
        "IndexError: at least 1 axis must be transformed",
    );
    t.check("np.fft.fftn(np.array(2.0))", fft::fftn(np::array(2.0), ()));
}

#[test]
fn helpers() {
    let t = test!(helpers);
    t.check("np.fft.fftfreq(8, 0.1)", fft::fftfreq(8, 0.1));
    t.check("np.fft.fftfreq(7)", fft::fftfreq(7, ()));
    t.check("np.fft.fftfreq(1, d=2)", fft::fftfreq(1, 2));
    t.fails_with(
        "np.fft.fftfreq(0)",
        fft::fftfreq(0, ()),
        "ZeroDivisionError: division by zero",
    );
    t.fails_with(
        "np.fft.fftfreq(3, 0.0)",
        fft::fftfreq(3, 0.0),
        "ZeroDivisionError: division by zero",
    );
    t.fails("np.fft.fftfreq(-3)", fft::fftfreq(-3, ()));
    t.check("np.fft.rfftfreq(8, 0.1)", fft::rfftfreq(8, 0.1));
    t.check("np.fft.rfftfreq(7)", fft::rfftfreq(7, ()));
    t.check("np.fft.rfftfreq(-3)", fft::rfftfreq(-3, ()));
    let a = t.given("a = np.arange(30).reshape(5, 6)");
    t.check("np.fft.fftshift(a)", fft::fftshift(&a, ()));
    t.check("np.fft.fftshift(a, 0)", fft::fftshift(&a, 0));
    t.check("np.fft.fftshift(a, (0, -1))", fft::fftshift(&a, (0, -1)));
    t.check("np.fft.ifftshift(a)", fft::ifftshift(&a, ()));
    t.check("np.fft.ifftshift(a, 0)", fft::ifftshift(&a, 0));
    t.fails_with(
        "np.fft.fftshift(a, 2)",
        fft::fftshift(&a, 2),
        "AxisError: axis 2 is out of bounds for array of dimension 2",
    );
}
