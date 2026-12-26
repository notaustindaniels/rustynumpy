//! `einsum` and `einsum_path`.

use np::{Array, ArrayView, Einsum, Order};
use rustynumpy as np;

#[test]
fn einsum() {
    let t = test!(einsum);
    let a = t.given("a = rng.integers(-9, 9, size=(3, 4))");
    let b = t.given("b = rng.normal(size=(4, 5))");
    let v = t.given("v = rng.normal(size=4)");
    let s = t.given("s = rng.normal(size=(2, 3, 3))");
    t.check("np.einsum('ij->ji', a)", np::einsum("ij->ji", &a, ()));
    t.check("np.einsum('ij', a)", np::einsum("ij", &a, ()));
    t.check("np.einsum('ba', a)", np::einsum("ba", &a, ()));
    t.check("np.einsum('ij->', a)", np::einsum("ij->", &a, ()));
    t.check(
        "np.einsum('...ii->...i', s)",
        np::einsum("...ii->...i", &s, ()),
    );
    t.check(
        "np.einsum('ij,jk', a, b)",
        np::einsum("ij,jk", [&a, &b], ()),
    );
    t.check("np.einsum('ij, jk -> ki', a, b)", {
        np::einsum("ij, jk -> ki", (&a, &b), ())
    });
    t.check("np.einsum('i,i', v, v)", np::einsum("i,i", (&v, &v), ()));
    t.check("np.einsum('ij,j,->i', a, v, 3)", {
        np::einsum("ij,j,->i", (&a, &v, 3), ())
    });
    t.check(
        "np.einsum('...,...', a, 2)",
        np::einsum("...,...", (&a, 2), ()),
    );
    t.check(
        "np.einsum('ij,j->i', a, v, dtype='f4', casting='unsafe')",
        {
            let options = Einsum::new().dtype(np::float32);
            np::einsum("ij,j->i", (&a, &v), options.casting(np::Casting::Unsafe))
        },
    );
    t.fails("np.einsum('ij,j->i', a, v, dtype='f4')", {
        np::einsum("ij,j->i", (&a, &v), Einsum::new().dtype(np::float32))
    });
    let fortran = np::einsum("ij,jk", [&a, &b], Einsum::new().order(Order::F));
    assert!(fortran.unwrap().is_f_contiguous());
    t.check(
        "np.einsum('i->i', [1, 2])",
        np::einsum("i->i", ([1, 2],), ()),
    );
    t.fails(
        "np.einsum('ij,jk', a, a)",
        np::einsum("ij,jk", (&a, &a), ()),
    );
    t.fails("np.einsum('ij', v)", np::einsum("ij", &v, ()));
    t.fails("np.einsum('i,i', v)", np::einsum("i,i", &v, ()));
    t.fails("np.einsum('i->j', v)", np::einsum("i->j", &v, ()));
    t.fails("np.einsum('i->ii', v)", np::einsum("i->ii", &v, ()));
    t.fails("np.einsum('i%', v)", np::einsum("i%", &v, ()));
    t.fails("np.einsum('i..->i', v)", np::einsum("i..->i", &v, ()));
}

#[test]
fn optimized() {
    let t = test!(optimized);
    let a = t.given("a = rng.normal(size=(2, 3))");
    let b = t.given("b = rng.normal(size=(3, 4))");
    let c = t.given("c = rng.normal(size=(4, 5))");
    let d = t.given("d = rng.integers(-9, 9, size=(5, 2))");
    let s = t.given("s = rng.normal(size=(2, 3, 3))");
    let one = t.given("one = rng.normal(size=(1, 3))");
    let f = t.given("f = b.astype('f4')");
    t.check("np.einsum('ij,jk,kl', a, b, c, optimize=True)", {
        np::einsum("ij,jk,kl", (&a, &b, &c), true)
    });
    t.check("np.einsum('ij,jk,kl', a, b, c, optimize=False)", {
        np::einsum("ij,jk,kl", (&a, &b, &c), false)
    });
    t.check(
        "np.einsum('ij,jk,kl,lm->mi', a, b, c, d, optimize='optimal')",
        { np::einsum("ij,jk,kl,lm->mi", [&a, &b, &c, &d], "optimal") },
    );
    t.check("np.einsum('ij,jk,kl,li', a, b, c, d, optimize='greedy')", {
        np::einsum("ij,jk,kl,li", [&a, &b, &c, &d], "greedy")
    });
    t.check("np.einsum('ij,jk,kl', a, b, c, optimize=('greedy', 7))", {
        np::einsum("ij,jk,kl", (&a, &b, &c), ("greedy", 7))
    });
    t.check(
        "np.einsum('ij,jk,kl', a, b, c, optimize=['einsum_path', (0, 1), (0, 1)])",
        { np::einsum("ij,jk,kl", (&a, &b, &c), vec![vec![0, 1], vec![0, 1]]) },
    );
    t.check("np.einsum('ij,ij->ij', a, a, optimize=True)", {
        np::einsum("ij,ij->ij", (&a, &a), true)
    });
    t.check("np.einsum('ij,kl->ljki', a, d, optimize=True)", {
        np::einsum("ij,kl->ljki", (&a, &d), true)
    });
    t.check("np.einsum('ijk,ikl->ilj', s, s, optimize=True)", {
        np::einsum("ijk,ikl->ilj", (&s, &s), true)
    });
    t.check("np.einsum('ijj,jk->i', s, b, optimize=True)", {
        np::einsum("ijj,jk->i", (&s, &b), true)
    });
    t.check("np.einsum('ij,ij->ij', a, one, optimize=True)", {
        np::einsum("ij,ij->ij", (&a, &one), true)
    });
    t.check("np.einsum('ij,kj->ik', one, a, optimize=True)", {
        np::einsum("ij,kj->ik", (&one, &a), true)
    });
    t.check("np.einsum('ij,ik,kj->ij', one, a, s[0], optimize=True)", {
        np::einsum("ij,ik,kj->ij", (&one, &a, s.get(0).unwrap()), true)
    });
    t.check("np.einsum('...ij,jk,...->...k', s, b, 2, optimize=True)", {
        np::einsum("...ij,jk,...->...k", (&s, &b, 2), true)
    });
    t.check(
        "np.einsum('ij,jk', a, f, dtype='f4', casting='same_kind', optimize=True)",
        {
            let options = Einsum::new().dtype(np::float32).optimize(true);
            let options = options.casting(np::Casting::SameKind);
            np::einsum("ij,jk", (&a, &f), options)
        },
    );
    for (order, is_fortran) in [(Order::F, true), (Order::C, false), (Order::A, false)] {
        let options = Einsum::new().order(order).optimize(true);
        let product = np::einsum("ij,jk->ki", (&a, &b), options).unwrap();
        assert_eq!(product.is_f_contiguous(), is_fortran);
        assert_eq!(product.is_c_contiguous(), !is_fortran);
    }
    t.check(
        "np.einsum('ij', a, optimize=True)",
        np::einsum("ij", &a, true),
    );
    t.fails("np.einsum('ij,jk', a, a, optimize=True)", {
        np::einsum("ij,jk", (&a, &a), true)
    });
    t.fails(
        "np.einsum('ij,jk,kl', a, b, c, optimize=['einsum_path', (0, 1)])",
        { np::einsum("ij,jk,kl", (&a, &b, &c), vec![vec![0, 1]]) },
    );
    t.fails(
        "np.einsum('ij,jk', a, b, optimize=['einsum_path', (0, 5)])",
        { np::einsum("ij,jk", (&a, &b), vec![vec![0, 5]]) },
    );
    t.fails_with(
        "np.einsum('ij,jk,kl', a, b, c, optimize='best')",
        np::einsum("ij,jk,kl", (&a, &b, &c), "best"),
        "KeyError: Path name best not found",
    );
}

#[test]
fn einsum_path() {
    let t = test!(einsum_path);
    let i = t.given("i = np.ones((10, 10))");
    let a = t.given("a = np.ones((10, 10, 10, 10))");
    let b = t.given("b = np.ones((2, 30))");
    let c = t.given("c = np.ones((30, 4, 5))");
    let d = t.given("d = np.ones((5, 2))");
    let e = t.given("e = np.ones(4)");
    // NumPy's paths begin with a string, and have tuples.
    let four = "ea,fb,abcd,gc,hd->efgh";
    let operands: [&Array; 5] = [&i, &i, &a, &i, &i];
    t.check(
        "np.einsum_path('ea,fb,abcd,gc,hd->efgh', i, i, a, i, i)[1]",
        { np::einsum_path(four, operands, ()).map(|r| r.1) },
    );
    t.check(
        "np.einsum_path('ea,fb,abcd,gc,hd->efgh', i, i, a, i, i, optimize='optimal')[1]",
        np::einsum_path(four, operands, "optimal").map(|r| r.1),
    );
    t.check(
        "np.einsum_path('ea,fb,abcd,gc,hd->efgh', i, i, a, i, i, optimize=False)[1]",
        np::einsum_path(four, operands, false).map(|r| r.1),
    );
    t.check(
        "np.einsum_path('ea,fb,abcd,gc,hd->efgh', i, i, a, i, i, optimize=('greedy', 100))[1]",
        np::einsum_path(four, operands, ("greedy", 100)).map(|r| r.1),
    );
    let (path, _) = np::einsum_path(four, operands, ()).unwrap();
    assert_eq!(path, [[0, 2], [0, 3], [0, 2], [0, 1]]);
    let mixed = [&b, &c, &d, &e, &d];
    t.check(
        "np.einsum_path('ij,jkl,lm,k,ni', b, c, d, e, d, optimize='optimal')[1]",
        np::einsum_path("ij,jkl,lm,k,ni", mixed, "optimal").map(|r| r.1),
    );
    t.check(
        "np.einsum_path('ij,jkl,lm,k,ni', b, c, d, e, d, optimize='greedy')[1]",
        np::einsum_path("ij,jkl,lm,k,ni", mixed, "greedy").map(|r| r.1),
    );
    t.check("np.einsum_path('ij,jkl,lm->', b, c, d)[1]", {
        np::einsum_path("ij,jkl,lm->", [&b, &c, &d], ()).map(|r| r.1)
    });
    t.check("np.einsum_path('i,j,k', e, e, e)[1]", {
        np::einsum_path("i,j,k", [&e, &e, &e], ()).map(|r| r.1)
    });
    t.check("np.einsum_path('i,j,k->', e, e, e)[1]", {
        np::einsum_path("i,j,k->", [&e, &e, &e], ()).map(|r| r.1)
    });
    t.check("np.einsum_path('i', e)[1]", {
        np::einsum_path("i", &e, ()).map(|r| r.1)
    });

    let none: [ArrayView; 0] = [];
    t.fails("np.einsum_path('')", np::einsum_path("", none, ()));
    t.fails("np.einsum_path('i,i', e)", np::einsum_path("i,i", &e, ()));
    t.fails("np.einsum_path('i%', e)", np::einsum_path("i%", &e, ()));
    t.fails("np.einsum_path('i-', e)", np::einsum_path("i-", &e, ()));
    t.fails("np.einsum_path('i->i->', e)", {
        np::einsum_path("i->i->", &e, ())
    });
    t.fails("np.einsum_path('i->j', e)", np::einsum_path("i->j", &e, ()));
    t.fails(
        "np.einsum_path('i->ii', e)",
        np::einsum_path("i->ii", &e, ()),
    );
    t.fails("np.einsum_path('i..', e)", np::einsum_path("i..", &e, ()));
    t.fails(
        "np.einsum_path('ij...', e)",
        np::einsum_path("ij...", &e, ()),
    );
    t.fails("np.einsum_path('ij,jk', b, d)", {
        np::einsum_path("ij,jk", [&b, &d], ())
    });
    t.fails_with(
        "np.einsum_path('ij', e)",
        np::einsum_path("ij", &e, ()),
        "ValueError: Einstein sum subscript ij does not contain the correct number of indices for \
         operand 0.",
    );
}
