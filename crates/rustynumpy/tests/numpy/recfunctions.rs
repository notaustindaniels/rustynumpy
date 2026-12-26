//! `np.lib.recfunctions`: functions for structured arrays.

use np::lib::recfunctions::{self as rfn, *};
use rustynumpy as np;

#[test]
fn dtypes() {
    let t = test!(dtypes);
    let a = t.given("a = np.array([(1, 'x', 1.5), (2, 'y', 2.5), (3, 'z', 3.5)], [('k', 'i4'), ('s', 'U3'), ('v', 'f8')])");
    let n = t.given("n = np.array([(1, (2.5, 3)), (4, (5.5, 6))], [('a', 'i4'), ('b', [('ba', 'f8'), ('bb', 'i8')])])");
    let flat = np::dtype(rfn::flatten_descr(&n.dtype()));
    t.check("np.dtype(list(rfn.flatten_descr(n.dtype)))", flat);
    t.check(
        "rfn.get_names_flat(n.dtype)",
        rfn::get_names_flat(&n.dtype()),
    );
    t.check("list(rfn.get_names(a.dtype))", {
        let names = rfn::get_names(&a.dtype());
        names.into_iter().map(|name| name.name).collect::<Vec<_>>()
    });
    let structure = rfn::get_fieldstructure(&n.dtype());
    t.check(
        "list(rfn.get_fieldstructure(n.dtype).items())",
        structure.into_iter().collect::<Vec<_>>(),
    );
    assert!(rfn::get_names_flat(&np::int64).is_empty());

    t.given("c = np.zeros(2, np.dtype('u1,<i8,<f4', align=True))");
    let gaps = rfn::repack_fields(np::dtype("u1,<i8,<f4").unwrap(), true).unwrap();
    let aligned = np::zeros(2, &gaps).unwrap();
    t.check("rfn.repack_fields(c)", rfn::repack_fields(&aligned, ()));
    t.check(
        "rfn.repack_fields(c.dtype)",
        rfn::repack_fields(&aligned.dtype(), ()),
    );
    t.check("rfn.repack_fields(c[['f0', 'f2']], align=True)", {
        rfn::repack_fields(aligned.fields(["f0", "f2"]).unwrap(), true)
    });
    t.given("d = np.zeros(2, [('a', 'u1'), ('b', c.dtype, 2)])");
    let pair = np::DType::subarray(gaps, 2).unwrap();
    let outer = np::zeros(2, [("a", np::uint8), ("b", pair)]).unwrap();
    t.check("rfn.repack_fields(d)", rfn::repack_fields(&outer, ()));
    t.check(
        "rfn.repack_fields(d, align=True)",
        rfn::repack_fields(&outer, true),
    );
    t.check("rfn.repack_fields(d, recurse=True)", {
        rfn::repack_fields(&outer, RepackFields::new().recurse(true))
    });
    t.check(
        "rfn.repack_fields(np.arange(3))",
        rfn::repack_fields(np::arange(3).unwrap(), ()),
    );
}

#[test]
fn fields() {
    let t = test!(fields);
    let a = t.given("a = np.array([(1, 'x', 1.5), (2, 'y', 2.5), (3, 'z', 3.5)], [('k', 'i4'), ('s', 'U3'), ('v', 'f8')])");
    let n = t.given("n = np.array([(1, (2.5, 3)), (4, (5.5, 6))], [('a', 'i4'), ('b', [('ba', 'f8'), ('bb', 'i8')])])");
    t.check(
        "rfn.append_fields(a, 'c', [7, 8, 9], usemask=False)",
        rfn::append_fields(&a, ("c", [7, 8, 9]), ()),
    );
    t.check("rfn.append_fields(a, 'c', np.arange(4), usemask=False)", {
        rfn::append_fields(&a, ("c", np::arange(4).unwrap()), ())
    });
    t.check(
        "rfn.append_fields(n, ['c', 'd'], [np.arange(4), [1.]], usemask=False)",
        { rfn::append_fields(&n, (("c", np::arange(4).unwrap()), ("d", [1.0])), ()) },
    );
    t.check(
        "rfn.append_fields(n, ['c', 'd'], [np.arange(4), [1.]], ['f4', 'i2'], usemask=False)",
        {
            rfn::append_fields(
                &n,
                (("c", np::arange(4).unwrap()), ("d", [1.0])),
                AppendFields::new().dtypes(["f4", "i2"]),
            )
        },
    );
    t.fails(
        "rfn.append_fields(a, 'k', [7, 8, 9], usemask=False)",
        rfn::append_fields(&a, ("k", [7, 8, 9]), ()),
    );
    assert_eq!(
        rfn::rec_append_fields(&a, ("c", [7, 8, 9]), ()).unwrap(),
        rfn::append_fields(&a, ("c", [7, 8, 9]), ()).unwrap()
    );

    t.check(
        "rfn.drop_fields(a, 's', usemask=False)",
        rfn::drop_fields(&a, "s"),
    );
    t.check(
        "rfn.drop_fields(n, 'ba', usemask=False)",
        rfn::drop_fields(&n, "ba"),
    );
    t.check(
        "rfn.drop_fields(n, ['ba', 'bb'], usemask=False)",
        rfn::drop_fields(&n, ["ba", "bb"]),
    );
    t.check(
        "rfn.drop_fields(n, ['a', 'b'], usemask=False)",
        rfn::drop_fields(&n, ["a", "b"]),
    );
    assert_eq!(
        rfn::rec_drop_fields(&a, "s").unwrap(),
        rfn::drop_fields(&a, "s").unwrap()
    );

    t.check("rfn.rename_fields(n, {'a': 'A', 'bb': 'BB', 'x': 'y'})", {
        rfn::rename_fields(&n, [("a", "A"), ("bb", "BB"), ("x", "y")])
    });

    let mut target = t.given("e = np.zeros(4, [('v', 'f4'), ('k', 'i8'), ('x', 'U2')])");
    rfn::recursive_fill_fields(&a, &mut target).unwrap();
    t.check("rfn.recursive_fill_fields(a, e)", target.view());
    let mut target = t.given("g = np.ones(3, [('v', 'f4'), ('x', 'i8')])");
    rfn::assign_fields_by_name(&mut target, &a, false).unwrap();
    t.check(
        "[rfn.assign_fields_by_name(g, a, zero_unassigned=False), g][1]",
        target.view(),
    );
    rfn::assign_fields_by_name(&mut target, &a, true).unwrap();
    t.check("[rfn.assign_fields_by_name(g, a), g][1]", target.view());
    t.check(
        "rfn.require_fields(a, [('v', 'f4'), ('u', 'i2'), ('k', 'i4')])",
        { rfn::require_fields(&a, [("v", "f4"), ("u", "i2"), ("k", "i4")]) },
    );
}

#[test]
fn unstructured() {
    let t = test!(unstructured);
    let n = t.given("n = np.array([(1, (2.5, 3)), (4, (5.5, 6))], [('a', 'i4'), ('b', [('ba', 'f8'), ('bb', 'i8')])])");
    let c = t.given("c = np.array([(1, 2, 5), (4, 5, 7), (7, 8, 11)], 'i4,f4,f8')");
    t.check(
        "rfn.structured_to_unstructured(c)",
        rfn::structured_to_unstructured(&c, ()),
    );
    t.check(
        "rfn.structured_to_unstructured(c, 'c8')",
        rfn::structured_to_unstructured(&c, "c8"),
    );
    t.check(
        "rfn.structured_to_unstructured(n)",
        rfn::structured_to_unstructured(&n, ()),
    );
    t.check("rfn.structured_to_unstructured(c[0:0])", {
        rfn::structured_to_unstructured(c.get(0..0).unwrap(), ())
    });
    let d =
        t.given("d = np.ones((2, 3), [('x', 'f8'), ('g', 'i4', (2, 2)), ('z', [('y', 'u1')])])");
    t.check(
        "rfn.structured_to_unstructured(d)",
        rfn::structured_to_unstructured(&d, ()),
    );
    t.fails(
        "rfn.structured_to_unstructured(np.zeros(2))",
        rfn::structured_to_unstructured([0.0, 0.0], ()),
    );
    t.fails("rfn.structured_to_unstructured(np.zeros(2, []))", {
        let none: [(&str, &str); 0] = [];
        rfn::structured_to_unstructured(np::zeros(2, none).unwrap(), ())
    });
    // Fields next to each other share their memory.
    let points = t.given("p = np.array([(1, 2), (3, 4)], [('x', 'f8'), ('y', 'f8')])");
    let view = rfn::structured_to_unstructured(&points, ()).unwrap();
    assert!(np::shares_memory(&points, &view).unwrap());
    t.check("rfn.structured_to_unstructured(p)", view.view());

    let e = t.given("e = np.arange(12).reshape(2, 6)");
    t.check(
        "rfn.unstructured_to_structured(e)",
        rfn::unstructured_to_structured(&e, ()),
    );
    let names = UnstructuredToStructured::new().names(["a", "b", "c", "d", "e", "f"]);
    t.check("rfn.unstructured_to_structured(e, names=list('abcdef'))", {
        rfn::unstructured_to_structured(&e, names)
    });
    t.check(
        "rfn.unstructured_to_structured(e, [('x', 'f8'), ('g', 'i4', (2, 2)), ('z', 'u1')])",
        {
            let grid = np::dtype("(2,2)i4").unwrap();
            rfn::unstructured_to_structured(&e, [("x", np::float64), ("g", grid), ("z", np::uint8)])
        },
    );
    t.fails(
        "rfn.unstructured_to_structured(e, 'i4,i4')",
        rfn::unstructured_to_structured(&e, "i4,i4"),
    );
    let error = rfn::unstructured_to_structured(&e, "i4").unwrap_err();
    assert_eq!(error.kind(), np::ErrorKind::Value);
    t.fails(
        "rfn.unstructured_to_structured(np.array(1))",
        rfn::unstructured_to_structured(1, ()),
    );

    t.check(
        "rfn.apply_along_fields(np.mean, c)",
        rfn::apply_along_fields(|x, axis| np::mean(x, axis), &c),
    );
    t.check("rfn.apply_along_fields(np.max, c[['f0', 'f2']])", {
        rfn::apply_along_fields(|x, axis| np::max(x, axis), c.fields(["f0", "f2"]).unwrap())
    });
}

#[test]
fn merge() {
    let t = test!(merge);
    let a = t.given("a = np.array([(1, 'x', 1.5), (2, 'y', 2.5), (3, 'z', 3.5)], [('k', 'i4'), ('s', 'U3'), ('v', 'f8')])");
    let b = t.given("b = np.array([(2, 'p', 20), (3, 'q', 30), (4, 'r', 40)], [('k', 'i4'), ('s', 'U5'), ('w', 'i8')])");
    let n = t.given("n = np.array([(1, (2.5, 3)), (4, (5.5, 6))], [('a', 'i4'), ('b', [('ba', 'f8'), ('bb', 'i8')])])");
    t.check(
        "rfn.merge_arrays((np.array([1, 2]), np.array([10., 20, 30])))",
        { rfn::merge_arrays((np::array([1, 2]), np::array([10.0, 20.0, 30.0])), ()) },
    );
    t.check(
        "rfn.merge_arrays((np.arange(3), ['a'], np.array(['2001-01-01'], 'M8[D]')))",
        {
            rfn::merge_arrays(
                (
                    np::arange(3).unwrap(),
                    ["a"],
                    np::datetime64("2001-01-01", ()).unwrap(),
                ),
                (),
            )
        },
    );
    t.check("rfn.merge_arrays((np.arange(3), [1]), fill_value=7)", {
        rfn::merge_arrays((np::arange(3).unwrap(), [1]), 7)
    });
    t.check("rfn.merge_arrays((a, n))", rfn::merge_arrays([&a, &n], ()));
    let flat = || MergeArrays::new().flatten(true);
    t.check("rfn.merge_arrays((a, b[['w']]), flatten=True)", {
        rfn::merge_arrays((&a, b.fields(["w"]).unwrap()), flat())
    });
    t.check(
        "rfn.merge_arrays((n, np.array([1, 2])), flatten=True)",
        rfn::merge_arrays((&n, [1, 2]), flat()),
    );
    t.check("rfn.merge_arrays(n)", rfn::merge_arrays(&n, ()));
    t.fails(
        "rfn.merge_arrays((a, b), flatten=True)",
        rfn::merge_arrays([&a, &b], flat()),
    );
}

#[test]
fn stack() {
    let t = test!(stack);
    let a = t.given("a = np.array([(1, 'x', 1.5), (2, 'y', 2.5), (3, 'z', 3.5)], [('k', 'i4'), ('s', 'U3'), ('v', 'f8')])");
    let b = t.given("b = np.array([(2, 'p', 20), (3, 'q', 30), (4, 'r', 40)], [('k', 'i4'), ('s', 'U5'), ('w', 'i8')])");
    let (a2, b2) = (a.fields(["k", "v"]).unwrap(), b.fields(["k", "w"]).unwrap());
    t.check(
        "rfn.stack_arrays((a[['k', 'v']], b[['k', 'w']]), usemask=False)",
        rfn::stack_arrays([&a2, &b2], ()),
    );
    t.check(
        "rfn.stack_arrays((np.array([1, 2]), b[['k', 'w']]), usemask=False)",
        { rfn::stack_arrays((np::array([1, 2]), &b2), ()) },
    );
    t.check(
        "rfn.stack_arrays((a[['k', 'v']], b[['k', 'w']]), {'v': -1, 'w': -2}, usemask=False)",
        {
            rfn::stack_arrays(
                [&a2, &b2],
                StackArrays::new().defaults((("v", -1), ("w", -2))),
            )
        },
    );
    t.check(
        "rfn.stack_arrays(a, usemask=False)",
        rfn::stack_arrays([&a], ()),
    );
    t.fails(
        "rfn.stack_arrays((a, b), usemask=False)",
        rfn::stack_arrays([&a, &b], ()),
    );
    t.check(
        "rfn.stack_arrays((a, b), usemask=False, autoconvert=True)",
        { rfn::stack_arrays([&a, &b], StackArrays::new().autoconvert(true)) },
    );
}

#[test]
fn duplicates() {
    let t = test!(duplicates);
    let a = t.given(
        "a = np.array([(1, 1.5), (2, 1.5), (1, 1.5), (0, 3), (2, 7)], [('i', 'i4'), ('x', 'f8')])",
    );
    t.check(
        "np.asarray(rfn.find_duplicates(np.ma.array(a)))",
        rfn::find_duplicates(&a, ()),
    );
    t.check(
        "np.asarray(rfn.find_duplicates(np.ma.array(a), 'i'))",
        rfn::find_duplicates(&a, "i"),
    );
    t.check(
        "tuple(map(np.asarray, rfn.find_duplicates(np.ma.array(a), 'i', return_index=True)))",
        rfn::find_duplicates_with_index(&a, "i"),
    );
}

#[test]
fn join() {
    let t = test!(join);
    let a = t.given("a = np.array([(1, 'x', 1.5), (2, 'y', 2.5), (3, 'z', 3.5)], [('k', 'i4'), ('s', 'U3'), ('v', 'f8')])");
    let b = t.given("b = np.array([(2, 'p', 20), (3, 'q', 30), (4, 'r', 40)], [('k', 'i4'), ('s', 'U5'), ('w', 'i8')])");
    let (a2, b2) = (a.fields(["k", "v"]).unwrap(), b.fields(["k", "w"]).unwrap());
    let options = JoinBy::new;
    t.check(
        "rfn.join_by('k', a, b, usemask=False)",
        rfn::join_by("k", &a, &b, ()),
    );
    t.check(
        "rfn.join_by('k', a, b, 'outer', usemask=False)",
        rfn::join_by("k", &a, &b, JoinType::Outer),
    );
    t.check("rfn.join_by('k', a, b, 'leftouter', usemask=False)", {
        rfn::join_by("k", &a, &b, JoinType::LeftOuter)
    });
    t.check(
        "rfn.join_by('k', a, b, r1postfix='_a', r2postfix='_b', usemask=False)",
        { rfn::join_by("k", &a, &b, options().r1postfix("_a").r2postfix("_b")) },
    );
    t.check("rfn.join_by('k', a[['k', 'v']], b[['k', 'w']], 'outer', defaults={'v': -1, 'w': -2}, usemask=False)", {
        rfn::join_by("k", &a2, &b2, options().jointype(JoinType::Outer).defaults((("v", -1), ("w", -2))))
    });
    t.check("rfn.join_by(['k', 's'], a, b, 'outer', usemask=False)", {
        rfn::join_by(["k", "s"], &a, &b, JoinType::Outer)
    });
    t.fails("rfn.join_by('x', a, b)", rfn::join_by("x", &a, &b, ()));
    t.fails("rfn.join_by('w', a, b)", rfn::join_by("w", &a, &b, ()));
    t.fails(
        "rfn.join_by(['k', 'k'], a, b)",
        rfn::join_by(["k", "k"], &a, &b, ()),
    );
    t.fails("rfn.join_by('k', a, b, r1postfix='', r2postfix='')", {
        rfn::join_by("k", &a, &b, options().r1postfix("").r2postfix(""))
    });
    assert_eq!(
        rfn::rec_join("k", &a, &b, ()).unwrap(),
        rfn::join_by("k", &a, &b, ()).unwrap()
    );
}
