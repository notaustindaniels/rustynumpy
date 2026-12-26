//! Buffered iterators.

use super::*;

#[test]
fn sizes_of_buffered_loops() {
    let c = arange(&[30], "i8");
    let buffered = IterFlags::BUFFERED | IterFlags::EXTERNAL_LOOP;
    let growing = buffered | IterFlags::GROWINNER;
    let lens = |op: IterOperand, flags, buffer_size| {
        sizes(&mut build(&[op], flags, Order::Keep, with_buffer(buffer_size)).unwrap())
    };
    for flags in [buffered, growing] {
        assert_eq!(lens(op_as(&c, R, "f8"), flags, 7), [7, 7, 7, 7, 2]);
        assert_eq!(lens(op_as(&c, R, "f8"), flags, 100), [30]);
    }
    assert_eq!(lens(op(&c, R), buffered, 7), [7, 7, 7, 7, 2]);
    assert_eq!(lens(op(&c, R), growing, 7), [30]);

    let b = arange(&[2, 3, 4], "f8");
    let every_other = slice(&b, 2, 0, 2, 2);
    let mut it = build(
        &[op(&every_other, R)],
        buffered,
        Order::Keep,
        with_buffer(5),
    )
    .unwrap();
    assert_eq!(
        chunks(&mut it),
        [
            vec![0., 2., 4., 6., 8.],
            vec![10., 12., 14., 16., 18.],
            vec![20., 22.]
        ]
    );
    let row = arange(&[4], "f8");
    let ops = [op_as(&reverse(&b, 1), R, "f4"), op(&row, R)];
    for (buffer_size, expected) in [(5, vec![4; 6]), (0, vec![24])] {
        let mut it = build(&ops, buffered, Order::Keep, with_buffer(buffer_size)).unwrap();
        assert_eq!(sizes(&mut it), expected);
    }
    let ranged = buffered | IterFlags::RANGED;
    let mut it = build(&[op_as(&b, R, "f4")], ranged, Order::Keep, with_buffer(6)).unwrap();
    it.reset_to_iter_index_range(4, 20).unwrap();
    let range = |start: i32, end: i32| (start..end).map(f64::from).collect::<Vec<_>>();
    assert_eq!(
        chunks(&mut it),
        [range(4, 10), range(10, 16), range(16, 20)]
    );
}

#[test]
fn buffers_are_written_back() {
    let a = arange(&[2, 3], ">i2");
    let target = a.reversed();
    let scalar = arange(&[], "f8");
    let ops = [op(&scalar, R), op_as(&target, RW, "f8")];
    for (buffer_size, external) in [(0, true), (1, true), (4, true), (0, false), (4, false)] {
        let mut flags = IterFlags::BUFFERED;
        flags.set(IterFlags::EXTERNAL_LOOP, external);
        // SAFETY: the array lives until the end.
        let mut it = unsafe {
            let options = with_buffer(buffer_size);
            NdIter::new(&ops, flags, Order::C, Casting::Unsafe, options).unwrap()
        };
        walk(&mut it, |it| {
            let n = if external { it.inner_size() } else { 1 };
            for i in 0..n {
                let ptr = it.data_ptrs()[1].wrapping_offset(i * it.inner_strides()[1]);
                // SAFETY: the inner loop has `n` elements.
                unsafe { *ptr.cast::<f64>() += 1.0 };
            }
        });
        it.close().unwrap();
    }
    assert_eq!(read(&a), [5., 6., 7., 8., 9., 10.]);
}

#[test]
fn reductions() {
    let b = arange(&[2, 3, 4], "f8");
    let flags = IterFlags::REDUCE_OK | IterFlags::EXTERNAL_LOOP | IterFlags::BUFFERED;
    let rows: (&[i32], &[isize], &[f64]) = (
        &[0, -1, 1],
        &[2, 4],
        &[12., 15., 18., 21., 48., 51., 54., 57.],
    );
    let layers: (&[i32], &[isize], &[f64]) = (
        &[-1, 0, 1],
        &[3, 4],
        &[12., 14., 16., 18., 20., 22., 24., 26., 28., 30., 32., 34.],
    );
    let columns: (&[i32], &[isize], &[f64]) =
        (&[0, 1, -1], &[2, 3], &[6., 22., 38., 54., 70., 86.]);
    let cases = [
        (rows, 0, vec![4; 6]),
        (rows, 3, [3, 1].repeat(6)),
        (rows, 8, vec![4; 6]),
        (layers, 0, vec![12, 12]),
        (layers, 3, vec![3; 8]),
        (layers, 7, vec![7, 5, 7, 5]),
        (layers, 30, vec![12, 12]),
        (columns, 0, vec![4; 6]),
        (columns, 3, [3, 1].repeat(6)),
    ];
    for ((axes, shape, sums), buffer_size, lens) in cases {
        let out = zeros(shape, "f4");
        let op_axes = [None, Some(axes)];
        let options = IterOptions {
            op_axes: Some(&op_axes),
            oa_ndim: Some(3),
            ..with_buffer(buffer_size)
        };
        let ops = [op_as(&b, R, "f8"), op_as(&out, RW, "f8")];
        let mut it = build(&ops, flags, Order::Keep, options).unwrap();
        assert_eq!(sizes(&mut it), lens, "{axes:?} {buffer_size}");
        it.reset().unwrap();
        add(&mut it);
        it.close().unwrap();
        assert_eq!(read(&out), sums, "{axes:?} {buffer_size}");
    }
}

/// NumPy loses results, or gives wrong ones, if a range starts or ends between two
/// elements that are added up. The expected sums are computed here.
#[test]
fn reductions_over_ranges() {
    let b = arange(&[2, 3, 4], "f8");
    let base = IterFlags::REDUCE_OK | IterFlags::BUFFERED | IterFlags::RANGED;
    for (axes, shape) in [
        ([0, -1, 1], [2, 4]),
        ([-1, 0, 1], [3, 4]),
        ([0, 1, -1], [2, 3]),
    ] {
        let op_axes: [Option<&[i32]>; 2] = [None, Some(&axes)];
        for buffer_size in [1, 3, 4, 5, 8, 9, 12, 100] {
            for start in 0..24 {
                for end in start..=24 {
                    let mut flags = base;
                    flags.set(IterFlags::EXTERNAL_LOOP, (start + end) % 2 == 0);
                    let out = zeros(&shape, "f4");
                    let options = IterOptions {
                        op_axes: Some(&op_axes),
                        oa_ndim: Some(3),
                        ..with_buffer(buffer_size)
                    };
                    let ops = [op(&b, R), op_as(&out, RW, "f8")];
                    let mut it = build(&ops, flags, Order::C, options).unwrap();
                    it.reset_to_iter_index_range(start, end).unwrap();
                    add(&mut it);
                    // Goes back to the start of the range.
                    it.reset().unwrap();
                    add(&mut it);
                    it.close().unwrap();
                    let mut sums = vec![0.0; product(&shape) as usize];
                    for i in start..end {
                        let index = [i / 12, i / 4 % 3, i % 4];
                        let mut to = [0; 2];
                        for (axis, &i) in axes.iter().zip(&index) {
                            if *axis >= 0 {
                                to[*axis as usize] = i;
                            }
                        }
                        sums[(to[0] * shape[1] + to[1]) as usize] += 2.0 * i as f64;
                    }
                    assert_eq!(read(&out), sums, "{axes:?} {buffer_size} {start}..{end}");
                }
            }
        }
    }
}

#[test]
fn first_visits() {
    let b = arange(&[2, 3, 4], "f8");
    let out = zeros(&[2, 4], "f8");
    let op_axes: [Option<&[i32]>; 2] = [None, Some(&[0, -1, 1])];
    let options = IterOptions {
        op_axes: Some(&op_axes),
        oa_ndim: Some(3),
        ..IterOptions::default()
    };
    let ops = [op(&b, R), op_as(&out, RW, "f8")];
    for flags in [IterFlags::NONE, IterFlags::BUFFERED] {
        let flags = flags | IterFlags::REDUCE_OK | IterFlags::EXTERNAL_LOOP;
        let mut it = build(&ops, flags, Order::Keep, options).unwrap();
        let visits = walk(&mut it, |it| it.is_first_visit(1));
        assert_eq!(visits, [true, false, false, true, false, false]);
    }
}

#[test]
fn masks() {
    let a = arange(&[2, 3], "f8");
    let mask = zeros(&[2, 3], "?");
    let out = zeros(&[2, 3], "i4");
    for i in [0, 2, 5] {
        // SAFETY: the mask has six elements.
        unsafe { *mask.raw().data.add(i) = 1 };
    }
    let ops = [
        op_as(&a, R, "f8"),
        op_as(&mask, R | OpFlags::ARRAYMASK, "?"),
        op_as(&out, W | OpFlags::WRITEMASKED, "f8"),
    ];
    // SAFETY: the arrays live until the end.
    let mut it = unsafe {
        NdIter::new(
            &ops,
            IterFlags::BUFFERED,
            Order::Keep,
            Casting::Unsafe,
            IterOptions::default(),
        )
        .unwrap()
    };
    walk(&mut it, |it| {
        let (from, to) = (
            it.data_ptrs()[0].cast::<f64>(),
            it.data_ptrs()[2].cast::<f64>(),
        );
        // SAFETY: the operands are iterated as float64.
        unsafe { *to = *from + 10.0 };
    });
    it.close().unwrap();
    assert_eq!(read(&out), [10., 0., 12., 0., 0., 15.]);

    let row = zeros(&[3], "f8");
    let ops = [
        op(&a, R),
        op(&mask, R | OpFlags::ARRAYMASK),
        op(&row, RW | OpFlags::WRITEMASKED),
    ];
    assert_eq!(
        message(build(
            &ops,
            IterFlags::REDUCE_OK,
            Order::Keep,
            IterOptions::default()
        )),
        "Iterator reduction operand is WRITEMASKED, but also broadcasts to multiple mask values. \
         There can be only one mask value per WRITEMASKED element."
    );
}

/// NumPy 2.5.3 looks at the wrong elements of the mask here.
#[test]
fn masks_in_double_loops() {
    let fill = |ops: &[IterOperand], target: usize| {
        let mut it = cast_in_buffers(ops, IterFlags::REDUCE_OK, 0);
        it.reset().unwrap();
        // SAFETY: the target is iterated as float64.
        walk(&mut it, |it| unsafe {
            *it.data_ptrs()[target].cast::<f64>() = 7.0
        });
        it.close().unwrap();
    };
    let mask_all = arange(&[3, 9], "?");
    let mask = slice(&mask_all, 1, 0, 4, 1);
    // SAFETY: the arrays have a first element.
    unsafe { *mask.data.add(10) = 0 };
    let out = zeros(&[3, 4], "i4");
    let sums = zeros(&[3, 1], "f8");
    let mask = op(&mask, R | OpFlags::ARRAYMASK);
    let out_op = op_as(&out, RW | OpFlags::WRITEMASKED, "f8");
    fill(&[mask, out_op, op(&sums, RW)], 1);
    assert_eq!(read(&out), [0., 7., 7., 7., 7., 0., 7., 7., 7., 7., 7., 7.]);

    let a = zeros(&[3, 4], "f8");
    let mask = arange(&[3, 1], "?");
    let sums = zeros(&[3, 1], "i4");
    let mask = op(&mask, R | OpFlags::ARRAYMASK);
    let sums_op = op_as(&sums, RW | OpFlags::WRITEMASKED, "f8");
    fill(&[mask, sums_op, op(&a, R)], 1);
    assert_eq!(read(&sums), [0., 7., 7.]);
}

#[test]
fn copying_in_the_middle() {
    let a = arange(&[4, 5], "i2");
    let external = IterFlags::EXTERNAL_LOOP;
    for (flags, op_flags) in [
        (IterFlags::NONE, R),
        (IterFlags::BUFFERED, R | OpFlags::CONTIG),
        (IterFlags::BUFFERED | external, R | OpFlags::CONTIG),
    ] {
        let ops = [op(&a.reversed(), op_flags)];
        let new = || build(&ops, flags, Order::C, with_buffer(3)).unwrap();
        let expected = chunks(&mut new());
        let mut it = new();
        it.iternext().unwrap();
        it.iternext().unwrap();
        let mut copy = it.try_clone().unwrap();
        assert_eq!(copy.iter_index(), it.iter_index());
        assert_eq!(chunks(&mut copy), expected[2..]);
        assert_eq!(chunks(&mut it), expected[2..]);
        it.reset().unwrap();
        copy.reset().unwrap();
        assert_eq!(chunks(&mut copy), expected);
        assert_eq!(chunks(&mut it), expected);
    }
}

/// An iterator with buffers that cast in any way, before the first reset.
fn cast_in_buffers(ops: &[IterOperand], flags: IterFlags, buffer_size: usize) -> NdIter {
    let flags = flags | IterFlags::BUFFERED | IterFlags::DELAY_BUFALLOC;
    let options = with_buffer(buffer_size);
    // SAFETY: the tests keep their arrays alive.
    unsafe { NdIter::new(ops, flags, Order::Keep, Casting::Unsafe, options).unwrap() }
}

/// Strings to be cast to years, one of which is none.
fn years(texts: &[&str]) -> Allocated {
    let array = zeros(&[texts.len() as isize], "S4");
    for (i, text) in texts.iter().enumerate() {
        // SAFETY: every element has room for four bytes.
        unsafe { array.data.add(4 * i).copy_from(text.as_ptr(), text.len()) };
    }
    array
}

#[test]
fn going_on_after_errors() {
    let error = "Error parsing datetime string \"x\" at position 0";
    let texts = years(&["2020", "x", "2022", "2023", "2024"]);
    let (numbers, direct) = (arange(&[5], "i4"), arange(&[5], "i8"));
    let ops = [
        op_as(&texts, R, "M8[Y]"),
        op_as(&numbers, R, "f8"),
        op(&direct, R),
    ];
    let mut it = cast_in_buffers(&ops, IterFlags::NONE, 2);
    assert_eq!(message(it.reset()), error);
    // All pointers are to the start of the buffers or operands, and stay within them.
    let start = it.data_ptrs().to_vec();
    assert!(start.iter().all(|ptr| !ptr.is_null()));
    assert_eq!(start[2], direct.data);
    let mut copy = it.try_clone().unwrap();
    assert!(
        copy.data_ptrs()[..2]
            .iter()
            .zip(&start)
            .all(|(a, b)| a != b)
    );
    for it in [&mut it, &mut copy] {
        let start = it.data_ptrs().to_vec();
        assert!(it.iternext().unwrap());
        let next: Vec<_> = start.iter().map(|ptr| ptr.wrapping_add(8)).collect();
        assert_eq!(it.data_ptrs(), next);
        // SAFETY: there is a current element, and the buffers are filled again.
        let current = |it: &NdIter| unsafe {
            (
                *it.data_ptrs()[0].cast::<i64>() + 1970,
                *it.data_ptrs()[1].cast::<f64>(),
                *it.data_ptrs()[2].cast::<i64>(),
            )
        };
        let mut found = Vec::new();
        while it.iternext().unwrap() {
            found.push(current(it));
        }
        assert_eq!(found, [(2022, 2.0, 2), (2023, 3.0, 3), (2024, 4.0, 4)]);
    }
}

/// A buffer that could not be filled is not used again when the next one would have
/// the same elements.
#[test]
fn failed_buffers_are_not_reused() {
    let error = "Error parsing datetime string \"x\" at position 0";
    let texts = years(&["2020", "x"]);
    let sums = zeros(&[4, 1], "f8");
    let ops = [op_as(&texts, R, "M8[Y]"), op_as(&sums, RW, "f4")];
    let mut it = cast_in_buffers(&ops, IterFlags::EXTERNAL_LOOP | IterFlags::REDUCE_OK, 4);
    assert_eq!(message(it.reset()), error);
    assert_eq!(it.inner_size(), 0);
    let failure = loop {
        match it.iternext() {
            Ok(more) => assert!(more, "the failed buffer was taken for a good one"),
            Err(failure) => break failure,
        }
    };
    assert_eq!(failure.message(), error);
}

/// `np.nditer(array, ['buffered', 'refs_ok'], [[access]], op_dtypes=[dtype],
/// casting='unsafe').iterationneedsapi`
#[test]
fn need_for_the_api() {
    let ask = |array: DType, dtype: &DType| {
        let array = Allocated::zeros(&[3], array, Order::C).unwrap();
        [R, W].map(|access| {
            let dtype = Some(dtype.clone());
            let ops = [IterOperand {
                dtype,
                ..op(&array, access)
            }];
            cast_in_buffers(&ops, IterFlags::REFS_OK, 0).iteration_needs_api()
        })
    };
    for (array, dtype, reading, writing) in [
        ("f8", "i4", false, false),
        ("f8", "S3", true, true),
        ("i4", "V4", true, true),
        ("S3", "S5", true, true),
        ("U3", ">U3", true, true),
        ("V4", "V8", false, false),
        ("S3", "M8[s]", false, true),
        ("U3", "M8[s]", true, true),
        ("S3", "m8[s]", true, true),
        ("T", "?", false, false),
        ("T", "f8", true, true),
        ("T", "S3", false, false),
        ("T", "U3", false, false),
        ("T", ">U3", true, true),
        ("T", "V3", false, false),
        ("T", "M8[s]", true, true),
        ("?", "T", true, true),
    ] {
        assert_eq!(
            ask(dt(array), &dt(dtype)),
            [reading, writing],
            "{array} {dtype}"
        );
    }
    let field = |name: &str, dtype: &str, offset| Field {
        name: name.into(),
        title: None,
        title_key: TitleKey::None,
        offset,
        dtype: dt(dtype),
    };
    let one = DType::structured_at(vec![field("a", "f4", 0)], 4, 1, false);
    assert_eq!(ask(one.clone(), &dt("f8")), [false; 2]);
    assert_eq!(ask(one, &dt("S3")), [true; 2]);
    let two = vec![field("a", "f4", 0), field("b", "S2", 4)];
    let two = DType::structured_at(two, 6, 1, false);
    let other = vec![field("a", "f8", 0), field("b", "S3", 8)];
    let other = DType::structured_at(other, 11, 1, false);
    assert_eq!(ask(two, &other), [true; 2]);
}

#[test]
fn delayed_buffers() {
    let a = arange(&[5], "i2");
    let flags = IterFlags::BUFFERED | IterFlags::DELAY_BUFALLOC | IterFlags::RANGED;
    let ops = [op_as(&a, R, "f8")];
    let mut it = iter(&ops, flags);
    assert!(it.has_delayed_buffers());
    assert_eq!(
        message(it.iternext()),
        "Iterator construction used delayed buffer allocation, and no reset has been done yet"
    );
    let mut copy = it.try_clone().unwrap();
    it.reset().unwrap();
    assert!(!it.has_delayed_buffers());
    assert_eq!(chunks(&mut it).concat(), [0., 1., 2., 3., 4.]);
    assert!(copy.has_delayed_buffers());
    copy.goto_iter_index(3).unwrap();
    assert_eq!(copy.iter_index(), 3);
    // Only a reset ends the delay.
    assert!(copy.has_delayed_buffers());
    copy.reset().unwrap();
    assert_eq!(chunks(&mut copy).concat(), [0., 1., 2., 3., 4.]);
    let mut it = iter(&ops, flags);
    it.reset_to_iter_index_range(1, 3).unwrap();
    assert_eq!(chunks(&mut it).concat(), [1., 2.]);
}

/// Elements that are subarrays go from the buffer into the new array as a whole.
#[test]
fn subarrays_in_buffers() {
    let a = arange(&[1], "f8");
    let output = IterOperand {
        dtype: Some(DType::subarray(dt("i4"), &[5]).unwrap()),
        ..missing(W | OpFlags::CONTIG)
    };
    let mut it = iter(&[op(&a, R), output], IterFlags::BUFFERED);
    // SAFETY: the buffer has room for one element.
    unsafe { it.data_ptrs()[1].cast::<[i32; 5]>().write([1, 2, 3, 4, 5]) };
    assert!(!it.iternext().unwrap());
    let result = it.take_allocated(1).unwrap();
    it.close().unwrap();
    assert_eq!(result.shape.as_slice(), [1, 5]);
    assert_eq!(read(&result), [1., 2., 3., 4., 5.]);
}
